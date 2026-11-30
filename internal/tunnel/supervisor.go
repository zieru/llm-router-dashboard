package tunnel

import (
	"context"
	"fmt"
	"log"
	"net"
	"net/http"
	"os"
	"os/exec"
	"path/filepath"
	"regexp"
	"strconv"
	"strings"
	"sync"
	"syscall"
	"time"

	"github.com/zieru/llm-router-dashboard/internal/colab"
	"github.com/zieru/llm-router-dashboard/internal/config"
	"github.com/zieru/llm-router-dashboard/internal/state"
	"github.com/zieru/llm-router-dashboard/internal/vault"
)

// TunnelProcess abstracts an active SSH tunnel subprocess for testing.
type TunnelProcess interface {
	Wait() error
	Stop() error
}

// Starter starts an SSH tunnel for a given account and session name.
type Starter func(ctx context.Context, acc vault.Account, sessionName string) (TunnelProcess, error)

// Supervisor manages the SSH port-forward tunnel and its 1-minute health probe.
type Supervisor struct {
	cfg             *config.Config
	store           *state.Store
	colabCli        *colab.Client
	logger          *log.Logger
	httpClient      *http.Client
	starter         Starter
	sessionAliveFn  func(ctx context.Context, acc vault.Account, sessionName, sessionEndpoint string) (alive bool, checked bool)
	portFreeFn      func(ctx context.Context, port int) error
	restartCooldown time.Duration

	mu             sync.Mutex
	activeAccount  string
	activeSession  string
	activeEndpoint string
	proc           TunnelProcess
	procCancel     context.CancelFunc
	consecFailures int
	paused         bool
	restartCh      chan struct{}
}

// NewSupervisor creates a tunnel supervisor.
func NewSupervisor(cfg *config.Config, store *state.Store, colabCli *colab.Client, logger *log.Logger) *Supervisor {
	if logger == nil {
		logger = log.Default()
	}
	s := &Supervisor{
		cfg:             cfg,
		store:           store,
		colabCli:        colabCli,
		logger:          logger,
		restartCooldown: 5 * time.Second,
		httpClient: &http.Client{
			Timeout: 8 * time.Second,
		},
		restartCh: make(chan struct{}, 1),
	}
	s.starter = s.defaultStartSSH
	s.sessionAliveFn = s.defaultCheckSessionAlive
	s.portFreeFn = s.defaultEnsurePortFree
	return s
}

// SetStarterForTest overrides the SSH starter (for integration tests).
func (s *Supervisor) SetStarterForTest(fn Starter) {
	s.starter = fn
	s.restartCooldown = 0
}

// SetPortFreeHookForTest overrides the local port cleanup hook (for integration tests).
func (s *Supervisor) SetPortFreeHookForTest(fn func(ctx context.Context, port int) error) {
	s.portFreeFn = fn
}

// TriggerRestart requests an immediate tunnel restart (e.g. after session change).
func (s *Supervisor) TriggerRestart() {
	select {
	case s.restartCh <- struct{}{}:
	default:
	}
}

// PauseForMaintenance temporarily stops the SSH tunnel and waits for the
// Colab runtime SSH slot to clear so an SSH maintenance operation (like SwitchModel)
// does not hit HTTP 429 "Already-active SSH session".
func (s *Supervisor) PauseForMaintenance() {
	s.mu.Lock()
	s.paused = true
	hadProc := s.stopCurrentLocked()
	cooldown := s.restartCooldown
	s.mu.Unlock()

	s.logger.Printf("[tunnel] paused for maintenance (stopped_existing=%v)", hadProc)
	if hadProc && cooldown > 0 {
		time.Sleep(cooldown)
	}
}

// ResumeFromMaintenance unpauses the tunnel supervisor and triggers an immediate reconnect.
func (s *Supervisor) ResumeFromMaintenance() {
	s.mu.Lock()
	s.paused = false
	s.mu.Unlock()
	s.logger.Printf("[tunnel] resumed from maintenance; reconnecting tunnel")
	s.TriggerRestart()
}

// Run supervises the tunnel until ctx is canceled.
func (s *Supervisor) Run(ctx context.Context) {
	s.cleanupOrphanedSSH(ctx)

	watchTicker := time.NewTicker(3 * time.Second)
	probeTicker := time.NewTicker(s.cfg.ProbeInterval)
	defer watchTicker.Stop()
	defer probeTicker.Stop()
	defer s.stopCurrent()

	for {
		select {
		case <-ctx.Done():
			return
		case <-s.restartCh:
			s.reconcile(ctx, true)
		case <-watchTicker.C:
			s.reconcile(ctx, false)
		case <-probeTicker.C:
			s.probeAndHeal(ctx)
		}
	}
}

func (s *Supervisor) reconcile(ctx context.Context, forceRestart bool) {
	st, err := s.store.LoadFromDisk()
	if err != nil {
		st = s.store.Snapshot()
	}

	// Only run tunnel when router is not paused and a session is in stage >= LoadingVRAMTunnel (3).
	wantActive := !st.Paused && st.SessionName != "" && st.CurrentAccountName != "" && st.Stage >= state.StageLoadingVRAMTunnel

	s.mu.Lock()
	defer s.mu.Unlock()

	if s.paused {
		return
	}

	if !wantActive {
		if s.proc != nil {
			s.logger.Printf("[tunnel] stopping tunnel (paused=%v, no active session in stage >= 3)", st.Paused)
			s.stopCurrentLocked()
		}
		s.activeAccount = ""
		s.activeSession = ""
		s.activeEndpoint = ""
		s.consecFailures = 0
		return
	}

	changed := s.activeSession != st.SessionName ||
		s.activeAccount != st.CurrentAccountName ||
		(st.SessionEndpoint != "" && s.activeEndpoint != st.SessionEndpoint)
	if !changed && !forceRestart && s.proc != nil {
		return
	}

	if changed {
		s.logger.Printf("[tunnel] session changed (%s/%s -> %s/%s), restarting tunnel",
			s.activeAccount, s.activeSession, st.CurrentAccountName, st.SessionName)
	} else if forceRestart {
		s.logger.Printf("[tunnel] forced tunnel restart for %s/%s", st.CurrentAccountName, st.SessionName)
	}

	if s.stopCurrentLocked() && s.restartCooldown > 0 {
		s.logger.Printf("[tunnel] waiting %s for previous SSH session to close", s.restartCooldown)
		s.mu.Unlock()
		select {
		case <-ctx.Done():
			s.mu.Lock()
			return
		case <-time.After(s.restartCooldown):
		}
		s.mu.Lock()
	}

	_, activeAccounts, err := vault.Discover(s.cfg.VaultDir, 0)
	if err != nil {
		s.logger.Printf("[tunnel] vault discovery error: %v", err)
		return
	}
	var targetAcc vault.Account
	found := false
	for _, a := range activeAccounts {
		if a.Name == st.CurrentAccountName {
			targetAcc = a
			found = true
			break
		}
	}
	if !found {
		s.logger.Printf("[tunnel] account %q not found in vault", st.CurrentAccountName)
		return
	}

	if s.sessionAliveFn != nil {
		if alive, checked := s.sessionAliveFn(ctx, targetAcc, st.SessionName, st.SessionEndpoint); checked && !alive {
			s.logger.Printf("[tunnel] session %s on %s is no longer alive; clearing state to waiting_for_gpu", st.SessionName, targetAcc.Name)
			s.activeAccount = ""
			s.activeSession = ""
			s.consecFailures = 0
			_ = s.store.Update(func(cur *state.State) {
				cur.SessionName = ""
				cur.SessionEndpoint = ""
				cur.Stage = state.StageWaitingForGPU
				cur.Status = "waiting_for_gpu"
				cur.StageDetail = fmt.Sprintf("Previous session %s on %s ended/preempted; waiting for GPU", st.SessionName, targetAcc.Name)
				cur.TunnelHealthy = false
				cur.Switching = false
			})
			return
		}
	}

	if s.portFreeFn != nil && s.cfg.TunnelLocalPort > 0 {
		if err := s.portFreeFn(ctx, s.cfg.TunnelLocalPort); err != nil {
			s.logger.Printf("[tunnel] local port %d still busy before starting tunnel: %v", s.cfg.TunnelLocalPort, err)
			_ = s.store.Update(func(cur *state.State) {
				cur.TunnelHealthy = false
			})
			return
		}
	}

	if st.SessionEndpoint != "" && s.colabCli != nil {
		s.colabCli.SetActiveSessionLock(st.SessionName, st.SessionEndpoint)
		repaired, mapErr := s.colabCli.EnsureAndVerifySessionMapping(st.SessionName, st.SessionEndpoint)
		if mapErr != nil {
			s.logger.Printf("[tunnel] failed to verify sessions.json mapping %s -> %s: %v", st.SessionName, st.SessionEndpoint, mapErr)
			_ = s.store.Update(func(cur *state.State) {
				cur.TunnelHealthy = false
			})
			return
		}
		if repaired {
			s.logger.Printf("[tunnel] repaired sessions.json drift -> locked %s -> %s before starting SSH", st.SessionName, st.SessionEndpoint)
		} else {
			s.logger.Printf("[tunnel] verified sessions.json mapping %s -> %s", st.SessionName, st.SessionEndpoint)
		}
	}

	procCtx, cancel := context.WithCancel(ctx)
	proc, err := s.starter(procCtx, targetAcc, st.SessionName)
	if err != nil {
		cancel()
		s.logger.Printf("[tunnel] failed to start SSH tunnel: %v", err)
		_ = s.store.Update(func(cur *state.State) {
			cur.TunnelHealthy = false
		})
		return
	}

	s.proc = proc
	s.procCancel = cancel
	s.activeAccount = targetAcc.Name
	s.activeSession = st.SessionName
	s.activeEndpoint = st.SessionEndpoint
	s.consecFailures = 0

	_ = s.store.Update(func(cur *state.State) {
		cur.TunnelLastRestart = time.Now().UTC()
	})

	go func(p TunnelProcess, sess string) {
		if err := p.Wait(); err != nil && ctx.Err() == nil {
			s.logger.Printf("[tunnel] SSH process for %s exited: %v", sess, err)
		}
		s.mu.Lock()
		if s.proc == p {
			s.proc = nil
		}
		s.mu.Unlock()
	}(proc, st.SessionName)
}

func (s *Supervisor) probeAndHeal(ctx context.Context) {
	s.mu.Lock()
	paused := s.paused
	hasProc := s.proc != nil
	sess := s.activeSession
	s.mu.Unlock()

	if paused || !hasProc || sess == "" {
		return
	}

	if st := s.store.Snapshot(); st.SessionEndpoint != "" && st.SessionName != "" && s.colabCli != nil {
		if repaired, mapErr := s.colabCli.EnsureAndVerifySessionMapping(st.SessionName, st.SessionEndpoint); mapErr != nil {
			s.logger.Printf("[tunnel] sessions.json verify warning: %v", mapErr)
		} else if repaired {
			s.logger.Printf("[tunnel] detected sessions.json drift during health probe; restored %s -> %s", st.SessionName, st.SessionEndpoint)
		}
	}

	url := fmt.Sprintf("http://127.0.0.1:%d/v1/models", s.cfg.TunnelLocalPort)
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, url, nil)
	if err != nil {
		return
	}
	resp, err := s.httpClient.Do(req)
	// Any HTTP response (e.g. 200 OK or 401 Unauthorized) proves the SSH tunnel
	// is alive and the gateway is listening; only transport errors are failures.
	ok := err == nil && resp != nil
	if resp != nil {
		resp.Body.Close()
	}

	if ok {
		s.mu.Lock()
		s.consecFailures = 0
		s.mu.Unlock()
		_ = s.store.Update(func(cur *state.State) {
			cur.TunnelHealthy = true
		})
		return
	}

	s.mu.Lock()
	s.consecFailures++
	failures := s.consecFailures
	s.mu.Unlock()

	s.logger.Printf("[tunnel] health probe failed (%d/%d) on %s: %v",
		failures, s.cfg.ProbeFailureThreshold, url, err)

	_ = s.store.Update(func(cur *state.State) {
		cur.TunnelHealthy = false
	})

	if failures >= s.cfg.ProbeFailureThreshold {
		s.logger.Printf("[tunnel] %d consecutive probe failures; restarting tunnel automatically", failures)
		s.reconcile(ctx, true)
	}
}

func (s *Supervisor) stopCurrent() {
	s.mu.Lock()
	defer s.mu.Unlock()
	s.stopCurrentLocked()
}

func (s *Supervisor) stopCurrentLocked() bool {
	hadProc := s.proc != nil || s.procCancel != nil
	if s.procCancel != nil {
		s.procCancel()
		s.procCancel = nil
	}
	if s.proc != nil {
		_ = s.proc.Stop()
		s.proc = nil
	}
	return hadProc
}

type osTunnelProc struct {
	cmd      *exec.Cmd
	logger   *log.Logger
	waitOnce sync.Once
	waitErr  error
	done     chan struct{}
}

func newOSTunnelProc(cmd *exec.Cmd, logger *log.Logger) *osTunnelProc {
	return &osTunnelProc{
		cmd:    cmd,
		logger: logger,
		done:   make(chan struct{}),
	}
}

func (p *osTunnelProc) Wait() error {
	p.waitOnce.Do(func() {
		p.waitErr = p.cmd.Wait()
		close(p.done)
	})
	return p.waitErr
}

func (p *osTunnelProc) Stop() error {
	if p.cmd.Process != nil {
		pid := p.cmd.Process.Pid
		// Kill the entire process group so child `colab ssh --proxy-mode` also exits.
		if pgid, err := syscall.Getpgid(pid); err == nil && pgid > 0 {
			if p.logger != nil {
				p.logger.Printf("[tunnel] stopping SSH tunnel pid=%d (pgid=%d)", pid, pgid)
			}
			_ = syscall.Kill(-pgid, syscall.SIGKILL)
		} else {
			if p.logger != nil {
				p.logger.Printf("[tunnel] stopping SSH tunnel pid=%d", pid)
			}
			_ = p.cmd.Process.Kill()
		}
	}
	select {
	case <-p.done:
	case <-time.After(5 * time.Second):
	}
	return nil
}

// BuildSSHArgs constructs the SSH arguments using explicit IPv4 (-4) and 127.0.0.1
// (never localhost), the configured SSH private key (-i), `colab ssh --proxy-mode`
// as ProxyCommand, and target `root@colab-runtime`.
func BuildSSHArgs(localPort, remotePort int, sshKeyPath, proxyCommand string) []string {
	if sshKeyPath == "" {
		sshKeyPath = "/home/zieru/.ssh/id_ed25519"
	}
	forward := fmt.Sprintf("127.0.0.1:%d:127.0.0.1:%d", localPort, remotePort)
	return []string{
		"-4",
		"-i", sshKeyPath,
		"-N",
		"-o", "ExitOnForwardFailure=yes",
		"-o", "ServerAliveInterval=30",
		"-o", "ServerAliveCountMax=3",
		"-o", "StrictHostKeyChecking=no",
		"-o", "UserKnownHostsFile=/dev/null",
		"-o", fmt.Sprintf("ProxyCommand=%s", proxyCommand),
		"-L", forward,
		"root@colab-runtime",
	}
}

func (s *Supervisor) defaultStartSSH(ctx context.Context, acc vault.Account, sessionName string) (TunnelProcess, error) {
	env, err := s.colabCli.AccountEnv(acc)
	if err != nil {
		return nil, err
	}
	st := s.store.Snapshot()
	if st.SessionEndpoint != "" {
		if _, mapErr := s.colabCli.EnsureAndVerifySessionMapping(sessionName, st.SessionEndpoint); mapErr != nil {
			return nil, fmt.Errorf("verify sessions.json before ssh: %w", mapErr)
		}
	}
	args := BuildSSHArgs(s.cfg.TunnelLocalPort, s.cfg.RemoteGatewayPort, s.cfg.SSHKeyPath, s.colabCli.ProxyCommand(sessionName))
	cmd := exec.CommandContext(ctx, "ssh", args...)
	cmd.Env = env
	cmd.SysProcAttr = &syscall.SysProcAttr{Setpgid: true}
	if err := cmd.Start(); err != nil {
		return nil, err
	}
	s.logger.Printf("[tunnel] started SSH tunnel pid=%d endpoint=%s 127.0.0.1:%d -> 127.0.0.1:%d for %s (%s)",
		cmd.Process.Pid, st.SessionEndpoint, s.cfg.TunnelLocalPort, s.cfg.RemoteGatewayPort, acc.Name, sessionName)
	return newOSTunnelProc(cmd, s.logger), nil
}

// cleanupOrphanedSSH terminates stale/orphaned `colab ssh --proxy-mode` (and its
// parent-less ssh) processes targeting the configured session name from previous
// router runs, leaving interactive user SSH sessions untouched, and frees the
// configured local tunnel port if still held by a stale process.
func (s *Supervisor) cleanupOrphanedSSH(ctx context.Context) {
	sessionName := s.cfg.SessionName
	if sessionName == "" {
		sessionName = "colab_router_engine"
	}
	s.logger.Printf("[tunnel] startup cleanup: scanning orphaned colab SSH processes and port %d holders", s.cfg.TunnelLocalPort)
	pids := findOrphanedColabSSHPIDs("/proc", os.Getpid(), sessionName)
	for _, pid := range pids {
		s.logger.Printf("[tunnel] killing orphaned colab SSH process pid=%d for session %s", pid, sessionName)
		_ = syscall.Kill(pid, syscall.SIGKILL)
	}
	if len(pids) > 0 && s.restartCooldown > 0 {
		s.logger.Printf("[tunnel] waiting %s after cleaning %d orphaned SSH process(es)", s.restartCooldown, len(pids))
		select {
		case <-ctx.Done():
		case <-time.After(s.restartCooldown):
		}
	}
	if s.portFreeFn != nil && s.cfg.TunnelLocalPort > 0 {
		if err := s.portFreeFn(ctx, s.cfg.TunnelLocalPort); err != nil {
			s.logger.Printf("[tunnel] startup port %d cleanup warning: %v", s.cfg.TunnelLocalPort, err)
		}
	}
}

var ssPIDRegexp = regexp.MustCompile(`pid=(\d+)`)

func parseSSPIDs(out string) []int {
	seen := make(map[int]struct{})
	var pids []int
	for _, m := range ssPIDRegexp.FindAllStringSubmatch(out, -1) {
		pid, err := strconv.Atoi(m[1])
		if err != nil || pid <= 1 {
			continue
		}
		if _, ok := seen[pid]; !ok {
			seen[pid] = struct{}{}
			pids = append(pids, pid)
		}
	}
	return pids
}

func parseLsofPIDs(out string) []int {
	seen := make(map[int]struct{})
	var pids []int
	for _, line := range strings.Fields(out) {
		pid, err := strconv.Atoi(strings.TrimSpace(line))
		if err != nil || pid <= 1 {
			continue
		}
		if _, ok := seen[pid]; !ok {
			seen[pid] = struct{}{}
			pids = append(pids, pid)
		}
	}
	return pids
}

func findPortHolderPIDs(ctx context.Context, port int) []int {
	selfPID := os.Getpid()
	filter := fmt.Sprintf("sport = :%d", port)
	if out, err := exec.CommandContext(ctx, "ss", "-ltnp", filter).CombinedOutput(); err == nil {
		var pids []int
		for _, pid := range parseSSPIDs(string(out)) {
			if pid != selfPID {
				pids = append(pids, pid)
			}
		}
		if len(pids) > 0 {
			return pids
		}
	}
	if out, err := exec.CommandContext(ctx, "lsof", "-t", fmt.Sprintf("-iTCP:%d", port), "-sTCP:LISTEN").CombinedOutput(); err == nil {
		var pids []int
		for _, pid := range parseLsofPIDs(string(out)) {
			if pid != selfPID {
				pids = append(pids, pid)
			}
		}
		return pids
	}
	return nil
}

func isTCPPortFree(port int) bool {
	ln, err := net.Listen("tcp", fmt.Sprintf("127.0.0.1:%d", port))
	if err != nil {
		return false
	}
	_ = ln.Close()
	return true
}

func (s *Supervisor) defaultEnsurePortFree(ctx context.Context, port int) error {
	if isTCPPortFree(port) {
		return nil
	}

	pids := findPortHolderPIDs(ctx, port)
	selfPID := os.Getpid()
	selfPgid, _ := syscall.Getpgid(selfPID)
	for _, pid := range pids {
		if pid <= 1 || pid == selfPID {
			continue
		}
		s.logger.Printf("[tunnel] killing stale process pid=%d holding local port %d", pid, port)
		if pgid, err := syscall.Getpgid(pid); err == nil && pgid > 0 && pgid != selfPgid {
			_ = syscall.Kill(-pgid, syscall.SIGKILL)
		} else {
			_ = syscall.Kill(pid, syscall.SIGKILL)
		}
	}

	for i := 0; i < 10; i++ {
		if isTCPPortFree(port) {
			s.logger.Printf("[tunnel] local port %d is now free", port)
			return nil
		}
		select {
		case <-ctx.Done():
			return ctx.Err()
		case <-time.After(200 * time.Millisecond):
		}
	}
	return fmt.Errorf("local port %d remains in use after killing holder pids %v", port, pids)
}

func findOrphanedColabSSHPIDs(procRoot string, selfPID int, sessionName string) []int {
	entries, err := os.ReadDir(procRoot)
	if err != nil {
		return nil
	}
	var killed []int
	for _, entry := range entries {
		if !entry.IsDir() {
			continue
		}
		pid, err := strconv.Atoi(entry.Name())
		if err != nil || pid <= 1 || pid == selfPID {
			continue
		}
		ppid, ok := readProcPPID(filepath.Join(procRoot, entry.Name(), "stat"))
		if !ok {
			continue
		}
		// Only clean up orphaned processes whose parent died (reparented to PID 1 or missing parent).
		isOrphan := ppid == 1
		if !isOrphan && ppid > 1 {
			if _, statErr := os.Stat(filepath.Join(procRoot, strconv.Itoa(ppid))); os.IsNotExist(statErr) {
				isOrphan = true
			}
		}
		if !isOrphan {
			continue
		}

		rawCmd, err := os.ReadFile(filepath.Join(procRoot, entry.Name(), "cmdline"))
		if err != nil || len(rawCmd) == 0 {
			continue
		}
		cmdline := strings.ReplaceAll(string(rawCmd), "\x00", " ")
		if isOrphanedColabSSHCmd(cmdline, sessionName) {
			killed = append(killed, pid)
		}
	}
	return killed
}

func readProcPPID(statPath string) (int, bool) {
	raw, err := os.ReadFile(statPath)
	if err != nil {
		return 0, false
	}
	s := string(raw)
	closeParen := strings.LastIndexByte(s, ')')
	if closeParen < 0 || closeParen+2 >= len(s) {
		return 0, false
	}
	fields := strings.Fields(s[closeParen+2:])
	// fields[0] is state, fields[1] is ppid
	if len(fields) < 2 {
		return 0, false
	}
	ppid, err := strconv.Atoi(fields[1])
	if err != nil {
		return 0, false
	}
	return ppid, true
}

func isOrphanedColabSSHCmd(cmdline, sessionName string) bool {
	if !strings.Contains(cmdline, sessionName) {
		return false
	}
	if strings.Contains(cmdline, "colab") && strings.Contains(cmdline, "ssh") && strings.Contains(cmdline, "--proxy-mode") {
		return true
	}
	if strings.Contains(cmdline, "root@colab-runtime") && strings.Contains(cmdline, "--proxy-mode") {
		return true
	}
	return false
}

func (s *Supervisor) defaultCheckSessionAlive(ctx context.Context, acc vault.Account, sessionName, sessionEndpoint string) (bool, bool) {
	if s.colabCli == nil {
		return false, false
	}
	sessions, err := s.colabCli.ListSessions(ctx, acc)
	if err != nil {
		s.logger.Printf("[tunnel] colab sessions check failed for %s: %v", acc.Name, err)
		return false, false
	}
	_, alive := colab.MatchLiveSession(sessions, sessionName, sessionEndpoint)
	return alive, true
}
