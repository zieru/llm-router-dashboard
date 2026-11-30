package tunnel

import (
	"context"
	"fmt"
	"log"
	"net/http"
	"os/exec"
	"sync"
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
	cfg        *config.Config
	store      *state.Store
	colabCli   *colab.Client
	logger     *log.Logger
	httpClient *http.Client
	starter    Starter

	mu             sync.Mutex
	activeAccount  string
	activeSession  string
	proc           TunnelProcess
	procCancel     context.CancelFunc
	consecFailures int
	restartCh      chan struct{}
}

// NewSupervisor creates a tunnel supervisor.
func NewSupervisor(cfg *config.Config, store *state.Store, colabCli *colab.Client, logger *log.Logger) *Supervisor {
	if logger == nil {
		logger = log.Default()
	}
	s := &Supervisor{
		cfg:      cfg,
		store:    store,
		colabCli: colabCli,
		logger:   logger,
		httpClient: &http.Client{
			Timeout: 8 * time.Second,
		},
		restartCh: make(chan struct{}, 1),
	}
	s.starter = s.defaultStartSSH
	return s
}

// TriggerRestart requests an immediate tunnel restart (e.g. after session change).
func (s *Supervisor) TriggerRestart() {
	select {
	case s.restartCh <- struct{}{}:
	default:
	}
}

// Run supervises the tunnel until ctx is canceled.
func (s *Supervisor) Run(ctx context.Context) {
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

	// Only run tunnel when a session is in stage >= LoadingVRAMTunnel (3) and has an account + session.
	wantActive := st.SessionName != "" && st.CurrentAccountName != "" && st.Stage >= state.StageLoadingVRAMTunnel

	s.mu.Lock()
	defer s.mu.Unlock()

	if !wantActive {
		if s.proc != nil {
			s.logger.Printf("[tunnel] stopping tunnel (no active session in stage >= 3)")
			s.stopCurrentLocked()
		}
		s.activeAccount = ""
		s.activeSession = ""
		s.consecFailures = 0
		return
	}

	changed := s.activeSession != st.SessionName || s.activeAccount != st.CurrentAccountName
	if !changed && !forceRestart && s.proc != nil {
		return
	}

	if changed {
		s.logger.Printf("[tunnel] session changed (%s/%s -> %s/%s), restarting tunnel",
			s.activeAccount, s.activeSession, st.CurrentAccountName, st.SessionName)
	} else if forceRestart {
		s.logger.Printf("[tunnel] forced tunnel restart for %s/%s", st.CurrentAccountName, st.SessionName)
	}

	s.stopCurrentLocked()

	_, activeAccounts, err := vault.Discover(s.cfg.VaultDir, s.cfg.AccountCount)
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
	hasProc := s.proc != nil
	sess := s.activeSession
	s.mu.Unlock()

	if !hasProc || sess == "" {
		return
	}

	url := fmt.Sprintf("http://127.0.0.1:%d/v1/models", s.cfg.TunnelLocalPort)
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, url, nil)
	if err != nil {
		return
	}
	resp, err := s.httpClient.Do(req)
	ok := err == nil && resp != nil && resp.StatusCode == http.StatusOK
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

func (s *Supervisor) stopCurrentLocked() {
	if s.procCancel != nil {
		s.procCancel()
		s.procCancel = nil
	}
	if s.proc != nil {
		_ = s.proc.Stop()
		s.proc = nil
	}
}

type osTunnelProc struct {
	cmd *exec.Cmd
}

func (p *osTunnelProc) Wait() error {
	return p.cmd.Wait()
}

func (p *osTunnelProc) Stop() error {
	if p.cmd.Process != nil {
		return p.cmd.Process.Kill()
	}
	return nil
}

// BuildSSHArgs constructs the SSH arguments using explicit 127.0.0.1 (never localhost)
// and `colab ssh --proxy-mode` as ProxyCommand.
func BuildSSHArgs(localPort, remotePort int, proxyCommand, sessionName string) []string {
	forward := fmt.Sprintf("127.0.0.1:%d:127.0.0.1:%d", localPort, remotePort)
	return []string{
		"-N",
		"-o", "ExitOnForwardFailure=yes",
		"-o", "ServerAliveInterval=30",
		"-o", "ServerAliveCountMax=3",
		"-o", "StrictHostKeyChecking=no",
		"-o", "UserKnownHostsFile=/dev/null",
		"-o", fmt.Sprintf("ProxyCommand=%s", proxyCommand),
		"-L", forward,
		sessionName,
	}
}

func (s *Supervisor) defaultStartSSH(ctx context.Context, acc vault.Account, sessionName string) (TunnelProcess, error) {
	env, err := s.colabCli.AccountEnv(acc)
	if err != nil {
		return nil, err
	}
	args := BuildSSHArgs(s.cfg.TunnelLocalPort, s.cfg.RemoteGatewayPort, s.colabCli.ProxyCommand(sessionName), sessionName)
	cmd := exec.CommandContext(ctx, "ssh", args...)
	cmd.Env = env
	if err := cmd.Start(); err != nil {
		return nil, err
	}
	s.logger.Printf("[tunnel] started SSH tunnel 127.0.0.1:%d -> 127.0.0.1:%d for %s (%s)",
		s.cfg.TunnelLocalPort, s.cfg.RemoteGatewayPort, acc.Name, sessionName)
	return &osTunnelProc{cmd: cmd}, nil
}
