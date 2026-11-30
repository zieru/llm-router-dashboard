package tunnel

import (
	"context"
	"net/http"
	"net/http/httptest"
	"net/url"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"sync/atomic"
	"testing"
	"time"

	"github.com/zieru/llm-router-dashboard/internal/colab"
	"github.com/zieru/llm-router-dashboard/internal/config"
	"github.com/zieru/llm-router-dashboard/internal/state"
	"github.com/zieru/llm-router-dashboard/internal/vault"
)

func TestBuildSSHArgs_UsesExplicitIPv4AndProxyCommand(t *testing.T) {
	proxyCmd := "colab ssh --proxy-mode -s colab_router_engine --identity /home/zieru/.ssh/id_ed25519 --colab-internal-mode proxy"
	args := BuildSSHArgs(18000, 8000, "/home/zieru/.ssh/id_ed25519", proxyCmd)
	joined := strings.Join(args, " ")
	if strings.Contains(joined, "localhost") {
		t.Fatalf("SSH args must never use localhost (IPv6 ::1 bug): %s", joined)
	}
	if !strings.Contains(joined, "-4 ") && !strings.HasPrefix(joined, "-4") {
		t.Fatalf("missing -4 (IPv4 only) flag in %s", joined)
	}
	if !strings.Contains(joined, "-i /home/zieru/.ssh/id_ed25519") {
		t.Fatalf("missing -i identity flag in %s", joined)
	}
	if !strings.Contains(joined, "127.0.0.1:18000:127.0.0.1:8000") {
		t.Fatalf("missing explicit IPv4 forward in %s", joined)
	}
	if !strings.Contains(joined, "ProxyCommand="+proxyCmd) {
		t.Fatalf("missing ProxyCommand in %s", joined)
	}
	if args[len(args)-1] != "root@colab-runtime" {
		t.Fatalf("last arg (target) = %q, want %q", args[len(args)-1], "root@colab-runtime")
	}
}

func TestFindOrphanedColabSSHPIDs(t *testing.T) {
	proc := t.TempDir()
	writeProc := func(pid, ppid int, comm, cmdline string) {
		dir := filepath.Join(proc, strconv.Itoa(pid))
		if err := os.MkdirAll(dir, 0o755); err != nil {
			t.Fatal(err)
		}
		stat := strconv.Itoa(pid) + " (" + comm + ") S " + strconv.Itoa(ppid) + " 0 0 0"
		if err := os.WriteFile(filepath.Join(dir, "stat"), []byte(stat), 0o644); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(filepath.Join(dir, "cmdline"), []byte(cmdline), 0o644); err != nil {
			t.Fatal(err)
		}
	}

	// Live parent PID 500
	writeProc(500, 1, "router", "router\x00all")
	// Orphaned colab ssh for colab_router_engine (ppid=1) -> MUST be killed
	writeProc(101, 1, "colab", "colab\x00ssh\x00--proxy-mode\x00-s\x00colab_router_engine\x00--colab-internal-mode\x00proxy")
	// Active child colab ssh whose parent 500 is alive -> MUST NOT be killed
	writeProc(102, 500, "colab", "colab\x00ssh\x00--proxy-mode\x00-s\x00colab_router_engine")
	// Interactive user SSH (ppid=1) -> MUST NOT be killed
	writeProc(103, 1, "ssh", "ssh\x00zieru@my-vps")
	// Orphaned colab ssh for a different session -> MUST NOT be killed
	writeProc(104, 1, "colab", "colab\x00ssh\x00--proxy-mode\x00-s\x00other_session")

	got := findOrphanedColabSSHPIDs(proc, 500, "colab_router_engine")
	if len(got) != 1 || got[0] != 101 {
		t.Fatalf("findOrphanedColabSSHPIDs = %v, want [101]", got)
	}
}

type fakeProc struct {
	stopped atomic.Bool
	done    chan struct{}
}

func newFakeProc() *fakeProc {
	return &fakeProc{done: make(chan struct{})}
}

func (p *fakeProc) Wait() error {
	<-p.done
	return nil
}

func (p *fakeProc) Stop() error {
	if p.stopped.CompareAndSwap(false, true) {
		close(p.done)
	}
	return nil
}

func TestSupervisor_ProbeFailuresTriggerRestart(t *testing.T) {
	tmp := t.TempDir()
	vaultDir := filepath.Join(tmp, "vault")
	accDir := filepath.Join(vaultDir, "acc1")
	if err := os.MkdirAll(accDir, 0o700); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(accDir, "token.json"), []byte(`{}`), 0o600); err != nil {
		t.Fatal(err)
	}

	var statusCode atomic.Int32
	statusCode.Store(http.StatusUnauthorized) // 401 from auth-protected gateway should still be healthy
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path == "/v1/models" {
			w.WriteHeader(int(statusCode.Load()))
			return
		}
		w.WriteHeader(http.StatusNotFound)
	}))

	u, _ := url.Parse(srv.URL)
	port, _ := strconv.Atoi(u.Port())

	store, err := state.NewStore(filepath.Join(tmp, "state.json"))
	if err != nil {
		t.Fatal(err)
	}
	_ = store.Update(func(s *state.State) {
		s.CurrentAccountIndex = 0
		s.CurrentAccountName = "acc1"
		s.SessionName = "colab_router_engine"
		s.Stage = state.StageOnline
	})

	cfg := &config.Config{
		VaultDir:              vaultDir,
		TunnelLocalPort:       port,
		RemoteGatewayPort:     8000,
		ProbeInterval:         time.Minute,
		ProbeFailureThreshold: 3,
	}

	sup := NewSupervisor(cfg, store, colab.NewClient("colab", ""), nil)
	sup.restartCooldown = 0
	sup.sessionAliveFn = nil
	var portClears atomic.Int32
	sup.portFreeFn = func(_ context.Context, gotPort int) error {
		if gotPort != port {
			t.Fatalf("portFreeFn got port %d, want %d", gotPort, port)
		}
		portClears.Add(1)
		return nil
	}
	var starts atomic.Int32
	sup.starter = func(_ context.Context, _ vault.Account, _ string) (TunnelProcess, error) {
		starts.Add(1)
		return newFakeProc(), nil
	}

	ctx := context.Background()
	sup.reconcile(ctx, false)
	if starts.Load() != 1 || portClears.Load() != 1 {
		t.Fatalf("expected 1 initial start and 1 port clear, got starts=%d clears=%d", starts.Load(), portClears.Load())
	}

	// 401 Unauthorized means tunnel + gateway are alive -> healthy, no restart.
	sup.probeAndHeal(ctx)
	sup.probeAndHeal(ctx)
	sup.probeAndHeal(ctx)
	if starts.Load() != 1 {
		t.Fatalf("expected no restart on 401 responses, got %d starts", starts.Load())
	}
	if !store.Snapshot().TunnelHealthy {
		t.Fatalf("expected TunnelHealthy=true on 401 response")
	}

	// Simulate dead tunnel (connection refused) by closing the test server.
	srv.Close()

	// 2 failures should not restart yet.
	sup.probeAndHeal(ctx)
	sup.probeAndHeal(ctx)
	if starts.Load() != 1 {
		t.Fatalf("expected no restart before threshold, got %d starts", starts.Load())
	}

	// 3rd failure should trigger restart and port cleanup.
	sup.probeAndHeal(ctx)
	if starts.Load() != 2 || portClears.Load() != 2 {
		t.Fatalf("expected restart and port clear on 3rd failure, got starts=%d clears=%d", starts.Load(), portClears.Load())
	}
}

func TestSupervisor_ClearsDeadSessionBeforeTunnel(t *testing.T) {
	tmp := t.TempDir()
	vaultDir := filepath.Join(tmp, "vault")
	accDir := filepath.Join(vaultDir, "acc1")
	if err := os.MkdirAll(accDir, 0o700); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(accDir, "token.json"), []byte(`{}`), 0o600); err != nil {
		t.Fatal(err)
	}

	store, err := state.NewStore(filepath.Join(tmp, "state.json"))
	if err != nil {
		t.Fatal(err)
	}
	_ = store.Update(func(s *state.State) {
		s.CurrentAccountIndex = 0
		s.CurrentAccountName = "acc1"
		s.SessionName = "colab_router_engine"
		s.Stage = state.StageOnline
		s.Status = "online"
	})

	cfg := &config.Config{
		VaultDir:              vaultDir,
		TunnelLocalPort:       18000,
		RemoteGatewayPort:     8000,
		ProbeInterval:         time.Minute,
		ProbeFailureThreshold: 3,
	}

	sup := NewSupervisor(cfg, store, colab.NewClient("colab", ""), nil)
	sup.restartCooldown = 0
	sup.sessionAliveFn = func(_ context.Context, _ vault.Account, _, _ string) (bool, bool) {
		return false, true // checked=true, alive=false
	}
	var starts atomic.Int32
	sup.starter = func(_ context.Context, _ vault.Account, _ string) (TunnelProcess, error) {
		starts.Add(1)
		return newFakeProc(), nil
	}

	sup.reconcile(context.Background(), false)
	if starts.Load() != 0 {
		t.Fatalf("expected SSH tunnel NOT to start for dead session, got %d starts", starts.Load())
	}
	st := store.Snapshot()
	if st.Stage != state.StageWaitingForGPU || st.SessionName != "" || st.Status != "waiting_for_gpu" {
		t.Fatalf("expected dead session state cleared to waiting_for_gpu, got %+v", st)
	}
}

func TestParseSSPIDsAndLsofPIDs(t *testing.T) {
	ssOut := `State  Recv-Q Send-Q Local Address:Port  Peer Address:Port Process
LISTEN 0      128        127.0.0.1:18000      0.0.0.0:*     users:(("ssh",pid=8312,fd=4),("ssh",pid=8312,fd=5))
LISTEN 0      128            [::1]:18000         [::]:*     users:(("ssh",pid=9001,fd=6))`
	gotSS := parseSSPIDs(ssOut)
	if len(gotSS) != 2 || gotSS[0] != 8312 || gotSS[1] != 9001 {
		t.Fatalf("parseSSPIDs = %v, want [8312 9001]", gotSS)
	}

	lsofOut := "8312\n9001\n8312\n"
	gotLsof := parseLsofPIDs(lsofOut)
	if len(gotLsof) != 2 || gotLsof[0] != 8312 || gotLsof[1] != 9001 {
		t.Fatalf("parseLsofPIDs = %v, want [8312 9001]", gotLsof)
	}
}

func TestSupervisor_HalfDeadTunnelTriggersRestart(t *testing.T) {
	tmp := t.TempDir()
	vaultDir := filepath.Join(tmp, "vault")
	accDir := filepath.Join(vaultDir, "acc1")
	if err := os.MkdirAll(accDir, 0o700); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(accDir, "token.json"), []byte(`{}`), 0o600); err != nil {
		t.Fatal(err)
	}

	// Simulate a half-dead tunnel: TCP port is open and accepting connections,
	// but immediately drops the connection (EOF / connection reset by peer).
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if hj, ok := w.(http.Hijacker); ok {
			if conn, _, err := hj.Hijack(); err == nil {
				_ = conn.Close()
				return
			}
		}
		w.WriteHeader(http.StatusBadGateway)
	}))
	defer srv.Close()

	u, _ := url.Parse(srv.URL)
	port, _ := strconv.Atoi(u.Port())

	store, err := state.NewStore(filepath.Join(tmp, "state.json"))
	if err != nil {
		t.Fatal(err)
	}
	_ = store.Update(func(s *state.State) {
		s.CurrentAccountIndex = 0
		s.CurrentAccountName = "acc1"
		s.SessionName = "colab_router_engine"
		s.Stage = state.StageOnline
	})

	cfg := &config.Config{
		VaultDir:              vaultDir,
		TunnelLocalPort:       port,
		RemoteGatewayPort:     8000,
		ProbeInterval:         time.Minute,
		ProbeFailureThreshold: 3,
	}

	sup := NewSupervisor(cfg, store, colab.NewClient("colab", ""), nil)
	sup.restartCooldown = 0
	sup.sessionAliveFn = nil
	var portClears atomic.Int32
	sup.portFreeFn = func(_ context.Context, _ int) error {
		portClears.Add(1)
		return nil
	}
	var procs []*fakeProc
	sup.starter = func(_ context.Context, _ vault.Account, _ string) (TunnelProcess, error) {
		p := newFakeProc()
		procs = append(procs, p)
		return p, nil
	}

	ctx := context.Background()
	sup.reconcile(ctx, false)
	if len(procs) != 1 {
		t.Fatalf("expected 1 initial tunnel, got %d", len(procs))
	}

	// 3 consecutive half-dead probe failures should force-stop the stuck tunnel and restart.
	sup.probeAndHeal(ctx)
	sup.probeAndHeal(ctx)
	sup.probeAndHeal(ctx)

	if !procs[0].stopped.Load() {
		t.Fatalf("expected stuck half-dead tunnel proc to be stopped")
	}
	if len(procs) != 2 || portClears.Load() != 2 {
		t.Fatalf("expected forced restart + port clear on half-dead tunnel, got procs=%d clears=%d", len(procs), portClears.Load())
	}
}

