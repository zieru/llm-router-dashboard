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
	args := BuildSSHArgs(18000, 8000, proxyCmd, "colab_router_engine")
	joined := strings.Join(args, " ")
	if strings.Contains(joined, "localhost") {
		t.Fatalf("SSH args must never use localhost (IPv6 ::1 bug): %s", joined)
	}
	if !strings.Contains(joined, "127.0.0.1:18000:127.0.0.1:8000") {
		t.Fatalf("missing explicit IPv4 forward in %s", joined)
	}
	if !strings.Contains(joined, "ProxyCommand="+proxyCmd) {
		t.Fatalf("missing ProxyCommand in %s", joined)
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
	var starts atomic.Int32
	sup.starter = func(_ context.Context, _ vault.Account, _ string) (TunnelProcess, error) {
		starts.Add(1)
		return newFakeProc(), nil
	}

	ctx := context.Background()
	sup.reconcile(ctx, false)
	if starts.Load() != 1 {
		t.Fatalf("expected 1 initial start, got %d", starts.Load())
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

	// 3rd failure should trigger restart.
	sup.probeAndHeal(ctx)
	if starts.Load() != 2 {
		t.Fatalf("expected restart on 3rd failure, got %d starts", starts.Load())
	}
}
