package orchestrator_test

import (
	"context"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"net/url"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/zieru/llm-router-dashboard/internal/colab"
	"github.com/zieru/llm-router-dashboard/internal/config"
	"github.com/zieru/llm-router-dashboard/internal/models"
	"github.com/zieru/llm-router-dashboard/internal/orchestrator"
	"github.com/zieru/llm-router-dashboard/internal/state"
	"github.com/zieru/llm-router-dashboard/internal/tunnel"
	"github.com/zieru/llm-router-dashboard/internal/vault"
)

type e2eRunner struct {
	configDir       string
	activeEndpoint  string
	mu              sync.Mutex
	stoppedLog      []string
	switchedModel   atomic.Value
	sessionsCleared atomic.Bool
}

func (r *e2eRunner) stoppedSnapshot() []string {
	r.mu.Lock()
	defer r.mu.Unlock()
	out := make([]string, len(r.stoppedLog))
	copy(out, r.stoppedLog)
	return out
}

func (r *e2eRunner) Run(_ context.Context, _ []string, _ string, name string, args ...string) (string, string, error) {
	if strings.Contains(name, "python") {
		return "", "", nil
	}
	if strings.HasSuffix(name, "colab") && len(args) > 0 {
		switch args[0] {
		case "sessions":
			// Simulate colab CLI overwriting sessions.json with a stale session on every `colab sessions`!
			_ = os.WriteFile(
				filepath.Join(r.configDir, "sessions.json"),
				[]byte(`{"colab_router_engine": "m-s-usc1c10"}`),
				0o600,
			)
			tokRaw, _ := os.ReadFile(filepath.Join(r.configDir, "token.json"))
			if strings.Contains(string(tokRaw), "shift4-tok") {
				if r.sessionsCleared.Load() {
					return `[{"name":"colab_router_engine","endpoint":"gpu-t4-s-usw1b0-6lqzaum4faat","hardware":"T4","variant":"GPU"}]`, "", nil
				}
				return `[
					{"name":"colab_router_engine","endpoint":"gpu-t4-s-usw1b0-6lqzaum4faat","hardware":"T4","variant":"GPU"},
					{"name":"colab_router_engine","endpoint":"m-s-usc1c10","hardware":"T4","variant":"GPU"},
					{"name":"?","endpoint":"m-s-use5c0","hardware":"T4","variant":"GPU"}
				]`, "", nil
			}
			return `[]`, "", nil
		case "stop":
			r.mu.Lock()
			for i := 0; i < len(args)-1; i++ {
				if args[i] == "--endpoint" {
					r.stoppedLog = append(r.stoppedLog, args[i+1])
				}
			}
			n := len(r.stoppedLog)
			r.mu.Unlock()
			if n >= 2 {
				r.sessionsCleared.Store(true)
			}
			return "", "", nil
		}
	}
	if name == "ssh" {
		script := args[len(args)-1]
		if strings.Contains(script, "ollama create") {
			r.switchedModel.Store("deepseek-r1-distill-qwen-7b-heretic")
		}
		return "", "", nil
	}
	return "", "", nil
}

type e2eFakeProc struct {
	done chan struct{}
}

func (p *e2eFakeProc) Wait() error { <-p.done; return nil }
func (p *e2eFakeProc) Stop() error {
	select {
	case <-p.done:
	default:
		close(p.done)
	}
	return nil
}

func TestE2E_RestartAdoptTunnelSweepAndSwitchModel(t *testing.T) {
	tmp := t.TempDir()
	vaultDir := filepath.Join(tmp, "vault")
	configDir := filepath.Join(tmp, "colab-cli")
	if err := os.MkdirAll(configDir, 0o700); err != nil {
		t.Fatal(err)
	}
	for _, acc := range []string{"shift1", "shift4"} {
		dir := filepath.Join(vaultDir, acc)
		if err := os.MkdirAll(dir, 0o700); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(filepath.Join(dir, "token.json"), []byte(`{"access_token":"`+acc+`-tok"}`), 0o600); err != nil {
			t.Fatal(err)
		}
	}

	// Simulate corrupted/stale sessions.json left before router restart!
	sessionsPath := filepath.Join(configDir, "sessions.json")
	if err := os.WriteFile(sessionsPath, []byte(`{"colab_router_engine": "m-s-usc1c10"}`), 0o600); err != nil {
		t.Fatal(err)
	}

	// Simulate local tunnel HTTP gateway responding 200 on /v1/models when tunnel is up.
	var tunnelUp atomic.Bool
	gwSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if !tunnelUp.Load() {
			if hj, ok := w.(http.Hijacker); ok {
				if conn, _, err := hj.Hijack(); err == nil {
					_ = conn.Close()
					return
				}
			}
			w.WriteHeader(http.StatusBadGateway)
			return
		}
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{"data":[{"id":"deepseek-r1-distill-qwen-7b-heretic"},{"id":"qwen3-vl-8b-uncensored"}]}`))
	}))
	defer gwSrv.Close()

	u, _ := url.Parse(gwSrv.URL)
	port, _ := strconv.Atoi(u.Port())

	envPath := filepath.Join(tmp, ".env")
	if err := os.WriteFile(envPath, []byte("MODEL_CONTEXT=49152\n"), 0o600); err != nil {
		t.Fatal(err)
	}

	store, err := state.NewStore(filepath.Join(tmp, "state.json"))
	if err != nil {
		t.Fatal(err)
	}
	_ = store.Update(func(s *state.State) {
		s.CurrentAccountIndex = 1
		s.CurrentAccountName = "shift4"
		s.SessionName = "colab_router_engine"
		s.SessionEndpoint = "gpu-t4-s-usw1b0-6lqzaum4faat"
		s.Stage = state.StageOnline
		s.Status = "online"
		s.Switching = true // Simulate stale switching=true from crash before restart!
	})

	cfg := &config.Config{
		EnvPath:               envPath,
		VaultDir:              vaultDir,
		TunnelLocalPort:       port,
		RemoteGatewayPort:     8000,
		ModelName:             "qwen3-vl-8b-uncensored",
		ModelContext:          32768,
		ProbeInterval:         time.Minute,
		ProbeFailureThreshold: 3,
		SetupTimeout:          time.Minute,
		ShiftMaxHours:         3.5,
		PreProvisionBeforeHrs: 2.0,
		SessionName:           "colab_router_engine",
	}

	runner := &e2eRunner{configDir: configDir, activeEndpoint: "gpu-t4-s-usw1b0-6lqzaum4faat"}
	cli := colab.NewClientWithRunner("colab", "python3", runner)
	cli.SetConfigDir(configDir)

	sup := tunnel.NewSupervisor(cfg, store, cli, nil)
	sup.SetPortFreeHookForTest(nil)
	sup.SetStarterForTest(func(_ context.Context, _ vault.Account, sessionName string) (tunnel.TunnelProcess, error) {
		// Verify sessions.json is ALREADY repaired to active endpoint BEFORE SSH starts!
		raw, err := os.ReadFile(sessionsPath)
		if err != nil {
			t.Fatalf("read sessions.json before ssh: %v", err)
		}
		var m map[string]string
		if err := json.Unmarshal(raw, &m); err != nil {
			t.Fatalf("parse sessions.json: %v", err)
		}
		if m[sessionName] != "gpu-t4-s-usw1b0-6lqzaum4faat" {
			t.Fatalf("sessions.json MUST be locked to gpu-t4-s-usw1b0-6lqzaum4faat before SSH starts, got %v", m)
		}
		tunnelUp.Store(true)
		return &e2eFakeProc{done: make(chan struct{})}, nil
	})

	orch := orchestrator.New(cfg, store, cli, sup, nil)

	ctx, cancel := context.WithCancel(context.Background())
	var wg sync.WaitGroup
	wg.Add(2)
	t.Cleanup(func() {
		cancel()
		wg.Wait()
	})

	// 1. Start tunnel + orchestrator (simulates router restart).
	go func() {
		defer wg.Done()
		sup.Run(ctx)
	}()
	go func() {
		defer wg.Done()
		orch.Run(ctx)
	}()

	// Wait until endpoint responds 200, stale switching flag is cleared, and orphans are swept.
	deadline := time.Now().Add(15 * time.Second)
	for time.Now().Before(deadline) {
		st := store.Snapshot()
		if !st.Switching && st.Stage == state.StageOnline && tunnelUp.Load() && len(runner.stoppedSnapshot()) == 2 {
			break
		}
		time.Sleep(50 * time.Millisecond)
	}

	st := store.Snapshot()
	if st.Switching {
		t.Fatalf("stale switching flag was not cleared on startup")
	}
	if !tunnelUp.Load() {
		t.Fatalf("tunnel did not come up")
	}
	if stopped := runner.stoppedSnapshot(); len(stopped) != 2 {
		t.Fatalf("expected 2 orphans (m-s-usc1c10, m-s-use5c0) swept, got %v", stopped)
	}

	// Verify endpoint 200.
	resp, err := http.Get(gwSrv.URL + "/v1/models")
	if err != nil || resp.StatusCode != http.StatusOK {
		t.Fatalf("expected 200 on /v1/models after adopt+tunnel, got err=%v resp=%v", err, resp)
	}
	resp.Body.Close()

	// Verify sessions.json is STILL locked to active endpoint even after `colab sessions` ran in sweepOrphans!
	raw, _ := os.ReadFile(sessionsPath)
	if !strings.Contains(string(raw), "gpu-t4-s-usw1b0-6lqzaum4faat") {
		t.Fatalf("sessions.json drifted after sweepOrphans: %s", string(raw))
	}

	// 2. Switch model to DeepSeek-R1-Distill-Qwen-7B-heretic.
	opt7B := models.ModelOption{
		ID:        "deepseek-r1-distill-qwen-7b-heretic",
		Name:      "DeepSeek-R1-Distill-Qwen-7B-heretic (Q4_K_M, text-only)",
		Repo:      "saidutta69/DeepSeek-R1-Distill-Qwen-7B-heretic",
		GGUFFile:  "DeepSeek-R1-Distill-Qwen-7B-heretic-Q4_K_M.gguf",
		GGUFURL:   "https://huggingface.co/saidutta69/DeepSeek-R1-Distill-Qwen-7B-heretic/resolve/main/DeepSeek-R1-Distill-Qwen-7B-heretic-Q4_K_M.gguf",
		Quant:     "Q4_K_M",
		SizeBytes: 4_683_073_408,
	}
	if err := orch.SwitchModel(context.Background(), opt7B); err != nil {
		t.Fatalf("SwitchModel failed: %v", err)
	}

	// Wait briefly for tunnel to resume after SwitchModel.
	deadline = time.Now().Add(5 * time.Second)
	for time.Now().Before(deadline) {
		if tunnelUp.Load() {
			break
		}
		time.Sleep(50 * time.Millisecond)
	}
	st = store.Snapshot()
	if st.ActiveModel != "deepseek-r1-distill-qwen-7b-heretic" || st.ActiveContext != 49152 || st.Switching {
		t.Fatalf("unexpected state after SwitchModel: %+v", st)
	}

	// Verify endpoint 200 again after SwitchModel!
	resp2, err := http.Get(gwSrv.URL + "/v1/models")
	if err != nil || resp2.StatusCode != http.StatusOK {
		t.Fatalf("expected 200 on /v1/models after SwitchModel, got err=%v resp=%v", err, resp2)
	}
	resp2.Body.Close()
}
