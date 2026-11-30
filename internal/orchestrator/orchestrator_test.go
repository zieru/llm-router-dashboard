package orchestrator

import (
	"context"
	"errors"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/zieru/llm-router-dashboard/internal/colab"
	"github.com/zieru/llm-router-dashboard/internal/config"
	"github.com/zieru/llm-router-dashboard/internal/models"
	"github.com/zieru/llm-router-dashboard/internal/state"
	"github.com/zieru/llm-router-dashboard/internal/vault"
)

type fakeBackend struct {
	provisionFn      func(acc vault.Account) (colab.SessionInfo, error)
	sessionsFn       func(acc vault.Account) ([]colab.SessionInfo, error)
	setupErr         error
	released         []string
	stoppedEndpoints []string
	lastSwitchCtx    int
	switchCalls      int
	checkOllamaErr   error
	restoredMappings []string
	lastSetupSpec    colab.SetupSpec
}

func (f *fakeBackend) StopEndpoint(_ context.Context, acc vault.Account, endpoint string) error {
	f.stoppedEndpoints = append(f.stoppedEndpoints, acc.Name+":"+endpoint)
	return nil
}

func (f *fakeBackend) ListSessions(_ context.Context, acc vault.Account) ([]colab.SessionInfo, error) {
	if f.sessionsFn != nil {
		return f.sessionsFn(acc)
	}
	return nil, nil
}

func (f *fakeBackend) ProvisionT4(_ context.Context, acc vault.Account, sessionName string, _ time.Duration) (colab.SessionInfo, error) {
	if f.provisionFn != nil {
		return f.provisionFn(acc)
	}
	return colab.SessionInfo{
		Name:     sessionName,
		Hardware: "Tesla T4",
		Shape:    "standard",
		Variant:  "GPU",
		State:    "running",
	}, nil
}

func (f *fakeBackend) UploadAndSetup(_ context.Context, _ vault.Account, _ string, spec colab.SetupSpec, _ time.Duration) error {
	f.lastSetupSpec = spec
	return f.setupErr
}

func (f *fakeBackend) ReleaseSession(_ context.Context, acc vault.Account, sessionName string) error {
	f.released = append(f.released, acc.Name+":"+sessionName)
	return nil
}

func (f *fakeBackend) CheckOllama(_ context.Context, _ vault.Account, _, _ string) error {
	return f.checkOllamaErr
}

func (f *fakeBackend) EnsureSessionMapping(sessionName, endpoint string) error {
	f.restoredMappings = append(f.restoredMappings, sessionName+"->"+endpoint)
	return nil
}

func (f *fakeBackend) SetActiveSessionLock(_, _ string) {}

func (f *fakeBackend) SwitchModel(_ context.Context, _ vault.Account, _, _, _, _, _, _, _, _, _ string, modelContext int, _ int64, _ time.Duration) error {
	f.switchCalls++
	f.lastSwitchCtx = modelContext
	return nil
}

type fakeTunnel struct {
	restarts int
	paused   int
	resumed  int
}

func (f *fakeTunnel) TriggerRestart() {
	f.restarts++
}

func (f *fakeTunnel) PauseForMaintenance() {
	f.paused++
}

func (f *fakeTunnel) ResumeFromMaintenance() {
	f.resumed++
}

func setupTestVault(t *testing.T, names ...string) (string, *state.Store, *config.Config) {
	t.Helper()
	tmp := t.TempDir()
	vaultDir := filepath.Join(tmp, "vault")
	for _, n := range names {
		dir := filepath.Join(vaultDir, n)
		if err := os.MkdirAll(dir, 0o700); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(filepath.Join(dir, "token.json"), []byte(`{}`), 0o600); err != nil {
			t.Fatal(err)
		}
	}
	store, err := state.NewStore(filepath.Join(tmp, "state.json"))
	if err != nil {
		t.Fatal(err)
	}
	cfg := &config.Config{
		VaultDir:              vaultDir,
		SessionName:           "colab_router_engine",
		ModelName:             "qwen3-vl-8b-heretic",
		ShiftMaxHours:         3.5,
		PreProvisionBeforeHrs: 2.0,
		ProvisionTimeout:      5 * time.Second,
		SetupTimeout:          5 * time.Second,
	}
	return tmp, store, cfg
}

func TestOrchestrator_BackoffAndFallback(t *testing.T) {
	_, store, cfg := setupTestVault(t, "acc1", "acc2")
	backend := &fakeBackend{
		provisionFn: func(acc vault.Account) (colab.SessionInfo, error) {
			if acc.Name == "acc1" {
				return colab.SessionInfo{}, colab.ErrServiceUnavailable
			}
			return colab.SessionInfo{Name: "colab_router_engine", Hardware: "Tesla T4", Variant: "GPU"}, nil
		},
	}
	tun := &fakeTunnel{}
	orch := New(cfg, store, backend, tun, nil)

	if err := orch.step(context.Background()); err != nil {
		t.Fatal(err)
	}

	st := store.Snapshot()
	if st.CurrentAccountName != "acc2" {
		t.Fatalf("expected fallback to acc2, got %q", st.CurrentAccountName)
	}
	if st.Stage != state.StageLoadingVRAMTunnel {
		t.Fatalf("expected StageLoadingVRAMTunnel (3), got %d", st.Stage)
	}
	if st.AccountFailures["acc1"] == nil || st.AccountFailures["acc1"].Failures != 1 {
		t.Fatalf("expected acc1 failure count 1, got %+v", st.AccountFailures["acc1"])
	}
	if tun.restarts != 1 {
		t.Fatalf("expected tunnel restart, got %d", tun.restarts)
	}
}

func TestOrchestrator_TriggerClaimDoesNotKillHealthySession(t *testing.T) {
	_, store, cfg := setupTestVault(t, "acc1")
	_ = store.Update(func(s *state.State) {
		s.CurrentAccountIndex = 0
		s.CurrentAccountName = "acc1"
		s.SessionName = "colab_router_engine"
		s.Stage = state.StageOnline
	})

	orch := New(cfg, store, &fakeBackend{}, &fakeTunnel{}, nil)
	if orch.TriggerClaim() {
		t.Fatalf("expected TriggerClaim to return false when session is healthy")
	}

	// When waiting for GPU, TriggerClaim should clear backoff and return true.
	_ = store.Update(func(s *state.State) {
		s.Stage = state.StageWaitingForGPU
		s.SessionName = ""
		s.AccountFailures["acc1"] = &state.AccountFailure{
			Failures:    2,
			NextRetryAt: time.Now().Add(10 * time.Minute),
		}
	})
	if !orch.TriggerClaim() {
		t.Fatalf("expected TriggerClaim to return true when waiting for GPU")
	}
	if !store.Snapshot().AccountFailures["acc1"].NextRetryAt.IsZero() {
		t.Fatalf("expected NextRetryAt to be cleared")
	}
}

func TestOrchestrator_ManualShiftFallback(t *testing.T) {
	_, store, cfg := setupTestVault(t, "acc1", "acc2")
	_ = store.Update(func(s *state.State) {
		s.CurrentAccountIndex = 0
		s.CurrentAccountName = "acc1"
		s.SessionName = "colab_router_engine"
		s.Stage = state.StageOnline
	})

	backend := &fakeBackend{
		provisionFn: func(acc vault.Account) (colab.SessionInfo, error) {
			if acc.Name == "acc2" {
				return colab.SessionInfo{}, errors.New("Service Unavailable")
			}
			return colab.SessionInfo{Name: "colab_router_engine", Hardware: "Tesla T4", Variant: "GPU"}, nil
		},
	}
	orch := New(cfg, store, backend, &fakeTunnel{}, nil)

	// Request shift to acc2 (index 1), which fails and falls back to acc1 (index 0).
	if err := orch.handleManualShift(context.Background(), 1); err != nil {
		t.Fatal(err)
	}
	if len(backend.released) == 0 || backend.released[0] != "acc1:colab_router_engine" {
		t.Fatalf("expected old session to be released, got %v", backend.released)
	}
	if store.Snapshot().CurrentAccountName != "acc1" {
		t.Fatalf("expected fallback to acc1, got %q", store.Snapshot().CurrentAccountName)
	}
}

func TestOrchestrator_MakeBeforeBreakRotation(t *testing.T) {
	_, store, cfg := setupTestVault(t, "acc1", "acc2")
	now := time.Now().UTC()
	_ = store.Update(func(s *state.State) {
		s.CurrentAccountIndex = 0
		s.CurrentAccountName = "acc1"
		s.SessionName = "colab_router_engine"
		s.Stage = state.StageOnline
		s.ShiftStart = now.Add(-4 * time.Hour) // past 3.5h
		s.PreProvision = &state.PreProvisionInfo{
			AccountIndex: 1,
			AccountName:  "acc2",
			SessionName:  "colab_router_engine",
			Status:       "ready",
			Ready:        true,
		}
	})

	backend := &fakeBackend{}
	tun := &fakeTunnel{}
	orch := New(cfg, store, backend, tun, nil)

	if err := orch.step(context.Background()); err != nil {
		t.Fatal(err)
	}

	st := store.Snapshot()
	if st.CurrentAccountName != "acc2" || st.TotalRotations != 1 {
		t.Fatalf("expected make-before-break rotation to acc2 with TotalRotations=1, got %+v", st)
	}
	if tun.restarts != 1 {
		t.Fatalf("expected tunnel restart on rotation, got %d", tun.restarts)
	}
	if len(backend.released) != 1 || backend.released[0] != "acc1:colab_router_engine" {
		t.Fatalf("expected old session acc1 released, got %v", backend.released)
	}
}

func TestOrchestrator_VerifyAdoptedSession(t *testing.T) {
	_, store, cfg := setupTestVault(t, "acc1")
	_ = store.Update(func(s *state.State) {
		s.CurrentAccountIndex = 0
		s.CurrentAccountName = "acc1"
		s.SessionName = "colab_router_engine"
		s.Stage = state.StageOnline
		s.Status = "online"
		s.TunnelHealthy = true
	})

	// When colab sessions returns empty (dead/preempted), state must reset to Stage 1.
	backend := &fakeBackend{
		sessionsFn: func(_ vault.Account) ([]colab.SessionInfo, error) {
			return []colab.SessionInfo{}, nil
		},
	}
	orch := New(cfg, store, backend, &fakeTunnel{}, nil)
	orch.verifyRetryDelay = 0
	orch.verifyAdoptedSession(context.Background())

	st := store.Snapshot()
	if st.Stage != state.StageWaitingForGPU || st.SessionName != "" || st.TunnelHealthy {
		t.Fatalf("expected dead session to reset to Stage 1, got %+v", st)
	}

	// When colab sessions returns "[?]" for an active T4 session, it must be adopted and endpoint backfilled.
	_ = store.Update(func(s *state.State) {
		s.SessionName = "colab_router_engine"
		s.SessionEndpoint = ""
		s.Stage = state.StageOnline
		s.Status = "online"
	})
	backend.sessionsFn = func(_ vault.Account) ([]colab.SessionInfo, error) {
		return []colab.SessionInfo{{Name: "?", Endpoint: "gpu-t4-s-usw4a1-abc", Hardware: "T4", Variant: "GPU"}}, nil
	}
	orch.verifyAdoptedSession(context.Background())
	st = store.Snapshot()
	if st.Stage != state.StageOnline || st.SessionName != "colab_router_engine" || st.SessionEndpoint != "gpu-t4-s-usw4a1-abc" {
		t.Fatalf("expected [?] T4 session to be adopted with endpoint backfilled, got %+v", st)
	}

	// When SessionEndpoint matches, session is kept alive regardless of name.
	backend.sessionsFn = func(_ vault.Account) ([]colab.SessionInfo, error) {
		return []colab.SessionInfo{{Name: "?", Endpoint: "gpu-t4-s-usw4a1-abc", Hardware: "T4", Variant: "GPU"}}, nil
	}
	orch.verifyAdoptedSession(context.Background())
	if store.Snapshot().Stage != state.StageOnline || store.Snapshot().SessionEndpoint != "gpu-t4-s-usw4a1-abc" {
		t.Fatalf("expected endpoint-matched session to remain online, got %+v", store.Snapshot())
	}
}

func TestOrchestrator_DynamicVaultDiscovery(t *testing.T) {
	_, store, cfg := setupTestVault(t, "shift1", "shift2", "shift3")
	cfg.AccountCount = 3 // Even if .env had ACCOUNT_COUNT=3, newly added shift4 must work

	// Dynamically add shift4 while orchestrator is running
	shift4Dir := filepath.Join(cfg.VaultDir, "shift4")
	if err := os.MkdirAll(shift4Dir, 0o700); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(shift4Dir, "token.json"), []byte(`{}`), 0o600); err != nil {
		t.Fatal(err)
	}

	orch := New(cfg, store, &fakeBackend{}, &fakeTunnel{}, nil)
	if err := orch.handleManualShift(context.Background(), 3); err != nil {
		t.Fatalf("expected manual shift to newly added shift4 (index 3) to succeed, got: %v", err)
	}
	if store.Snapshot().CurrentAccountName != "shift4" {
		t.Fatalf("expected CurrentAccountName=shift4, got %q", store.Snapshot().CurrentAccountName)
	}
}

func TestOrchestrator_ManualShiftRejectsLiveHealthySession(t *testing.T) {
	_, store, cfg := setupTestVault(t, "acc1", "acc2")
	_ = store.Update(func(s *state.State) {
		s.CurrentAccountIndex = 0
		s.CurrentAccountName = "acc1"
		s.SessionName = "colab_router_engine"
		s.Stage = state.StageLoadingVRAMTunnel
		s.Status = "loading_vram_tunnel"
	})

	backend := &fakeBackend{
		sessionsFn: func(_ vault.Account) ([]colab.SessionInfo, error) {
			return []colab.SessionInfo{{Name: "colab_router_engine"}}, nil
		},
	}
	orch := New(cfg, store, backend, &fakeTunnel{}, nil)

	err := orch.handleManualShift(context.Background(), 1)
	if !errors.Is(err, ErrSessionHealthy) {
		t.Fatalf("expected ErrSessionHealthy when Stage 3/4 session is alive, got %v", err)
	}
	if len(backend.released) != 0 {
		t.Fatalf("expected live session NOT to be released, got %v", backend.released)
	}
}

func TestOrchestrator_StaleShiftRequestExpires(t *testing.T) {
	_, store, cfg := setupTestVault(t, "acc1", "acc2")
	_ = store.Update(func(s *state.State) {
		s.CurrentAccountIndex = 0
		s.CurrentAccountName = "acc1"
		s.SessionName = "colab_router_engine"
		s.Stage = state.StageOnline
	})

	backend := &fakeBackend{
		sessionsFn: func(_ vault.Account) ([]colab.SessionInfo, error) {
			return []colab.SessionInfo{{Name: "colab_router_engine"}}, nil
		},
	}
	orch := New(cfg, store, backend, &fakeTunnel{}, nil)

	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	go orch.Run(ctx)

	reply := make(chan error, 1)
	orch.shiftCh <- shiftRequest{
		accountIndex: 1,
		createdAt:    time.Now().Add(-35 * time.Second), // older than 30s TTL
		reply:        reply,
	}

	err := <-reply
	if !errors.Is(err, ErrShiftExpired) {
		t.Fatalf("expected ErrShiftExpired for stale >30s request, got %v", err)
	}
	if len(backend.released) != 0 {
		t.Fatalf("expected stale request NOT to release session, got %v", backend.released)
	}
}

func TestOrchestrator_SweepOrphans(t *testing.T) {
	_, store, cfg := setupTestVault(t, "shift1", "shift2", "shift3")
	_ = store.Update(func(s *state.State) {
		s.CurrentAccountIndex = 0
		s.CurrentAccountName = "shift1"
		s.SessionName = "colab_router_engine"
		s.SessionEndpoint = "gpu-t4-active"
		s.Stage = state.StageOnline
		s.PreProvision = &state.PreProvisionInfo{
			AccountIndex: 2,
			AccountName:  "shift3",
			SessionName:  "colab_router_engine",
			Status:       "ready",
			Ready:        true,
		}
	})

	backend := &fakeBackend{
		sessionsFn: func(acc vault.Account) ([]colab.SessionInfo, error) {
			switch acc.Name {
			case "shift1":
				return []colab.SessionInfo{
					{Name: "colab_router_engine", Endpoint: "gpu-t4-active", Hardware: "T4", Variant: "GPU"},
					{Name: "?", Endpoint: "gpu-t4-orphan1", Hardware: "T4", Variant: "GPU"},
					{Name: "my_notebook", Endpoint: "cpu-user-nb", Hardware: "CPU", Variant: "CPU"},
				}, nil
			case "shift2":
				return []colab.SessionInfo{
					{Name: "colab_router_engine", Endpoint: "gpu-t4-stale2", Hardware: "T4", Variant: "GPU"},
					{Name: "nb2", Endpoint: "cpu-nb2", Hardware: "CPU", Variant: "CPU"},
				}, nil
			case "shift3":
				return []colab.SessionInfo{
					{Name: "colab_router_engine", Endpoint: "gpu-t4-preprov", Hardware: "T4", Variant: "GPU"},
				}, nil
			}
			return nil, nil
		},
	}

	orch := New(cfg, store, backend, &fakeTunnel{}, nil)
	orch.sweepOrphans(context.Background())

	want := map[string]bool{
		"shift1:gpu-t4-orphan1": true,
		"shift1:cpu-user-nb":    true,
		"shift2:gpu-t4-stale2":  true,
		"shift2:cpu-nb2":        true,
	}
	if len(backend.stoppedEndpoints) != len(want) {
		t.Fatalf("stoppedEndpoints = %v, want %v", backend.stoppedEndpoints, want)
	}
	for _, got := range backend.stoppedEndpoints {
		if !want[got] {
			t.Fatalf("unexpected stopped endpoint: %q (all=%v)", got, backend.stoppedEndpoints)
		}
	}
}

func TestOrchestrator_SwitchModelPausesAndResumesTunnel(t *testing.T) {
	_, store, cfg := setupTestVault(t, "shift5")
	_ = store.Update(func(s *state.State) {
		s.CurrentAccountIndex = 0
		s.CurrentAccountName = "shift5"
		s.SessionName = "colab_router_engine"
		s.Stage = state.StageOnline
		s.Status = "online"
	})

	tun := &fakeTunnel{}
	fb := &fakeBackend{
		sessionsFn: func(_ vault.Account) ([]colab.SessionInfo, error) {
			return []colab.SessionInfo{{Name: "colab_router_engine", Endpoint: "gpu-t4-s-live", Hardware: "T4"}}, nil
		},
	}
	orch := New(cfg, store, fb, tun, nil)
	opt := models.DefaultModelOption()

	if err := orch.SwitchModel(context.Background(), opt); err != nil {
		t.Fatalf("unexpected SwitchModel error: %v", err)
	}
	if tun.paused != 1 || tun.resumed != 1 {
		t.Fatalf("expected tunnel paused=1 and resumed=1, got paused=%d resumed=%d", tun.paused, tun.resumed)
	}
	if store.Snapshot().Switching || store.Snapshot().Status != "online" {
		t.Fatalf("expected Switching=false and Status=online after switch, got %+v", store.Snapshot())
	}
}

func TestOrchestrator_SwitchModelReloadsEnvContextAndCaps14B(t *testing.T) {
	tmp := t.TempDir()
	vaultDir := filepath.Join(tmp, "vault")
	accDir := filepath.Join(vaultDir, "shift5")
	if err := os.MkdirAll(accDir, 0o700); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(accDir, "token.json"), []byte(`{"access_token":"tok"}`), 0o600); err != nil {
		t.Fatal(err)
	}

	envPath := filepath.Join(tmp, ".env")
	if err := os.WriteFile(envPath, []byte("MODEL_CONTEXT=49152\n"), 0o600); err != nil {
		t.Fatal(err)
	}

	store, err := state.NewStore(filepath.Join(tmp, "state.json"))
	if err != nil {
		t.Fatal(err)
	}
	_ = store.Update(func(s *state.State) {
		s.CurrentAccountIndex = 0
		s.CurrentAccountName = "shift5"
		s.SessionName = "colab_router_engine"
		s.Stage = state.StageOnline
		s.Status = "online"
	})

	// Simulate stale in-memory ModelContext=32768 from before .env was edited.
	cfg := &config.Config{
		EnvPath:      envPath,
		VaultDir:     vaultDir,
		ModelName:    "qwen3-vl-8b-uncensored",
		ModelContext: 32768,
		SetupTimeout: time.Minute,
	}

	fb := &fakeBackend{
		sessionsFn: func(_ vault.Account) ([]colab.SessionInfo, error) {
			return []colab.SessionInfo{{Name: "colab_router_engine", Endpoint: "gpu-t4-s-live", Hardware: "T4"}}, nil
		},
	}
	orch := New(cfg, store, fb, &fakeTunnel{}, nil)

	// 7B (~4.68 GB) should pick up 49152 directly from .env without service restart.
	opt7B := models.ModelOption{
		ID:        "deepseek-r1-distill-qwen-7b-heretic",
		Name:      "DeepSeek-R1-Distill-Qwen-7B-heretic (Q4_K_M, text-only)",
		SizeBytes: 4_683_073_408,
	}
	if err := orch.SwitchModel(context.Background(), opt7B); err != nil {
		t.Fatalf("unexpected SwitchModel 7B error: %v", err)
	}
	if fb.lastSwitchCtx != 49152 {
		t.Fatalf("7B SwitchModel got modelContext=%d, want 49152", fb.lastSwitchCtx)
	}

	// 14B (~8.99 GB) should be capped at 32768 so it fits T4 VRAM.
	opt14B := models.ModelOption{
		ID:        "deepseek-r1-distill-qwen-14b-heretic",
		Name:      "DeepSeek-R1-Distill-Qwen-14B-heretic (Q4_K_M, text-only)",
		SizeBytes: 8_988_110_144,
	}
	if err := orch.SwitchModel(context.Background(), opt14B); err != nil {
		t.Fatalf("unexpected SwitchModel 14B error: %v", err)
	}
	if fb.lastSwitchCtx != 32768 {
		t.Fatalf("14B SwitchModel got modelContext=%d, want 32768", fb.lastSwitchCtx)
	}
	st := store.Snapshot()
	if st.ActiveModel != "deepseek-r1-distill-qwen-14b-heretic" {
		t.Fatalf("expected dynamic ActiveModel=%q, got %q", "deepseek-r1-distill-qwen-14b-heretic", st.ActiveModel)
	}
	if st.ContextNote == "" || st.ActiveContext != 32768 {
		t.Fatalf("expected ContextNote and ActiveContext=32768 for capped 14B, got note=%q ctx=%d", st.ContextNote, st.ActiveContext)
	}
}

func TestOrchestrator_SwitchModelAbortsWhenOllamaDead(t *testing.T) {
	tmp := t.TempDir()
	vaultDir := filepath.Join(tmp, "vault")
	accDir := filepath.Join(vaultDir, "shift5")
	if err := os.MkdirAll(accDir, 0o700); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(accDir, "token.json"), []byte(`{"access_token":"tok"}`), 0o600); err != nil {
		t.Fatal(err)
	}

	store, err := state.NewStore(filepath.Join(tmp, "state.json"))
	if err != nil {
		t.Fatal(err)
	}
	_ = store.Update(func(s *state.State) {
		s.CurrentAccountIndex = 0
		s.CurrentAccountName = "shift5"
		s.SessionName = "colab_router_engine"
		s.Stage = state.StageOnline
		s.Status = "online"
	})

	cfg := &config.Config{
		VaultDir:     vaultDir,
		ModelName:    "qwen3-vl-8b-uncensored",
		ModelContext: 32768,
		SetupTimeout: time.Minute,
	}
	fb := &fakeBackend{
		checkOllamaErr: errors.New("Ollama tidak jalan, sesi mungkin sekarat"),
		sessionsFn: func(_ vault.Account) ([]colab.SessionInfo, error) {
			return []colab.SessionInfo{{Name: "colab_router_engine", Endpoint: "gpu-t4-s-live", Hardware: "T4"}}, nil
		},
	}
	tun := &fakeTunnel{}
	orch := New(cfg, store, fb, tun, nil)

	err = orch.SwitchModel(context.Background(), models.ModelOption{
		ID:        "deepseek-r1-distill-qwen-7b-heretic",
		Name:      "DeepSeek-R1-Distill-Qwen-7B-heretic",
		SizeBytes: 4_683_073_408,
	})
	if err == nil || !strings.Contains(err.Error(), "Ollama tidak jalan") {
		t.Fatalf("expected Ollama error, got %v", err)
	}
	if fb.switchCalls != 0 {
		t.Fatalf("expected SwitchModel NOT to download when Ollama is dead, got %d calls", fb.switchCalls)
	}
	st := store.Snapshot()
	if st.Switching || st.Status != "online" {
		t.Fatalf("expected Switching=false and Status=online after abort, got %+v", st)
	}
	if tun.paused != 1 || tun.resumed != 1 {
		t.Fatalf("expected tunnel paused=1 resumed=1, got %d/%d", tun.paused, tun.resumed)
	}
}

func TestOrchestrator_SweepOrphansSkipsActiveSSHSessions(t *testing.T) {
	tmp := t.TempDir()
	vaultDir := filepath.Join(tmp, "vault")
	for _, name := range []string{"shift1", "shift2"} {
		accDir := filepath.Join(vaultDir, name)
		if err := os.MkdirAll(accDir, 0o700); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(filepath.Join(accDir, "token.json"), []byte(`{"access_token":"tok"}`), 0o600); err != nil {
			t.Fatal(err)
		}
	}

	store, err := state.NewStore(filepath.Join(tmp, "state.json"))
	if err != nil {
		t.Fatal(err)
	}
	_ = store.Update(func(s *state.State) {
		s.CurrentAccountIndex = 0
		s.CurrentAccountName = "shift1"
		s.SessionName = "colab_router_engine"
		s.SessionEndpoint = "gpu-t4-active"
		s.Stage = state.StageOnline
		s.Status = "online"
	})

	fb := &fakeBackend{
		sessionsFn: func(acc vault.Account) ([]colab.SessionInfo, error) {
			if acc.Name == "shift1" {
				return []colab.SessionInfo{
					{Name: "colab_router_engine", Endpoint: "gpu-t4-active", Hardware: "T4"},
					{Name: "colab_router_engine", Endpoint: "m-s-usc1c10", Hardware: "T4"},
					{Name: "?", Endpoint: "m-s-use5c0", Hardware: "T4"},
				}, nil
			}
			return []colab.SessionInfo{
				{Name: "ssh_alive_session", Endpoint: "gpu-t4-ssh-alive", Hardware: "T4"},
			}, nil
		},
	}

	cfg := &config.Config{VaultDir: vaultDir}
	orch := New(cfg, store, fb, nil, nil)
	orch.activeSSHFn = func() []string {
		return []string{
			"colab ssh --proxy-mode -s colab_router_engine",
			"ssh root@colab-runtime gpu-t4-ssh-alive",
		}
	}

	orch.sweepOrphans(context.Background())

	if len(fb.stoppedEndpoints) != 2 ||
		fb.stoppedEndpoints[0] != "shift1:m-s-usc1c10" ||
		fb.stoppedEndpoints[1] != "shift1:m-s-use5c0" {
		t.Fatalf("expected both m-s-usc1c10 and m-s-use5c0 stopped (skipping active & endpoint-matched SSH), got %v", fb.stoppedEndpoints)
	}
}

func TestOrchestrator_ProvisionUsesPersistedSelectedModelAndAutoAlias(t *testing.T) {
	_, store, cfg := setupTestVault(t, "shift1", "shift2")
	cfg.ModelName = "auto"

	// Simulate that Ahmad previously switched to Huihui-Qwen3.5-9B-abliterated (Q4_K_M)
	// and then a shift rotation / new provision happens.
	_ = store.Update(func(s *state.State) {
		s.SelectedModelID = "huihui-qwen3-5-9b-abliterated-mradermacher-q4_k_m"
		s.Stage = state.StageWaitingForGPU
		s.Status = "waiting_for_gpu"
	})

	fb := &fakeBackend{}
	orch := New(cfg, store, fb, &fakeTunnel{}, nil)

	if err := orch.step(context.Background()); err != nil {
		t.Fatalf("unexpected step error: %v", err)
	}

	if fb.lastSetupSpec.ModelName != "huihui-qwen3-5-9b-abliterated-mradermacher-q4_k_m" {
		t.Fatalf("provision ModelName = %q, want persisted selected model", fb.lastSetupSpec.ModelName)
	}
	if fb.lastSetupSpec.ModelAlias != "auto" {
		t.Fatalf("provision ModelAlias = %q, want auto", fb.lastSetupSpec.ModelAlias)
	}
	if !strings.Contains(fb.lastSetupSpec.GGUFURL, "Huihui-Qwen3.5-9B-abliterated.Q4_K_M.gguf") {
		t.Fatalf("provision GGUFURL = %q, want Huihui-Qwen3.5-9B-abliterated", fb.lastSetupSpec.GGUFURL)
	}
	if !strings.Contains(fb.lastSetupSpec.MMProjURL, "Huihui-Qwen3.5-9B-abliterated.mmproj-Q8_0.gguf") {
		t.Fatalf("provision MMProjURL = %q, want vision mmproj", fb.lastSetupSpec.MMProjURL)
	}
	st := store.Snapshot()
	if st.ActiveModel != "huihui-qwen3-5-9b-abliterated-mradermacher-q4_k_m" {
		t.Fatalf("ActiveModel = %q, want huihui-qwen3-5-9b-abliterated-mradermacher-q4_k_m", st.ActiveModel)
	}
}

func TestOrchestrator_StopAndStartRouter_PersistsPausedAndUsesSelectedModel(t *testing.T) {
	tmp := t.TempDir()
	vaultDir := filepath.Join(tmp, "vault")
	accDir := filepath.Join(vaultDir, "shift1")
	if err := os.MkdirAll(accDir, 0o700); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(accDir, "token.json"), []byte(`{"access_token":"tok"}`), 0o600); err != nil {
		t.Fatal(err)
	}

	statePath := filepath.Join(tmp, "state.json")
	store, err := state.NewStore(statePath)
	if err != nil {
		t.Fatal(err)
	}
	_ = store.Update(func(s *state.State) {
		s.CurrentAccountIndex = 0
		s.CurrentAccountName = "shift1"
		s.SessionName = "colab_router_engine"
		s.SessionEndpoint = "gpu-t4-s-active"
		s.SelectedModelID = "deepseek-r1-distill-qwen-7b-heretic"
		s.Stage = state.StageOnline
		s.Status = "online"
		s.AccountFailures["shift1"] = &state.AccountFailure{
			Failures:    3,
			NextRetryAt: time.Now().Add(time.Hour),
		}
	})

	cfg := &config.Config{
		VaultDir:     vaultDir,
		ModelName:    "auto",
		ModelContext: 32768,
		SetupTimeout: time.Minute,
	}
	fb := &fakeBackend{}
	tun := &fakeTunnel{}
	orch := New(cfg, store, fb, tun, nil)

	// StartRouter when already online -> no-op (false)
	if orch.StartRouter() {
		t.Fatalf("expected StartRouter to be no-op when already online")
	}

	// StopRouter -> stops active endpoint, triggers tunnel stop, persists paused=true
	if err := orch.StopRouter(context.Background()); err != nil {
		t.Fatalf("StopRouter failed: %v", err)
	}
	if len(fb.stoppedEndpoints) != 1 || fb.stoppedEndpoints[0] != "shift1:gpu-t4-s-active" {
		t.Fatalf("expected active endpoint stopped, got %v", fb.stoppedEndpoints)
	}
	if tun.restarts != 1 {
		t.Fatalf("expected tunnel TriggerRestart called to stop tunnel, got %d", tun.restarts)
	}

	// Reload state.json from disk to verify paused=true persists across restart/re-exec.
	reloadedStore, err := state.NewStore(statePath)
	if err != nil {
		t.Fatal(err)
	}
	st := reloadedStore.Snapshot()
	if !st.Paused || st.Status != "stopped" || st.SessionName != "" {
		t.Fatalf("expected persisted paused=true & status=stopped, got %+v", st)
	}

	// step() while paused MUST NOT provision.
	orch2 := New(cfg, reloadedStore, fb, tun, nil)
	if err := orch2.step(context.Background()); err != nil {
		t.Fatalf("step while paused returned error: %v", err)
	}
	if fb.lastSetupSpec.ModelName != "" {
		t.Fatalf("expected NO provisioning while paused, got %+v", fb.lastSetupSpec)
	}

	// StartRouter -> unpauses, clears backoff, and provisions persisted SelectedModelID with alias "auto".
	if !orch2.StartRouter() {
		t.Fatalf("expected StartRouter to return true when paused")
	}
	if err := orch2.step(context.Background()); err != nil {
		t.Fatalf("step after StartRouter failed: %v", err)
	}
	if fb.lastSetupSpec.ModelName != "deepseek-r1-distill-qwen-7b-heretic" || fb.lastSetupSpec.ModelAlias != "auto" {
		t.Fatalf("expected provision of persisted SelectedModelID with alias auto, got %+v", fb.lastSetupSpec)
	}
}




