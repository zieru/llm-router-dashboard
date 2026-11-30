package dashboard

import (
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"net/url"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"testing"
	"time"

	"github.com/zieru/llm-router-dashboard/internal/config"
	"github.com/zieru/llm-router-dashboard/internal/state"
)

func TestDashboard_StatusAndHTML(t *testing.T) {
	tmp := t.TempDir()
	vaultDir := filepath.Join(tmp, "vault")
	if err := os.MkdirAll(filepath.Join(vaultDir, "acc1"), 0o700); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(vaultDir, "acc1", "token.json"), []byte(`{"account":"acc1@example.com"}`), 0o600); err != nil {
		t.Fatal(err)
	}
	if err := os.MkdirAll(filepath.Join(vaultDir, "acc2_missing"), 0o700); err != nil {
		t.Fatal(err)
	}

	fakeGW := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.Path {
		case "/v1/models":
			_, _ = w.Write([]byte(`{"data":[{"id":"qwen3-vl-8b-heretic"}]}`))
		case "/ps":
			_, _ = w.Write([]byte(`{"gpu_type":"Tesla T4","vram_used":"6.1 GiB / 15.0 GiB","model_in_vram":"qwen3-vl-8b-heretic","engine":"Ollama","context":32768}`))
		default:
			w.WriteHeader(http.StatusNotFound)
		}
	}))
	defer fakeGW.Close()

	u, _ := url.Parse(fakeGW.URL)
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
		s.Status = "online"
		s.ShiftStart = time.Now().UTC().Add(-1 * time.Hour)
	})

	cfg := &config.Config{
		VaultDir:          vaultDir,
		TunnelLocalPort:   port,
		PublicEndpointURL: fakeGW.URL + "/v1",
		ShiftMaxHours:     3.5,
		ModelName:         "qwen3-vl-8b-heretic",
		APIKey:            "test-secret",
	}

	srv := NewServer(cfg, store, nil)

	// Test GET /
	rec := httptest.NewRecorder()
	srv.Handler().ServeHTTP(rec, httptest.NewRequest(http.MethodGet, "/", nil))
	if rec.Code != http.StatusOK || !strings.Contains(rec.Body.String(), "Colab LLM Router Dashboard") {
		t.Fatalf("expected dashboard HTML, got code=%d", rec.Code)
	}

	// Test GET /api/status without auth -> email must NOT be leaked
	rec = httptest.NewRecorder()
	srv.Handler().ServeHTTP(rec, httptest.NewRequest(http.MethodGet, "/api/status", nil))
	if rec.Code != http.StatusOK {
		t.Fatalf("expected 200 on /api/status, got %d", rec.Code)
	}
	var payload DashboardPayload
	if err := json.Unmarshal(rec.Body.Bytes(), &payload); err != nil {
		t.Fatal(err)
	}
	if !payload.Gateway.Online || payload.GPU.GPUType != "Tesla T4" {
		t.Fatalf("unexpected gateway/gpu status: %+v / %+v", payload.Gateway, payload.GPU)
	}
	if len(payload.Accounts) != 2 || !payload.Accounts[0].TokenPresent || payload.Accounts[1].TokenPresent {
		t.Fatalf("unexpected accounts view: %+v", payload.Accounts)
	}
	if payload.Accounts[0].Email != "" {
		t.Fatalf("expected email to be omitted when unauthenticated, got %q", payload.Accounts[0].Email)
	}

	// Test GET /api/status with Bearer auth -> email must be included
	authReq := httptest.NewRequest(http.MethodGet, "/api/status", nil)
	authReq.Header.Set("Authorization", "Bearer test-secret")
	rec = httptest.NewRecorder()
	srv.Handler().ServeHTTP(rec, authReq)
	if err := json.Unmarshal(rec.Body.Bytes(), &payload); err != nil {
		t.Fatal(err)
	}
	if payload.Accounts[0].Email != "acc1@example.com" || payload.Accounts[1].Email != "-" {
		t.Fatalf("expected authenticated emails [acc1@example.com, -], got %+v", payload.Accounts)
	}
}

func TestProbeGPU_OffloadWarningAnd100PercentGPU(t *testing.T) {
	psBody := `{"gpu_type":"Tesla T4","vram_used":"13.8 GiB / 15.0 GiB","model_in_vram":"deepseek-r1-distill-qwen-14b-heretic","engine":"Ollama","context":32768,"models":[{"size":10000,"size_vram":7000}]}`
	fakeGW := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		_, _ = w.Write([]byte(psBody))
	}))
	defer fakeGW.Close()

	u, _ := url.Parse(fakeGW.URL)
	port, _ := strconv.Atoi(u.Port())

	store, err := state.NewStore(filepath.Join(t.TempDir(), "state.json"))
	if err != nil {
		t.Fatal(err)
	}
	srv := NewServer(&config.Config{TunnelLocalPort: port}, store, nil)

	// 70% GPU / 30% CPU -> must report warning
	gpu := srv.probeGPU()
	if gpu.Processor != "30%/70% CPU/GPU" || gpu.OffloadWarning == "" {
		t.Fatalf("expected CPU/GPU offload warning, got processor=%q warning=%q", gpu.Processor, gpu.OffloadWarning)
	}

	// 100% GPU -> no warning
	psBody = `{"gpu_type":"Tesla T4","vram_used":"10.5 GiB / 15.0 GiB","model_in_vram":"deepseek-r1-distill-qwen-14b-heretic","processor":"100% GPU","gpu_percent":100,"engine":"Ollama","context":32768}`
	gpu = srv.probeGPU()
	if gpu.Processor != "100% GPU" || gpu.OffloadWarning != "" {
		t.Fatalf("expected 100%% GPU with no warning, got processor=%q warning=%q", gpu.Processor, gpu.OffloadWarning)
	}
}

func TestDashboard_PrunesGhostFavourites(t *testing.T) {
	dir := t.TempDir()
	statePath := filepath.Join(dir, "state.json")
	store, err := state.NewStore(statePath)
	if err != nil {
		t.Fatal(err)
	}
	_ = store.Update(func(s *state.State) {
		s.FavouriteModels = []string{"deepseek-r1-distill-qwen-7b-heretic", "nonexistent-ghost-model"}
	})

	srv := NewServer(&config.Config{StateFile: statePath}, store, nil)

	rec := httptest.NewRecorder()
	srv.Handler().ServeHTTP(rec, httptest.NewRequest(http.MethodGet, "/api/models/catalog", nil))
	if rec.Code != http.StatusOK {
		t.Fatalf("expected 200 on /api/models/catalog, got %d body=%s", rec.Code, rec.Body.String())
	}

	var resp struct {
		Favourites []string `json:"favourites"`
	}
	if err := json.Unmarshal(rec.Body.Bytes(), &resp); err != nil {
		t.Fatal(err)
	}
	if len(resp.Favourites) != 1 || resp.Favourites[0] != "deepseek-r1-distill-qwen-7b-heretic" {
		t.Fatalf("expected pruned favourites [deepseek-r1-distill-qwen-7b-heretic], got %v", resp.Favourites)
	}

	// Verify persisted state.json was also cleaned
	reloaded, err := state.NewStore(statePath)
	if err != nil {
		t.Fatal(err)
	}
	got := reloaded.Snapshot().FavouriteModels
	if len(got) != 1 || got[0] != "deepseek-r1-distill-qwen-7b-heretic" {
		t.Fatalf("expected persisted pruned favourites, got %v", got)
	}
}

func TestDashboard_VersionEndpoint(t *testing.T) {
	dir := t.TempDir()
	statePath := filepath.Join(dir, "state.json")
	store, err := state.NewStore(statePath)
	if err != nil {
		t.Fatal(err)
	}
	srv := NewServer(&config.Config{StateFile: statePath}, store, nil)

	rec := httptest.NewRecorder()
	srv.Handler().ServeHTTP(rec, httptest.NewRequest(http.MethodGet, "/api/version", nil))
	if rec.Code != http.StatusOK {
		t.Fatalf("expected 200 on /api/version, got %d", rec.Code)
	}
	var info struct {
		Commit       string `json:"commit"`
		BuildTime    string `json:"build_time"`
		BuildTimeWIB string `json:"build_time_wib"`
	}
	if err := json.Unmarshal(rec.Body.Bytes(), &info); err != nil {
		t.Fatal(err)
	}
	if info.Commit != "unknown" || info.BuildTime != "unknown" || info.BuildTimeWIB != "unknown" {
		t.Fatalf("expected unknown defaults when built without ldflags, got %+v", info)
	}

	// Verify /favicon.ico does not 404
	favRec := httptest.NewRecorder()
	srv.Handler().ServeHTTP(favRec, httptest.NewRequest(http.MethodGet, "/favicon.ico", nil))
	if favRec.Code != http.StatusOK {
		t.Fatalf("expected 200 on /favicon.ico, got %d", favRec.Code)
	}
}

