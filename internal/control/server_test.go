package control

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/zieru/llm-router-dashboard/internal/models"
	"github.com/zieru/llm-router-dashboard/internal/state"
)

type mockController struct {
	triggerResult bool
	triggerCalled int
	shiftIdx      int
	shiftCalled   int
	stopCalled    int
	startCalled   int
}

func (m *mockController) TriggerClaim() bool {
	m.triggerCalled++
	return m.triggerResult
}

func (m *mockController) ManualShift(_ context.Context, accountIndex int) error {
	m.shiftCalled++
	m.shiftIdx = accountIndex
	return nil
}

func (m *mockController) SwitchModel(_ context.Context, _ models.ModelOption) error {
	return nil
}

func (m *mockController) StopRouter(_ context.Context) error {
	m.stopCalled++
	return nil
}

func (m *mockController) StartRouter() bool {
	m.startCalled++
	return true
}

func TestControlAPI_AuthAndEndpoints(t *testing.T) {
	store, err := state.NewStore(filepath.Join(t.TempDir(), "state.json"))
	if err != nil {
		t.Fatal(err)
	}
	ctrl := &mockController{triggerResult: true}
	srv := NewServer("secret-key", store, ctrl, nil)

	// Unauthenticated request -> 401
	req := httptest.NewRequest(http.MethodGet, "/api/health", nil)
	rec := httptest.NewRecorder()
	srv.Handler().ServeHTTP(rec, req)
	if rec.Code != http.StatusUnauthorized {
		t.Fatalf("expected 401 without token, got %d", rec.Code)
	}

	// Authenticated GET /api/health -> 200
	req = httptest.NewRequest(http.MethodGet, "/api/health", nil)
	req.Header.Set("Authorization", "Bearer secret-key")
	rec = httptest.NewRecorder()
	srv.Handler().ServeHTTP(rec, req)
	if rec.Code != http.StatusOK {
		t.Fatalf("expected 200 on /api/health, got %d", rec.Code)
	}

	// Authenticated POST /api/trigger -> 200
	req = httptest.NewRequest(http.MethodPost, "/api/trigger", nil)
	req.Header.Set("Authorization", "Bearer secret-key")
	rec = httptest.NewRecorder()
	srv.Handler().ServeHTTP(rec, req)
	if rec.Code != http.StatusOK || ctrl.triggerCalled != 1 {
		t.Fatalf("expected /api/trigger 200 and called once, got %d / %d", rec.Code, ctrl.triggerCalled)
	}

	// Authenticated POST /api/shift -> 200
	req = httptest.NewRequest(http.MethodPost, "/api/shift", bytes.NewBufferString(`{"account_index":2}`))
	req.Header.Set("Authorization", "Bearer secret-key")
	rec = httptest.NewRecorder()
	srv.Handler().ServeHTTP(rec, req)
	if rec.Code != http.StatusOK || ctrl.shiftCalled != 1 || ctrl.shiftIdx != 2 {
		t.Fatalf("expected /api/shift 200 with index 2, got %d / %d / %d", rec.Code, ctrl.shiftCalled, ctrl.shiftIdx)
	}
}

func TestControlAPI_Logs(t *testing.T) {
	dir := t.TempDir()
	store, err := state.NewStore(filepath.Join(dir, "state.json"))
	if err != nil {
		t.Fatal(err)
	}

	var sb strings.Builder
	for i := 1; i <= 200; i++ {
		sb.WriteString(fmt.Sprintf("line %d\n", i))
	}
	logPath := filepath.Join(dir, "orchestrator.log")
	if err := os.WriteFile(logPath, []byte(sb.String()), 0o600); err != nil {
		t.Fatal(err)
	}

	srv := NewServer("secret-key", store, &mockController{}, nil)
	srv.SetLogPath(logPath)

	// Unauthenticated -> 401
	rec := httptest.NewRecorder()
	srv.Handler().ServeHTTP(rec, httptest.NewRequest(http.MethodGet, "/api/logs", nil))
	if rec.Code != http.StatusUnauthorized {
		t.Fatalf("expected 401 without token, got %d", rec.Code)
	}

	// Authenticated -> 200 with last 150 lines (line 51..200)
	req := httptest.NewRequest(http.MethodGet, "/api/logs", nil)
	req.Header.Set("Authorization", "Bearer secret-key")
	rec = httptest.NewRecorder()
	srv.Handler().ServeHTTP(rec, req)
	if rec.Code != http.StatusOK {
		t.Fatalf("expected 200 on /api/logs, got %d", rec.Code)
	}
	var payload struct {
		OK    bool     `json:"ok"`
		Lines []string `json:"lines"`
	}
	if err := json.Unmarshal(rec.Body.Bytes(), &payload); err != nil {
		t.Fatal(err)
	}
	if !payload.OK || len(payload.Lines) != 150 || payload.Lines[0] != "line 51" || payload.Lines[149] != "line 200" {
		t.Fatalf("unexpected logs tail: ok=%v len=%d first=%q last=%q", payload.OK, len(payload.Lines), payload.Lines[0], payload.Lines[len(payload.Lines)-1])
	}
}

func TestControlAPI_UpdateSafetyGuard(t *testing.T) {
	store, err := state.NewStore(filepath.Join(t.TempDir(), "state.json"))
	if err != nil {
		t.Fatal(err)
	}
	srv := NewServer("secret-key", store, &mockController{}, nil)

	// Unauthenticated -> 401
	rec := httptest.NewRecorder()
	srv.Handler().ServeHTTP(rec, httptest.NewRequest(http.MethodPost, "/api/update", nil))
	if rec.Code != http.StatusUnauthorized {
		t.Fatalf("expected 401 without token, got %d", rec.Code)
	}

	// Stage 2 (InstallingModel) -> 409 Conflict
	_ = store.Update(func(s *state.State) {
		s.Stage = state.StageInstallingModel
	})
	req := httptest.NewRequest(http.MethodPost, "/api/update", nil)
	req.Header.Set("Authorization", "Bearer secret-key")
	rec = httptest.NewRecorder()
	srv.Handler().ServeHTTP(rec, req)
	if rec.Code != http.StatusConflict {
		t.Fatalf("expected 409 during StageInstallingModel, got %d", rec.Code)
	}

	// Switching = true -> 409 Conflict
	_ = store.Update(func(s *state.State) {
		s.Stage = state.StageOnline
		s.Switching = true
	})
	req = httptest.NewRequest(http.MethodPost, "/api/update", nil)
	req.Header.Set("Authorization", "Bearer secret-key")
	rec = httptest.NewRecorder()
	srv.Handler().ServeHTTP(rec, req)
	if rec.Code != http.StatusConflict {
		t.Fatalf("expected 409 during model switch, got %d", rec.Code)
	}
}

func TestControlAPI_VMStats(t *testing.T) {
	store, err := state.NewStore(filepath.Join(t.TempDir(), "state.json"))
	if err != nil {
		t.Fatal(err)
	}
	fakeGW := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path == "/vm-stats" {
			w.Header().Set("Content-Type", "application/json")
			_, _ = w.Write([]byte(`{"gpu_util_percent":42.5,"gpu_temp_c":61,"vram_used_mb":6000,"vram_total_mb":15360,"cpu_percent":12.3,"ram_used_mb":2048,"ram_total_mb":12288,"disk_used_gb":25.1,"disk_total_gb":78.2,"uptime_seconds":3661}`))
			return
		}
		w.WriteHeader(http.StatusNotFound)
	}))
	defer fakeGW.Close()

	srv := NewServer("secret-key", store, &mockController{}, nil)
	srv.SetTunnelBaseURL(fakeGW.URL)

	// Unauthenticated -> 401
	rec := httptest.NewRecorder()
	srv.Handler().ServeHTTP(rec, httptest.NewRequest(http.MethodGet, "/api/vm-stats", nil))
	if rec.Code != http.StatusUnauthorized {
		t.Fatalf("expected 401 without token, got %d", rec.Code)
	}

	// No active session -> 503
	req := httptest.NewRequest(http.MethodGet, "/api/vm-stats", nil)
	req.Header.Set("Authorization", "Bearer secret-key")
	rec = httptest.NewRecorder()
	srv.Handler().ServeHTTP(rec, req)
	if rec.Code != http.StatusServiceUnavailable {
		t.Fatalf("expected 503 when no session online, got %d", rec.Code)
	}

	// Active online session -> 200 with stats JSON
	_ = store.Update(func(s *state.State) {
		s.SessionName = "colab_router_engine"
		s.Stage = state.StageOnline
	})
	req = httptest.NewRequest(http.MethodGet, "/api/vm-stats", nil)
	req.Header.Set("Authorization", "Bearer secret-key")
	rec = httptest.NewRecorder()
	srv.Handler().ServeHTTP(rec, req)
	if rec.Code != http.StatusOK || !strings.Contains(rec.Body.String(), `"gpu_util_percent":42.5`) {
		t.Fatalf("expected 200 with vm-stats JSON, got code=%d body=%s", rec.Code, rec.Body.String())
	}
}

func TestControlAPI_RouterStartStop(t *testing.T) {
	store, err := state.NewStore(filepath.Join(t.TempDir(), "state.json"))
	if err != nil {
		t.Fatal(err)
	}
	ctrl := &mockController{}
	srv := NewServer("secret-key", store, ctrl, nil)

	// Unauthenticated -> 401
	rec := httptest.NewRecorder()
	srv.Handler().ServeHTTP(rec, httptest.NewRequest(http.MethodPost, "/api/router/stop", nil))
	if rec.Code != http.StatusUnauthorized {
		t.Fatalf("expected 401 on unauthenticated /api/router/stop, got %d", rec.Code)
	}

	// Authenticated stop -> 200
	req := httptest.NewRequest(http.MethodPost, "/api/router/stop", nil)
	req.Header.Set("Authorization", "Bearer secret-key")
	rec = httptest.NewRecorder()
	srv.Handler().ServeHTTP(rec, req)
	if rec.Code != http.StatusOK || ctrl.stopCalled != 1 {
		t.Fatalf("expected 200 and stopCalled=1, got code=%d stopCalled=%d", rec.Code, ctrl.stopCalled)
	}

	// Authenticated start -> 200
	req = httptest.NewRequest(http.MethodPost, "/api/router/start", nil)
	req.Header.Set("Authorization", "Bearer secret-key")
	rec = httptest.NewRecorder()
	srv.Handler().ServeHTTP(rec, req)
	if rec.Code != http.StatusOK || ctrl.startCalled != 1 {
		t.Fatalf("expected 200 and startCalled=1, got code=%d startCalled=%d", rec.Code, ctrl.startCalled)
	}
}

func TestControlAPI_ModelFavourite(t *testing.T) {
	dir := t.TempDir()
	statePath := filepath.Join(dir, "state.json")
	store, err := state.NewStore(statePath)
	if err != nil {
		t.Fatal(err)
	}
	modelMgr := models.NewManager(filepath.Join(dir, "catalog.json"))
	srv := NewServer("secret-key", store, &mockController{}, nil)
	srv.SetModelManager(modelMgr)

	// Unauthenticated -> 401
	rec := httptest.NewRecorder()
	srv.Handler().ServeHTTP(rec, httptest.NewRequest(http.MethodPost, "/api/models/favourite", bytes.NewBufferString(`{"model_id":"deepseek-r1-distill-qwen-7b-heretic","favourite":true}`)))
	if rec.Code != http.StatusUnauthorized {
		t.Fatalf("expected 401 without token, got %d", rec.Code)
	}

	// Unknown model -> 404
	req := httptest.NewRequest(http.MethodPost, "/api/models/favourite", bytes.NewBufferString(`{"model_id":"does-not-exist","favourite":true}`))
	req.Header.Set("Authorization", "Bearer secret-key")
	rec = httptest.NewRecorder()
	srv.Handler().ServeHTTP(rec, req)
	if rec.Code != http.StatusNotFound {
		t.Fatalf("expected 404 for unknown model, got %d body=%s", rec.Code, rec.Body.String())
	}

	// Add favourite -> 200, persists to disk
	req = httptest.NewRequest(http.MethodPost, "/api/models/favourite", bytes.NewBufferString(`{"model_id":"deepseek-r1-distill-qwen-7b-heretic","favourite":true}`))
	req.Header.Set("Authorization", "Bearer secret-key")
	rec = httptest.NewRecorder()
	srv.Handler().ServeHTTP(rec, req)
	if rec.Code != http.StatusOK {
		t.Fatalf("expected 200 adding favourite, got %d body=%s", rec.Code, rec.Body.String())
	}

	// Adding same model twice should not duplicate
	req = httptest.NewRequest(http.MethodPost, "/api/models/favourite", bytes.NewBufferString(`{"model_id":"deepseek-r1-distill-qwen-7b-heretic","favourite":true}`))
	req.Header.Set("Authorization", "Bearer secret-key")
	rec = httptest.NewRecorder()
	srv.Handler().ServeHTTP(rec, req)
	if rec.Code != http.StatusOK {
		t.Fatalf("expected 200 re-adding favourite, got %d", rec.Code)
	}

	// Reload from disk to verify persistence across restarts
	reloaded, err := state.NewStore(statePath)
	if err != nil {
		t.Fatal(err)
	}
	got := reloaded.Snapshot().FavouriteModels
	if len(got) != 1 || got[0] != "deepseek-r1-distill-qwen-7b-heretic" {
		t.Fatalf("expected persisted [deepseek-r1-distill-qwen-7b-heretic], got %v", got)
	}

	// Remove favourite -> 200, list becomes empty
	req = httptest.NewRequest(http.MethodPost, "/api/models/favourite", bytes.NewBufferString(`{"model_id":"deepseek-r1-distill-qwen-7b-heretic","favourite":false}`))
	req.Header.Set("Authorization", "Bearer secret-key")
	rec = httptest.NewRecorder()
	srv.Handler().ServeHTTP(rec, req)
	if rec.Code != http.StatusOK {
		t.Fatalf("expected 200 removing favourite, got %d", rec.Code)
	}
	if len(store.Snapshot().FavouriteModels) != 0 {
		t.Fatalf("expected empty FavouriteModels after remove, got %v", store.Snapshot().FavouriteModels)
	}
}
