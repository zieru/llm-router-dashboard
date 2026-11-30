package control

import (
	"bytes"
	"context"
	"net/http"
	"net/http/httptest"
	"path/filepath"
	"testing"

	"github.com/zieru/llm-router-dashboard/internal/models"
	"github.com/zieru/llm-router-dashboard/internal/state"
)

type mockController struct {
	triggerResult bool
	triggerCalled int
	shiftIdx      int
	shiftCalled   int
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
