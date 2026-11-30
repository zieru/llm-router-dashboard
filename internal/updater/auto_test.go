package updater

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"sync/atomic"
	"testing"
	"time"

	"github.com/zieru/llm-router-dashboard/internal/state"
)

func TestAutoUpdater_GuardsAndApply(t *testing.T) {
	tmp := t.TempDir()
	exePath := filepath.Join(tmp, "router")
	if err := os.WriteFile(exePath, []byte("old-binary"), 0o755); err != nil {
		t.Fatal(err)
	}
	newBytes := []byte("new-binary-v2")
	sum := sha256.Sum256(newBytes)
	newSHA := hex.EncodeToString(sum[:])

	var srv *httptest.Server
	srv = httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.Path {
		case "/release":
			w.Header().Set("Content-Type", "application/json")
			_ = json.NewEncoder(w).Encode(map[string]any{
				"tag_name": "latest",
				"assets": []map[string]any{
					{"name": "router", "browser_download_url": srv.URL + "/router"},
					{"name": "router.sha256", "browser_download_url": srv.URL + "/router.sha256"},
				},
			})
		case "/router.sha256":
			_, _ = w.Write([]byte(newSHA + "  router\n"))
		case "/router":
			_, _ = w.Write(newBytes)
		default:
			http.NotFound(w, r)
		}
	}))
	defer srv.Close()

	store, err := state.NewStore(filepath.Join(tmp, "state.json"))
	if err != nil {
		t.Fatal(err)
	}

	upd := New()
	upd.ReleaseAPIURL = srv.URL + "/release"

	var restarts atomic.Int32
	auto := NewAutoUpdater(upd, store, true, time.Minute, nil, func(_, _ string) {
		restarts.Add(1)
	})
	auto.exePath = exePath

	// 1. Stage 2 (InstallingModel) -> MUST skip.
	_ = store.Update(func(s *state.State) { s.Stage = state.StageInstallingModel })
	if auto.CheckAndApply(context.Background()) {
		t.Fatalf("expected skip during StageInstallingModel")
	}

	// 2. Stage 4 Online + Switching=true -> MUST skip.
	_ = store.Update(func(s *state.State) {
		s.Stage = state.StageOnline
		s.Switching = true
	})
	if auto.CheckAndApply(context.Background()) {
		t.Fatalf("expected skip during Switching=true")
	}

	// 3. Disabled via toggle -> MUST skip.
	disabled := false
	_ = store.Update(func(s *state.State) {
		s.Switching = false
		s.AutoUpdateEnabled = &disabled
	})
	if auto.CheckAndApply(context.Background()) {
		t.Fatalf("expected skip when AutoUpdateEnabled=false")
	}

	// 3b. Paused/Stopped -> MUST skip even when enabled and online.
	enabled := true
	_ = store.Update(func(s *state.State) {
		s.AutoUpdateEnabled = &enabled
		s.Paused = true
	})
	if auto.CheckAndApply(context.Background()) {
		t.Fatalf("expected skip when Paused=true")
	}

	// 4. Enabled + not paused + Stage 4 Online + not switching -> MUST update and trigger restart.
	_ = store.Update(func(s *state.State) {
		s.Paused = false
	})
	if !auto.CheckAndApply(context.Background()) {
		t.Fatalf("expected update to apply when online and enabled")
	}
	if restarts.Load() != 1 {
		t.Fatalf("expected 1 restart callback, got %d", restarts.Load())
	}
	got, err := os.ReadFile(exePath)
	if err != nil || string(got) != string(newBytes) {
		t.Fatalf("updated binary mismatch: %q, err=%v", string(got), err)
	}
	if _, err := os.Stat(exePath + ".bak"); err != nil {
		t.Fatalf("expected backup file at %s.bak: %v", exePath, err)
	}
}
