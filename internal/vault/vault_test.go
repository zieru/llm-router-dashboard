package vault

import (
	"context"
	"fmt"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"sync/atomic"
	"testing"
)

func TestDiscoverAndResolveEmail(t *testing.T) {
	vaultDir := t.TempDir()

	// shift1 has account field in token.json
	s1 := filepath.Join(vaultDir, "shift1")
	if err := os.MkdirAll(s1, 0o700); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(s1, "token.json"), []byte(`{"account":"one@example.com"}`), 0o600); err != nil {
		t.Fatal(err)
	}

	// shift2 has expired access_token + refresh_token and no account field
	var userinfoHits atomic.Int32
	var srvURL string
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.Path {
		case "/token":
			_, _ = w.Write([]byte(`{"access_token":"fresh-token"}`))
		case "/userinfo":
			userinfoHits.Add(1)
			if r.Header.Get("Authorization") != "Bearer fresh-token" {
				w.WriteHeader(http.StatusUnauthorized)
				return
			}
			_, _ = w.Write([]byte(`{"email":"two@example.com"}`))
		default:
			w.WriteHeader(http.StatusNotFound)
		}
	}))
	defer srv.Close()
	srvURL = srv.URL

	s2 := filepath.Join(vaultDir, "shift2")
	if err := os.MkdirAll(s2, 0o700); err != nil {
		t.Fatal(err)
	}
	tok2 := fmt.Sprintf(`{"access_token":"expired-token","refresh_token":"ref123","client_id":"cid","client_secret":"csec","token_uri":"%s/token"}`, srvURL)
	if err := os.WriteFile(filepath.Join(s2, "token.json"), []byte(tok2), 0o600); err != nil {
		t.Fatal(err)
	}

	all, _, err := Discover(vaultDir, 0)
	if err != nil {
		t.Fatal(err)
	}
	if len(all) != 2 || all[0].Email != "one@example.com" || all[1].Email != "" {
		t.Fatalf("unexpected Discover result: %+v", all)
	}

	email2 := ResolveEmail(context.Background(), all[1], srvURL+"/userinfo")
	if email2 != "two@example.com" {
		t.Fatalf("expected two@example.com after refresh, got %q", email2)
	}
	if hits := userinfoHits.Load(); hits != 2 {
		t.Fatalf("expected 2 userinfo calls (initial 401 + retry), got %d", hits)
	}

	// Second ResolveEmail must use cached email.txt (no new HTTP calls).
	email2Cached := ResolveEmail(context.Background(), all[1], srvURL+"/userinfo")
	if email2Cached != "two@example.com" || userinfoHits.Load() != 2 {
		t.Fatalf("expected cached email.txt hit without network call, got %q (hits=%d)", email2Cached, userinfoHits.Load())
	}
}
