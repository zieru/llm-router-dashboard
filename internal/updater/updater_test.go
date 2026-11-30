package updater

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"fmt"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"testing"
)

func TestUpdater_VerifyAndReplaceAndSkipUpToDate(t *testing.T) {
	newBin := []byte("#!/bin/sh\necho v2\n")
	sum := sha256.Sum256(newBin)
	sumHex := hex.EncodeToString(sum[:])

	var srvURL string
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.Path {
		case "/release":
			_, _ = fmt.Fprintf(w, `{"tag_name":"latest","assets":[{"name":"router","browser_download_url":"%s/router"},{"name":"router.sha256","browser_download_url":"%s/router.sha256"}]}`, srvURL, srvURL)
		case "/router":
			_, _ = w.Write(newBin)
		case "/router.sha256":
			_, _ = fmt.Fprintf(w, "%s  router\n", sumHex)
		default:
			w.WriteHeader(http.StatusNotFound)
		}
	}))
	defer srv.Close()
	srvURL = srv.URL

	dir := t.TempDir()
	exePath := filepath.Join(dir, "router")
	if err := os.WriteFile(exePath, []byte("old-binary"), 0o755); err != nil {
		t.Fatal(err)
	}

	restarted := ""
	u := New()
	u.ReleaseAPIURL = srvURL + "/release"
	u.RestartFn = func(_ context.Context, svc string) error {
		restarted = svc
		return nil
	}

	updated, _, err := u.Run(context.Background(), exePath)
	if err != nil {
		t.Fatal(err)
	}
	if !updated || restarted != "colab-router" {
		t.Fatalf("expected updated=true and restarted=colab-router, got updated=%v restarted=%q", updated, restarted)
	}
	got, _ := os.ReadFile(exePath)
	if string(got) != string(newBin) {
		t.Fatalf("binary content not replaced")
	}

	// Running again when already at same SHA256 should do nothing.
	restarted = ""
	updated, _, err = u.Run(context.Background(), exePath)
	if err != nil {
		t.Fatal(err)
	}
	if updated || restarted != "" {
		t.Fatalf("expected no-op when already up to date, got updated=%v restarted=%q", updated, restarted)
	}
}
