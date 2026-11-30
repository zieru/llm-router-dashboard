package accounts

import (
	"context"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func TestOAuthManager_AuthURLAndExchangeAndSave(t *testing.T) {
	vaultDir := t.TempDir()
	for _, existing := range []string{"shift1", "shift2", "shift3"} {
		if err := os.MkdirAll(filepath.Join(vaultDir, existing), 0o700); err != nil {
			t.Fatal(err)
		}
	}

	var gotGrant, gotCode, gotRedirect string
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if err := r.ParseForm(); err != nil {
			t.Fatal(err)
		}
		gotGrant = r.Form.Get("grant_type")
		gotCode = r.Form.Get("code")
		gotRedirect = r.Form.Get("redirect_uri")
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{"access_token":"ya29.test","refresh_token":"1//refresh","expires_in":3600,"scope":"openid"}`))
	}))
	defer srv.Close()

	mgr := NewManager(vaultDir, "")
	mgr.TokenURL = srv.URL
	mgr.ClientLoader = func(_ context.Context) (ClientConfig, error) {
		return ClientConfig{ClientID: "test-client-id.apps.googleusercontent.com", ClientSecret: "test-client-secret"}, nil
	}

	authURL, err := mgr.AuthURL(context.Background())
	if err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(authURL, "redirect_uri=http%3A%2F%2Flocalhost%3A8080") {
		t.Fatalf("expected localhost:8080 redirect_uri in %s", authURL)
	}
	if strings.Contains(authURL, "oob") {
		t.Fatalf("must never use OOB redirect_uri: %s", authURL)
	}

	acc, err := mgr.ExchangeAndSave(context.Background(), "http://localhost:8080/?code=4%2F0AfJohXtestcode&scope=openid")
	if err != nil {
		t.Fatal(err)
	}
	if gotGrant != "authorization_code" || gotCode != "4/0AfJohXtestcode" || gotRedirect != "http://localhost:8080" {
		t.Fatalf("unexpected token POST form: grant=%q code=%q redirect=%q", gotGrant, gotCode, gotRedirect)
	}
	if acc.Name != "shift4" {
		t.Fatalf("expected auto-named shift4, got %q", acc.Name)
	}

	info, err := os.Stat(acc.TokenPath)
	if err != nil {
		t.Fatal(err)
	}
	if info.Mode().Perm() != 0o600 {
		t.Fatalf("expected mode 0600 on token.json, got %04o", info.Mode().Perm())
	}
}

func TestOAuthManager_LoadClientConfigFromVenv(t *testing.T) {
	venv := filepath.Join(t.TempDir(), ".venv")
	binDir := filepath.Join(venv, "bin")
	siteDir := filepath.Join(venv, "lib", "python3.14", "site-packages", "colab_cli")
	if err := os.MkdirAll(binDir, 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.MkdirAll(siteDir, 0o755); err != nil {
		t.Fatal(err)
	}
	colabBin := filepath.Join(binDir, "colab")
	if err := os.WriteFile(colabBin, []byte("#!/bin/sh\n"), 0o755); err != nil {
		t.Fatal(err)
	}
	oauthJSON := `{"installed":{"client_id":"123.apps.googleusercontent.com","client_secret":"test-secret"}}`
	if err := os.WriteFile(filepath.Join(siteDir, "oauth_config.json"), []byte(oauthJSON), 0o644); err != nil {
		t.Fatal(err)
	}

	mgr := NewManager(t.TempDir(), colabBin)
	cfg, err := mgr.loadClientConfig(context.Background())
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	if cfg.ClientID != "123.apps.googleusercontent.com" || cfg.ClientSecret != "test-secret" {
		t.Fatalf("unexpected client config: %+v", cfg)
	}
}
