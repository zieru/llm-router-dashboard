package accounts

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"net/url"
	"os"
	"os/exec"
	"path/filepath"
	"regexp"
	"strconv"
	"strings"
	"time"

	"github.com/zieru/llm-router-dashboard/internal/vault"
)

const (
	GoogleAuthEndpoint  = "https://accounts.google.com/o/oauth2/v2/auth"
	GoogleTokenEndpoint = "https://oauth2.googleapis.com/token"
	RedirectURI         = "http://localhost:8080"
)

// DefaultScopes matches google-colab-cli OAuth scopes.
var DefaultScopes = []string{
	"openid",
	"https://www.googleapis.com/auth/userinfo.profile",
	"https://www.googleapis.com/auth/userinfo.email",
	"https://www.googleapis.com/auth/cloud-platform",
	"https://www.googleapis.com/auth/colaboratory",
	"https://www.googleapis.com/auth/drive.file",
}

// ClientConfig holds the OAuth client_id and client_secret read from env or google-colab-cli.
type ClientConfig struct {
	ClientID     string `json:"client_id"`
	ClientSecret string `json:"client_secret"`
}

// Manager generates Colab OAuth URLs, exchanges single-use codes via direct POST,
// and saves vault/<shiftN>/token.json (mode 0600).
type Manager struct {
	VaultDir     string
	ColabCLIBin  string
	TokenURL     string
	HTTPClient   *http.Client
	ClientLoader func(ctx context.Context) (ClientConfig, error)
}

// NewManager creates an account OAuth manager.
func NewManager(vaultDir, colabCLIBin string) *Manager {
	m := &Manager{
		VaultDir:    vaultDir,
		ColabCLIBin: colabCLIBin,
		TokenURL:    GoogleTokenEndpoint,
		HTTPClient:  &http.Client{Timeout: 20 * time.Second},
	}
	m.ClientLoader = m.loadClientConfig
	return m
}

// AuthURL builds the Google OAuth2 authorization URL using redirect_uri=http://localhost:8080.
func (m *Manager) AuthURL(ctx context.Context) (string, error) {
	cfg, err := m.ClientLoader(ctx)
	if err != nil {
		return "", err
	}
	q := url.Values{}
	q.Set("client_id", cfg.ClientID)
	q.Set("redirect_uri", RedirectURI)
	q.Set("response_type", "code")
	q.Set("access_type", "offline")
	q.Set("prompt", "consent")
	q.Set("scope", strings.Join(DefaultScopes, " "))
	return GoogleAuthEndpoint + "?" + q.Encode(), nil
}

// ExchangeAndSave extracts `code` from redirectInput, exchanges it via direct POST
// to Google's token endpoint (without strict scope validation), and saves it to
// vault/<next-shift>/token.json with mode 0600.
func (m *Manager) ExchangeAndSave(ctx context.Context, redirectInput string) (vault.Account, error) {
	code, err := extractAuthCode(redirectInput)
	if err != nil {
		return vault.Account{}, err
	}
	cfg, err := m.ClientLoader(ctx)
	if err != nil {
		return vault.Account{}, err
	}

	form := url.Values{}
	form.Set("code", code)
	form.Set("client_id", cfg.ClientID)
	form.Set("client_secret", cfg.ClientSecret)
	form.Set("redirect_uri", RedirectURI)
	form.Set("grant_type", "authorization_code")

	req, err := http.NewRequestWithContext(ctx, http.MethodPost, m.TokenURL, strings.NewReader(form.Encode()))
	if err != nil {
		return vault.Account{}, err
	}
	req.Header.Set("Content-Type", "application/x-www-form-urlencoded")

	resp, err := m.HTTPClient.Do(req)
	if err != nil {
		return vault.Account{}, fmt.Errorf("token exchange request failed: %w", err)
	}
	defer resp.Body.Close()

	body, err := io.ReadAll(io.LimitReader(resp.Body, 1<<20))
	if err != nil {
		return vault.Account{}, err
	}
	if resp.StatusCode != http.StatusOK {
		return vault.Account{}, fmt.Errorf("oauth2 token exchange failed (HTTP %d): %s", resp.StatusCode, strings.TrimSpace(string(body)))
	}

	var tokResp struct {
		AccessToken  string `json:"access_token"`
		RefreshToken string `json:"refresh_token"`
		ExpiresIn    int    `json:"expires_in"`
		Scope        string `json:"scope"`
		TokenType    string `json:"token_type"`
		IDToken      string `json:"id_token,omitempty"`
	}
	if err := json.Unmarshal(body, &tokResp); err != nil {
		return vault.Account{}, fmt.Errorf("parse token response: %w", err)
	}
	if tokResp.AccessToken == "" {
		return vault.Account{}, errors.New("token response missing access_token")
	}

	scopes := DefaultScopes
	if tokResp.Scope != "" {
		scopes = strings.Fields(tokResp.Scope)
	}
	expiry := time.Now().UTC().Add(time.Duration(tokResp.ExpiresIn) * time.Second).Format(time.RFC3339)

	// Save in google.oauth2.credentials / google-colab-cli compatible format.
	savedToken := map[string]any{
		"token":         tokResp.AccessToken,
		"access_token":  tokResp.AccessToken,
		"refresh_token": tokResp.RefreshToken,
		"token_uri":     GoogleTokenEndpoint,
		"client_id":     cfg.ClientID,
		"client_secret": cfg.ClientSecret,
		"scopes":        scopes,
		"expiry":        expiry,
	}
	encoded, err := json.MarshalIndent(savedToken, "", "  ")
	if err != nil {
		return vault.Account{}, err
	}

	name, err := NextAccountName(m.VaultDir)
	if err != nil {
		return vault.Account{}, err
	}
	accDir := filepath.Join(m.VaultDir, name)
	if err := os.MkdirAll(accDir, 0o700); err != nil {
		return vault.Account{}, fmt.Errorf("create vault account dir: %w", err)
	}
	tokPath := filepath.Join(accDir, "token.json")
	if err := os.WriteFile(tokPath, append(encoded, '\n'), 0o600); err != nil {
		return vault.Account{}, fmt.Errorf("write token.json: %w", err)
	}

	return vault.Account{
		Name:         name,
		TokenPath:    tokPath,
		TokenPresent: true,
		Mode:         "0600",
	}, nil
}

// NextAccountName finds the next unused `shiftN` directory name in vaultDir (e.g. shift4).
func NextAccountName(vaultDir string) (string, error) {
	entries, err := os.ReadDir(vaultDir)
	if err != nil && !os.IsNotExist(err) {
		return "", err
	}
	used := make(map[string]bool, len(entries))
	maxN := 0
	re := regexp.MustCompile(`^shift(\d+)$`)
	for _, e := range entries {
		if !e.IsDir() {
			continue
		}
		used[e.Name()] = true
		if m := re.FindStringSubmatch(e.Name()); len(m) == 2 {
			if n, convErr := strconv.Atoi(m[1]); convErr == nil && n > maxN {
				maxN = n
			}
		}
	}
	n := maxN + 1
	if n < 1 {
		n = 1
	}
	for used[fmt.Sprintf("shift%d", n)] {
		n++
	}
	return fmt.Sprintf("shift%d", n), nil
}

func extractAuthCode(input string) (string, error) {
	trimmed := strings.TrimSpace(input)
	if trimmed == "" {
		return "", errors.New("redirect URL or authorization code is required")
	}
	if strings.Contains(trimmed, "://") || strings.Contains(trimmed, "code=") {
		rawURL := trimmed
		if !strings.Contains(rawURL, "://") && strings.HasPrefix(rawURL, "?") {
			rawURL = "http://localhost:8080" + rawURL
		} else if !strings.Contains(rawURL, "://") {
			rawURL = "http://localhost:8080/?" + rawURL
		}
		u, err := url.Parse(rawURL)
		if err == nil {
			if errParam := u.Query().Get("error"); errParam != "" {
				return "", fmt.Errorf("google oauth returned error: %s", errParam)
			}
			if code := u.Query().Get("code"); code != "" {
				return code, nil
			}
		}
	}
	return trimmed, nil
}

func (m *Manager) loadClientConfig(ctx context.Context) (ClientConfig, error) {
	if id, sec := os.Getenv("COLAB_OAUTH_CLIENT_ID"), os.Getenv("COLAB_OAUTH_CLIENT_SECRET"); id != "" && sec != "" {
		return ClientConfig{ClientID: id, ClientSecret: sec}, nil
	}

	venvs := m.candidateVenvs()
	for _, venv := range venvs {
		patterns := []string{
			filepath.Join(venv, "lib", "python*", "site-packages", "colab_cli", "oauth_config.json"),
			filepath.Join(venv, "lib64", "python*", "site-packages", "colab_cli", "oauth_config.json"),
		}
		for _, pat := range patterns {
			matches, _ := filepath.Glob(pat)
			for _, path := range matches {
				if cfg, ok := parseOAuthConfigFile(path); ok {
					return cfg, nil
				}
			}
		}

		// Fallback: ask the venv's python where colab_cli is installed.
		py := filepath.Join(venv, "bin", "python")
		if _, err := os.Stat(py); err == nil {
			out, err := exec.CommandContext(ctx, py, "-c",
				"import colab_cli, pathlib; print(pathlib.Path(colab_cli.__file__).resolve().parent / 'oauth_config.json')").Output()
			if err == nil {
				if cfg, ok := parseOAuthConfigFile(strings.TrimSpace(string(out))); ok {
					return cfg, nil
				}
			}
		}
	}

	return ClientConfig{}, errors.New("could not load colab_cli/oauth_config.json (set COLAB_OAUTH_CLIENT_ID / COLAB_OAUTH_CLIENT_SECRET or check COLAB_CLI_BIN)")
}

func (m *Manager) candidateVenvs() []string {
	var venvs []string
	seen := map[string]bool{}
	add := func(v string) {
		if v != "" && !seen[v] {
			seen[v] = true
			venvs = append(venvs, v)
		}
	}

	if m.ColabCLIBin != "" {
		binPath := m.ColabCLIBin
		if !filepath.IsAbs(binPath) {
			if resolved, err := exec.LookPath(binPath); err == nil {
				binPath = resolved
			}
		}
		if resolved, err := filepath.EvalSymlinks(binPath); err == nil {
			binPath = resolved
		}
		// e.g. /home/zieru/colab-fleet/.venv/bin/colab -> /home/zieru/colab-fleet/.venv
		add(filepath.Dir(filepath.Dir(binPath)))
	}
	add("/home/zieru/colab-fleet/.venv")
	return venvs
}

func parseOAuthConfigFile(path string) (ClientConfig, bool) {
	raw, err := os.ReadFile(path)
	if err != nil {
		return ClientConfig{}, false
	}
	var direct ClientConfig
	if err := json.Unmarshal(raw, &direct); err == nil && direct.ClientID != "" && direct.ClientSecret != "" {
		return direct, true
	}
	var nested struct {
		Installed *ClientConfig `json:"installed"`
		Web       *ClientConfig `json:"web"`
	}
	if err := json.Unmarshal(raw, &nested); err == nil {
		if nested.Installed != nil && nested.Installed.ClientID != "" && nested.Installed.ClientSecret != "" {
			return *nested.Installed, true
		}
		if nested.Web != nil && nested.Web.ClientID != "" && nested.Web.ClientSecret != "" {
			return *nested.Web, true
		}
	}
	return ClientConfig{}, false
}
