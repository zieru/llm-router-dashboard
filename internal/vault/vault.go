package vault

import (
	"context"
	"encoding/json"
	"fmt"
	"net/http"
	"net/url"
	"os"
	"path/filepath"
	"sort"
	"strings"
	"time"
)

const DefaultUserInfoURL = "https://openidconnect.googleapis.com/v1/userinfo"

// Account represents a Google account entry discovered in the vault directory.
type Account struct {
	Index        int    `json:"index"`
	Name         string `json:"name"`
	Email        string `json:"email,omitempty"`
	TokenPath    string `json:"token_path"`
	TokenPresent bool   `json:"token_present"`
	Mode         string `json:"mode,omitempty"`
}

// Discover scans vaultDir for subdirectories (`vault/<name>/token.json`).
// It returns all discovered account entries sorted by name.
// If accountCount > 0, active accounts are capped to at most accountCount.
func Discover(vaultDir string, accountCount int) (all []Account, active []Account, err error) {
	entries, err := os.ReadDir(vaultDir)
	if err != nil {
		if os.IsNotExist(err) {
			return nil, nil, nil
		}
		return nil, nil, fmt.Errorf("read vault dir %q: %w", vaultDir, err)
	}

	sort.Slice(entries, func(i, j int) bool {
		return entries[i].Name() < entries[j].Name()
	})

	idx := 0
	for _, entry := range entries {
		if !entry.IsDir() {
			continue
		}
		name := entry.Name()
		accDir := filepath.Join(vaultDir, name)
		tokenPath := filepath.Join(accDir, "token.json")
		info, statErr := os.Stat(tokenPath)
		acc := Account{
			Index:     idx,
			Name:      name,
			TokenPath: tokenPath,
		}
		if statErr == nil && !info.IsDir() {
			acc.TokenPresent = true
			perm := info.Mode().Perm()
			acc.Mode = fmt.Sprintf("%04o", perm)
			if perm != 0o600 {
				// Enforce 0600 on OAuth token files when possible.
				if chmodErr := os.Chmod(tokenPath, 0o600); chmodErr == nil {
					acc.Mode = "0600"
				}
			}
			acc.Email = readCachedEmail(tokenPath, filepath.Join(accDir, "email.txt"))
		}
		all = append(all, acc)
		idx++
	}

	for _, acc := range all {
		if !acc.TokenPresent {
			continue
		}
		if accountCount > 0 && len(active) >= accountCount {
			break
		}
		active = append(active, acc)
	}

	return all, active, nil
}

// ResolveEmail returns the account's email from token.json / email.txt cache,
// or fetches it once from Google's userinfo endpoint (refreshing the access token
// if expired) and caches it to vault/<name>/email.txt.
func ResolveEmail(ctx context.Context, acc Account, userinfoURL string) string {
	if acc.Email != "" {
		return acc.Email
	}
	if !acc.TokenPresent || acc.TokenPath == "" {
		return ""
	}
	if cached := readCachedEmail(acc.TokenPath, filepath.Join(filepath.Dir(acc.TokenPath), "email.txt")); cached != "" {
		return cached
	}
	if userinfoURL == "" {
		userinfoURL = DefaultUserInfoURL
	}

	raw, err := os.ReadFile(acc.TokenPath)
	if err != nil {
		return ""
	}
	var tok struct {
		Account      string `json:"account"`
		Token        string `json:"token"`
		AccessToken  string `json:"access_token"`
		RefreshToken string `json:"refresh_token"`
		TokenURI     string `json:"token_uri"`
		ClientID     string `json:"client_id"`
		ClientSecret string `json:"client_secret"`
	}
	if err := json.Unmarshal(raw, &tok); err != nil {
		return ""
	}
	accessToken := tok.AccessToken
	if accessToken == "" {
		accessToken = tok.Token
	}

	cli := &http.Client{Timeout: 5 * time.Second}
	email, status := fetchUserInfoEmail(ctx, cli, userinfoURL, accessToken)
	if status == http.StatusUnauthorized && tok.RefreshToken != "" && tok.ClientID != "" && tok.ClientSecret != "" {
		tokenURI := tok.TokenURI
		if tokenURI == "" {
			tokenURI = "https://oauth2.googleapis.com/token"
		}
		if refreshed := refreshAccessToken(ctx, cli, tokenURI, tok.ClientID, tok.ClientSecret, tok.RefreshToken); refreshed != "" {
			email, _ = fetchUserInfoEmail(ctx, cli, userinfoURL, refreshed)
		}
	}

	if email != "" {
		emailFile := filepath.Join(filepath.Dir(acc.TokenPath), "email.txt")
		_ = os.WriteFile(emailFile, []byte(email+"\n"), 0o600)
	}
	return email
}

func readCachedEmail(tokenPath, emailTxtPath string) string {
	if raw, err := os.ReadFile(tokenPath); err == nil {
		var tok struct {
			Account string `json:"account"`
			Email   string `json:"email"`
		}
		if json.Unmarshal(raw, &tok) == nil {
			if e := strings.TrimSpace(tok.Account); e != "" {
				return e
			}
			if e := strings.TrimSpace(tok.Email); e != "" {
				return e
			}
		}
	}
	if raw, err := os.ReadFile(emailTxtPath); err == nil {
		if e := strings.TrimSpace(string(raw)); e != "" {
			return e
		}
	}
	return ""
}

func fetchUserInfoEmail(ctx context.Context, cli *http.Client, userinfoURL, accessToken string) (string, int) {
	if accessToken == "" {
		return "", http.StatusUnauthorized
	}
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, userinfoURL, nil)
	if err != nil {
		return "", 0
	}
	req.Header.Set("Authorization", "Bearer "+accessToken)
	resp, err := cli.Do(req)
	if err != nil {
		return "", 0
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		return "", resp.StatusCode
	}
	var body struct {
		Email string `json:"email"`
	}
	if err := json.NewDecoder(resp.Body).Decode(&body); err != nil {
		return "", resp.StatusCode
	}
	return strings.TrimSpace(body.Email), resp.StatusCode
}

func refreshAccessToken(ctx context.Context, cli *http.Client, tokenURI, clientID, clientSecret, refreshToken string) string {
	form := url.Values{}
	form.Set("grant_type", "refresh_token")
	form.Set("client_id", clientID)
	form.Set("client_secret", clientSecret)
	form.Set("refresh_token", refreshToken)

	req, err := http.NewRequestWithContext(ctx, http.MethodPost, tokenURI, strings.NewReader(form.Encode()))
	if err != nil {
		return ""
	}
	req.Header.Set("Content-Type", "application/x-www-form-urlencoded")
	resp, err := cli.Do(req)
	if err != nil {
		return ""
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		return ""
	}
	var body struct {
		AccessToken string `json:"access_token"`
	}
	if err := json.NewDecoder(resp.Body).Decode(&body); err != nil {
		return ""
	}
	return strings.TrimSpace(body.AccessToken)
}
