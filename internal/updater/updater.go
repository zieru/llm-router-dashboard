package updater

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"time"
)

const DefaultReleaseURL = "https://api.github.com/repos/zieru/llm-router-dashboard/releases/tags/latest"

// Updater checks GitHub Releases for a newer linux/amd64 `router` binary,
// verifies its SHA256 checksum, replaces the executable safely, and restarts OpenRC.
type Updater struct {
	ReleaseAPIURL string
	ServiceName   string
	HTTPClient    *http.Client
	RestartFn     func(ctx context.Context, serviceName string) error
}

// New creates an Updater with production defaults.
func New() *Updater {
	return &Updater{
		ReleaseAPIURL: DefaultReleaseURL,
		ServiceName:   "colab-router",
		HTTPClient:    &http.Client{Timeout: 120 * time.Second},
		RestartFn:     defaultRestartOpenRC,
	}
}

type ghRelease struct {
	TagName string `json:"tag_name"`
	Assets  []struct {
		Name               string `json:"name"`
		BrowserDownloadURL string `json:"browser_download_url"`
	} `json:"assets"`
}

// Run checks for a newer binary, updates exePath if needed, and restarts the service.
// It returns updated=true if a new binary was installed.
func (u *Updater) Run(ctx context.Context, exePath string) (updated bool, msg string, err error) {
	if exePath == "" {
		exePath, err = os.Executable()
		if err != nil {
			return false, "", fmt.Errorf("locate executable: %w", err)
		}
	}
	if resolved, rErr := filepath.EvalSymlinks(exePath); rErr == nil {
		exePath = resolved
	}

	rel, err := u.fetchRelease(ctx)
	if err != nil {
		return false, "", err
	}

	var binURL, shaURL string
	for _, a := range rel.Assets {
		switch a.Name {
		case "router":
			binURL = a.BrowserDownloadURL
		case "router.sha256":
			shaURL = a.BrowserDownloadURL
		}
	}
	if binURL == "" || shaURL == "" {
		return false, "", fmt.Errorf("release %q missing router or router.sha256 asset", rel.TagName)
	}

	expectedSHA, err := u.fetchExpectedSHA(ctx, shaURL)
	if err != nil {
		return false, "", err
	}

	currentSHA, err := fileSHA256(exePath)
	if err == nil && strings.EqualFold(currentSHA, expectedSHA) {
		return false, fmt.Sprintf("Already up to date (sha256: %s)", currentSHA), nil
	}

	dir := filepath.Dir(exePath)
	tmpBin, err := os.CreateTemp(dir, ".router-update-*")
	if err != nil {
		return false, "", fmt.Errorf("create temp binary in %s: %w", dir, err)
	}
	tmpPath := tmpBin.Name()
	cleanupTmp := true
	defer func() {
		if cleanupTmp {
			_ = os.Remove(tmpPath)
		}
	}()

	if err := u.downloadToFile(ctx, binURL, tmpBin); err != nil {
		_ = tmpBin.Close()
		return false, "", fmt.Errorf("download binary: %w", err)
	}
	if err := tmpBin.Close(); err != nil {
		return false, "", err
	}

	gotSHA, err := fileSHA256(tmpPath)
	if err != nil {
		return false, "", err
	}
	if !strings.EqualFold(gotSHA, expectedSHA) {
		return false, "", fmt.Errorf("checksum mismatch: got %s, want %s", gotSHA, expectedSHA)
	}

	if err := os.Chmod(tmpPath, 0o755); err != nil {
		return false, "", fmt.Errorf("chmod new binary: %w", err)
	}
	if err := os.Rename(tmpPath, exePath); err != nil {
		return false, "", fmt.Errorf("replace binary %s: %w", exePath, err)
	}
	cleanupTmp = false

	if u.RestartFn != nil && u.ServiceName != "" {
		if rErr := u.RestartFn(ctx, u.ServiceName); rErr != nil {
			return true, fmt.Sprintf("Updated to sha256 %s, but service restart failed (%v); restart %s manually", gotSHA, rErr, u.ServiceName), nil
		}
	}

	return true, fmt.Sprintf("Updated %s to sha256 %s and restarted service %s", exePath, gotSHA, u.ServiceName), nil
}

func (u *Updater) fetchRelease(ctx context.Context) (ghRelease, error) {
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, u.ReleaseAPIURL, nil)
	if err != nil {
		return ghRelease{}, err
	}
	req.Header.Set("Accept", "application/vnd.github+json")
	resp, err := u.HTTPClient.Do(req)
	if err != nil {
		return ghRelease{}, fmt.Errorf("query GitHub release: %w", err)
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		return ghRelease{}, fmt.Errorf("GitHub release API returned HTTP %d", resp.StatusCode)
	}
	var rel ghRelease
	if err := json.NewDecoder(resp.Body).Decode(&rel); err != nil {
		return ghRelease{}, err
	}
	return rel, nil
}

func (u *Updater) fetchExpectedSHA(ctx context.Context, url string) (string, error) {
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, url, nil)
	if err != nil {
		return "", err
	}
	resp, err := u.HTTPClient.Do(req)
	if err != nil {
		return "", fmt.Errorf("download checksum: %w", err)
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		return "", fmt.Errorf("checksum download returned HTTP %d", resp.StatusCode)
	}
	raw, err := io.ReadAll(io.LimitReader(resp.Body, 4096))
	if err != nil {
		return "", err
	}
	fields := strings.Fields(string(raw))
	if len(fields) == 0 || len(fields[0]) != 64 {
		return "", fmt.Errorf("invalid sha256 file content: %q", strings.TrimSpace(string(raw)))
	}
	return strings.ToLower(fields[0]), nil
}

func (u *Updater) downloadToFile(ctx context.Context, url string, dst *os.File) error {
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, url, nil)
	if err != nil {
		return err
	}
	resp, err := u.HTTPClient.Do(req)
	if err != nil {
		return err
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		return fmt.Errorf("HTTP %d", resp.StatusCode)
	}
	_, err = io.Copy(dst, resp.Body)
	return err
}

func fileSHA256(path string) (string, error) {
	f, err := os.Open(path)
	if err != nil {
		return "", err
	}
	defer f.Close()
	h := sha256.New()
	if _, err := io.Copy(h, f); err != nil {
		return "", err
	}
	return hex.EncodeToString(h.Sum(nil)), nil
}

func defaultRestartOpenRC(ctx context.Context, serviceName string) error {
	if os.Geteuid() == 0 {
		return exec.CommandContext(ctx, "rc-service", serviceName, "restart").Run()
	}
	if err := exec.CommandContext(ctx, "sudo", "-n", "rc-service", serviceName, "restart").Run(); err == nil {
		return nil
	}
	return exec.CommandContext(ctx, "rc-service", serviceName, "restart").Run()
}
