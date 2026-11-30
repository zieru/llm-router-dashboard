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

// CheckResult summarizes the local vs. latest GitHub Release binary SHA256.
type CheckResult struct {
	CurrentSHA      string `json:"current_sha"`
	CurrentShort    string `json:"current_short"`
	LatestSHA       string `json:"latest_sha,omitempty"`
	LatestShort     string `json:"latest_short,omitempty"`
	UpdateAvailable bool   `json:"update_available"`
}

// UpdateResult holds the outcome of PrepareUpdate.
type UpdateResult struct {
	Updated    bool   `json:"updated"`
	ExePath    string `json:"exe_path"`
	BackupPath string `json:"backup_path,omitempty"`
	NewSHA     string `json:"new_sha"`
	NewShort   string `json:"new_short"`
	Message    string `json:"message"`
}

func resolveExePath(exePath string) (string, error) {
	if exePath == "" {
		var err error
		exePath, err = os.Executable()
		if err != nil {
			return "", fmt.Errorf("locate executable: %w", err)
		}
	}
	if resolved, rErr := filepath.EvalSymlinks(exePath); rErr == nil {
		exePath = resolved
	}
	return exePath, nil
}

func shortSHA(full string) string {
	if len(full) > 12 {
		return full[:12]
	}
	return full
}

// CurrentSHA returns the SHA256 hex digest of exePath (or the running executable).
func CurrentSHA(exePath string) (string, error) {
	resolved, err := resolveExePath(exePath)
	if err != nil {
		return "", err
	}
	return fileSHA256(resolved)
}

// Check compares the running binary's SHA256 against the latest GitHub Release checksum.
func (u *Updater) Check(ctx context.Context, exePath string) (CheckResult, error) {
	resolved, err := resolveExePath(exePath)
	if err != nil {
		return CheckResult{}, err
	}
	cur, err := fileSHA256(resolved)
	if err != nil {
		return CheckResult{}, err
	}
	res := CheckResult{
		CurrentSHA:   cur,
		CurrentShort: shortSHA(cur),
	}

	rel, err := u.fetchRelease(ctx)
	if err != nil {
		return res, err
	}
	var shaURL string
	for _, a := range rel.Assets {
		if a.Name == "router.sha256" {
			shaURL = a.BrowserDownloadURL
			break
		}
	}
	if shaURL == "" {
		return res, fmt.Errorf("release %q missing router.sha256 asset", rel.TagName)
	}
	expectedSHA, err := u.fetchExpectedSHA(ctx, shaURL)
	if err != nil {
		return res, err
	}
	res.LatestSHA = expectedSHA
	res.LatestShort = shortSHA(expectedSHA)
	res.UpdateAvailable = !strings.EqualFold(cur, expectedSHA)
	return res, nil
}

// PrepareUpdate downloads the latest binary, verifies its SHA256, backs up the
// existing binary to <exePath>.bak, and atomically replaces exePath.
func (u *Updater) PrepareUpdate(ctx context.Context, exePath string) (UpdateResult, error) {
	var err error
	exePath, err = resolveExePath(exePath)
	if err != nil {
		return UpdateResult{}, err
	}

	rel, err := u.fetchRelease(ctx)
	if err != nil {
		return UpdateResult{}, err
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
		return UpdateResult{}, fmt.Errorf("release %q missing router or router.sha256 asset", rel.TagName)
	}

	expectedSHA, err := u.fetchExpectedSHA(ctx, shaURL)
	if err != nil {
		return UpdateResult{}, err
	}

	currentSHA, err := fileSHA256(exePath)
	if err == nil && strings.EqualFold(currentSHA, expectedSHA) {
		return UpdateResult{
			Updated:  false,
			ExePath:  exePath,
			NewSHA:   currentSHA,
			NewShort: shortSHA(currentSHA),
			Message:  fmt.Sprintf("Already up to date (sha256: %s)", shortSHA(currentSHA)),
		}, nil
	}

	dir := filepath.Dir(exePath)
	tmpBin, err := os.CreateTemp(dir, ".router-update-*")
	if err != nil {
		return UpdateResult{}, fmt.Errorf("create temp binary in %s: %w", dir, err)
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
		return UpdateResult{}, fmt.Errorf("download binary: %w", err)
	}
	if err := tmpBin.Close(); err != nil {
		return UpdateResult{}, err
	}

	gotSHA, err := fileSHA256(tmpPath)
	if err != nil {
		return UpdateResult{}, err
	}
	if !strings.EqualFold(gotSHA, expectedSHA) {
		return UpdateResult{}, fmt.Errorf("checksum mismatch: got %s, want %s", gotSHA, expectedSHA)
	}

	if err := os.Chmod(tmpPath, 0o755); err != nil {
		return UpdateResult{}, fmt.Errorf("chmod new binary: %w", err)
	}

	// Save backup of old binary for rollback if the new binary fails health check.
	bakPath := exePath + ".bak"
	_ = copyFile(exePath, bakPath, 0o755)

	if err := os.Rename(tmpPath, exePath); err != nil {
		return UpdateResult{}, fmt.Errorf("replace binary %s: %w", exePath, err)
	}
	cleanupTmp = false

	return UpdateResult{
		Updated:    true,
		ExePath:    exePath,
		BackupPath: bakPath,
		NewSHA:     gotSHA,
		NewShort:   shortSHA(gotSHA),
		Message:    fmt.Sprintf("Updated ke %s, sesi Colab dipertahankan", shortSHA(gotSHA)),
	}, nil
}

// Run checks for a newer binary, updates exePath if needed, and restarts the service.
// It returns updated=true if a new binary was installed.
func (u *Updater) Run(ctx context.Context, exePath string) (updated bool, msg string, err error) {
	res, err := u.PrepareUpdate(ctx, exePath)
	if err != nil {
		return false, "", err
	}
	if !res.Updated {
		return false, res.Message, nil
	}

	if u.RestartFn != nil && u.ServiceName != "" {
		if rErr := u.RestartFn(ctx, u.ServiceName); rErr != nil {
			return true, fmt.Sprintf("Updated to sha256 %s, but service restart failed (%v); restart %s manually", res.NewSHA, rErr, u.ServiceName), nil
		}
	}

	return true, fmt.Sprintf("Updated %s to sha256 %s and restarted service %s", res.ExePath, res.NewSHA, u.ServiceName), nil
}

// RollbackWatch polls healthURL for up to timeout after an in-place re-exec.
// If the new binary becomes healthy, bakPath is removed. Otherwise, bakPath is
// restored over exePath and started.
func RollbackWatch(exePath, bakPath, healthURL string, timeout time.Duration) error {
	deadline := time.Now().Add(timeout)
	cli := &http.Client{Timeout: 2 * time.Second}
	for time.Now().Before(deadline) {
		resp, err := cli.Get(healthURL)
		if err == nil {
			resp.Body.Close()
			if resp.StatusCode == http.StatusOK || resp.StatusCode == http.StatusUnauthorized {
				_ = os.Remove(bakPath)
				fmt.Fprintf(os.Stderr, "[updater] rollback watch: new binary healthy (%s), removed backup\n", healthURL)
				return nil
			}
		}
		time.Sleep(500 * time.Millisecond)
	}

	// New binary failed to become healthy: restore backup.
	fmt.Fprintf(os.Stderr, "[updater] rollback watch: health check timed out (%s), rolling back to %s\n", healthURL, bakPath)
	if err := os.Rename(bakPath, exePath); err != nil {
		return fmt.Errorf("rollback restore failed: %w", err)
	}
	cmd := exec.Command(exePath, "all")
	return cmd.Start()
}

func copyFile(src, dst string, mode os.FileMode) error {
	in, err := os.Open(src)
	if err != nil {
		return err
	}
	defer in.Close()
	out, err := os.OpenFile(dst, os.O_CREATE|os.O_WRONLY|os.O_TRUNC, mode)
	if err != nil {
		return err
	}
	defer out.Close()
	_, err = io.Copy(out, in)
	return err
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
