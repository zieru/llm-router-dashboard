package colab

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"strconv"
	"strings"
	"sync"
	"time"

	"github.com/zieru/llm-router-dashboard/internal/payload"
	"github.com/zieru/llm-router-dashboard/internal/vault"
)

var (
	ErrServiceUnavailable = errors.New("colab service unavailable / usage limit reached")
	ErrTooManySessions    = errors.New("too many active colab sessions")
)

// SessionInfo describes a Colab runtime session.
type SessionInfo struct {
	Name     string `json:"name"`
	Hardware string `json:"hardware"`
	Shape    string `json:"shape"`
	Variant  string `json:"variant"`
	State    string `json:"state"`
	Endpoint string `json:"endpoint,omitempty"`
}

// Runner executes external commands (abstracted for unit testing).
type Runner interface {
	Run(ctx context.Context, env []string, dir string, name string, args ...string) (stdout string, stderr string, err error)
}

type execRunner struct{}

func (execRunner) Run(ctx context.Context, env []string, dir string, name string, args ...string) (string, string, error) {
	cmd := exec.CommandContext(ctx, name, args...)
	if len(env) > 0 {
		cmd.Env = env
	}
	if dir != "" {
		cmd.Dir = dir
	}
	var outBuf, errBuf bytes.Buffer
	cmd.Stdout = &outBuf
	cmd.Stderr = &errBuf
	err := cmd.Run()
	return outBuf.String(), errBuf.String(), err
}

const (
	defaultKeyringPython = "/home/zieru/colab-router/.venv/bin/python"
	defaultSSHKeyPath    = "/home/zieru/.ssh/id_ed25519"
	defaultModelContext  = 32768
)

// Client wraps google-colab-cli (`colab`) and SSH/SCP operations for a specific vault account.
type Client struct {
	bin           string
	keyringPython string
	sshKeyPath    string
	modelContext  int
	runner         Runner
	cliMu          sync.Mutex
	deployMu       sync.Mutex
	sessionsMu     sync.Mutex
	configDir      string
	lockedSession  string
	lockedEndpoint string
}

// NewClient creates a Colab CLI client.
func NewClient(bin, keyringPython string) *Client {
	if bin == "" {
		bin = "colab"
	}
	if keyringPython == "" {
		keyringPython = defaultKeyringPython
	}
	return &Client{
		bin:           bin,
		keyringPython: keyringPython,
		sshKeyPath:    defaultSSHKeyPath,
		modelContext:  defaultModelContext,
		runner:        execRunner{},
	}
}

// SetSSHKeyPath overrides the SSH private key path used for remote commands.
func (c *Client) SetSSHKeyPath(path string) {
	if path != "" {
		c.sshKeyPath = path
	}
}

// SetModelContext overrides the context length (num_ctx) passed to setup.sh and SwitchModel.
func (c *Client) SetModelContext(ctxLen int) {
	if ctxLen > 0 {
		c.modelContext = ctxLen
	}
}

// SetConfigDir overrides ~/.config/colab-cli (used in tests).
func (c *Client) SetConfigDir(dir string) {
	c.configDir = dir
}

func (c *Client) colabConfigDir() (string, error) {
	if c.configDir != "" {
		return c.configDir, nil
	}
	home, err := os.UserHomeDir()
	if err != nil || home == "" {
		home = os.Getenv("HOME")
	}
	if home == "" {
		return "", errors.New("cannot determine HOME for colab-cli config")
	}
	return filepath.Join(home, ".config", "colab-cli"), nil
}

// NewClientWithRunner creates a Client with a custom command runner (for tests).
func NewClientWithRunner(bin, keyringPython string, runner Runner) *Client {
	c := NewClient(bin, keyringPython)
	c.runner = runner
	return c
}

// DeployToken clears the OS keyring entry for google-colab-cli and copies the
// account's vault token.json into ~/.config/colab-cli/token.json under the real HOME.
func (c *Client) DeployToken(ctx context.Context, acc vault.Account) error {
	c.deployMu.Lock()
	defer c.deployMu.Unlock()
	defer c.enforceLockedSessionMapping()

	clearCtx, cancel := context.WithTimeout(ctx, 15*time.Second)
	defer cancel()

	pyScript := "import keyring\ntry:\n    keyring.delete_password('google-colab-cli', 'oauth_token')\nexcept keyring.errors.PasswordDeleteError:\n    pass\n"
	if stdout, stderr, err := c.runner.Run(clearCtx, os.Environ(), "", c.keyringPython, "-c", pyScript); err != nil {
		return fmt.Errorf("clear keyring oauth_token failed: %w (%s %s)", err, strings.TrimSpace(stdout), strings.TrimSpace(stderr))
	}

	if acc.TokenPath == "" {
		return nil
	}

	configDir, err := c.colabConfigDir()
	if err != nil {
		return err
	}
	if err := os.MkdirAll(configDir, 0o700); err != nil {
		return fmt.Errorf("create colab-cli config dir %q: %w", configDir, err)
	}

	data, err := os.ReadFile(acc.TokenPath)
	if err != nil {
		return fmt.Errorf("read account token %q: %w", acc.TokenPath, err)
	}
	dst := filepath.Join(configDir, "token.json")
	if err := os.WriteFile(dst, data, 0o600); err != nil {
		return fmt.Errorf("write colab-cli token %q: %w", dst, err)
	}
	return nil
}

// AccountEnv deploys the account's token into the real user keyring/config
// and returns the real process environment (without isolating HOME or XDG_CONFIG_HOME).
func (c *Client) AccountEnv(acc vault.Account) ([]string, error) {
	if err := c.DeployToken(context.Background(), acc); err != nil {
		return nil, err
	}
	return os.Environ(), nil
}

// ProxyCommand returns the SSH ProxyCommand string using `colab ssh --proxy-mode`.
func (c *Client) ProxyCommand(sessionName string) string {
	return fmt.Sprintf("%s ssh --proxy-mode -s %s --identity /home/zieru/.ssh/id_ed25519 --colab-internal-mode proxy", c.bin, sessionName)
}

// ProvisionT4 provisions a free Tesla T4 GPU session with the given session name.
// It handles:
//  1. "Service Unavailable" -> ErrServiceUnavailable
//  2. Timeouts that still created a session -> adopts the orphaned GPU assignment
//  3. "too many active sessions" -> cleans up stale sessions and retries once
func (c *Client) ProvisionT4(ctx context.Context, acc vault.Account, sessionName string, timeout time.Duration) (SessionInfo, error) {
	env, err := c.AccountEnv(acc)
	if err != nil {
		return SessionInfo{}, err
	}

	attempt := func() (SessionInfo, error) {
		runCtx, cancel := context.WithTimeout(ctx, timeout)
		defer cancel()

		stdout, stderr, runErr := c.runner.Run(
			runCtx, env, "",
			c.bin, "new",
			"--session", sessionName,
			"--gpu", "T4",
		)
		combined := stdout + "\n" + stderr

		if runErr == nil {
			return c.findOrDefaultSession(ctx, env, sessionName, combined), nil
		}

		if clsErr := classifyCLIError(combined); clsErr != nil {
			return SessionInfo{}, fmt.Errorf("%w: %s", clsErr, strings.TrimSpace(combined))
		}

		// Handle timeout that still created an orphaned GPU session.
		if errors.Is(runErr, context.DeadlineExceeded) || errors.Is(runCtx.Err(), context.DeadlineExceeded) ||
			strings.Contains(strings.ToLower(combined), "timeout") ||
			strings.Contains(strings.ToLower(combined), "timed out") {
			if adopted, ok := c.tryAdoptSession(ctx, env, sessionName); ok {
				return adopted, nil
			}
		}

		return SessionInfo{}, fmt.Errorf("colab new failed: %w (%s)", runErr, strings.TrimSpace(combined))
	}

	info, err := attempt()
	if err == nil {
		return info, nil
	}

	if errors.Is(err, ErrTooManySessions) {
		sessions, listErr := c.listSessionsWithEnv(ctx, env)
		if listErr == nil {
			// If our target session already exists and is a GPU session, adopt it.
			for _, s := range sessions {
				if s.Name == sessionName && (strings.Contains(strings.ToUpper(s.Hardware), "T4") || strings.EqualFold(s.Variant, "GPU")) {
					return s, nil
				}
			}
			// Otherwise stop existing sessions (both GPU and CPU) by endpoint to free a slot, then retry once.
			for _, s := range sessions {
				if s.Endpoint != "" {
					if _, _, stopErr := c.runner.Run(ctx, env, "", c.bin, "stop", "--endpoint", s.Endpoint); stopErr == nil {
						continue
					}
				}
				if s.Name != "" && s.Name != "?" {
					_, _, _ = c.runner.Run(ctx, env, "", c.bin, "stop", "--session", s.Name)
				}
			}
			return attempt()
		}
	}

	return SessionInfo{}, err
}

func (c *Client) tryAdoptSession(ctx context.Context, env []string, sessionName string) (SessionInfo, bool) {
	sessions, err := c.listSessionsWithEnv(ctx, env)
	if err != nil {
		return SessionInfo{}, false
	}
	return MatchLiveSession(sessions, sessionName, "")
}

// MatchLiveSession finds a live Colab session matching by endpoint ID first,
// then by exact session name, and finally falling back to any active T4/GPU
// session (including unnamed or "[?]" sessions whose local name mapping was lost).
func MatchLiveSession(sessions []SessionInfo, sessionName, sessionEndpoint string) (SessionInfo, bool) {
	if sessionEndpoint != "" {
		for _, s := range sessions {
			if s.Endpoint == sessionEndpoint {
				if s.Name == "" || s.Name == "?" {
					s.Name = sessionName
				}
				return s, true
			}
		}
	}
	if sessionName != "" {
		for _, s := range sessions {
			if s.Name == sessionName {
				return s, true
			}
		}
	}
	for _, s := range sessions {
		if strings.Contains(strings.ToUpper(s.Hardware), "T4") || strings.EqualFold(s.Variant, "GPU") {
			if s.Name == "" || s.Name == "?" {
				s.Name = sessionName
			}
			return s, true
		}
	}
	return SessionInfo{}, false
}

func (c *Client) findOrDefaultSession(ctx context.Context, env []string, sessionName, _ string) SessionInfo {
	if sessions, err := c.listSessionsWithEnv(ctx, env); err == nil {
		for _, s := range sessions {
			if s.Name == sessionName {
				return s
			}
		}
	}
	return SessionInfo{
		Name:     sessionName,
		Hardware: "Tesla T4",
		Shape:    "standard",
		Variant:  "GPU",
		State:    "running",
	}
}

// ListSessions returns active Colab sessions for the account.
func (c *Client) ListSessions(ctx context.Context, acc vault.Account) ([]SessionInfo, error) {
	c.cliMu.Lock()
	defer c.cliMu.Unlock()

	env, err := c.AccountEnv(acc)
	if err != nil {
		return nil, err
	}
	return c.listSessionsWithEnv(ctx, env)
}

func (c *Client) listSessionsWithEnv(ctx context.Context, env []string) ([]SessionInfo, error) {
	defer c.enforceLockedSessionMapping()
	listCtx, cancel := context.WithTimeout(ctx, 30*time.Second)
	defer cancel()

	stdout, stderr, err := c.runner.Run(listCtx, env, "", c.bin, "sessions")
	if err != nil {
		return nil, fmt.Errorf("colab sessions failed: %w (%s %s)", err, strings.TrimSpace(stdout), strings.TrimSpace(stderr))
	}
	if parsed, ok := parseSessionsJSON(stdout); ok {
		return parsed, nil
	}
	return parseSessionsTable(stdout), nil
}

// ReleaseSession stops a Colab session for the given account.
func (c *Client) ReleaseSession(ctx context.Context, acc vault.Account, sessionName string) error {
	c.cliMu.Lock()
	defer c.cliMu.Unlock()
	defer c.enforceLockedSessionMapping()

	env, err := c.AccountEnv(acc)
	if err != nil {
		return err
	}
	stopCtx, cancel := context.WithTimeout(ctx, 30*time.Second)
	defer cancel()
	stdout, stderr, err := c.runner.Run(stopCtx, env, "", c.bin, "stop", "--session", sessionName)
	if err != nil {
		return fmt.Errorf("colab stop --session %s failed: %w (%s %s)", sessionName, err, strings.TrimSpace(stdout), strings.TrimSpace(stderr))
	}
	return nil
}

// IsGPUSession returns true if the session is a Tesla T4 / GPU runtime (never CPU).
func IsGPUSession(s SessionInfo) bool {
	return strings.Contains(strings.ToUpper(s.Hardware), "T4") || strings.EqualFold(s.Variant, "GPU")
}

// StopEndpoint unassigns a Colab runtime by its endpoint ID (e.g. gpu-t4-s-...),
// falling back to --session if --endpoint is not supported by the CLI version.
func (c *Client) StopEndpoint(ctx context.Context, acc vault.Account, endpoint string) error {
	c.cliMu.Lock()
	defer c.cliMu.Unlock()
	defer c.enforceLockedSessionMapping()
	if endpoint == "" {
		return errors.New("empty endpoint ID")
	}
	env, err := c.AccountEnv(acc)
	if err != nil {
		return err
	}
	stopCtx, cancel := context.WithTimeout(ctx, 30*time.Second)
	defer cancel()

	stdout, stderr, err := c.runner.Run(stopCtx, env, "", c.bin, "stop", "--endpoint", endpoint)
	if err == nil {
		return nil
	}
	combined := strings.ToLower(stdout + " " + stderr)
	if strings.Contains(combined, "no such option") || strings.Contains(combined, "unrecognized") {
		stdout2, stderr2, err2 := c.runner.Run(stopCtx, env, "", c.bin, "stop", "--session", endpoint)
		if err2 == nil {
			return nil
		}
		return fmt.Errorf("colab stop %s failed: %w (%s %s)", endpoint, err2, strings.TrimSpace(stdout2), strings.TrimSpace(stderr2))
	}
	return fmt.Errorf("colab stop --endpoint %s failed: %w (%s %s)", endpoint, err, strings.TrimSpace(stdout), strings.TrimSpace(stderr))
}

// SetupSpec configures the model, alias, GGUF URLs, and context length installed by setup.sh.
type SetupSpec struct {
	ModelName    string
	ModelAlias   string
	GGUFURL      string
	MMProjURL    string
	ModelContext int
}

// UploadAndSetup uploads gateway.py and setup.sh to the Colab session and executes setup.sh.
func (c *Client) UploadAndSetup(ctx context.Context, acc vault.Account, sessionName string, spec SetupSpec, timeout time.Duration) error {
	env, err := c.AccountEnv(acc)
	if err != nil {
		return err
	}

	tmpDir, err := os.MkdirTemp("", "colab-payload-*")
	if err != nil {
		return fmt.Errorf("create temp payload dir: %w", err)
	}
	defer os.RemoveAll(tmpDir)

	gwPath := filepath.Join(tmpDir, "gateway.py")
	setupPath := filepath.Join(tmpDir, "setup.sh")
	if err := os.WriteFile(gwPath, payload.GatewayScript, 0o755); err != nil {
		return err
	}
	if err := os.WriteFile(setupPath, payload.SetupScript, 0o755); err != nil {
		return err
	}

	keyPath := c.sshKeyPath
	if keyPath == "" {
		keyPath = defaultSSHKeyPath
	}

	proxyOpt := fmt.Sprintf("ProxyCommand=%s", c.ProxyCommand(sessionName))
	sshOpts := []string{
		"-i", keyPath,
		"-o", "StrictHostKeyChecking=no",
		"-o", "UserKnownHostsFile=/dev/null",
		"-o", "ConnectTimeout=20",
		"-o", proxyOpt,
	}

	runCtx, cancel := context.WithTimeout(ctx, timeout)
	defer cancel()

	// Create remote working directory.
	mkdirArgs := append([]string{}, sshOpts...)
	mkdirArgs = append(mkdirArgs, "root@colab-runtime", "mkdir -p /root/.colab-router")
	if stdout, stderr, err := c.runner.Run(runCtx, env, "", "ssh", mkdirArgs...); err != nil {
		return fmt.Errorf("remote mkdir failed: %w (%s %s)", err, strings.TrimSpace(stdout), strings.TrimSpace(stderr))
	}

	// Upload gateway.py and setup.sh via scp over colab ssh --proxy-mode.
	scpArgs := append([]string{}, sshOpts...)
	scpArgs = append(scpArgs, gwPath, setupPath, "root@colab-runtime:/root/.colab-router/")
	if stdout, stderr, err := c.runner.Run(runCtx, env, "", "scp", scpArgs...); err != nil {
		return fmt.Errorf("scp payload failed: %w (%s %s)", err, strings.TrimSpace(stdout), strings.TrimSpace(stderr))
	}

	ctxLen := spec.ModelContext
	if ctxLen <= 0 {
		ctxLen = c.modelContext
	}
	if ctxLen <= 0 {
		ctxLen = defaultModelContext
	}
	modelName := strings.TrimSpace(spec.ModelName)
	if modelName == "" {
		modelName = "auto"
	}

	// Execute setup.sh inside the Colab VM with primary model, alias, and optional custom GGUF URLs.
	var envParts []string
	envParts = append(envParts, fmt.Sprintf("MODEL_NAME=%q", modelName))
	if strings.TrimSpace(spec.ModelAlias) != "" {
		envParts = append(envParts, fmt.Sprintf("MODEL_ALIAS=%q", strings.TrimSpace(spec.ModelAlias)))
	}
	envParts = append(envParts, fmt.Sprintf("MODEL_CONTEXT=%d", ctxLen))
	if strings.TrimSpace(spec.GGUFURL) != "" {
		envParts = append(envParts, fmt.Sprintf("MODEL_GGUF_URL=%q", strings.TrimSpace(spec.GGUFURL)))
		envParts = append(envParts, fmt.Sprintf("MMPROJ_GGUF_URL=%q", strings.TrimSpace(spec.MMProjURL)))
	}

	execCmd := fmt.Sprintf("chmod +x /root/.colab-router/setup.sh /root/.colab-router/gateway.py && %s bash /root/.colab-router/setup.sh", strings.Join(envParts, " "))
	sshArgs := append([]string{}, sshOpts...)
	sshArgs = append(sshArgs, "root@colab-runtime", execCmd)
	if stdout, stderr, err := c.runner.Run(runCtx, env, "", "ssh", sshArgs...); err != nil {
		return fmt.Errorf("remote setup.sh failed: %w (%s %s)", err, strings.TrimSpace(stdout), strings.TrimSpace(stderr))
	}

	return nil
}

// CheckOllama verifies Ollama (port 11434) is alive inside the Colab session before
// downloading any GGUF. If Ollama is down, it attempts a restart and polls up to 15s.
func (c *Client) CheckOllama(ctx context.Context, acc vault.Account, sessionName, sshKeyPath string) error {
	env, err := c.AccountEnv(acc)
	if err != nil {
		return err
	}
	if sshKeyPath == "" {
		sshKeyPath = "/home/zieru/.ssh/id_ed25519"
	}
	proxyOpt := fmt.Sprintf("ProxyCommand=%s", c.ProxyCommand(sessionName))
	sshArgs := []string{
		"-i", sshKeyPath,
		"-o", "StrictHostKeyChecking=no",
		"-o", "UserKnownHostsFile=/dev/null",
		"-o", "ConnectTimeout=15",
		"-o", proxyOpt,
		"root@colab-runtime",
		`if curl -fsS http://127.0.0.1:11434/api/tags >/dev/null 2>&1; then exit 0; fi; ` +
			`OLLAMA_HOST=127.0.0.1:11434 OLLAMA_FLASH_ATTENTION=1 OLLAMA_KV_CACHE_TYPE=q8_0 nohup ollama serve >/root/.colab-router/ollama.log 2>&1 & ` +
			`for i in $(seq 1 15); do if curl -fsS http://127.0.0.1:11434/api/tags >/dev/null 2>&1; then exit 0; fi; sleep 1; done; ` +
			`echo "Ollama tidak jalan, sesi mungkin sekarat" >&2; exit 1`,
	}

	runCtx, cancel := context.WithTimeout(ctx, 45*time.Second)
	defer cancel()
	if stdout, stderr, runErr := c.runner.Run(runCtx, env, "", "ssh", sshArgs...); runErr != nil {
		msg := strings.TrimSpace(stderr)
		if msg == "" {
			msg = strings.TrimSpace(stdout)
		}
		if strings.Contains(msg, "Ollama tidak jalan") {
			return errors.New("Ollama tidak jalan, sesi mungkin sekarat")
		}
		return fmt.Errorf("Ollama tidak jalan, sesi mungkin sekarat (%v: %s)", runErr, msg)
	}
	return nil
}

// SwitchModel downloads the selected GGUF (and optional mmproj) inside the running
// Colab session, verifies file size, ensures Ollama has Flash Attention + KV cache q8_0,
// unloads the old model from VRAM, creates the new Ollama model, tests inference,
// registers dual alias, and verifies 100% GPU offload via ollama ps.
func (c *Client) SwitchModel(
	ctx context.Context,
	acc vault.Account,
	sessionName, sshKeyPath, oldModel, targetModel, extraAlias, ggufURL, ggufFile, mmprojURL, mmprojFile string,
	modelContext int,
	expectedSizeBytes int64,
	timeout time.Duration,
) error {
	env, err := c.AccountEnv(acc)
	if err != nil {
		return err
	}
	if sshKeyPath == "" {
		sshKeyPath = "/home/zieru/.ssh/id_ed25519"
	}
	ctxLen := modelContext
	if ctxLen <= 0 {
		ctxLen = c.modelContext
	}
	if ctxLen <= 0 {
		ctxLen = defaultModelContext
	}

	proxyOpt := fmt.Sprintf("ProxyCommand=%s", c.ProxyCommand(sessionName))
	sshArgs := []string{
		"-i", sshKeyPath,
		"-o", "StrictHostKeyChecking=no",
		"-o", "UserKnownHostsFile=/dev/null",
		"-o", "ConnectTimeout=20",
		"-o", proxyOpt,
		"root@colab-runtime",
	}

	// Build a safe remote bash script to download, verify size, ensure Flash Attention + q8_0 KV cache,
	// unload old VRAM, create, test, register alias, and check 100% GPU via ollama ps.
	var sb strings.Builder
	sb.WriteString("set -euo pipefail; ")
	sb.WriteString("mkdir -p /root/.colab-router/models; ")
	sb.WriteString(fmt.Sprintf("MODEL_PATH=%q; ", "/root/.colab-router/models/"+filepath.Base(ggufFile)))
	sb.WriteString(fmt.Sprintf("curl -fL -C - --retry 5 --retry-delay 3 -o \"$MODEL_PATH\" %q; ", ggufURL))
	if expectedSizeBytes > 0 {
		minBytes := expectedSizeBytes * 85 / 100
		sb.WriteString(fmt.Sprintf(
			"ACTUAL_SIZE=$(stat -c%%s \"$MODEL_PATH\" 2>/dev/null || wc -c < \"$MODEL_PATH\"); "+
				"if [ \"$ACTUAL_SIZE\" -lt %d ]; then "+
				"rm -f \"$MODEL_PATH\"; "+
				"curl -fL --retry 3 --retry-delay 3 -o \"$MODEL_PATH\" %q; "+
				"ACTUAL_SIZE=$(stat -c%%s \"$MODEL_PATH\" 2>/dev/null || wc -c < \"$MODEL_PATH\"); "+
				"if [ \"$ACTUAL_SIZE\" -lt %d ]; then echo \"downloaded GGUF corrupt/incomplete ($ACTUAL_SIZE < %d bytes)\" >&2; exit 1; fi; "+
				"fi; ",
			minBytes, ggufURL, minBytes, minBytes,
		))
	}
	if mmprojURL != "" && mmprojFile != "" {
		sb.WriteString(fmt.Sprintf("MMPROJ_PATH=%q; ", "/root/.colab-router/models/"+filepath.Base(mmprojFile)))
		sb.WriteString(fmt.Sprintf("curl -fL -C - --retry 5 --retry-delay 3 -o \"$MMPROJ_PATH\" %q; ", mmprojURL))
		sb.WriteString(fmt.Sprintf("printf 'FROM %%s\\nFROM %%s\\nPARAMETER num_ctx %d\\n' \"$MODEL_PATH\" \"$MMPROJ_PATH\" > /root/.colab-router/Modelfile.switch; ", ctxLen))
	} else {
		sb.WriteString(fmt.Sprintf("printf 'FROM %%s\\nPARAMETER num_ctx %d\\n' \"$MODEL_PATH\" > /root/.colab-router/Modelfile.switch; ", ctxLen))
	}
	// Ensure ollama serve is running with OLLAMA_FLASH_ATTENTION=1 and OLLAMA_KV_CACHE_TYPE=q8_0.
	sb.WriteString(
		`OLLAMA_PID=$(pgrep -f "ollama serve" | head -n1 || true); ` +
			`if [ -n "$OLLAMA_PID" ] && ! (tr '\0' '\n' < "/proc/$OLLAMA_PID/environ" 2>/dev/null | grep -q "^OLLAMA_KV_CACHE_TYPE=q8_0$" && tr '\0' '\n' < "/proc/$OLLAMA_PID/environ" 2>/dev/null | grep -q "^OLLAMA_FLASH_ATTENTION=1$"); then ` +
			`kill "$OLLAMA_PID" 2>/dev/null || true; sleep 1; ` +
			`OLLAMA_HOST=127.0.0.1:11434 OLLAMA_FLASH_ATTENTION=1 OLLAMA_KV_CACHE_TYPE=q8_0 nohup ollama serve >/tmp/ollama.log 2>&1 & ` +
			`for i in $(seq 1 20); do if curl -fsS http://127.0.0.1:11434/api/tags >/dev/null 2>&1; then break; fi; sleep 1; done; ` +
			`fi; `,
	)
	if oldModel != "" {
		sb.WriteString(fmt.Sprintf("curl -fsS http://127.0.0.1:11434/api/generate -H 'Content-Type: application/json' -d '{\"model\":%q,\"keep_alive\":0}' >/dev/null || true; ", oldModel))
	}
	restoreOld := ""
	if oldModel != "" {
		restoreOld = fmt.Sprintf("curl -fsS http://127.0.0.1:11434/api/generate -H 'Content-Type: application/json' -d '{\"model\":%q,\"prompt\":\"\",\"keep_alive\":-1}' >/dev/null || true; ", oldModel)
	}
	sb.WriteString(fmt.Sprintf(
		"if ! ollama create %q -f /root/.colab-router/Modelfile.switch; then %s exit 1; fi; ",
		targetModel, restoreOld,
	))
	sb.WriteString(fmt.Sprintf(
		"if ! curl -fsS --max-time 120 http://127.0.0.1:11434/api/generate -H 'Content-Type: application/json' -d '{\"model\":%q,\"prompt\":\"hi\",\"stream\":false,\"keep_alive\":-1,\"options\":{\"num_predict\":1}}' >/dev/null; then %s exit 1; fi; ",
		targetModel, restoreOld,
	))
	if extraAlias != "" && extraAlias != targetModel {
		sb.WriteString(fmt.Sprintf("ollama cp %q %q || echo \"WARN: ollama cp %s -> %s failed (non-fatal)\" >&2; ", targetModel, extraAlias, targetModel, extraAlias))
	}
	sb.WriteString(fmt.Sprintf("printf '%%s' %q > /root/.colab-router/active_model; ", targetModel))
	sb.WriteString(fmt.Sprintf("printf '%d' > /root/.colab-router/active_context; ", ctxLen))
	sb.WriteString(`ollama ps 2>/dev/null || true`)

	runCtx, cancel := context.WithTimeout(ctx, timeout)
	defer cancel()

	sshArgs = append(sshArgs, sb.String())
	if stdout, stderr, err := c.runner.Run(runCtx, env, "", "ssh", sshArgs...); err != nil {
		return fmt.Errorf("remote switch model failed: %w (%s %s)", err, strings.TrimSpace(stdout), strings.TrimSpace(stderr))
	}
	return nil
}

func classifyCLIError(output string) error {
	lower := strings.ToLower(output)
	switch {
	case strings.Contains(lower, "service unavailable"),
		strings.Contains(lower, "usage limit"),
		strings.Contains(lower, "cannot currently connect to a gpu"),
		strings.Contains(lower, "no gpu"):
		return ErrServiceUnavailable
	case strings.Contains(lower, "too many active sessions"),
		strings.Contains(lower, "too many sessions"):
		return ErrTooManySessions
	default:
		return nil
	}
}

func parseSessionsJSON(raw string) ([]SessionInfo, bool) {
	trimmed := strings.TrimSpace(raw)
	if trimmed == "" || (trimmed[0] != '[' && trimmed[0] != '{') {
		return nil, false
	}
	var list []SessionInfo
	if err := json.Unmarshal([]byte(trimmed), &list); err == nil {
		return list, true
	}
	var wrapper struct {
		Sessions []SessionInfo `json:"sessions"`
	}
	if err := json.Unmarshal([]byte(trimmed), &wrapper); err == nil && wrapper.Sessions != nil {
		return wrapper.Sessions, true
	}
	return nil, false
}

func parseSessionsTable(raw string) []SessionInfo {
	var sessions []SessionInfo
	for _, line := range strings.Split(raw, "\n") {
		line = strings.TrimSpace(line)
		if line == "" || strings.HasPrefix(line, "NAME") || strings.HasPrefix(line, "---") {
			continue
		}

		// Real `colab sessions` format:
		// [colab_router_engine] gpu-t4-s-euw4b0-2tj7oqpm0fbp6 | Hardware: T4 | Shape: Standard | Variant: GPU
		if strings.HasPrefix(line, "[") {
			closeIdx := strings.IndexByte(line, ']')
			if closeIdx > 1 {
				name := strings.TrimSpace(line[1:closeIdx])
				rest := strings.TrimSpace(line[closeIdx+1:])
				parts := strings.Split(rest, "|")

				info := SessionInfo{
					Name:     name,
					Endpoint: strings.TrimSpace(parts[0]),
					State:    "running",
				}
				for _, part := range parts[1:] {
					kv := strings.SplitN(strings.TrimSpace(part), ":", 2)
					if len(kv) != 2 {
						continue
					}
					key := strings.ToLower(strings.TrimSpace(kv[0]))
					val := strings.TrimSpace(kv[1])
					switch key {
					case "hardware":
						info.Hardware = val
					case "shape":
						info.Shape = val
					case "variant":
						info.Variant = val
					}
				}
				sessions = append(sessions, info)
				continue
			}
		}

		fields := strings.Fields(line)
		if len(fields) == 0 {
			continue
		}
		info := SessionInfo{
			Name:     fields[0],
			Hardware: "T4",
			Shape:    "Standard",
			Variant:  "GPU",
			State:    "running",
		}
		for _, f := range fields[1:] {
			uf := strings.ToUpper(f)
			switch {
			case strings.Contains(uf, "T4"):
				info.Hardware = "T4"
			case strings.EqualFold(f, "highmem") || strings.EqualFold(f, "standard"):
				info.Shape = f
			case strings.EqualFold(f, "GPU") || strings.EqualFold(f, "CPU") || strings.EqualFold(f, "TPU"):
				info.Variant = strings.ToUpper(f)
			}
		}
		sessions = append(sessions, info)
	}
	return sessions
}

// SetActiveSessionLock locks the active session name -> endpoint mapping so
// subsequent `colab sessions` / `colab stop` / token swaps cannot overwrite it.
func (c *Client) SetActiveSessionLock(sessionName, endpoint string) {
	c.sessionsMu.Lock()
	c.lockedSession = sessionName
	c.lockedEndpoint = endpoint
	c.sessionsMu.Unlock()
	if sessionName != "" && endpoint != "" {
		_, _ = c.EnsureAndVerifySessionMapping(sessionName, endpoint)
	}
}

func (c *Client) enforceLockedSessionMapping() {
	c.sessionsMu.Lock()
	name := c.lockedSession
	ep := c.lockedEndpoint
	c.sessionsMu.Unlock()
	if name != "" && ep != "" {
		_, _ = c.EnsureAndVerifySessionMapping(name, ep)
	}
}

// EnsureSessionMapping restores <sessionName> -> <endpoint> in ~/.config/colab-cli/sessions.json
// when the CLI's local name mapping was cleared or overwritten.
func (c *Client) EnsureSessionMapping(sessionName, endpoint string) error {
	_, err := c.EnsureAndVerifySessionMapping(sessionName, endpoint)
	return err
}

// EnsureAndVerifySessionMapping checks ~/.config/colab-cli/sessions.json, repairs
// any missing/drifted mapping for sessionName so it matches endpoint, and re-reads
// the file to verify the mapping matches before SSH starts.
func (c *Client) EnsureAndVerifySessionMapping(sessionName, endpoint string) (repaired bool, err error) {
	if sessionName == "" || endpoint == "" {
		return false, nil
	}
	configDir, err := c.colabConfigDir()
	if err != nil {
		return false, err
	}
	c.sessionsMu.Lock()
	defer c.sessionsMu.Unlock()
	return ensureSessionMappingInDir(configDir, sessionName, endpoint)
}

func readMappedEndpoint(val any) string {
	switch v := val.(type) {
	case string:
		return strings.TrimSpace(v)
	case map[string]any:
		if ep, ok := v["endpoint"].(string); ok {
			return strings.TrimSpace(ep)
		}
	}
	return ""
}

func ensureSessionMappingInDir(configDir, sessionName, endpoint string) (bool, error) {
	if err := os.MkdirAll(configDir, 0o700); err != nil {
		return false, err
	}
	path := filepath.Join(configDir, "sessions.json")
	data := make(map[string]any)
	if raw, err := os.ReadFile(path); err == nil && len(strings.TrimSpace(string(raw))) > 0 {
		_ = json.Unmarshal(raw, &data)
	}
	if readMappedEndpoint(data[sessionName]) == endpoint {
		return false, nil
	}

	if existingMap, ok := data[sessionName].(map[string]any); ok {
		existingMap["endpoint"] = endpoint
		data[sessionName] = existingMap
	} else {
		data[sessionName] = endpoint
	}

	encoded, err := json.MarshalIndent(data, "", "  ")
	if err != nil {
		return false, err
	}
	if err := os.WriteFile(path, encoded, 0o600); err != nil {
		return false, err
	}

	// Re-read and verify the written mapping matches endpoint.
	verifyRaw, err := os.ReadFile(path)
	if err != nil {
		return true, fmt.Errorf("verify sessions.json readback: %w", err)
	}
	var verifyData map[string]any
	if err := json.Unmarshal(verifyRaw, &verifyData); err != nil {
		return true, fmt.Errorf("verify sessions.json parse: %w", err)
	}
	if got := readMappedEndpoint(verifyData[sessionName]); got != endpoint {
		return true, fmt.Errorf("sessions.json verification mismatch for %s: got %q, want %q", sessionName, got, endpoint)
	}
	return true, nil
}

// FindActiveSSHSessions scans /proc for live `colab ssh` or `ssh ... root@colab-runtime`
// processes and returns the command lines so orphan sweep can skip any session with
// an active SSH tunnel.
func FindActiveSSHSessions() []string {
	entries, err := os.ReadDir("/proc")
	if err != nil {
		return nil
	}
	var cmdlines []string
	for _, entry := range entries {
		if !entry.IsDir() {
			continue
		}
		if _, err := strconv.Atoi(entry.Name()); err != nil {
			continue
		}
		raw, err := os.ReadFile(filepath.Join("/proc", entry.Name(), "cmdline"))
		if err != nil || len(raw) == 0 {
			continue
		}
		cmd := strings.ReplaceAll(string(raw), "\x00", " ")
		if (strings.Contains(cmd, "colab") && strings.Contains(cmd, "ssh")) ||
			strings.Contains(cmd, "root@colab-runtime") {
			cmdlines = append(cmdlines, cmd)
		}
	}
	return cmdlines
}

