package colab

import (
	"context"
	"errors"
	"os"
	"path/filepath"
	"reflect"
	"strings"
	"testing"
	"time"

	"github.com/zieru/llm-router-dashboard/internal/vault"
)

type fakeCall struct {
	name string
	args []string
	env  []string
}

type fakeRunner struct {
	calls []fakeCall
	fn    func(ctx context.Context, call fakeCall) (string, string, error)
}

func (f *fakeRunner) Run(ctx context.Context, env []string, _ string, name string, args ...string) (string, string, error) {
	c := fakeCall{name: name, args: args, env: env}
	f.calls = append(f.calls, c)
	return f.fn(ctx, c)
}

func makeTestAccount(t *testing.T) vault.Account {
	t.Helper()
	dir := t.TempDir()
	tok := filepath.Join(dir, "token.json")
	if err := os.WriteFile(tok, []byte(`{"access_token":"test"}`), 0o600); err != nil {
		t.Fatal(err)
	}
	return vault.Account{
		Index:        0,
		Name:         "acc1",
		TokenPath:    tok,
		TokenPresent: true,
	}
}

func TestAccountEnv_DeploysToRealHomeAndClearsKeyringFirst(t *testing.T) {
	realHome := t.TempDir()
	t.Setenv("HOME", realHome)
	acc := makeTestAccount(t)

	var callOrder []string
	runner := &fakeRunner{
		fn: func(_ context.Context, c fakeCall) (string, string, error) {
			callOrder = append(callOrder, c.name)
			// Verify token.json has NOT been written yet when keyring is being cleared.
			dst := filepath.Join(realHome, ".config", "colab-cli", "token.json")
			if _, err := os.Stat(dst); err == nil {
				t.Fatalf("expected keyring clear to happen BEFORE copying token.json")
			}
			return "", "", nil
		},
	}

	client := NewClientWithRunner("colab", "/opt/venv/bin/python", runner)
	env, err := client.AccountEnv(acc)
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}

	if len(callOrder) != 1 || callOrder[0] != "/opt/venv/bin/python" {
		t.Fatalf("expected keyring python call, got %v", callOrder)
	}
	if len(runner.calls[0].args) < 2 || runner.calls[0].args[0] != "-c" ||
		!strings.Contains(runner.calls[0].args[1], "delete_password('google-colab-cli', 'oauth_token')") {
		t.Fatalf("unexpected keyring clear script args: %v", runner.calls[0].args)
	}

	dst := filepath.Join(realHome, ".config", "colab-cli", "token.json")
	data, err := os.ReadFile(dst)
	if err != nil {
		t.Fatalf("expected token.json at %s: %v", dst, err)
	}
	if string(data) != `{"access_token":"test"}` {
		t.Fatalf("unexpected token contents: %q", string(data))
	}

	var hasRealHome, hasColabTokenFile bool
	for _, e := range env {
		if e == "HOME="+realHome {
			hasRealHome = true
		}
		if strings.HasPrefix(e, "COLAB_TOKEN_FILE=") {
			hasColabTokenFile = true
		}
	}
	if !hasRealHome {
		t.Fatalf("expected real HOME=%s in env", realHome)
	}
	if hasColabTokenFile {
		t.Fatalf("COLAB_TOKEN_FILE must not be set in env")
	}
}

func TestProvisionT4_CommandFlags(t *testing.T) {
	t.Setenv("HOME", t.TempDir())
	acc := makeTestAccount(t)
	runner := &fakeRunner{
		fn: func(_ context.Context, c fakeCall) (string, string, error) {
			if c.name == "colab" && len(c.args) > 0 && c.args[0] == "sessions" {
				return "[colab_router_engine] gpu-t4-s-euw4b0-2tj7oqpm0fbp6 | Hardware: T4 | Shape: Standard | Variant: GPU\n", "", nil
			}
			return "created", "", nil
		},
	}
	client := NewClientWithRunner("colab", "/opt/venv/bin/python", runner)

	info, err := client.ProvisionT4(context.Background(), acc, "colab_router_engine", 5*time.Second)
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	wantNew := []string{"new", "--session", "colab_router_engine", "--gpu", "T4"}
	var gotNew []string
	for _, c := range runner.calls {
		if c.name == "colab" && len(c.args) > 0 && c.args[0] == "new" {
			gotNew = c.args
			break
		}
	}
	if !reflect.DeepEqual(gotNew, wantNew) {
		t.Fatalf("colab new args = %v, want %v", gotNew, wantNew)
	}
	if info.Name != "colab_router_engine" || info.Hardware != "T4" || info.Shape != "Standard" || info.Variant != "GPU" || info.Endpoint != "gpu-t4-s-euw4b0-2tj7oqpm0fbp6" {
		t.Fatalf("unexpected parsed SessionInfo: %+v", info)
	}
}

func TestProvisionT4_ServiceUnavailable(t *testing.T) {
	t.Setenv("HOME", t.TempDir())
	acc := makeTestAccount(t)
	runner := &fakeRunner{
		fn: func(_ context.Context, c fakeCall) (string, string, error) {
			if c.name == "colab" {
				return "", "Error: 503 Service Unavailable - no free T4 GPU available", errors.New("exit 1")
			}
			return "", "", nil
		},
	}
	client := NewClientWithRunner("colab", "/opt/venv/bin/python", runner)

	_, err := client.ProvisionT4(context.Background(), acc, "colab_router_engine", 5*time.Second)
	if !errors.Is(err, ErrServiceUnavailable) {
		t.Fatalf("expected ErrServiceUnavailable, got %v", err)
	}
}

func TestProvisionT4_TimeoutAdoptsOrphanedSession(t *testing.T) {
	t.Setenv("HOME", t.TempDir())
	acc := makeTestAccount(t)
	runner := &fakeRunner{
		fn: func(_ context.Context, c fakeCall) (string, string, error) {
			if c.name == "colab" && len(c.args) > 0 && c.args[0] == "new" {
				return "", "request timed out", context.DeadlineExceeded
			}
			if c.name == "colab" && len(c.args) > 0 && c.args[0] == "sessions" {
				return "[colab_router_engine] gpu-t4-s-euw4b0-2tj7oqpm0fbp6 | Hardware: T4 | Shape: Standard | Variant: GPU\n", "", nil
			}
			return "", "", nil
		},
	}
	client := NewClientWithRunner("colab", "/opt/venv/bin/python", runner)

	info, err := client.ProvisionT4(context.Background(), acc, "colab_router_engine", 5*time.Second)
	if err != nil {
		t.Fatalf("expected orphaned session to be adopted, got err: %v", err)
	}
	if info.Name != "colab_router_engine" || info.Hardware != "T4" {
		t.Fatalf("unexpected adopted session: %+v", info)
	}
}

func TestProvisionT4_TooManySessionsStopsAndRetries(t *testing.T) {
	t.Setenv("HOME", t.TempDir())
	acc := makeTestAccount(t)
	newAttempts := 0
	var stopArgs [][]string
	runner := &fakeRunner{
		fn: func(_ context.Context, c fakeCall) (string, string, error) {
			if c.name != "colab" {
				return "", "", nil
			}
			switch c.args[0] {
			case "new":
				newAttempts++
				if newAttempts == 1 {
					return "", "too many active sessions", errors.New("exit 1")
				}
				return "created", "", nil
			case "sessions":
				if len(stopArgs) == 0 {
					return "[notebook] cpu-s-123 | Hardware: CPU | Shape: Standard | Variant: CPU\n[?] gpu-t4-s-old | Hardware: T4 | Shape: Standard | Variant: GPU\n", "", nil
				}
				return "[colab_router_engine] gpu-t4-s-euw4b0-2tj7oqpm0fbp6 | Hardware: T4 | Shape: Standard | Variant: GPU\n", "", nil
			case "stop":
				stopArgs = append(stopArgs, c.args)
				return "stopped", "", nil
			}
			return "", "", nil
		},
	}
	client := NewClientWithRunner("colab", "/opt/venv/bin/python", runner)

	info, err := client.ProvisionT4(context.Background(), acc, "colab_router_engine", 5*time.Second)
	if err != nil {
		t.Fatalf("expected retry after stop to succeed, got %v", err)
	}
	if len(stopArgs) != 2 || newAttempts != 2 {
		t.Fatalf("expected 2 endpoint stops (cpu + gpu) and newAttempts=2, got stopArgs=%v newAttempts=%d", stopArgs, newAttempts)
	}
	if info.Name != "colab_router_engine" {
		t.Fatalf("unexpected session info: %+v", info)
	}
}

func TestReleaseSession_UsesStopWithSessionFlag(t *testing.T) {
	t.Setenv("HOME", t.TempDir())
	acc := makeTestAccount(t)
	runner := &fakeRunner{
		fn: func(_ context.Context, _ fakeCall) (string, string, error) {
			return "stopped", "", nil
		},
	}
	client := NewClientWithRunner("colab", "/opt/venv/bin/python", runner)

	if err := client.ReleaseSession(context.Background(), acc, "colab_router_engine"); err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	want := []string{"stop", "--session", "colab_router_engine"}
	var got []string
	for _, c := range runner.calls {
		if c.name == "colab" {
			got = c.args
		}
	}
	if !reflect.DeepEqual(got, want) {
		t.Fatalf("ReleaseSession args = %v, want %v", got, want)
	}
}

func TestProxyCommand(t *testing.T) {
	c := NewClient("colab", "")
	got := c.ProxyCommand("colab_router_engine")
	want := "colab ssh --proxy-mode -s colab_router_engine --identity /home/zieru/.ssh/id_ed25519 --colab-internal-mode proxy"
	if got != want {
		t.Fatalf("ProxyCommand = %q, want %q", got, want)
	}
}

func TestUploadAndSetup_UsesRootTargetAndIdentityKey(t *testing.T) {
	t.Setenv("HOME", t.TempDir())
	acc := makeTestAccount(t)
	runner := &fakeRunner{
		fn: func(_ context.Context, _ fakeCall) (string, string, error) {
			return "", "", nil
		},
	}
	client := NewClientWithRunner("colab", "/opt/venv/bin/python", runner)
	client.SetSSHKeyPath("/custom/id_ed25519")
	client.SetModelContext(49152)

	spec := SetupSpec{
		ModelName:  "deepseek-r1-distill-qwen-7b-heretic",
		ModelAlias: "auto",
		GGUFURL:    "https://huggingface.co/saidutta69/DeepSeek-R1-Distill-Qwen-7B-heretic/resolve/main/DeepSeek-R1-Distill-Qwen-7B-heretic-Q4_K_M.gguf",
	}
	if err := client.UploadAndSetup(context.Background(), acc, "colab_router_engine", spec, 10*time.Second); err != nil {
		t.Fatalf("unexpected error: %v", err)
	}

	var sshCalls, scpCalls int
	var sawContext, sawAlias, sawGGUF bool
	for _, c := range runner.calls {
		if c.name == "ssh" {
			sshCalls++
			joined := strings.Join(c.args, " ")
			if !strings.Contains(joined, "-i /custom/id_ed25519") {
				t.Fatalf("ssh call missing -i /custom/id_ed25519: %s", joined)
			}
			if !strings.Contains(joined, "root@colab-runtime") {
				t.Fatalf("ssh call missing root@colab-runtime target: %s", joined)
			}
			if strings.Contains(joined, "MODEL_CONTEXT=49152") {
				sawContext = true
			}
			if strings.Contains(joined, `MODEL_ALIAS="auto"`) {
				sawAlias = true
			}
			if strings.Contains(joined, `MODEL_GGUF_URL=`) && strings.Contains(joined, `MMPROJ_GGUF_URL=""`) {
				sawGGUF = true
			}
		}
		if c.name == "scp" {
			scpCalls++
			joined := strings.Join(c.args, " ")
			if !strings.Contains(joined, "-i /custom/id_ed25519") {
				t.Fatalf("scp call missing -i /custom/id_ed25519: %s", joined)
			}
			if !strings.Contains(joined, "root@colab-runtime:/root/.colab-router/") {
				t.Fatalf("scp call missing root@colab-runtime:/root/.colab-router/: %s", joined)
			}
		}
	}
	if sshCalls != 2 || scpCalls != 1 || !sawContext || !sawAlias || !sawGGUF {
		t.Fatalf("expected 2 ssh, 1 scp, context, alias, gguf; got ssh=%d scp=%d ctx=%v alias=%v gguf=%v",
			sshCalls, scpCalls, sawContext, sawAlias, sawGGUF)
	}
}

func TestSwitchModel_DualAliasCommand(t *testing.T) {
	acc := makeTestAccount(t)
	fr := &fakeRunner{
		fn: func(_ context.Context, _ fakeCall) (string, string, error) {
			return "", "", nil
		},
	}
	cli := NewClient("colab", "")
	cli.runner = fr
	cli.SetModelContext(49152)

	err := cli.SwitchModel(
		context.Background(),
		acc,
		"colab_router_engine",
		"/tmp/id_ed25519",
		"qwen3-vl-8b-uncensored",
		"qwen3-vl-8b-uncensored",
		"deepseek-r1-distill-qwen-14b-heretic",
		"https://huggingface.co/example/model.gguf",
		"model.gguf",
		"",
		"",
		49152,
		4_683_073_408,
		time.Minute,
	)
	if err != nil {
		t.Fatalf("SwitchModel failed: %v", err)
	}
	var script string
	for _, c := range fr.calls {
		if c.name == "ssh" {
			script = c.args[len(c.args)-1]
			break
		}
	}
	if script == "" {
		t.Fatalf("expected an ssh call, got %+v", fr.calls)
	}
	if !strings.Contains(script, `PARAMETER num_ctx 49152`) {
		t.Fatalf("missing num_ctx 49152 in script: %s", script)
	}
	if !strings.Contains(script, `ACTUAL_SIZE=`) {
		t.Fatalf("missing download size verification in script: %s", script)
	}
	if !strings.Contains(script, `printf '49152' > /root/.colab-router/active_context`) {
		t.Fatalf("missing active_context write in script: %s", script)
	}
	if !strings.Contains(script, `OLLAMA_FLASH_ATTENTION=1`) || !strings.Contains(script, `OLLAMA_KV_CACHE_TYPE=q8_0`) {
		t.Fatalf("missing Flash Attention / KV cache q8_0 env in script: %s", script)
	}
	if !strings.Contains(script, `ollama ps`) {
		t.Fatalf("missing ollama ps verification in script: %s", script)
	}
	if !strings.Contains(script, `ollama create "qwen3-vl-8b-uncensored" -f /root/.colab-router/Modelfile.switch`) {
		t.Fatalf("missing primary ollama create in script: %s", script)
	}
	if !strings.Contains(script, `ollama cp "qwen3-vl-8b-uncensored" "deepseek-r1-distill-qwen-14b-heretic" || echo "WARN:`) {
		t.Fatalf("missing non-fatal dual alias ollama cp in script: %s", script)
	}
}

func TestEnsureSessionMappingInDir(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "sessions.json")
	if err := os.WriteFile(path, []byte(`{"colab_router_engine": "m-s-usc1c10"}`), 0o600); err != nil {
		t.Fatal(err)
	}
	repaired, err := ensureSessionMappingInDir(dir, "colab_router_engine", "gpu-t4-s-usw1b0-6lqzaum4faat")
	if err != nil {
		t.Fatal(err)
	}
	if !repaired {
		t.Fatalf("expected repaired=true when sessions.json pointed to stale m-s-usc1c10")
	}
	raw, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(string(raw), `"colab_router_engine": "gpu-t4-s-usw1b0-6lqzaum4faat"`) {
		t.Fatalf("unexpected sessions.json content: %s", string(raw))
	}

	// Second call when already matching should report repaired=false.
	repaired2, err := ensureSessionMappingInDir(dir, "colab_router_engine", "gpu-t4-s-usw1b0-6lqzaum4faat")
	if err != nil || repaired2 {
		t.Fatalf("expected repaired=false, err=nil when already matching, got repaired=%v err=%v", repaired2, err)
	}
}


