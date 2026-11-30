package colab

import (
	"context"
	"errors"
	"os"
	"path/filepath"
	"reflect"
	"testing"
	"time"

	"github.com/zieru/llm-router-dashboard/internal/vault"
)

type fakeCall struct {
	name string
	args []string
}

type fakeRunner struct {
	calls []fakeCall
	fn    func(ctx context.Context, call fakeCall) (string, string, error)
}

func (f *fakeRunner) Run(ctx context.Context, _ []string, _ string, name string, args ...string) (string, string, error) {
	c := fakeCall{name: name, args: args}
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

func TestProvisionT4_CommandFlags(t *testing.T) {
	acc := makeTestAccount(t)
	runner := &fakeRunner{
		fn: func(_ context.Context, c fakeCall) (string, string, error) {
			if len(c.args) > 0 && c.args[0] == "sessions" {
				return "[colab_router_engine] gpu-t4-s-euw4b0-2tj7oqpm0fbp6 | Hardware: T4 | Shape: Standard | Variant: GPU\n", "", nil
			}
			return "created", "", nil
		},
	}
	client := NewClientWithRunner("colab", t.TempDir(), runner)

	info, err := client.ProvisionT4(context.Background(), acc, "colab_router_engine", 5*time.Second)
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	wantNew := []string{"new", "--session", "colab_router_engine", "--gpu", "T4"}
	if !reflect.DeepEqual(runner.calls[0].args, wantNew) {
		t.Fatalf("colab new args = %v, want %v", runner.calls[0].args, wantNew)
	}
	if info.Name != "colab_router_engine" || info.Hardware != "T4" || info.Shape != "Standard" || info.Variant != "GPU" || info.Endpoint != "gpu-t4-s-euw4b0-2tj7oqpm0fbp6" {
		t.Fatalf("unexpected parsed SessionInfo: %+v", info)
	}
}

func TestProvisionT4_ServiceUnavailable(t *testing.T) {
	acc := makeTestAccount(t)
	runner := &fakeRunner{
		fn: func(_ context.Context, _ fakeCall) (string, string, error) {
			return "", "Error: 503 Service Unavailable - no free T4 GPU available", errors.New("exit 1")
		},
	}
	client := NewClientWithRunner("colab", t.TempDir(), runner)

	_, err := client.ProvisionT4(context.Background(), acc, "colab_router_engine", 5*time.Second)
	if !errors.Is(err, ErrServiceUnavailable) {
		t.Fatalf("expected ErrServiceUnavailable, got %v", err)
	}
}

func TestProvisionT4_TimeoutAdoptsOrphanedSession(t *testing.T) {
	acc := makeTestAccount(t)
	runner := &fakeRunner{
		fn: func(_ context.Context, c fakeCall) (string, string, error) {
			if len(c.args) > 0 && c.args[0] == "new" {
				return "", "request timed out", context.DeadlineExceeded
			}
			if len(c.args) > 0 && c.args[0] == "sessions" {
				return "[colab_router_engine] gpu-t4-s-euw4b0-2tj7oqpm0fbp6 | Hardware: T4 | Shape: Standard | Variant: GPU\n", "", nil
			}
			return "", "", nil
		},
	}
	client := NewClientWithRunner("colab", t.TempDir(), runner)

	info, err := client.ProvisionT4(context.Background(), acc, "colab_router_engine", 5*time.Second)
	if err != nil {
		t.Fatalf("expected orphaned session to be adopted, got err: %v", err)
	}
	if info.Name != "colab_router_engine" || info.Hardware != "T4" {
		t.Fatalf("unexpected adopted session: %+v", info)
	}
}

func TestProvisionT4_TooManySessionsStopsAndRetries(t *testing.T) {
	acc := makeTestAccount(t)
	newAttempts := 0
	var stopArgs []string
	runner := &fakeRunner{
		fn: func(_ context.Context, c fakeCall) (string, string, error) {
			switch c.args[0] {
			case "new":
				newAttempts++
				if newAttempts == 1 {
					return "", "too many active sessions", errors.New("exit 1")
				}
				return "created", "", nil
			case "sessions":
				if len(stopArgs) == 0 {
					return "[old_session] cpu-s-123 | Hardware: CPU | Shape: Standard | Variant: CPU\n", "", nil
				}
				return "[colab_router_engine] gpu-t4-s-euw4b0-2tj7oqpm0fbp6 | Hardware: T4 | Shape: Standard | Variant: GPU\n", "", nil
			case "stop":
				stopArgs = c.args
				return "stopped", "", nil
			}
			return "", "", nil
		},
	}
	client := NewClientWithRunner("colab", t.TempDir(), runner)

	info, err := client.ProvisionT4(context.Background(), acc, "colab_router_engine", 5*time.Second)
	if err != nil {
		t.Fatalf("expected retry after stop to succeed, got %v", err)
	}
	wantStop := []string{"stop", "--session", "old_session"}
	if !reflect.DeepEqual(stopArgs, wantStop) || newAttempts != 2 {
		t.Fatalf("expected stopArgs=%v and newAttempts=2, got stopArgs=%v newAttempts=%d", wantStop, stopArgs, newAttempts)
	}
	if info.Name != "colab_router_engine" {
		t.Fatalf("unexpected session info: %+v", info)
	}
}

func TestReleaseSession_UsesStopWithSessionFlag(t *testing.T) {
	acc := makeTestAccount(t)
	runner := &fakeRunner{
		fn: func(_ context.Context, _ fakeCall) (string, string, error) {
			return "stopped", "", nil
		},
	}
	client := NewClientWithRunner("colab", t.TempDir(), runner)

	if err := client.ReleaseSession(context.Background(), acc, "colab_router_engine"); err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	want := []string{"stop", "--session", "colab_router_engine"}
	if len(runner.calls) != 1 || !reflect.DeepEqual(runner.calls[0].args, want) {
		t.Fatalf("ReleaseSession args = %v, want %v", runner.calls[0].args, want)
	}
}

func TestProxyCommand(t *testing.T) {
	c := NewClient("colab", t.TempDir())
	got := c.ProxyCommand("colab_router_engine")
	want := "colab ssh --proxy-mode -s colab_router_engine --identity /home/zieru/.ssh/id_ed25519 --colab-internal-mode proxy"
	if got != want {
		t.Fatalf("ProxyCommand = %q, want %q", got, want)
	}
}
