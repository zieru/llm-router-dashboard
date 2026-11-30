package colab

import (
	"context"
	"errors"
	"os"
	"path/filepath"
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
			if len(c.args) > 0 && c.args[0] == "list" {
				return `[{"name":"colab_router_engine","hardware":"Tesla T4","shape":"standard","variant":"GPU","state":"running"}]`, "", nil
			}
			return "", "", nil
		},
	}
	client := NewClientWithRunner("colab", t.TempDir(), runner)

	info, err := client.ProvisionT4(context.Background(), acc, "colab_router_engine", 5*time.Second)
	if err != nil {
		t.Fatalf("expected orphaned session to be adopted, got err: %v", err)
	}
	if info.Name != "colab_router_engine" || info.Hardware != "Tesla T4" {
		t.Fatalf("unexpected adopted session: %+v", info)
	}
}

func TestProvisionT4_TooManySessionsCleansAndRetries(t *testing.T) {
	acc := makeTestAccount(t)
	newAttempts := 0
	rmCalled := false
	runner := &fakeRunner{
		fn: func(_ context.Context, c fakeCall) (string, string, error) {
			switch c.args[0] {
			case "new":
				newAttempts++
				if newAttempts == 1 {
					return "", "too many active sessions", errors.New("exit 1")
				}
				return "created", "", nil
			case "list":
				if !rmCalled {
					return `[{"name":"old_session","hardware":"CPU","shape":"standard","variant":"CPU","state":"running"}]`, "", nil
				}
				return `[{"name":"colab_router_engine","hardware":"Tesla T4","shape":"standard","variant":"GPU","state":"running"}]`, "", nil
			case "rm":
				rmCalled = true
				return "removed", "", nil
			}
			return "", "", nil
		},
	}
	client := NewClientWithRunner("colab", t.TempDir(), runner)

	info, err := client.ProvisionT4(context.Background(), acc, "colab_router_engine", 5*time.Second)
	if err != nil {
		t.Fatalf("expected retry after rm to succeed, got %v", err)
	}
	if !rmCalled || newAttempts != 2 {
		t.Fatalf("expected rmCalled=true and newAttempts=2, got rmCalled=%v newAttempts=%d", rmCalled, newAttempts)
	}
	if info.Name != "colab_router_engine" {
		t.Fatalf("unexpected session info: %+v", info)
	}
}

func TestProxyCommand(t *testing.T) {
	c := NewClient("colab", t.TempDir())
	got := c.ProxyCommand("colab_router_engine")
	want := "colab ssh --proxy-mode colab_router_engine"
	if got != want {
		t.Fatalf("ProxyCommand = %q, want %q", got, want)
	}
}
