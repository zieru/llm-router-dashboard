package buildinfo

import "testing"

func TestCurrent_DefaultUnknown(t *testing.T) {
	info := Current()
	if info.Commit != "unknown" || info.BuildTime != "unknown" || info.BuildTimeWIB != "unknown" {
		t.Fatalf("expected all unknown by default, got %+v", info)
	}
}

func TestFormatWIB(t *testing.T) {
	if got := FormatWIB("2026-11-30T23:46:00Z"); got != "01 Dec 2026 06:46 WIB" {
		t.Fatalf("expected 01 Dec 2026 06:46 WIB, got %q", got)
	}
	if got := FormatWIB(""); got != "unknown" {
		t.Fatalf("expected unknown for empty string, got %q", got)
	}
	if got := FormatWIB("unknown"); got != "unknown" {
		t.Fatalf("expected unknown for unknown, got %q", got)
	}
	if got := FormatWIB("not-a-timestamp"); got != "unknown" {
		t.Fatalf("expected unknown for invalid timestamp, got %q", got)
	}
}

func TestShortCommit(t *testing.T) {
	if got := shortCommit("98bba2c1234567890abcdef"); got != "98bba2c" {
		t.Fatalf("expected 98bba2c, got %q", got)
	}
	if got := shortCommit(""); got != "unknown" {
		t.Fatalf("expected unknown, got %q", got)
	}
}
