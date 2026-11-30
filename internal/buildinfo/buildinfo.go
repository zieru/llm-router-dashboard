package buildinfo

import (
	"strings"
	"time"
)

// These variables are populated at build time via -ldflags.
// When built locally without ldflags they remain "unknown".
var (
	Commit    = "unknown"
	BuildTime = "unknown"
)

var wibZone = time.FixedZone("WIB", 7*3600)

// Info describes the running router binary build metadata.
type Info struct {
	Commit       string `json:"commit"`
	BuildTime    string `json:"build_time"`
	BuildTimeWIB string `json:"build_time_wib"`
}

// Current returns the build metadata embedded in the running binary.
func Current() Info {
	commit := shortCommit(Commit)
	rawTime := strings.TrimSpace(BuildTime)
	if rawTime == "" {
		rawTime = "unknown"
	}
	return Info{
		Commit:       commit,
		BuildTime:    rawTime,
		BuildTimeWIB: FormatWIB(rawTime),
	}
}

// FormatWIB parses an RFC3339 timestamp and formats it in WIB (UTC+7, Asia/Jakarta).
// Returns "unknown" if the input is empty, "unknown", or not a valid timestamp.
func FormatWIB(raw string) string {
	s := strings.TrimSpace(raw)
	if s == "" || strings.EqualFold(s, "unknown") {
		return "unknown"
	}
	t, err := time.Parse(time.RFC3339, s)
	if err != nil {
		t, err = time.Parse(time.RFC3339Nano, s)
		if err != nil {
			return "unknown"
		}
	}
	return t.In(wibZone).Format("02 Jan 2006 15:04 WIB")
}

func shortCommit(raw string) string {
	s := strings.TrimSpace(raw)
	if s == "" || strings.EqualFold(s, "unknown") {
		return "unknown"
	}
	if len(s) > 7 {
		return s[:7]
	}
	return s
}
