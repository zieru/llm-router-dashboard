package dashboard

import (
	"embed"
	"encoding/json"
	"io"
	"io/fs"
	"log"
	"net/http"
	"strings"
	"time"

	"github.com/zieru/llm-router-dashboard/internal/config"
	"github.com/zieru/llm-router-dashboard/internal/state"
	"github.com/zieru/llm-router-dashboard/internal/vault"
)

//go:embed static/*
var staticFS embed.FS

// GatewayStatus summarizes the public/local gateway health check.
type GatewayStatus struct {
	Online      bool      `json:"online"`
	ActiveModel string    `json:"active_model"`
	EndpointURL string    `json:"endpoint_url"`
	LastChecked time.Time `json:"last_checked"`
	StatusCode  int       `json:"status_code,omitempty"`
	Error       string    `json:"error,omitempty"`
}

// GPUStatus is populated from the Colab gateway's /ps endpoint.
type GPUStatus struct {
	Available   bool   `json:"available"`
	GPUType     string `json:"gpu_type"`
	VRAMUsed    string `json:"vram_used"`
	ModelInVRAM string `json:"model_in_vram"`
	Engine      string `json:"engine"`
	Context     int    `json:"context"`
}

// AccountView combines vault discovery with orchestrator failure state.
type AccountView struct {
	Index        int       `json:"index"`
	Name         string    `json:"name"`
	TokenPresent bool      `json:"token_present"`
	Mode         string    `json:"mode,omitempty"`
	Active       bool      `json:"active"`
	Trying       bool      `json:"trying"`
	Failures     int       `json:"failures"`
	NextRetryAt  time.Time `json:"next_retry_at,omitempty"`
	NextRetryIn  string    `json:"next_retry_in,omitempty"`
	LastError    string    `json:"last_error,omitempty"`
}

// DashboardPayload is returned by GET /api/status.
type DashboardPayload struct {
	Gateway          GatewayStatus `json:"gateway"`
	GPU              GPUStatus     `json:"gpu"`
	State            state.State   `json:"state"`
	Accounts         []AccountView `json:"accounts"`
	ShiftElapsed     string        `json:"shift_elapsed"`
	AutoRotationIn   string        `json:"auto_rotation_in"`
	ShiftProgressPct float64       `json:"shift_progress_pct"`
	ShiftMaxHours    float64       `json:"shift_max_hours"`
	Timestamp        time.Time     `json:"timestamp"`
}

// Server serves the web dashboard and status API.
type Server struct {
	cfg     *config.Config
	store   *state.Store
	logger  *log.Logger
	httpCli *http.Client
	mux     *http.ServeMux
}

// NewServer creates a dashboard HTTP server.
func NewServer(cfg *config.Config, store *state.Store, logger *log.Logger) *Server {
	if logger == nil {
		logger = log.Default()
	}
	s := &Server{
		cfg:     cfg,
		store:   store,
		logger:  logger,
		httpCli: &http.Client{Timeout: 4 * time.Second},
		mux:     http.NewServeMux(),
	}

	sub, _ := fs.Sub(staticFS, "static")
	fileServer := http.FileServer(http.FS(sub))

	s.mux.HandleFunc("/api/status", s.handleStatus)
	s.mux.HandleFunc("/api/trigger", s.proxyToControl)
	s.mux.HandleFunc("/api/shift", s.proxyToControl)
	s.mux.Handle("/", fileServer)
	return s
}

// Handler returns the http.Handler for the dashboard.
func (s *Server) Handler() http.Handler {
	return s.mux
}

func (s *Server) handleStatus(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodGet {
		http.Error(w, "method not allowed", http.StatusMethodNotAllowed)
		return
	}

	st, err := s.store.LoadFromDisk()
	if err != nil {
		st = s.store.Snapshot()
	}

	allAccounts, _, _ := vault.Discover(s.cfg.VaultDir, s.cfg.AccountCount)
	now := time.Now().UTC()

	accountViews := make([]AccountView, 0, len(allAccounts))
	for _, acc := range allAccounts {
		av := AccountView{
			Index:        acc.Index,
			Name:         acc.Name,
			TokenPresent: acc.TokenPresent,
			Mode:         acc.Mode,
			Active:       acc.Name == st.CurrentAccountName && st.SessionName != "",
			Trying:       acc.Name == st.TryingAccountName && st.Stage == state.StageWaitingForGPU,
		}
		if f := st.AccountFailures[acc.Name]; f != nil {
			av.Failures = f.Failures
			av.NextRetryAt = f.NextRetryAt
			av.LastError = f.LastError
			if !f.NextRetryAt.IsZero() && f.NextRetryAt.After(now) {
				rem := f.NextRetryAt.Sub(now).Round(time.Minute)
				if rem < time.Minute {
					rem = time.Minute
				}
				av.NextRetryIn = rem.String()
			}
		}
		accountViews = append(accountViews, av)
	}

	gw := s.probeGateway()
	gpu := s.probeGPU()

	// If public gateway responds online and orchestrator is in stage 3, reflect online in payload.
	if gw.Online && st.Stage == state.StageLoadingVRAMTunnel {
		st.Stage = state.StageOnline
		st.Status = "online"
	}

	elapsedStr, remStr, pct := computeShiftTiming(st.ShiftStart, s.cfg.ShiftDuration(), now)

	payload := DashboardPayload{
		Gateway:          gw,
		GPU:              gpu,
		State:            st,
		Accounts:         accountViews,
		ShiftElapsed:     elapsedStr,
		AutoRotationIn:   remStr,
		ShiftProgressPct: pct,
		ShiftMaxHours:    s.cfg.ShiftMaxHours,
		Timestamp:        now,
	}

	w.Header().Set("Content-Type", "application/json")
	_ = json.NewEncoder(w).Encode(payload)
}

func (s *Server) probeGateway() GatewayStatus {
	now := time.Now().UTC()
	endpoint := s.cfg.PublicEndpointURL
	if endpoint == "" {
		endpoint = s.cfg.LocalTunnelBaseURL() + "/v1"
	}
	modelsURL := strings.TrimRight(endpoint, "/") + "/models"

	gw := GatewayStatus{
		EndpointURL: endpoint,
		ActiveModel: s.cfg.ModelName,
		LastChecked: now,
	}

	req, err := http.NewRequest(http.MethodGet, modelsURL, nil)
	if err != nil {
		gw.Error = err.Error()
		return gw
	}
	if s.cfg.APIKey != "" {
		req.Header.Set("Authorization", "Bearer "+s.cfg.APIKey)
	}

	resp, err := s.httpCli.Do(req)
	if err != nil {
		// Fallback check on local tunnel if public URL is unreachable from inside VPS.
		localReq, lErr := http.NewRequest(http.MethodGet, s.cfg.LocalTunnelBaseURL()+"/v1/models", nil)
		if lErr == nil {
			if lResp, lDoErr := s.httpCli.Do(localReq); lDoErr == nil {
				defer lResp.Body.Close()
				gw.StatusCode = lResp.StatusCode
				gw.Online = lResp.StatusCode == http.StatusOK
				if gw.Online {
					gw.ActiveModel = parseActiveModel(lResp.Body, gw.ActiveModel)
					return gw
				}
			}
		}
		gw.Error = err.Error()
		return gw
	}
	defer resp.Body.Close()

	gw.StatusCode = resp.StatusCode
	gw.Online = resp.StatusCode == http.StatusOK
	if gw.Online {
		gw.ActiveModel = parseActiveModel(resp.Body, gw.ActiveModel)
	}
	return gw
}

func (s *Server) probeGPU() GPUStatus {
	gpu := GPUStatus{
		GPUType:     "Tesla T4",
		VRAMUsed:    "N/A",
		ModelInVRAM: "None",
		Engine:      "Ollama",
		Context:     32768,
	}

	req, err := http.NewRequest(http.MethodGet, s.cfg.LocalTunnelBaseURL()+"/ps", nil)
	if err != nil {
		return gpu
	}
	resp, err := s.httpCli.Do(req)
	if err != nil {
		return gpu
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		return gpu
	}

	var parsed struct {
		GPUType     string `json:"gpu_type"`
		VRAMUsed    string `json:"vram_used"`
		ModelInVRAM string `json:"model_in_vram"`
		Engine      string `json:"engine"`
		Context     int    `json:"context"`
	}
	if err := json.NewDecoder(resp.Body).Decode(&parsed); err != nil {
		return gpu
	}
	gpu.Available = true
	if parsed.GPUType != "" {
		gpu.GPUType = parsed.GPUType
	}
	if parsed.VRAMUsed != "" {
		gpu.VRAMUsed = parsed.VRAMUsed
	}
	if parsed.ModelInVRAM != "" {
		gpu.ModelInVRAM = parsed.ModelInVRAM
	}
	if parsed.Engine != "" {
		gpu.Engine = parsed.Engine
	}
	if parsed.Context > 0 {
		gpu.Context = parsed.Context
	}
	return gpu
}

func (s *Server) proxyToControl(w http.ResponseWriter, r *http.Request) {
	targetURL := "http://" + s.cfg.ControlAPIAddr + r.URL.Path
	req, err := http.NewRequestWithContext(r.Context(), r.Method, targetURL, r.Body)
	if err != nil {
		http.Error(w, err.Error(), http.StatusInternalServerError)
		return
	}
	if auth := r.Header.Get("Authorization"); auth != "" {
		req.Header.Set("Authorization", auth)
	}
	if ct := r.Header.Get("Content-Type"); ct != "" {
		req.Header.Set("Content-Type", ct)
	}

	cli := &http.Client{Timeout: 10 * time.Minute}
	resp, err := cli.Do(req)
	if err != nil {
		w.Header().Set("Content-Type", "application/json")
		w.WriteHeader(http.StatusBadGateway)
		_ = json.NewEncoder(w).Encode(map[string]string{"error": "control API unreachable: " + err.Error()})
		return
	}
	defer resp.Body.Close()

	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(resp.StatusCode)
	_, _ = io.Copy(w, resp.Body)
}

func parseActiveModel(r io.Reader, fallback string) string {
	var data struct {
		Data []struct {
			ID string `json:"id"`
		} `json:"data"`
	}
	if err := json.NewDecoder(r).Decode(&data); err == nil && len(data.Data) > 0 && data.Data[0].ID != "" {
		return data.Data[0].ID
	}
	return fallback
}

func computeShiftTiming(start time.Time, maxDur time.Duration, now time.Time) (elapsedStr, remStr string, pct float64) {
	if start.IsZero() || maxDur <= 0 {
		return "0h 0m", formatHM(maxDur), 0
	}
	elapsed := now.Sub(start)
	if elapsed < 0 {
		elapsed = 0
	}
	rem := maxDur - elapsed
	if rem < 0 {
		rem = 0
	}
	pct = (float64(elapsed) / float64(maxDur)) * 100
	if pct > 100 {
		pct = 100
	}
	return formatHM(elapsed), formatHM(rem), pct
}

func formatHM(d time.Duration) string {
	if d <= 0 {
		return "0h 0m"
	}
	h := int(d.Hours())
	m := int(d.Minutes()) % 60
	return strings.TrimSpace(
		strings.Join([]string{
			itoa(h) + "h",
			itoa(m) + "m",
		}, " "),
	)
}

func itoa(n int) string {
	if n == 0 {
		return "0"
	}
	var buf [20]byte
	i := len(buf)
	for n > 0 {
		i--
		buf[i] = byte('0' + n%10)
		n /= 10
	}
	return string(buf[i:])
}
