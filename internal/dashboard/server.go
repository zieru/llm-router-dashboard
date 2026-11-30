package dashboard

import (
	"crypto/subtle"
	"embed"
	"encoding/json"
	"fmt"
	"io"
	"io/fs"
	"log"
	"net/http"
	"path/filepath"
	"strings"
	"time"

	"github.com/zieru/llm-router-dashboard/internal/buildinfo"
	"github.com/zieru/llm-router-dashboard/internal/config"
	"github.com/zieru/llm-router-dashboard/internal/models"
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
	Available      bool   `json:"available"`
	GPUType        string `json:"gpu_type"`
	VRAMUsed       string `json:"vram_used"`
	ModelInVRAM    string `json:"model_in_vram"`
	Processor      string `json:"processor,omitempty"`
	GPUPercent     int    `json:"gpu_percent,omitempty"`
	OffloadWarning string `json:"offload_warning,omitempty"`
	Engine         string `json:"engine"`
	Context        int    `json:"context"`
}

// AccountView combines vault discovery with orchestrator failure state.
type AccountView struct {
	Index        int       `json:"index"`
	Name         string    `json:"name"`
	Email        string    `json:"email,omitempty"`
	TokenPresent bool      `json:"token_present"`
	Mode         string    `json:"mode,omitempty"`
	Active       bool      `json:"active"`
	Trying       bool      `json:"trying"`
	Failures     int       `json:"failures"`
	NextRetryAt  time.Time `json:"next_retry_at,omitempty"`
	NextRetryIn  string    `json:"next_retry_in,omitempty"`
	LastError    string    `json:"last_error,omitempty"`
}

// DailyUsage holds token counts for a single UTC day.
type DailyUsage struct {
	In  int64 `json:"in"`
	Out int64 `json:"out"`
}

// UsageStatus holds accumulated input/output token counts from the Colab gateway.
type UsageStatus struct {
	Available bool                  `json:"available"`
	TotalIn   int64                 `json:"total_in"`
	TotalOut  int64                 `json:"total_out"`
	TodayIn   int64                 `json:"today_in"`
	TodayOut  int64                 `json:"today_out"`
	Daily     map[string]DailyUsage `json:"daily,omitempty"`
}

// DashboardPayload is returned by GET /api/status.
type DashboardPayload struct {
	Gateway          GatewayStatus `json:"gateway"`
	GPU              GPUStatus     `json:"gpu"`
	Usage            UsageStatus   `json:"usage"`
	State            state.State   `json:"state"`
	Accounts         []AccountView `json:"accounts"`
	ShiftElapsed     string        `json:"shift_elapsed"`
	AutoRotationIn   string        `json:"auto_rotation_in"`
	ShiftProgressPct  float64       `json:"shift_progress_pct"`
	ShiftMaxHours     float64       `json:"shift_max_hours"`
	ModelAlias        string         `json:"model_alias"`
	AutoUpdateEnabled bool           `json:"auto_update_enabled"`
	BuildInfo         buildinfo.Info `json:"build_info"`
	Timestamp         time.Time      `json:"timestamp"`
}

// Server serves the web dashboard and status API.
type Server struct {
	cfg      *config.Config
	store    *state.Store
	modelMgr *models.Manager
	logger   *log.Logger
	httpCli  *http.Client
	mux      *http.ServeMux
}

// NewServer creates a dashboard HTTP server.
func NewServer(cfg *config.Config, store *state.Store, logger *log.Logger) *Server {
	if logger == nil {
		logger = log.Default()
	}
	cachePath := "models_cache.json"
	if cfg.StateFile != "" {
		cachePath = filepath.Join(filepath.Dir(cfg.StateFile), "models_cache.json")
	}
	s := &Server{
		cfg:      cfg,
		store:    store,
		modelMgr: models.NewManager(cachePath),
		logger:   logger,
		httpCli:  &http.Client{Timeout: 4 * time.Second},
		mux:      http.NewServeMux(),
	}

	sub, _ := fs.Sub(staticFS, "static")
	fileServer := http.FileServer(http.FS(sub))

	s.mux.HandleFunc("/api/status", s.handleStatus)
	s.mux.HandleFunc("/api/version", s.handleVersion)
	s.mux.HandleFunc("/api/trigger", s.proxyToControl)
	s.mux.HandleFunc("/api/shift", s.proxyToControl)
	s.mux.HandleFunc("/api/router/stop", s.proxyToControl)
	s.mux.HandleFunc("/api/router/start", s.proxyToControl)
	s.mux.HandleFunc("/api/logs", s.proxyToControl)
	s.mux.HandleFunc("/api/vm-stats", s.proxyToControl)
	s.mux.HandleFunc("/api/update", s.proxyToControl)
	s.mux.HandleFunc("/api/update/status", s.proxyToControl)
	s.mux.HandleFunc("/api/auto-update", s.proxyToControl)
	s.mux.HandleFunc("/api/models/catalog", s.handleModelsCatalog)
	s.mux.HandleFunc("/api/models/refresh", s.handleModelsRefresh)
	s.mux.HandleFunc("/api/models/switch", s.proxyToControl)
	s.mux.HandleFunc("/api/models/favourite", s.proxyToControl)
	s.mux.HandleFunc("/api/accounts/oauth-url", s.proxyToControl)
	s.mux.HandleFunc("/api/accounts/add", s.proxyToControl)
	s.mux.HandleFunc("/favicon.ico", s.handleFavicon)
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

	allAccounts, _, _ := vault.Discover(s.cfg.VaultDir, 0)
	now := time.Now().UTC()
	authorized := s.isAuthorized(r)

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
		if authorized {
			email := vault.ResolveEmail(r.Context(), acc, "")
			if email == "" {
				email = "-"
			}
			av.Email = email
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
	if st.ActiveModel != "" {
		gw.ActiveModel = st.ActiveModel
	}
	gpu := s.probeGPU()
	usage := s.probeUsage(now)

	// If public gateway responds online and orchestrator is in stage 3, reflect online in payload.
	if gw.Online && st.Stage == state.StageLoadingVRAMTunnel {
		st.Stage = state.StageOnline
		st.Status = "online"
	}

	elapsedStr, remStr, pct := computeShiftTiming(st.ShiftStart, s.cfg.ShiftDuration(), now)

	payload := DashboardPayload{
		Gateway:           gw,
		GPU:               gpu,
		Usage:             usage,
		State:             st,
		Accounts:          accountViews,
		ShiftElapsed:      elapsedStr,
		AutoRotationIn:    remStr,
		ShiftProgressPct:  pct,
		ShiftMaxHours:     s.cfg.ShiftMaxHours,
		ModelAlias:        s.cfg.ModelName,
		AutoUpdateEnabled: st.IsAutoUpdateEnabled(s.cfg.AutoUpdate),
		BuildInfo:         buildinfo.Current(),
		Timestamp:         now,
	}

	w.Header().Set("Content-Type", "application/json")
	_ = json.NewEncoder(w).Encode(payload)
}

func (s *Server) handleVersion(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodGet {
		http.Error(w, "method not allowed", http.StatusMethodNotAllowed)
		return
	}
	w.Header().Set("Content-Type", "application/json")
	_ = json.NewEncoder(w).Encode(buildinfo.Current())
}

func (s *Server) handleFavicon(w http.ResponseWriter, r *http.Request) {
	w.Header().Set("Content-Type", "image/svg+xml")
	w.Header().Set("Cache-Control", "public, max-age=86400")
	_, _ = w.Write([]byte(`<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 64 64"><rect width="64" height="64" rx="14" fill="#0b0f17"/><circle cx="32" cy="32" r="18" fill="none" stroke="#38bdf8" stroke-width="6"/><circle cx="32" cy="32" r="6" fill="#22c55e"/></svg>`))
}

func (s *Server) pruneGhostFavourites(cat models.Catalog) []string {
	st, err := s.store.LoadFromDisk()
	if err != nil {
		st = s.store.Snapshot()
	}
	if len(st.FavouriteModels) == 0 {
		return []string{}
	}
	validIDs := make(map[string]bool, len(cat.Models))
	for _, m := range cat.Models {
		validIDs[m.ID] = true
	}
	cleaned := make([]string, 0, len(st.FavouriteModels))
	changed := false
	for _, id := range st.FavouriteModels {
		if validIDs[id] {
			cleaned = append(cleaned, id)
		} else {
			changed = true
		}
	}
	if changed {
		_ = s.store.Update(func(cur *state.State) {
			cur.FavouriteModels = cleaned
		})
	}
	return cleaned
}

func (s *Server) handleModelsCatalog(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodGet {
		http.Error(w, "method not allowed", http.StatusMethodNotAllowed)
		return
	}
	cat, err := s.modelMgr.GetCatalog(r.Context(), false)
	favs := s.pruneGhostFavourites(cat)
	w.Header().Set("Content-Type", "application/json")
	resp := map[string]any{
		"fetched_at": cat.FetchedAt,
		"models":     cat.Models,
		"favourites": favs,
	}
	if err != nil {
		resp["warning"] = err.Error()
	}
	_ = json.NewEncoder(w).Encode(resp)
}

func (s *Server) handleModelsRefresh(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodPost {
		http.Error(w, "method not allowed", http.StatusMethodNotAllowed)
		return
	}
	cat, err := s.modelMgr.GetCatalog(r.Context(), true)
	w.Header().Set("Content-Type", "application/json")
	if err != nil && len(cat.Models) == 0 {
		w.WriteHeader(http.StatusBadGateway)
		_ = json.NewEncoder(w).Encode(map[string]string{"error": err.Error()})
		return
	}
	favs := s.pruneGhostFavourites(cat)
	resp := map[string]any{
		"ok":         true,
		"fetched_at": cat.FetchedAt,
		"models":     cat.Models,
		"favourites": favs,
	}
	if err != nil {
		resp["warning"] = err.Error()
	}
	_ = json.NewEncoder(w).Encode(resp)
}

func (s *Server) probeUsage(now time.Time) UsageStatus {
	u := UsageStatus{Daily: map[string]DailyUsage{}}
	req, err := http.NewRequest(http.MethodGet, s.cfg.LocalTunnelBaseURL()+"/usage", nil)
	if err != nil {
		return u
	}
	resp, err := s.httpCli.Do(req)
	if err != nil {
		return u
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		return u
	}
	var parsed struct {
		TotalIn  int64                 `json:"total_in"`
		TotalOut int64                 `json:"total_out"`
		Daily    map[string]DailyUsage `json:"daily"`
	}
	if err := json.NewDecoder(resp.Body).Decode(&parsed); err != nil {
		return u
	}
	u.Available = true
	u.TotalIn = parsed.TotalIn
	u.TotalOut = parsed.TotalOut
	if parsed.Daily != nil {
		u.Daily = parsed.Daily
	}
	todayKey := now.Format("2006-01-02")
	if d, ok := u.Daily[todayKey]; ok {
		u.TodayIn = d.In
		u.TodayOut = d.Out
	}
	return u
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
		GPUType        string `json:"gpu_type"`
		VRAMUsed       string `json:"vram_used"`
		ModelInVRAM    string `json:"model_in_vram"`
		Processor      string `json:"processor"`
		GPUPercent     int    `json:"gpu_percent"`
		OffloadWarning string `json:"offload_warning"`
		Engine         string `json:"engine"`
		Context        int    `json:"context"`
		Models         []struct {
			Size     int64 `json:"size"`
			SizeVRAM int64 `json:"size_vram"`
		} `json:"models"`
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
	if parsed.Processor != "" {
		gpu.Processor = parsed.Processor
		gpu.GPUPercent = parsed.GPUPercent
		gpu.OffloadWarning = parsed.OffloadWarning
	} else if len(parsed.Models) > 0 && parsed.Models[0].Size > 0 {
		pct := int((parsed.Models[0].SizeVRAM*100 + parsed.Models[0].Size/2) / parsed.Models[0].Size)
		if pct > 100 {
			pct = 100
		}
		if pct < 0 {
			pct = 0
		}
		gpu.GPUPercent = pct
		if pct == 100 {
			gpu.Processor = "100% GPU"
		} else if pct == 0 {
			gpu.Processor = "100% CPU"
			gpu.OffloadWarning = "WARNING: Model berjalan 100% CPU (tidak di GPU) — kecepatan sangat lambat!"
		} else {
			gpu.Processor = fmt.Sprintf("%d%%/%d%% CPU/GPU", 100-pct, pct)
			gpu.OffloadWarning = fmt.Sprintf("WARNING: Model tidak 100%% GPU (%s) — layer jatuh ke CPU, kecepatan turun drastis!", gpu.Processor)
		}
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

func (s *Server) isAuthorized(r *http.Request) bool {
	if s.cfg.APIKey == "" {
		return false
	}
	auth := r.Header.Get("Authorization")
	if !strings.HasPrefix(auth, "Bearer ") {
		return false
	}
	token := strings.TrimPrefix(auth, "Bearer ")
	return subtle.ConstantTimeCompare([]byte(token), []byte(s.cfg.APIKey)) == 1
}
