package control

import (
	"context"
	"crypto/subtle"
	"encoding/json"
	"errors"
	"io"
	"log"
	"net/http"
	"os"
	"strconv"
	"strings"
	"sync"
	"time"

	"github.com/zieru/llm-router-dashboard/internal/accounts"
	"github.com/zieru/llm-router-dashboard/internal/models"
	"github.com/zieru/llm-router-dashboard/internal/orchestrator"
	"github.com/zieru/llm-router-dashboard/internal/state"
	"github.com/zieru/llm-router-dashboard/internal/updater"
)

// Controller defines the orchestrator actions exposed by the Control API.
type Controller interface {
	TriggerClaim() bool
	ManualShift(ctx context.Context, accountIndex int) error
	SwitchModel(ctx context.Context, opt models.ModelOption) error
	StopRouter(ctx context.Context) error
	StartRouter() bool
}

// Server serves the authenticated Control API on 127.0.0.1:18081.
type Server struct {
	apiKey          string
	store           *state.Store
	controller      Controller
	modelMgr        *models.Manager
	accountMgr      *accounts.Manager
	updater         *updater.Updater
	onUpdateRestart func(exePath, bakPath string)
	logPath         string
	tunnelBaseURL   string
	logger          *log.Logger
	mux             *http.ServeMux

	updateMu       sync.Mutex
	cachedCheck    updater.CheckResult
	cachedCheckAt  time.Time
}

// NewServer creates a Control API HTTP handler.
func NewServer(apiKey string, store *state.Store, controller Controller, logger *log.Logger) *Server {
	if logger == nil {
		logger = log.Default()
	}
	s := &Server{
		apiKey:        apiKey,
		store:         store,
		controller:    controller,
		updater:       updater.New(),
		logPath:       "orchestrator.log",
		tunnelBaseURL: "http://127.0.0.1:18000",
		logger:        logger,
		mux:           http.NewServeMux(),
	}
	s.mux.HandleFunc("/api/health", s.withAuth(s.handleHealth))
	s.mux.HandleFunc("/api/trigger", s.withAuth(s.handleTrigger))
	s.mux.HandleFunc("/api/shift", s.withAuth(s.handleShift))
	s.mux.HandleFunc("/api/router/stop", s.withAuth(s.handleRouterStop))
	s.mux.HandleFunc("/api/router/start", s.withAuth(s.handleRouterStart))
	s.mux.HandleFunc("/api/logs", s.withAuth(s.handleLogs))
	s.mux.HandleFunc("/api/vm-stats", s.withAuth(s.handleVMStats))
	s.mux.HandleFunc("/api/update", s.withAuth(s.handleUpdate))
	s.mux.HandleFunc("/api/update/status", s.withAuth(s.handleUpdateStatus))
	s.mux.HandleFunc("/api/auto-update", s.withAuth(s.handleAutoUpdate))
	s.mux.HandleFunc("/api/models/switch", s.withAuth(s.handleModelSwitch))
	s.mux.HandleFunc("/api/models/favourite", s.withAuth(s.handleModelFavourite))
	s.mux.HandleFunc("/api/accounts/oauth-url", s.withAuth(s.handleOAuthURL))
	s.mux.HandleFunc("/api/accounts/add", s.withAuth(s.handleAddAccount))
	return s
}

// SetModelManager attaches the Hugging Face model catalog manager.
func (s *Server) SetModelManager(m *models.Manager) {
	s.modelMgr = m
}

// SetAccountManager attaches the Colab OAuth account manager.
func (s *Server) SetAccountManager(a *accounts.Manager) {
	s.accountMgr = a
}

// SetLogPath sets the orchestrator log file path served by GET /api/logs.
func (s *Server) SetLogPath(path string) {
	if path != "" {
		s.logPath = path
	}
}

// SetUpdater overrides the updater (used in tests).
func (s *Server) SetUpdater(u *updater.Updater) {
	if u != nil {
		s.updater = u
	}
}

// SetOnUpdateRestart sets the callback invoked after a new binary is installed.
func (s *Server) SetOnUpdateRestart(fn func(exePath, bakPath string)) {
	s.onUpdateRestart = fn
}

// SetTunnelBaseURL sets the local tunnel URL for /api/vm-stats.
func (s *Server) SetTunnelBaseURL(url string) {
	if url != "" {
		s.tunnelBaseURL = strings.TrimRight(url, "/")
	}
}

// Handler returns the http.Handler for the Control API.
func (s *Server) Handler() http.Handler {
	return s.mux
}

func (s *Server) withAuth(next http.HandlerFunc) http.HandlerFunc {
	return func(w http.ResponseWriter, r *http.Request) {
		if s.apiKey == "" {
			writeJSON(w, http.StatusServiceUnavailable, map[string]string{"error": "GDQ_API_KEY is not configured"})
			return
		}
		auth := r.Header.Get("Authorization")
		if !strings.HasPrefix(auth, "Bearer ") {
			writeJSON(w, http.StatusUnauthorized, map[string]string{"error": "missing Bearer token"})
			return
		}
		token := strings.TrimPrefix(auth, "Bearer ")
		if subtle.ConstantTimeCompare([]byte(token), []byte(s.apiKey)) != 1 {
			writeJSON(w, http.StatusUnauthorized, map[string]string{"error": "invalid API key"})
			return
		}
		next(w, r)
	}
}

func (s *Server) handleHealth(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodGet {
		writeJSON(w, http.StatusMethodNotAllowed, map[string]string{"error": "method not allowed"})
		return
	}
	st := s.store.Snapshot()
	writeJSON(w, http.StatusOK, map[string]any{
		"ok":    true,
		"state": st,
	})
}

func (s *Server) handleTrigger(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodPost {
		writeJSON(w, http.StatusMethodNotAllowed, map[string]string{"error": "method not allowed"})
		return
	}
	triggered := s.controller.TriggerClaim()
	if !triggered {
		writeJSON(w, http.StatusOK, map[string]any{
			"ok":        true,
			"triggered": false,
			"message":   "Healthy GPU session already active; did not interrupt",
		})
		return
	}
	writeJSON(w, http.StatusOK, map[string]any{
		"ok":        true,
		"triggered": true,
		"message":   "GPU claim triggered immediately",
	})
}

func (s *Server) handleShift(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodPost {
		writeJSON(w, http.StatusMethodNotAllowed, map[string]string{"error": "method not allowed"})
		return
	}
	var req struct {
		AccountIndex *int `json:"account_index"`
	}
	if err := json.NewDecoder(r.Body).Decode(&req); err != nil || req.AccountIndex == nil {
		writeJSON(w, http.StatusBadRequest, map[string]string{"error": "account_index is required"})
		return
	}

	if err := s.controller.ManualShift(r.Context(), *req.AccountIndex); err != nil {
		code := http.StatusInternalServerError
		if errors.Is(err, orchestrator.ErrShiftExpired) {
			code = http.StatusRequestTimeout
		} else if errors.Is(err, orchestrator.ErrSessionHealthy) {
			code = http.StatusConflict
		}
		writeJSON(w, code, map[string]string{"error": err.Error()})
		return
	}
	writeJSON(w, http.StatusOK, map[string]any{
		"ok":            true,
		"account_index": *req.AccountIndex,
		"message":       "Manual shift completed",
	})
}

func (s *Server) handleModelSwitch(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodPost {
		writeJSON(w, http.StatusMethodNotAllowed, map[string]string{"error": "method not allowed"})
		return
	}
	if s.modelMgr == nil {
		writeJSON(w, http.StatusServiceUnavailable, map[string]string{"error": "model manager not configured"})
		return
	}
	var req struct {
		ModelID string `json:"model_id"`
	}
	if err := json.NewDecoder(r.Body).Decode(&req); err != nil || strings.TrimSpace(req.ModelID) == "" {
		writeJSON(w, http.StatusBadRequest, map[string]string{"error": "model_id is required"})
		return
	}
	opt, ok := s.modelMgr.FindByID(r.Context(), strings.TrimSpace(req.ModelID))
	if !ok {
		writeJSON(w, http.StatusNotFound, map[string]string{"error": "model not found in catalog"})
		return
	}
	if !opt.FitsT4 {
		writeJSON(w, http.StatusBadRequest, map[string]string{"error": "model does not fit Tesla T4 VRAM (15 GB)"})
		return
	}
	st := s.store.Snapshot()
	if st.Switching {
		writeJSON(w, http.StatusConflict, map[string]string{"error": "a model switch is already in progress"})
		return
	}
	if st.SessionName == "" || st.Stage != state.StageOnline {
		writeJSON(w, http.StatusConflict, map[string]string{"error": "tidak ada sesi aktif Stage 4 Online untuk ganti model"})
		return
	}

	go func(option models.ModelOption) {
		if err := s.controller.SwitchModel(context.Background(), option); err != nil {
			s.logger.Printf("[control] async SwitchModel failed: %v", err)
		}
	}(opt)

	writeJSON(w, http.StatusAccepted, map[string]any{
		"ok":      true,
		"model":   opt.Name,
		"message": "Model switch started; endpoint may be briefly unavailable while downloading and loading VRAM",
	})
}

func (s *Server) handleModelFavourite(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodPost {
		writeJSON(w, http.StatusMethodNotAllowed, map[string]string{"error": "method not allowed"})
		return
	}
	var req struct {
		ModelID   string `json:"model_id"`
		Favourite bool   `json:"favourite"`
	}
	if err := json.NewDecoder(r.Body).Decode(&req); err != nil || strings.TrimSpace(req.ModelID) == "" {
		writeJSON(w, http.StatusBadRequest, map[string]string{"error": "model_id is required"})
		return
	}
	modelID := strings.TrimSpace(req.ModelID)
	if req.Favourite && s.modelMgr != nil {
		if _, ok := s.modelMgr.FindByID(r.Context(), modelID); !ok {
			writeJSON(w, http.StatusNotFound, map[string]string{"error": "model not found in catalog"})
			return
		}
	}

	var updated []string
	if err := s.store.Update(func(cur *state.State) {
		var next []string
		found := false
		for _, id := range cur.FavouriteModels {
			if id == modelID {
				found = true
				if req.Favourite {
					next = append(next, id)
				}
				continue
			}
			next = append(next, id)
		}
		if req.Favourite && !found {
			next = append(next, modelID)
		}
		cur.FavouriteModels = next
		updated = append([]string{}, next...)
	}); err != nil {
		writeJSON(w, http.StatusInternalServerError, map[string]string{"error": err.Error()})
		return
	}

	if updated == nil {
		updated = []string{}
	}
	writeJSON(w, http.StatusOK, map[string]any{
		"ok":               true,
		"model_id":         modelID,
		"favourite":        req.Favourite,
		"favourite_models": updated,
	})
}

func (s *Server) handleOAuthURL(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodGet {
		writeJSON(w, http.StatusMethodNotAllowed, map[string]string{"error": "method not allowed"})
		return
	}
	if s.accountMgr == nil {
		writeJSON(w, http.StatusServiceUnavailable, map[string]string{"error": "account manager not configured"})
		return
	}
	authURL, err := s.accountMgr.AuthURL(r.Context())
	if err != nil {
		writeJSON(w, http.StatusInternalServerError, map[string]string{"error": err.Error()})
		return
	}
	writeJSON(w, http.StatusOK, map[string]any{
		"ok":  true,
		"url": authURL,
	})
}

func (s *Server) handleAddAccount(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodPost {
		writeJSON(w, http.StatusMethodNotAllowed, map[string]string{"error": "method not allowed"})
		return
	}
	if s.accountMgr == nil {
		writeJSON(w, http.StatusServiceUnavailable, map[string]string{"error": "account manager not configured"})
		return
	}
	var req struct {
		RedirectURL string `json:"redirect_url"`
	}
	if err := json.NewDecoder(r.Body).Decode(&req); err != nil || strings.TrimSpace(req.RedirectURL) == "" {
		writeJSON(w, http.StatusBadRequest, map[string]string{"error": "redirect_url is required"})
		return
	}
	acc, err := s.accountMgr.ExchangeAndSave(r.Context(), req.RedirectURL)
	if err != nil {
		writeJSON(w, http.StatusBadRequest, map[string]string{"error": err.Error()})
		return
	}
	writeJSON(w, http.StatusOK, map[string]any{
		"ok":      true,
		"account": acc,
		"message": "Account " + acc.Name + " added to vault",
	})
}

func (s *Server) handleLogs(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodGet {
		writeJSON(w, http.StatusMethodNotAllowed, map[string]string{"error": "method not allowed"})
		return
	}
	limit := 150
	if raw := r.URL.Query().Get("lines"); raw != "" {
		if n, err := strconv.Atoi(raw); err == nil && n > 0 {
			limit = n
		}
	}
	if limit > 500 {
		limit = 500
	}

	lines, err := readTailLines(s.logPath, limit)
	if err != nil {
		if os.IsNotExist(err) {
			writeJSON(w, http.StatusOK, map[string]any{"ok": true, "lines": []string{}})
			return
		}
		writeJSON(w, http.StatusInternalServerError, map[string]string{"error": err.Error()})
		return
	}
	writeJSON(w, http.StatusOK, map[string]any{
		"ok":    true,
		"lines": lines,
	})
}

func readTailLines(path string, maxLines int) ([]string, error) {
	raw, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	text := strings.TrimRight(string(raw), "\r\n")
	if text == "" {
		return []string{}, nil
	}
	lines := strings.Split(text, "\n")
	if len(lines) > maxLines {
		lines = lines[len(lines)-maxLines:]
	}
	return lines, nil
}

func (s *Server) handleUpdateStatus(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodGet {
		writeJSON(w, http.StatusMethodNotAllowed, map[string]string{"error": "method not allowed"})
		return
	}

	s.updateMu.Lock()
	if time.Since(s.cachedCheckAt) < 5*time.Minute && s.cachedCheck.CurrentSHA != "" {
		cached := s.cachedCheck
		s.updateMu.Unlock()
		writeJSON(w, http.StatusOK, map[string]any{"ok": true, "check": cached})
		return
	}
	s.updateMu.Unlock()

	res, err := s.updater.Check(r.Context(), "")
	if err == nil {
		s.updateMu.Lock()
		s.cachedCheck = res
		s.cachedCheckAt = time.Now()
		s.updateMu.Unlock()
	}
	payload := map[string]any{
		"ok":    true,
		"check": res,
	}
	if err != nil {
		payload["warning"] = err.Error()
	}
	writeJSON(w, http.StatusOK, payload)
}

func (s *Server) handleUpdate(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodPost {
		writeJSON(w, http.StatusMethodNotAllowed, map[string]string{"error": "method not allowed"})
		return
	}

	st := s.store.Snapshot()
	if st.Switching {
		writeJSON(w, http.StatusConflict, map[string]string{
			"error": "Update ditolak: router sedang mengganti model. Tunggu hingga selesai.",
		})
		return
	}
	if st.Stage == state.StageInstallingModel || st.Stage == state.StageLoadingVRAMTunnel {
		writeJSON(w, http.StatusConflict, map[string]string{
			"error": "Update ditolak: router sedang dalam proses setup model / aktivasi tunnel. Tunggu hingga stage Online atau Waiting for GPU.",
		})
		return
	}

	res, err := s.updater.PrepareUpdate(r.Context(), "")
	if err != nil {
		writeJSON(w, http.StatusInternalServerError, map[string]string{"error": err.Error()})
		return
	}

	s.updateMu.Lock()
	s.cachedCheck = updater.CheckResult{
		CurrentSHA:      res.NewSHA,
		CurrentShort:    res.NewShort,
		LatestSHA:       res.NewSHA,
		LatestShort:     res.NewShort,
		UpdateAvailable: false,
	}
	s.cachedCheckAt = time.Now()
	s.updateMu.Unlock()

	if !res.Updated {
		writeJSON(w, http.StatusOK, map[string]any{
			"ok":      true,
			"updated": false,
			"sha256":  res.NewShort,
			"message": res.Message,
		})
		return
	}

	writeJSON(w, http.StatusOK, map[string]any{
		"ok":      true,
		"updated": true,
		"sha256":  res.NewShort,
		"message": res.Message,
	})
	if f, ok := w.(http.Flusher); ok {
		f.Flush()
	}

	if s.onUpdateRestart != nil {
		go func(exePath, bakPath string) {
			time.Sleep(350 * time.Millisecond)
			s.onUpdateRestart(exePath, bakPath)
		}(res.ExePath, res.BackupPath)
	}
}

func (s *Server) handleAutoUpdate(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodPost {
		writeJSON(w, http.StatusMethodNotAllowed, map[string]string{"error": "method not allowed"})
		return
	}
	var req struct {
		Enabled bool `json:"enabled"`
	}
	if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
		writeJSON(w, http.StatusBadRequest, map[string]string{"error": "invalid JSON body"})
		return
	}
	if err := s.store.Update(func(cur *state.State) {
		v := req.Enabled
		cur.AutoUpdateEnabled = &v
	}); err != nil {
		writeJSON(w, http.StatusInternalServerError, map[string]string{"error": err.Error()})
		return
	}
	statusText := "disabled"
	if req.Enabled {
		statusText = "enabled"
	}
	s.logger.Printf("[control] auto-update %s via dashboard", statusText)
	writeJSON(w, http.StatusOK, map[string]any{
		"ok":      true,
		"enabled": req.Enabled,
		"message": "Auto-update " + statusText,
	})
}

func (s *Server) handleRouterStop(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodPost {
		writeJSON(w, http.StatusMethodNotAllowed, map[string]string{"error": "method not allowed"})
		return
	}
	if err := s.controller.StopRouter(r.Context()); err != nil {
		writeJSON(w, http.StatusInternalServerError, map[string]string{"error": err.Error()})
		return
	}
	writeJSON(w, http.StatusOK, map[string]any{
		"ok":      true,
		"paused":  true,
		"status":  "stopped",
		"message": "Router stopped (sesi Colab & tunnel dimatikan, auto-provision dijeda)",
	})
}

func (s *Server) handleRouterStart(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodPost {
		writeJSON(w, http.StatusMethodNotAllowed, map[string]string{"error": "method not allowed"})
		return
	}
	started := s.controller.StartRouter()
	msg := "Router started (memulai klaim GPU dengan model pilihan terakhir)"
	if !started {
		msg = "Router sudah aktif / online (no-op)"
	}
	writeJSON(w, http.StatusOK, map[string]any{
		"ok":      true,
		"started": started,
		"paused":  false,
		"message": msg,
	})
}

func (s *Server) handleVMStats(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodGet {
		writeJSON(w, http.StatusMethodNotAllowed, map[string]string{"error": "method not allowed"})
		return
	}

	st := s.store.Snapshot()
	if st.SessionName == "" || st.Stage < state.StageLoadingVRAMTunnel {
		writeJSON(w, http.StatusServiceUnavailable, map[string]string{
			"error": "Tidak ada sesi Colab aktif yang online",
		})
		return
	}

	cli := &http.Client{Timeout: 4 * time.Second}
	req, err := http.NewRequestWithContext(r.Context(), http.MethodGet, s.tunnelBaseURL+"/vm-stats", nil)
	if err != nil {
		writeJSON(w, http.StatusInternalServerError, map[string]string{"error": err.Error()})
		return
	}
	resp, err := cli.Do(req)
	if err != nil {
		writeJSON(w, http.StatusServiceUnavailable, map[string]string{
			"error": "Gateway tidak dapat dijangkau melalui tunnel: " + err.Error(),
		})
		return
	}
	defer resp.Body.Close()

	if resp.StatusCode == http.StatusNotFound {
		writeJSON(w, http.StatusNotFound, map[string]string{
			"error": "stats tersedia setelah provision berikutnya",
		})
		return
	}

	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(resp.StatusCode)
	_, _ = io.Copy(w, resp.Body)
}

func writeJSON(w http.ResponseWriter, code int, v any) {
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(code)
	_ = json.NewEncoder(w).Encode(v)
}
