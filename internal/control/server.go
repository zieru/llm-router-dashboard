package control

import (
	"context"
	"crypto/subtle"
	"encoding/json"
	"log"
	"net/http"
	"os"
	"strconv"
	"strings"

	"github.com/zieru/llm-router-dashboard/internal/accounts"
	"github.com/zieru/llm-router-dashboard/internal/models"
	"github.com/zieru/llm-router-dashboard/internal/state"
)

// Controller defines the orchestrator actions exposed by the Control API.
type Controller interface {
	TriggerClaim() bool
	ManualShift(ctx context.Context, accountIndex int) error
	SwitchModel(ctx context.Context, opt models.ModelOption) error
}

// Server serves the authenticated Control API on 127.0.0.1:18081.
type Server struct {
	apiKey     string
	store      *state.Store
	controller Controller
	modelMgr   *models.Manager
	accountMgr *accounts.Manager
	logPath    string
	logger     *log.Logger
	mux        *http.ServeMux
}

// NewServer creates a Control API HTTP handler.
func NewServer(apiKey string, store *state.Store, controller Controller, logger *log.Logger) *Server {
	if logger == nil {
		logger = log.Default()
	}
	s := &Server{
		apiKey:     apiKey,
		store:      store,
		controller: controller,
		logPath:    "orchestrator.log",
		logger:     logger,
		mux:        http.NewServeMux(),
	}
	s.mux.HandleFunc("/api/health", s.withAuth(s.handleHealth))
	s.mux.HandleFunc("/api/trigger", s.withAuth(s.handleTrigger))
	s.mux.HandleFunc("/api/shift", s.withAuth(s.handleShift))
	s.mux.HandleFunc("/api/logs", s.withAuth(s.handleLogs))
	s.mux.HandleFunc("/api/models/switch", s.withAuth(s.handleModelSwitch))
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
		writeJSON(w, http.StatusInternalServerError, map[string]string{"error": err.Error()})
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
	if st := s.store.Snapshot(); st.Switching {
		writeJSON(w, http.StatusConflict, map[string]string{"error": "a model switch is already in progress"})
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

func writeJSON(w http.ResponseWriter, code int, v any) {
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(code)
	_ = json.NewEncoder(w).Encode(v)
}
