package control

import (
	"context"
	"crypto/subtle"
	"encoding/json"
	"log"
	"net/http"
	"strings"

	"github.com/zieru/llm-router-dashboard/internal/state"
)

// Controller defines the orchestrator actions exposed by the Control API.
type Controller interface {
	TriggerClaim() bool
	ManualShift(ctx context.Context, accountIndex int) error
}

// Server serves the authenticated Control API on 127.0.0.1:18081.
type Server struct {
	apiKey     string
	store      *state.Store
	controller Controller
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
		logger:     logger,
		mux:        http.NewServeMux(),
	}
	s.mux.HandleFunc("/api/health", s.withAuth(s.handleHealth))
	s.mux.HandleFunc("/api/trigger", s.withAuth(s.handleTrigger))
	s.mux.HandleFunc("/api/shift", s.withAuth(s.handleShift))
	return s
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

func writeJSON(w http.ResponseWriter, code int, v any) {
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(code)
	_ = json.NewEncoder(w).Encode(v)
}
