package state

import (
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"sync"
	"time"
)

// Stage represents the 4-stage pipeline status shown on the dashboard.
type Stage int

const (
	StageWaitingForGPU      Stage = 1
	StageInstallingModel    Stage = 2
	StageLoadingVRAMTunnel  Stage = 3
	StageOnline             Stage = 4
)

// BackoffDurations defines the per-account exponential backoff schedule: 5, 10, 20, 40, 60 minutes.
var BackoffDurations = []time.Duration{
	5 * time.Minute,
	10 * time.Minute,
	20 * time.Minute,
	40 * time.Minute,
	60 * time.Minute,
}

// BackoffForFailures returns the backoff duration for a 1-based failure count.
func BackoffForFailures(failures int) time.Duration {
	if failures <= 0 {
		return 0
	}
	idx := failures - 1
	if idx >= len(BackoffDurations) {
		idx = len(BackoffDurations) - 1
	}
	return BackoffDurations[idx]
}

// AccountFailure tracks per-account provision failures and backoff schedule.
type AccountFailure struct {
	Failures      int       `json:"failures"`
	LastFailureAt time.Time `json:"last_failure_at,omitempty"`
	NextRetryAt   time.Time `json:"next_retry_at,omitempty"`
	LastError     string    `json:"last_error,omitempty"`
}

// PreProvisionInfo tracks make-before-break pre-provisioning for the next account.
type PreProvisionInfo struct {
	AccountIndex int       `json:"account_index"`
	AccountName  string    `json:"account_name"`
	SessionName  string    `json:"session_name"`
	Status       string    `json:"status"`
	Ready        bool      `json:"ready"`
	StartedAt    time.Time `json:"started_at,omitempty"`
	ReadyAt      time.Time `json:"ready_at,omitempty"`
	Error        string    `json:"error,omitempty"`
}

// State is the persisted orchestrator state saved to state.json.
type State struct {
	CurrentAccountIndex int                        `json:"current_account_index"`
	CurrentAccountName  string                     `json:"current_account_name"`
	SessionName         string                     `json:"session_name"`
	SessionEndpoint     string                     `json:"session_endpoint,omitempty"`
	Hardware            string                     `json:"hardware,omitempty"`
	Shape               string                     `json:"shape,omitempty"`
	Variant             string                     `json:"variant,omitempty"`
	Status              string                     `json:"status"`
	Stage               Stage                      `json:"stage"`
	StageDetail         string                     `json:"stage_detail,omitempty"`
	TryingAccountIndex  int                        `json:"trying_account_index"`
	TryingAccountName   string                     `json:"trying_account_name,omitempty"`
	AccountFailures     map[string]*AccountFailure `json:"account_failures"`
	ShiftStart          time.Time                  `json:"shift_start,omitempty"`
	TotalRotations      int                        `json:"total_rotations"`
	ConsecutiveFailures int                        `json:"consecutive_failures"`
	ProvisionFailures   int                        `json:"provision_failures"`
	PreProvision        *PreProvisionInfo          `json:"pre_provision,omitempty"`
	TunnelHealthy       bool                       `json:"tunnel_healthy"`
	TunnelLastRestart   time.Time                  `json:"tunnel_last_restart,omitempty"`
	ActiveModel         string                     `json:"active_model,omitempty"`
	ActiveModelSource   string                     `json:"active_model_source,omitempty"`
	SelectedModelID     string                     `json:"selected_model_id,omitempty"`
	FavouriteModels     []string                   `json:"favourite_models,omitempty"`
	ActiveContext       int                        `json:"active_context,omitempty"`
	ContextNote         string                     `json:"context_note,omitempty"`
	Switching           bool                       `json:"switching,omitempty"`
	Paused              bool                       `json:"paused,omitempty"`
	AutoUpdateEnabled   *bool                      `json:"auto_update_enabled,omitempty"`
	UpdatedAt           time.Time                  `json:"updated_at"`
}

// IsAutoUpdateEnabled returns the persisted toggle if set, or defaultVal otherwise.
func (s State) IsAutoUpdateEnabled(defaultVal bool) bool {
	if s.AutoUpdateEnabled != nil {
		return *s.AutoUpdateEnabled
	}
	return defaultVal
}

// Store provides thread-safe read/write access to state.json.
type Store struct {
	mu   sync.RWMutex
	path string
	data State
}

// NewStore loads state from path if it exists, or initializes a default State.
func NewStore(path string) (*Store, error) {
	s := &Store{
		path: path,
		data: State{
			CurrentAccountIndex: -1,
			TryingAccountIndex:  -1,
			Status:              "waiting_for_gpu",
			Stage:               StageWaitingForGPU,
			AccountFailures:     make(map[string]*AccountFailure),
		},
	}

	raw, err := os.ReadFile(path)
	if err != nil {
		if os.IsNotExist(err) {
			return s, nil
		}
		return nil, fmt.Errorf("read state file %q: %w", path, err)
	}

	if len(raw) > 0 {
		if err := json.Unmarshal(raw, &s.data); err != nil {
			return nil, fmt.Errorf("parse state file %q: %w", path, err)
		}
	}
	if s.data.AccountFailures == nil {
		s.data.AccountFailures = make(map[string]*AccountFailure)
	}
	return s, nil
}

// LoadFromDisk refreshes the in-memory state from state.json (useful for separate dashboard/tunnel processes).
func (s *Store) LoadFromDisk() (State, error) {
	raw, err := os.ReadFile(s.path)
	if err != nil {
		if os.IsNotExist(err) {
			return s.Snapshot(), nil
		}
		return State{}, err
	}
	var loaded State
	if len(raw) > 0 {
		if err := json.Unmarshal(raw, &loaded); err != nil {
			return State{}, err
		}
	}
	if loaded.AccountFailures == nil {
		loaded.AccountFailures = make(map[string]*AccountFailure)
	}
	s.mu.Lock()
	s.data = loaded
	s.mu.Unlock()
	return loaded, nil
}

// Snapshot returns a deep-enough copy of the current State.
func (s *Store) Snapshot() State {
	s.mu.RLock()
	defer s.mu.RUnlock()
	return cloneState(s.data)
}

// Update mutates the state under lock and atomically persists it to disk.
func (s *Store) Update(fn func(*State)) error {
	s.mu.Lock()
	defer s.mu.Unlock()

	if s.data.AccountFailures == nil {
		s.data.AccountFailures = make(map[string]*AccountFailure)
	}
	fn(&s.data)
	s.data.UpdatedAt = time.Now().UTC()
	return s.saveLocked()
}

func (s *Store) saveLocked() error {
	dir := filepath.Dir(s.path)
	if dir != "" && dir != "." {
		if err := os.MkdirAll(dir, 0o755); err != nil {
			return err
		}
	}

	encoded, err := json.MarshalIndent(s.data, "", "  ")
	if err != nil {
		return err
	}

	tmp := s.path + ".tmp"
	if err := os.WriteFile(tmp, append(encoded, '\n'), 0o600); err != nil {
		return err
	}
	return os.Rename(tmp, s.path)
}

func cloneState(in State) State {
	out := in
	out.AccountFailures = make(map[string]*AccountFailure, len(in.AccountFailures))
	for k, v := range in.AccountFailures {
		if v != nil {
			cp := *v
			out.AccountFailures[k] = &cp
		}
	}
	if in.PreProvision != nil {
		cp := *in.PreProvision
		out.PreProvision = &cp
	}
	return out
}
