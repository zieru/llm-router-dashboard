package orchestrator

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"log"
	"net/http"
	"strings"
	"sync"
	"time"

	"github.com/zieru/llm-router-dashboard/internal/colab"
	"github.com/zieru/llm-router-dashboard/internal/config"
	"github.com/zieru/llm-router-dashboard/internal/models"
	"github.com/zieru/llm-router-dashboard/internal/state"
	"github.com/zieru/llm-router-dashboard/internal/vault"
)

// ColabBackend abstracts Colab CLI operations for testability.
type ColabBackend interface {
	ProvisionT4(ctx context.Context, acc vault.Account, sessionName string, timeout time.Duration) (colab.SessionInfo, error)
	ListSessions(ctx context.Context, acc vault.Account) ([]colab.SessionInfo, error)
	UploadAndSetup(ctx context.Context, acc vault.Account, sessionName string, spec colab.SetupSpec, timeout time.Duration) error
	ReleaseSession(ctx context.Context, acc vault.Account, sessionName string) error
	StopEndpoint(ctx context.Context, acc vault.Account, endpoint string) error
	CheckOllama(ctx context.Context, acc vault.Account, sessionName, sshKeyPath string) error
	EnsureSessionMapping(sessionName, endpoint string) error
	SetActiveSessionLock(sessionName, endpoint string)
	SwitchModel(ctx context.Context, acc vault.Account, sessionName, sshKeyPath, oldModel, targetModel, extraAlias, ggufURL, ggufFile, mmprojURL, mmprojFile string, modelContext int, expectedSizeBytes int64, timeout time.Duration) error
}

// TunnelNotifier is called when the active session/account changes or pauses for maintenance.
type TunnelNotifier interface {
	TriggerRestart()
	PauseForMaintenance()
	ResumeFromMaintenance()
}

// Orchestrator manages multi-account Colab T4 provisioning, shift rotation,
// pre-provisioning, backoff, and manual controls.
type Orchestrator struct {
	cfg      *config.Config
	store    *state.Store
	backend  ColabBackend
	tunnel   TunnelNotifier
	modelMgr *models.Manager
	logger   *log.Logger
	httpCli  *http.Client
	nowFn    func() time.Time

	triggerCh        chan struct{}
	shiftCh          chan shiftRequest
	verifyRetryDelay time.Duration
	activeSSHFn      func() []string

	switchMu         sync.Mutex
	switchCancelMu   sync.Mutex
	switchCancel     context.CancelFunc
	sweepMu          sync.Mutex
	preProvMu        sync.Mutex
	preProvActive    bool
	startupSweepDone bool
}

var (
	ErrShiftExpired   = errors.New("shift request expired, coba lagi")
	ErrSessionHealthy = errors.New("sesi baru saja online / masih hidup")
)

const manualShiftTTL = 30 * time.Second

type shiftRequest struct {
	accountIndex int
	createdAt    time.Time
	reply        chan error
}

// New creates an Orchestrator.
func New(cfg *config.Config, store *state.Store, backend ColabBackend, tunnel TunnelNotifier, logger *log.Logger) *Orchestrator {
	if logger == nil {
		logger = log.Default()
	}
	return &Orchestrator{
		cfg:              cfg,
		store:            store,
		backend:          backend,
		tunnel:           tunnel,
		logger:           logger,
		httpCli:          &http.Client{Timeout: 5 * time.Second},
		nowFn:            time.Now,
		triggerCh:        make(chan struct{}, 1),
		shiftCh:          make(chan shiftRequest, 4),
		verifyRetryDelay: 5 * time.Second,
		activeSSHFn:      colab.FindActiveSSHSessions,
	}
}

// SetModelManager attaches the model catalog manager so new provisions/rotations
// can resolve persistent user-selected models from state.json.
func (o *Orchestrator) SetModelManager(m *models.Manager) {
	o.modelMgr = m
}

// TriggerClaim wakes the orchestrator to immediately try claiming a GPU
// without waiting for backoff. It never kills a healthy running GPU session.
func (o *Orchestrator) TriggerClaim() bool {
	st := o.store.Snapshot()
	if st.Paused {
		o.logger.Printf("[orchestrator] Claim GPU ignored: router is stopped/paused (use Start to resume)")
		return false
	}
	if st.Stage >= state.StageInstallingModel && st.SessionName != "" {
		o.logger.Printf("[orchestrator] Claim GPU requested, but session %s (%s) is already active (stage %d); keeping healthy session",
			st.SessionName, st.CurrentAccountName, st.Stage)
		return false
	}
	// Reset next_retry_at so all accounts are immediately eligible.
	_ = o.store.Update(func(s *state.State) {
		for _, f := range s.AccountFailures {
			if f != nil {
				f.NextRetryAt = time.Time{}
			}
		}
	})
	select {
	case o.triggerCh <- struct{}{}:
	default:
	}
	o.logger.Printf("[orchestrator] Manual GPU claim triggered")
	return true
}

func (o *Orchestrator) cancelActiveSwitch() {
	o.switchCancelMu.Lock()
	cancel := o.switchCancel
	o.switchCancelMu.Unlock()
	if cancel != nil {
		o.logger.Printf("[orchestrator] cancelling in-flight model switch due to router stop")
		cancel()
	}
}

// StopRouter stops any active Colab session (and cancels any running SwitchModel),
// shuts down the SSH tunnel, and persists paused=true in state.json so provisioning
// does not resume even after router restart/re-exec.
func (o *Orchestrator) StopRouter(ctx context.Context) error {
	o.logger.Printf("[orchestrator] StopRouter requested by user")
	o.cancelActiveSwitch()

	st := o.store.Snapshot()
	o.backend.SetActiveSessionLock("", "")

	// Persist paused=true immediately so step(), tunnel, and auto-update all halt.
	_ = o.store.Update(func(s *state.State) {
		s.Paused = true
		s.Switching = false
		s.TunnelHealthy = false
		s.SessionName = ""
		s.SessionEndpoint = ""
		s.PreProvision = nil
		s.Stage = state.StageWaitingForGPU
		s.Status = "stopped"
		s.StageDetail = "Router stopped by user (paused)"
	})

	if o.tunnel != nil {
		o.tunnel.TriggerRestart()
	}

	_, accounts, err := vault.Discover(o.cfg.VaultDir, 0)
	if err == nil {
		if st.CurrentAccountName != "" && (st.SessionEndpoint != "" || st.SessionName != "") {
			if acc, ok := findAccountByName(accounts, st.CurrentAccountName); ok {
				if st.SessionEndpoint != "" {
					if stopErr := o.backend.StopEndpoint(ctx, acc, st.SessionEndpoint); stopErr != nil {
						o.logger.Printf("[orchestrator] StopRouter: stop endpoint %s (%s) warning: %v", st.SessionEndpoint, acc.Name, stopErr)
					} else {
						o.logger.Printf("[orchestrator] StopRouter: stopped active Colab endpoint %s (%s)", st.SessionEndpoint, acc.Name)
					}
				} else {
					if relErr := o.backend.ReleaseSession(ctx, acc, st.SessionName); relErr != nil {
						o.logger.Printf("[orchestrator] StopRouter: release session %s (%s) warning: %v", st.SessionName, acc.Name, relErr)
					} else {
						o.logger.Printf("[orchestrator] StopRouter: released active Colab session %s (%s)", st.SessionName, acc.Name)
					}
				}
			}
		}
		if st.PreProvision != nil && st.PreProvision.AccountName != "" && st.PreProvision.SessionName != "" {
			if preAcc, ok := findAccountByName(accounts, st.PreProvision.AccountName); ok {
				_ = o.backend.ReleaseSession(ctx, preAcc, st.PreProvision.SessionName)
			}
		}
	}

	return nil
}

// StartRouter unpauses the router, resets account backoff timers, and triggers
// immediate provisioning using the persisted SelectedModelID. No-op if already online.
func (o *Orchestrator) StartRouter() bool {
	st := o.store.Snapshot()
	if !st.Paused && st.Stage == state.StageOnline && st.SessionName != "" {
		o.logger.Printf("[orchestrator] StartRouter ignored: session %s (%s) is already online", st.SessionName, st.CurrentAccountName)
		return false
	}

	_ = o.store.Update(func(s *state.State) {
		s.Paused = false
		if s.SessionName == "" {
			s.Stage = state.StageWaitingForGPU
			s.Status = "waiting_for_gpu"
			s.StageDetail = "Router started by user; claiming GPU..."
		}
		for _, f := range s.AccountFailures {
			if f != nil {
				f.NextRetryAt = time.Time{}
			}
		}
	})

	select {
	case o.triggerCh <- struct{}{}:
	default:
	}
	o.logger.Printf("[orchestrator] Router started by user (paused=false, backoff cleared)")
	return true
}

// ManualShift requests an immediate switch to the specified account index.
// If the orchestrator is busy and cannot process the request within 30s, it expires.
func (o *Orchestrator) ManualShift(ctx context.Context, accountIndex int) error {
	o.logger.Printf("[orchestrator] manual shift to account index %d requested", accountIndex)
	req := shiftRequest{
		accountIndex: accountIndex,
		createdAt:    o.nowFn(),
		reply:        make(chan error, 1),
	}
	shiftCtx, cancel := context.WithTimeout(ctx, manualShiftTTL)
	defer cancel()

	select {
	case o.shiftCh <- req:
	case <-shiftCtx.Done():
		if ctx.Err() != nil {
			return ctx.Err()
		}
		o.logger.Printf("[orchestrator] manual shift to index %d expired before pickup", accountIndex)
		return ErrShiftExpired
	}
	select {
	case err := <-req.reply:
		return err
	case <-shiftCtx.Done():
		if ctx.Err() != nil {
			return ctx.Err()
		}
		o.logger.Printf("[orchestrator] manual shift to index %d timed out waiting for reply", accountIndex)
		return ErrShiftExpired
	}
}

// Run executes the orchestrator control loop until ctx is canceled.
func (o *Orchestrator) Run(ctx context.Context) {
	o.logger.Printf("[orchestrator] started (shift_max=%.2fh, pre_provision_before=%.2fh, session=%s)",
		o.cfg.ShiftMaxHours, o.cfg.PreProvisionBeforeHrs, o.cfg.SessionName)

	// Self-heal stale switching=true left over from an interrupted/crashed switch.
	if st := o.store.Snapshot(); st.Switching {
		o.logger.Printf("[orchestrator] clearing stale switching flag from previous run")
		_ = o.store.Update(func(s *state.State) {
			s.Switching = false
			if s.Paused {
				s.Status = "stopped"
			} else if s.Stage == state.StageOnline {
				s.Status = "online"
			} else if s.Stage == state.StageLoadingVRAMTunnel {
				s.Status = "loading_vram_tunnel"
			} else {
				s.Status = "waiting_for_gpu"
			}
		})
	}

	if st := o.store.Snapshot(); st.Paused {
		o.logger.Printf("[orchestrator] starting in paused/stopped state (persisted in state.json); provisioning disabled until Start")
		_ = o.store.Update(func(s *state.State) {
			s.Status = "stopped"
			s.Stage = state.StageWaitingForGPU
			if s.StageDetail == "" {
				s.StageDetail = "Router stopped by user (paused)"
			}
		})
	} else {
		o.verifyAdoptedSession(ctx)
		if st := o.store.Snapshot(); st.Stage == state.StageOnline && o.checkLocalGateway(ctx) {
			o.startupSweepDone = true
			o.sweepOrphans(ctx)
		}
	}

	ticker := time.NewTicker(10 * time.Second)
	defer ticker.Stop()

	for {
		if err := o.step(ctx); err != nil && !errors.Is(err, context.Canceled) {
			o.logger.Printf("[orchestrator] step error: %v", err)
		}

		select {
		case <-ctx.Done():
			o.logger.Printf("[orchestrator] shutting down")
			return
		case <-o.triggerCh:
			continue
		case req := <-o.shiftCh:
			if o.nowFn().Sub(req.createdAt) > manualShiftTTL {
				o.logger.Printf("[orchestrator] dropping stale manual shift request for index %d (age %.1fs)",
					req.accountIndex, o.nowFn().Sub(req.createdAt).Seconds())
				req.reply <- ErrShiftExpired
				continue
			}
			req.reply <- o.handleManualShift(ctx, req.accountIndex)
		case <-ticker.C:
		}
	}
}

func (o *Orchestrator) step(ctx context.Context) error {
	st := o.store.Snapshot()
	if st.Paused {
		return nil
	}

	_, accounts, err := vault.Discover(o.cfg.VaultDir, 0)
	if err != nil {
		return err
	}
	if len(accounts) == 0 {
		_ = o.store.Update(func(s *state.State) {
			s.Stage = state.StageWaitingForGPU
			s.Status = "waiting_for_gpu"
			s.StageDetail = "No valid token.json found in vault"
		})
		return nil
	}

	st = o.store.Snapshot()

	// If we don't have an active session, try to provision one.
	if st.SessionName == "" || st.Stage == state.StageWaitingForGPU {
		startIdx := 0
		if st.CurrentAccountIndex >= 0 {
			startIdx = (st.CurrentAccountIndex + 1) % len(accounts)
		}
		return o.provisionWithFallback(ctx, accounts, startIdx, false)
	}

	// If we are in Stage 3 (Loading VRAM + tunnel), check if local tunnel /v1/models responds.
	if st.Stage == state.StageLoadingVRAMTunnel {
		if o.checkLocalGateway(ctx) {
			_ = o.store.Update(func(s *state.State) {
				s.Stage = state.StageOnline
				s.Status = "online"
				s.StageDetail = "Gateway online and serving requests"
				s.TunnelHealthy = true
			})
			o.logger.Printf("[orchestrator] Stage 4 Online: %s (%s) is serving", st.CurrentAccountName, st.SessionName)
			o.logGPUOffloadStatus(ctx)
			if !o.startupSweepDone {
				o.startupSweepDone = true
				o.sweepOrphans(ctx)
			}
		}
		return nil
	}

	if st.Stage == state.StageOnline && !o.startupSweepDone && o.checkLocalGateway(ctx) {
		o.startupSweepDone = true
		o.sweepOrphans(ctx)
	}

	// Active session: check shift rotation and pre-provisioning.
	if !st.ShiftStart.IsZero() {
		elapsed := o.nowFn().Sub(st.ShiftStart)
		shiftDur := o.cfg.ShiftDuration()
		preProvAt := shiftDur - o.cfg.PreProvisionOffset()

		if elapsed >= shiftDur {
			o.logger.Printf("[orchestrator] shift limit reached (%.2fh), rotating to next account", elapsed.Hours())
			return o.rotateShift(ctx, accounts)
		}

		if preProvAt > 0 && elapsed >= preProvAt && len(accounts) > 1 {
			o.maybeStartPreProvision(ctx, accounts, st)
		}
	}

	return nil
}

func (o *Orchestrator) maybeStartPreProvision(ctx context.Context, accounts []vault.Account, st state.State) {
	if st.PreProvision != nil && (st.PreProvision.Ready || st.PreProvision.Status == "provisioning") {
		return
	}
	o.preProvMu.Lock()
	if o.preProvActive {
		o.preProvMu.Unlock()
		return
	}
	o.preProvActive = true
	o.preProvMu.Unlock()

	nextIdx := (st.CurrentAccountIndex + 1) % len(accounts)
	if st.CurrentAccountIndex < 0 {
		nextIdx = 0
	}
	nextAcc := accounts[nextIdx]

	_ = o.store.Update(func(s *state.State) {
		s.PreProvision = &state.PreProvisionInfo{
			AccountIndex: nextAcc.Index,
			AccountName:  nextAcc.Name,
			SessionName:  o.cfg.SessionName,
			Status:       "provisioning",
			StartedAt:    o.nowFn().UTC(),
		}
	})

	go func() {
		defer func() {
			o.preProvMu.Lock()
			o.preProvActive = false
			o.preProvMu.Unlock()
		}()

		o.logger.Printf("[orchestrator] pre-provisioning next account %s (make-before-break)", nextAcc.Name)
		_, err := o.backend.ProvisionT4(ctx, nextAcc, o.cfg.SessionName, o.cfg.ProvisionTimeout)
		if err != nil {
			o.logger.Printf("[orchestrator] pre-provision T4 failed for %s: %v (will fall back to break-before-make)", nextAcc.Name, err)
			_ = o.store.Update(func(s *state.State) {
				if s.PreProvision != nil {
					s.PreProvision.Status = "failed"
					s.PreProvision.Error = err.Error()
				}
			})
			return
		}

		spec, _, _ := o.resolveProvisionSpec(ctx)
		if err := o.backend.UploadAndSetup(ctx, nextAcc, o.cfg.SessionName, spec, o.cfg.SetupTimeout); err != nil {
			o.logger.Printf("[orchestrator] pre-provision setup failed for %s: %v", nextAcc.Name, err)
			_ = o.backend.ReleaseSession(ctx, nextAcc, o.cfg.SessionName)
			_ = o.store.Update(func(s *state.State) {
				if s.PreProvision != nil {
					s.PreProvision.Status = "failed"
					s.PreProvision.Error = err.Error()
				}
			})
			return
		}

		o.logger.Printf("[orchestrator] pre-provision ready for %s", nextAcc.Name)
		_ = o.store.Update(func(s *state.State) {
			if s.PreProvision != nil {
				s.PreProvision.Status = "ready"
				s.PreProvision.Ready = true
				s.PreProvision.ReadyAt = o.nowFn().UTC()
			}
		})
	}()
}

func (o *Orchestrator) rotateShift(ctx context.Context, accounts []vault.Account) error {
	st := o.store.Snapshot()
	oldAcc, hasOld := findAccountByName(accounts, st.CurrentAccountName)

	// Make-before-break: if pre-provisioned session is ready, switch immediately!
	if st.PreProvision != nil && st.PreProvision.Ready {
		nextAcc, ok := findAccountByName(accounts, st.PreProvision.AccountName)
		if ok {
			o.logger.Printf("[orchestrator] make-before-break rotation: %s -> %s", st.CurrentAccountName, nextAcc.Name)
			_ = o.store.Update(func(s *state.State) {
				s.CurrentAccountIndex = nextAcc.Index
				s.CurrentAccountName = nextAcc.Name
				s.SessionName = o.cfg.SessionName
				s.Stage = state.StageLoadingVRAMTunnel
				s.Status = "loading_vram_tunnel"
				s.StageDetail = "Switched to pre-provisioned session; activating tunnel"
				s.ShiftStart = o.nowFn().UTC()
				s.TotalRotations++
				s.ConsecutiveFailures = 0
				s.PreProvision = nil
			})
			if o.tunnel != nil {
				o.tunnel.TriggerRestart()
			}
			if hasOld && oldAcc.Name != nextAcc.Name {
				_ = o.backend.ReleaseSession(ctx, oldAcc, o.cfg.SessionName)
			}
			return nil
		}
	}

	// Break-before-make fallback: release old session, then provision next account.
	o.logger.Printf("[orchestrator] break-before-make rotation from %s", st.CurrentAccountName)
	if hasOld && st.SessionName != "" {
		_ = o.backend.ReleaseSession(ctx, oldAcc, st.SessionName)
	}
	nextStart := 0
	if st.CurrentAccountIndex >= 0 {
		nextStart = (st.CurrentAccountIndex + 1) % len(accounts)
	}
	_ = o.store.Update(func(s *state.State) {
		s.SessionName = ""
		s.Stage = state.StageWaitingForGPU
		s.Status = "waiting_for_gpu"
		s.PreProvision = nil
	})
	return o.provisionWithFallback(ctx, accounts, nextStart, true)
}

func (o *Orchestrator) handleManualShift(ctx context.Context, accountIndex int) error {
	_, accounts, err := vault.Discover(o.cfg.VaultDir, 0)
	if err != nil {
		return err
	}
	if len(accounts) == 0 {
		return errors.New("no accounts available in vault")
	}

	targetPos := -1
	for i, a := range accounts {
		if a.Index == accountIndex {
			targetPos = i
			break
		}
	}
	if targetPos < 0 {
		return fmt.Errorf("account index %d not found in vault", accountIndex)
	}

	st := o.store.Snapshot()
	if oldAcc, ok := findAccountByName(accounts, st.CurrentAccountName); ok && st.SessionName != "" {
		if st.Stage == state.StageLoadingVRAMTunnel || st.Stage == state.StageOnline {
			if sessions, listErr := o.backend.ListSessions(ctx, oldAcc); listErr == nil {
				if _, alive := colab.MatchLiveSession(sessions, st.SessionName, st.SessionEndpoint); alive {
					o.logger.Printf("[orchestrator] manual shift rejected: session %s (%s) is alive at stage %d", st.SessionName, oldAcc.Name, st.Stage)
					return fmt.Errorf("%w: sesi %s (%s) sedang aktif di stage %d; tidak di-release", ErrSessionHealthy, st.SessionName, oldAcc.Name, st.Stage)
				}
			}
		}
		o.logger.Printf("[orchestrator] manual shift: releasing current session %s (%s)", st.SessionName, oldAcc.Name)
		_ = o.backend.ReleaseSession(ctx, oldAcc, st.SessionName)
	}

	// Clear backoff for the explicitly chosen account so it is tried first.
	chosen := accounts[targetPos]
	_ = o.store.Update(func(s *state.State) {
		if f := s.AccountFailures[chosen.Name]; f != nil {
			f.NextRetryAt = time.Time{}
		}
		s.SessionName = ""
		s.SessionEndpoint = ""
		s.Stage = state.StageWaitingForGPU
		s.Status = "waiting_for_gpu"
		s.StageDetail = fmt.Sprintf("Manual shift to %s requested", chosen.Name)
		s.PreProvision = nil
	})

	return o.provisionWithFallback(ctx, accounts, targetPos, true)
}

func (o *Orchestrator) provisionWithFallback(ctx context.Context, accounts []vault.Account, startPos int, isRotation bool) error {
	now := o.nowFn().UTC()
	st := o.store.Snapshot()

	for offset := 0; offset < len(accounts); offset++ {
		if ctx.Err() != nil {
			return ctx.Err()
		}
		acc := accounts[(startPos+offset)%len(accounts)]

		if f := st.AccountFailures[acc.Name]; f != nil && !f.NextRetryAt.IsZero() && now.Before(f.NextRetryAt) {
			continue
		}

		_ = o.store.Update(func(s *state.State) {
			s.Stage = state.StageWaitingForGPU
			s.Status = "waiting_for_gpu"
			s.TryingAccountIndex = acc.Index
			s.TryingAccountName = acc.Name
			s.StageDetail = fmt.Sprintf("Provisioning Tesla T4 with account %s", acc.Name)
		})

		o.logger.Printf("[orchestrator] Stage 1 Waiting for GPU: trying account %s (index %d)", acc.Name, acc.Index)
		sess, err := o.backend.ProvisionT4(ctx, acc, o.cfg.SessionName, o.cfg.ProvisionTimeout)
		if err != nil {
			o.recordProvisionFailure(acc.Name, err)
			o.logger.Printf("[orchestrator] provision failed for %s: %v", acc.Name, err)
			if errors.Is(err, colab.ErrTooManySessions) {
				o.sweepOrphans(ctx)
			}
			continue
		}

		// Stage 2: Installing model.
		o.logger.Printf("[orchestrator] Stage 2 Installing model: T4 session %s ready on %s", sess.Name, acc.Name)
		if sess.Endpoint != "" {
			o.backend.SetActiveSessionLock(sess.Name, sess.Endpoint)
		}
		_ = o.store.Update(func(s *state.State) {
			s.CurrentAccountIndex = acc.Index
			s.CurrentAccountName = acc.Name
			s.SessionName = sess.Name
			s.SessionEndpoint = sess.Endpoint
			s.Hardware = sess.Hardware
			s.Shape = sess.Shape
			s.Variant = sess.Variant
			s.Stage = state.StageInstallingModel
			s.Status = "installing_model"
			s.StageDetail = "Installing Ollama & Qwen3-VL-8B inside Colab VM"
			s.TryingAccountIndex = -1
			s.TryingAccountName = ""
			s.ConsecutiveFailures = 0
			if f := s.AccountFailures[acc.Name]; f != nil {
				f.Failures = 0
				f.NextRetryAt = time.Time{}
				f.LastError = ""
			}
		})

		spec, selectedOpt, contextNote := o.resolveProvisionSpec(ctx)
		if err := o.backend.UploadAndSetup(ctx, acc, sess.Name, spec, o.cfg.SetupTimeout); err != nil {
			o.logger.Printf("[orchestrator] setup payload failed on %s: %v", acc.Name, err)
			_ = o.backend.ReleaseSession(ctx, acc, sess.Name)
			o.recordProvisionFailure(acc.Name, err)
			_ = o.store.Update(func(s *state.State) {
				s.SessionName = ""
				s.Stage = state.StageWaitingForGPU
				s.Status = "waiting_for_gpu"
				s.StageDetail = fmt.Sprintf("Setup failed on %s: %v", acc.Name, err)
			})
			continue
		}

		// Stage 3: Loading VRAM + tunnel.
		o.logger.Printf("[orchestrator] Stage 3 Loading VRAM + tunnel for %s (%s, model=%s, alias=%s, num_ctx=%d)",
			acc.Name, sess.Name, spec.ModelName, spec.ModelAlias, spec.ModelContext)
		_ = o.store.Update(func(s *state.State) {
			s.Stage = state.StageLoadingVRAMTunnel
			s.Status = "loading_vram_tunnel"
			s.StageDetail = fmt.Sprintf("Loading %s into VRAM and activating SSH tunnel", spec.ModelName)
			s.ActiveModel = spec.ModelName
			if selectedOpt != nil {
				s.ActiveModelSource = selectedOpt.Name
			}
			s.ActiveContext = spec.ModelContext
			s.ContextNote = contextNote
			s.ShiftStart = o.nowFn().UTC()
			if isRotation {
				s.TotalRotations++
			}
		})
		if o.tunnel != nil {
			o.tunnel.TriggerRestart()
		}
		return nil
	}

	_ = o.store.Update(func(s *state.State) {
		s.Stage = state.StageWaitingForGPU
		s.Status = "waiting_for_gpu"
		s.StageDetail = "All accounts in backoff; waiting for next retry"
	})
	return nil
}

func (o *Orchestrator) recordProvisionFailure(accountName string, err error) {
	now := o.nowFn().UTC()
	_ = o.store.Update(func(s *state.State) {
		s.ConsecutiveFailures++
		s.ProvisionFailures++
		f := s.AccountFailures[accountName]
		if f == nil {
			f = &state.AccountFailure{}
			s.AccountFailures[accountName] = f
		}
		f.Failures++
		f.LastFailureAt = now
		f.NextRetryAt = now.Add(state.BackoffForFailures(f.Failures))
		f.LastError = err.Error()
	})
}

func (o *Orchestrator) checkLocalGateway(ctx context.Context) bool {
	url := o.cfg.LocalTunnelBaseURL() + "/v1/models"
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, url, nil)
	if err != nil {
		return false
	}
	if o.cfg.APIKey != "" {
		req.Header.Set("Authorization", "Bearer "+o.cfg.APIKey)
	}
	resp, err := o.httpCli.Do(req)
	if err != nil {
		return false
	}
	resp.Body.Close()
	return resp.StatusCode == http.StatusOK || resp.StatusCode == http.StatusUnauthorized
}

func (o *Orchestrator) logGPUOffloadStatus(ctx context.Context) {
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, o.cfg.LocalTunnelBaseURL()+"/ps", nil)
	if err != nil {
		return
	}
	resp, err := o.httpCli.Do(req)
	if err != nil {
		return
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		return
	}
	var ps struct {
		VRAMUsed       string `json:"vram_used"`
		ModelInVRAM    string `json:"model_in_vram"`
		Processor      string `json:"processor"`
		OffloadWarning string `json:"offload_warning"`
	}
	if err := json.NewDecoder(resp.Body).Decode(&ps); err != nil || ps.Processor == "" {
		return
	}
	if ps.OffloadWarning != "" {
		o.logger.Printf("[orchestrator] %s (model=%s, vram=%s)", ps.OffloadWarning, ps.ModelInVRAM, ps.VRAMUsed)
	} else {
		o.logger.Printf("[orchestrator] GPU offload verified: %s (model=%s, vram=%s)", ps.Processor, ps.ModelInVRAM, ps.VRAMUsed)
	}
}

// verifyAdoptedSession checks that a session loaded from state.json is still
// alive in Colab before the tunnel tries to connect to it. It matches by saved
// endpoint ID first, then by session name, then any active T4/GPU session (e.g.
// "[?]" when local CLI name mapping was lost), retrying once after a short delay
// before concluding the session is dead.
func (o *Orchestrator) verifyAdoptedSession(ctx context.Context) {
	st := o.store.Snapshot()
	if st.SessionName == "" || st.CurrentAccountName == "" || st.Stage < state.StageInstallingModel {
		return
	}

	_, accounts, err := vault.Discover(o.cfg.VaultDir, 0)
	if err != nil {
		return
	}
	acc, ok := findAccountByName(accounts, st.CurrentAccountName)
	if !ok {
		o.clearDeadSession("Previous session account no longer in vault; waiting for GPU")
		return
	}

	for attempt := 0; attempt < 2; attempt++ {
		sessions, listErr := o.backend.ListSessions(ctx, acc)
		if listErr != nil {
			o.logger.Printf("[orchestrator] could not verify adopted session %s (%s): %v", st.SessionName, acc.Name, listErr)
			return
		}
		if matched, alive := colab.MatchLiveSession(sessions, st.SessionName, st.SessionEndpoint); alive {
			o.logger.Printf("[orchestrator] verified live adopted session %s (endpoint=%s) on %s", matched.Name, matched.Endpoint, acc.Name)
			if st.SessionEndpoint == "" && matched.Endpoint != "" {
				_ = o.store.Update(func(s *state.State) {
					s.SessionEndpoint = matched.Endpoint
				})
			}
			if matched.Endpoint != "" {
				o.backend.SetActiveSessionLock(st.SessionName, matched.Endpoint)
				if mapErr := o.backend.EnsureSessionMapping(st.SessionName, matched.Endpoint); mapErr != nil {
					o.logger.Printf("[orchestrator] warning: could not restore sessions.json mapping %s -> %s: %v", st.SessionName, matched.Endpoint, mapErr)
				} else if matched.Name == "" || matched.Name == "[?]" || matched.Name == "?" {
					o.logger.Printf("[orchestrator] restored sessions.json mapping %s -> %s", st.SessionName, matched.Endpoint)
				}
			}
			return
		}
		if attempt == 0 && o.verifyRetryDelay > 0 {
			o.logger.Printf("[orchestrator] session %s on %s not seen on first check; retrying in %s", st.SessionName, acc.Name, o.verifyRetryDelay)
			select {
			case <-ctx.Done():
				return
			case <-time.After(o.verifyRetryDelay):
			}
		}
	}

	o.logger.Printf("[orchestrator] adopted session %s on %s is no longer alive; clearing state to re-provision", st.SessionName, acc.Name)
	o.clearDeadSession(fmt.Sprintf("Previous session %s on %s ended/preempted; waiting for GPU", st.SessionName, acc.Name))
}

func (o *Orchestrator) clearDeadSession(reason string) {
	o.backend.SetActiveSessionLock("", "")
	_ = o.store.Update(func(s *state.State) {
		s.SessionName = ""
		s.SessionEndpoint = ""
		s.Stage = state.StageWaitingForGPU
		s.Status = "waiting_for_gpu"
		s.StageDetail = reason
		s.TunnelHealthy = false
		s.Switching = false
	})
}

func findAccountByName(accounts []vault.Account, name string) (vault.Account, bool) {
	for _, a := range accounts {
		if a.Name == name {
			return a, true
		}
	}
	return vault.Account{}, false
}

// SwitchModel downloads and loads a new GGUF model on the active Colab session,
// performing pre-checks (active session, Ollama alive), 15m timeout + self-healing,
// dynamic active model naming, and dual-alias registration.
func (o *Orchestrator) SwitchModel(ctx context.Context, opt models.ModelOption) error {
	if !o.switchMu.TryLock() {
		return errors.New("model switch already in progress")
	}
	defer o.switchMu.Unlock()

	st := o.store.Snapshot()
	if st.SessionName == "" || st.CurrentAccountName == "" || st.Stage < state.StageOnline {
		return errors.New("no active Stage 4 Online Colab session ready for model switch")
	}
	if st.Switching {
		return errors.New("model switch already in progress")
	}

	_, accounts, err := vault.Discover(o.cfg.VaultDir, 0)
	if err != nil {
		return err
	}
	acc, ok := findAccountByName(accounts, st.CurrentAccountName)
	if !ok {
		return fmt.Errorf("active account %q not found in vault", st.CurrentAccountName)
	}

	// Pre-check 1: verify session is still alive in Colab before touching anything.
	if sessions, listErr := o.backend.ListSessions(ctx, acc); listErr == nil {
		if _, alive := colab.MatchLiveSession(sessions, st.SessionName, st.SessionEndpoint); !alive {
			o.clearDeadSession(fmt.Sprintf("Session %s on %s is no longer alive; waiting for GPU", st.SessionName, acc.Name))
			return errors.New("sesi Colab tidak aktif / sudah mati")
		}
	}

	oldModel := st.ActiveModel
	if oldModel == "" {
		oldModel = o.cfg.ModelName
	}
	primaryModel := strings.TrimSpace(opt.ID)
	if primaryModel == "" {
		primaryModel = o.cfg.ModelName
	}
	compatAlias := strings.TrimSpace(o.cfg.ModelName)

	switchTimeout := 15 * time.Minute
	if o.cfg.SetupTimeout > 0 && o.cfg.SetupTimeout < switchTimeout {
		switchTimeout = o.cfg.SetupTimeout
	}
	switchCtx, cancel := context.WithTimeout(ctx, switchTimeout)
	o.switchCancelMu.Lock()
	o.switchCancel = cancel
	o.switchCancelMu.Unlock()
	defer func() {
		o.switchCancelMu.Lock()
		o.switchCancel = nil
		o.switchCancelMu.Unlock()
		cancel()
	}()

	o.logger.Printf("[orchestrator] switching model to %s (%s)", opt.Name, opt.Repo)
	_ = o.store.Update(func(s *state.State) {
		s.Switching = true
		s.Status = "switching"
		s.StageDetail = fmt.Sprintf("Pre-checking Ollama & switching model to %s...", opt.Name)
	})

	switchedOK := false
	defer func() {
		if !switchedOK {
			_ = o.store.Update(func(s *state.State) {
				s.Switching = false
				if s.Paused {
					s.Status = "stopped"
				} else if s.Stage >= state.StageOnline && s.SessionName != "" {
					s.Status = "online"
				}
			})
		}
	}()

	if o.tunnel != nil {
		o.logger.Printf("[orchestrator] pausing SSH tunnel before remote model switch")
		o.tunnel.PauseForMaintenance()
		defer func() {
			o.logger.Printf("[orchestrator] resuming SSH tunnel after model switch")
			o.tunnel.ResumeFromMaintenance()
		}()
	}

	// Pre-check 2: verify Ollama (port 11434) is alive before downloading multi-GB GGUF.
	if err := o.backend.CheckOllama(switchCtx, acc, st.SessionName, o.cfg.SSHKeyPath); err != nil {
		o.logger.Printf("[orchestrator] pre-check failed before download: %v", err)
		_ = o.store.Update(func(s *state.State) {
			s.Switching = false
			s.Status = "online"
			s.StageDetail = fmt.Sprintf("Model switch aborted: %v", err)
		})
		return err
	}

	rawCtx := config.ReadEnvInt(o.cfg.EnvPath, "MODEL_CONTEXT", o.cfg.ModelContext)
	if rawCtx <= 0 {
		rawCtx = 32768
	}
	ctxLen := rawCtx
	contextNote := ""
	if opt.SizeBytes > 7_500_000_000 && rawCtx > 32768 {
		ctxLen = 32768
		contextNote = fmt.Sprintf("num_ctx di-cap 32768 (dari %d) agar muat VRAM T4", rawCtx)
		o.logger.Printf("[orchestrator] %s for %s (size=%d bytes)", contextNote, opt.ID, opt.SizeBytes)
	}

	_ = o.store.Update(func(s *state.State) {
		s.StageDetail = fmt.Sprintf("Downloading & loading %s (num_ctx=%d)...", opt.Name, ctxLen)
	})

	if compatAlias != "" && compatAlias != primaryModel {
		o.logger.Printf("[orchestrator] running remote model switch on %s (%s): primary=%s, compat_alias=%s, num_ctx=%d",
			st.SessionName, acc.Name, primaryModel, compatAlias, ctxLen)
	} else {
		o.logger.Printf("[orchestrator] running remote model switch on %s (%s): model=%s, num_ctx=%d",
			st.SessionName, acc.Name, primaryModel, ctxLen)
	}

	err = o.backend.SwitchModel(
		switchCtx,
		acc,
		st.SessionName,
		o.cfg.SSHKeyPath,
		oldModel,
		primaryModel,
		compatAlias,
		opt.GGUFURL,
		opt.GGUFFile,
		opt.MMProjURL,
		opt.MMProjFile,
		ctxLen,
		opt.SizeBytes,
		switchTimeout,
	)
	if err != nil {
		if o.store.Snapshot().Paused {
			o.logger.Printf("[orchestrator] model switch cancelled because router was stopped")
			return errors.New("model switch cancelled: router stopped")
		}
		o.logger.Printf("[orchestrator] model switch failed: %v", err)
		// Check if session was preempted during the switch.
		if sessions, listErr := o.backend.ListSessions(ctx, acc); listErr == nil {
			if _, alive := colab.MatchLiveSession(sessions, st.SessionName, st.SessionEndpoint); !alive {
				o.logger.Printf("[orchestrator] session %s on %s died during model switch; clearing state", st.SessionName, acc.Name)
				o.clearDeadSession(fmt.Sprintf("Session %s on %s preempted during model switch; waiting for GPU", st.SessionName, acc.Name))
				return fmt.Errorf("session preempted during model switch: %w", err)
			}
		}
		_ = o.store.Update(func(s *state.State) {
			s.Switching = false
			if s.Paused {
				s.Status = "stopped"
			} else {
				s.Status = "online"
				s.StageDetail = fmt.Sprintf("Model switch failed: %v", err)
			}
		})
		return err
	}

	switchedOK = true
	_ = o.store.Update(func(s *state.State) {
		s.Switching = false
		s.Status = "online"
		s.ActiveModel = primaryModel
		s.ActiveModelSource = opt.Name
		s.SelectedModelID = primaryModel
		s.ActiveContext = ctxLen
		s.ContextNote = contextNote
		s.StageDetail = fmt.Sprintf("Model switched to %s (num_ctx=%d)", opt.Name, ctxLen)
	})
	o.logger.Printf("[orchestrator] model switched to %s (primary=%s, compat_alias=%s, num_ctx=%d)",
		opt.Name, primaryModel, compatAlias, ctxLen)
	go func() {
		time.Sleep(4 * time.Second)
		checkCtx, checkCancel := context.WithTimeout(context.Background(), 8*time.Second)
		defer checkCancel()
		o.logGPUOffloadStatus(checkCtx)
	}()
	return nil
}

// resolveProvisionSpec builds the SetupSpec for a new session (provision, rotation,
// or pre-provision), honoring the persisted SelectedModelID from state.json so shift
// rotations never revert the user's chosen model back to the default.
func (o *Orchestrator) resolveProvisionSpec(ctx context.Context) (colab.SetupSpec, *models.ModelOption, string) {
	alias := strings.TrimSpace(o.cfg.ModelName)
	if alias == "" {
		alias = "auto"
	}
	rawCtx := config.ReadEnvInt(o.cfg.EnvPath, "MODEL_CONTEXT", o.cfg.ModelContext)
	if rawCtx <= 0 {
		rawCtx = 32768
	}

	st := o.store.Snapshot()
	selectedID := strings.TrimSpace(st.SelectedModelID)
	if selectedID != "" {
		var opt models.ModelOption
		var ok bool
		if o.modelMgr != nil {
			opt, ok = o.modelMgr.FindByID(ctx, selectedID)
		} else {
			for _, b := range models.BuiltinModels() {
				if b.ID == selectedID || b.Name == selectedID {
					opt, ok = b, true
					break
				}
			}
		}
		if ok && opt.GGUFURL != "" {
			ctxLen := rawCtx
			contextNote := ""
			if opt.SizeBytes > 7_500_000_000 && rawCtx > 32768 {
				ctxLen = 32768
				contextNote = fmt.Sprintf("num_ctx di-cap 32768 (dari %d) agar muat VRAM T4", rawCtx)
			}
			return colab.SetupSpec{
				ModelName:    opt.ID,
				ModelAlias:   alias,
				GGUFURL:      opt.GGUFURL,
				MMProjURL:    opt.MMProjURL,
				ModelContext: ctxLen,
			}, &opt, contextNote
		}
		o.logger.Printf("[orchestrator] persisted SelectedModelID %q not found in catalog; falling back to default %s", selectedID, alias)
	}

	return colab.SetupSpec{
		ModelName:    alias,
		ModelAlias:   alias,
		ModelContext: rawCtx,
	}, nil, ""
}

// sweepOrphans unassigns orphaned/stale T4/GPU and CPU sessions (by endpoint ID)
// across active and inactive vault accounts while preserving:
//   - the currently active session on the current shift account
//   - any active or ready pre-provision session for the next shift
//   - any session that currently has a live SSH tunnel process connected
func (o *Orchestrator) sweepOrphans(ctx context.Context) {
	o.sweepMu.Lock()
	defer o.sweepMu.Unlock()

	st := o.store.Snapshot()
	if st.Stage == state.StageInstallingModel || st.Stage == state.StageLoadingVRAMTunnel || st.Switching {
		return
	}

	_, accounts, err := vault.Discover(o.cfg.VaultDir, 0)
	if err != nil {
		return
	}

	var activeSSHCmds []string
	if o.activeSSHFn != nil {
		activeSSHCmds = o.activeSSHFn()
	}

	o.preProvMu.Lock()
	preProvRunning := o.preProvActive
	o.preProvMu.Unlock()

	for _, acc := range accounts {
		if ctx.Err() != nil {
			return
		}
		// Never sweep an account currently running or holding a pre-provision session.
		if st.PreProvision != nil && acc.Name == st.PreProvision.AccountName &&
			(preProvRunning || st.PreProvision.Status == "provisioning" || st.PreProvision.Ready) {
			continue
		}

		sessions, listErr := o.backend.ListSessions(ctx, acc)
		if listErr != nil {
			continue
		}

		for _, s := range sessions {
			if s.Endpoint == "" {
				continue
			}
			if acc.Name == st.CurrentAccountName {
				if st.SessionEndpoint != "" && s.Endpoint == st.SessionEndpoint {
					continue
				}
				if st.SessionEndpoint == "" && st.SessionName != "" && s.Name == st.SessionName {
					continue
				}
			}
			if sessionHasActiveSSH(s, activeSSHCmds) {
				o.logger.Printf("[orchestrator] orphan sweep: skipping endpoint=%s (name=%s) on %s — active SSH process detected",
					s.Endpoint, s.Name, acc.Name)
				continue
			}

			o.logger.Printf("[orchestrator] orphan sweep: unassigning session endpoint=%s (name=%s, hw=%s) on account %s",
				s.Endpoint, s.Name, s.Hardware, acc.Name)
			if stopErr := o.backend.StopEndpoint(ctx, acc, s.Endpoint); stopErr != nil {
				o.logger.Printf("[orchestrator] orphan sweep failed for endpoint=%s on %s: %v",
					s.Endpoint, acc.Name, stopErr)
			}
		}
	}
}

func sessionHasActiveSSH(s colab.SessionInfo, activeSSHCmds []string) bool {
	if len(activeSSHCmds) == 0 || s.Endpoint == "" {
		return false
	}
	for _, cmd := range activeSSHCmds {
		if strings.Contains(cmd, s.Endpoint) {
			return true
		}
	}
	return false
}

