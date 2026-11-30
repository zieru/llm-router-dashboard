package orchestrator

import (
	"context"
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
	UploadAndSetup(ctx context.Context, acc vault.Account, sessionName, modelName string, timeout time.Duration) error
	ReleaseSession(ctx context.Context, acc vault.Account, sessionName string) error
	StopEndpoint(ctx context.Context, acc vault.Account, endpoint string) error
	SwitchModel(ctx context.Context, acc vault.Account, sessionName, sshKeyPath, oldModel, targetModel, extraAlias, ggufURL, ggufFile, mmprojURL, mmprojFile string, modelContext int, timeout time.Duration) error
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
	cfg     *config.Config
	store   *state.Store
	backend ColabBackend
	tunnel  TunnelNotifier
	logger  *log.Logger
	httpCli *http.Client
	nowFn   func() time.Time

	triggerCh        chan struct{}
	shiftCh          chan shiftRequest
	verifyRetryDelay time.Duration

	sweepMu       sync.Mutex
	preProvMu     sync.Mutex
	preProvActive bool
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
	}
}

// TriggerClaim wakes the orchestrator to immediately try claiming a GPU
// without waiting for backoff. It never kills a healthy running GPU session.
func (o *Orchestrator) TriggerClaim() bool {
	st := o.store.Snapshot()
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

	o.verifyAdoptedSession(ctx)
	o.sweepOrphans(ctx)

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

	st := o.store.Snapshot()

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
		}
		return nil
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

		if err := o.backend.UploadAndSetup(ctx, nextAcc, o.cfg.SessionName, o.cfg.ModelName, o.cfg.SetupTimeout); err != nil {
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

		if err := o.backend.UploadAndSetup(ctx, acc, sess.Name, o.cfg.ModelName, o.cfg.SetupTimeout); err != nil {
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
		o.logger.Printf("[orchestrator] Stage 3 Loading VRAM + tunnel for %s (%s)", acc.Name, sess.Name)
		_ = o.store.Update(func(s *state.State) {
			s.Stage = state.StageLoadingVRAMTunnel
			s.Status = "loading_vram_tunnel"
			s.StageDetail = "Loading model into VRAM and activating SSH tunnel"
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
// unloading the previous model from VRAM first and marking state as "switching".
func (o *Orchestrator) SwitchModel(ctx context.Context, opt models.ModelOption) error {
	st := o.store.Snapshot()
	if st.SessionName == "" || st.CurrentAccountName == "" || st.Stage < state.StageLoadingVRAMTunnel {
		return errors.New("no active Colab session ready for model switch")
	}

	_, accounts, err := vault.Discover(o.cfg.VaultDir, 0)
	if err != nil {
		return err
	}
	acc, ok := findAccountByName(accounts, st.CurrentAccountName)
	if !ok {
		return fmt.Errorf("active account %q not found in vault", st.CurrentAccountName)
	}

	oldModel := st.ActiveModel
	if oldModel == "" {
		oldModel = o.cfg.ModelName
	}
	targetModel := o.cfg.ModelName // Keep gateway alias consistent for 9router

	o.logger.Printf("[orchestrator] switching model to %s (%s)", opt.Name, opt.Repo)
	_ = o.store.Update(func(s *state.State) {
		s.Switching = true
		s.Status = "switching"
		s.StageDetail = fmt.Sprintf("Switching model to %s (pausing tunnel, downloading & loading VRAM)...", opt.Name)
	})

	if o.tunnel != nil {
		o.logger.Printf("[orchestrator] pausing SSH tunnel before remote model switch")
		o.tunnel.PauseForMaintenance()
		defer func() {
			o.logger.Printf("[orchestrator] resuming SSH tunnel after model switch")
			o.tunnel.ResumeFromMaintenance()
		}()
	}

	ctxLen := config.ReadEnvInt(o.cfg.EnvPath, "MODEL_CONTEXT", o.cfg.ModelContext)
	if ctxLen <= 0 {
		ctxLen = 32768
	}
	if opt.SizeBytes > 7_500_000_000 && ctxLen > 32768 {
		o.logger.Printf("[orchestrator] capping num_ctx to 32768 for large model %s (size=%d bytes)", opt.ID, opt.SizeBytes)
		ctxLen = 32768
	}

	extraAlias := strings.TrimSpace(opt.ID)
	if extraAlias != "" && extraAlias != targetModel {
		o.logger.Printf("[orchestrator] running remote model switch on %s (%s) with dual alias: %s + %s (num_ctx=%d)", st.SessionName, acc.Name, targetModel, extraAlias, ctxLen)
	} else {
		o.logger.Printf("[orchestrator] running remote model switch on %s (%s) (num_ctx=%d)", st.SessionName, acc.Name, ctxLen)
	}
	err = o.backend.SwitchModel(
		ctx,
		acc,
		st.SessionName,
		o.cfg.SSHKeyPath,
		oldModel,
		targetModel,
		extraAlias,
		opt.GGUFURL,
		opt.GGUFFile,
		opt.MMProjURL,
		opt.MMProjFile,
		ctxLen,
		o.cfg.SetupTimeout,
	)
	if err != nil {
		o.logger.Printf("[orchestrator] model switch failed: %v", err)
		_ = o.store.Update(func(s *state.State) {
			s.Switching = false
			s.Status = "online"
			s.StageDetail = fmt.Sprintf("Model switch failed: %v", err)
		})
		return err
	}

	_ = o.store.Update(func(s *state.State) {
		s.Switching = false
		s.Status = "online"
		s.ActiveModel = targetModel
		s.ActiveModelSource = opt.Name
		s.StageDetail = fmt.Sprintf("Model switched to %s", opt.Name)
	})
	o.logger.Printf("[orchestrator] model switched to %s (alias %s)", opt.Name, targetModel)
	return nil
}

// sweepOrphans unassigns orphaned/stale T4/GPU and CPU sessions (by endpoint ID)
// across active and inactive vault accounts while preserving:
//   - the currently active session on the current shift account
//   - any active or ready pre-provision session for the next shift
func (o *Orchestrator) sweepOrphans(ctx context.Context) {
	o.sweepMu.Lock()
	defer o.sweepMu.Unlock()

	st := o.store.Snapshot()
	if st.Stage == state.StageInstallingModel {
		return
	}

	_, accounts, err := vault.Discover(o.cfg.VaultDir, 0)
	if err != nil {
		return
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

			o.logger.Printf("[orchestrator] orphan sweep: unassigning session endpoint=%s (name=%s, hw=%s) on account %s",
				s.Endpoint, s.Name, s.Hardware, acc.Name)
			if stopErr := o.backend.StopEndpoint(ctx, acc, s.Endpoint); stopErr != nil {
				o.logger.Printf("[orchestrator] orphan sweep failed for endpoint=%s on %s: %v",
					s.Endpoint, acc.Name, stopErr)
			}
		}
	}
}
