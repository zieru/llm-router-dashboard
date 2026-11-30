package updater

import (
	"context"
	"log"
	"time"

	"github.com/zieru/llm-router-dashboard/internal/state"
)

// AutoUpdater periodically checks GitHub Releases and applies in-place updates
// only when the router is Stage 4 Online and not switching/provisioning.
type AutoUpdater struct {
	updater        *Updater
	store          *state.Store
	defaultEnabled bool
	interval       time.Duration
	exePath        string
	logger         *log.Logger
	onRestart      func(exePath, bakPath string)
}

// NewAutoUpdater creates a periodic auto-update supervisor.
func NewAutoUpdater(
	u *Updater,
	store *state.Store,
	defaultEnabled bool,
	interval time.Duration,
	logger *log.Logger,
	onRestart func(exePath, bakPath string),
) *AutoUpdater {
	if u == nil {
		u = New()
	}
	if interval <= 0 {
		interval = 60 * time.Minute
	}
	if logger == nil {
		logger = log.Default()
	}
	return &AutoUpdater{
		updater:        u,
		store:          store,
		defaultEnabled: defaultEnabled,
		interval:       interval,
		logger:         logger,
		onRestart:      onRestart,
	}
}

// Run starts the periodic auto-update loop until ctx is canceled.
func (a *AutoUpdater) Run(ctx context.Context) {
	a.logger.Printf("[auto-update] loop started (default_enabled=%v, interval=%s)", a.defaultEnabled, a.interval)
	ticker := time.NewTicker(a.interval)
	defer ticker.Stop()

	for {
		select {
		case <-ctx.Done():
			return
		case <-ticker.C:
			if a.CheckAndApply(ctx) {
				return
			}
		}
	}
}

// CheckAndApply performs a single auto-update check and triggers in-place re-exec
// if a newer binary is available and the router is safely Stage 4 Online.
func (a *AutoUpdater) CheckAndApply(ctx context.Context) bool {
	st := a.store.Snapshot()
	if st.Paused {
		a.logger.Printf("[auto-update] check skipped: router is paused/stopped")
		return false
	}
	if !st.IsAutoUpdateEnabled(a.defaultEnabled) {
		a.logger.Printf("[auto-update] check skipped: auto-update is disabled")
		return false
	}
	if st.Stage != state.StageOnline || st.Switching {
		a.logger.Printf("[auto-update] check skipped: session not idle online (stage=%d, switching=%v)", st.Stage, st.Switching)
		return false
	}

	a.logger.Printf("[auto-update] checking GitHub release for updates...")
	chk, err := a.updater.Check(ctx, a.exePath)
	if err != nil {
		a.logger.Printf("[auto-update] check failed: %v", err)
		return false
	}
	if !chk.UpdateAvailable {
		a.logger.Printf("[auto-update] already up to date (sha256: %s)", chk.CurrentShort)
		return false
	}

	a.logger.Printf("[auto-update] new release available (%s -> %s); preparing update...", chk.CurrentShort, chk.LatestShort)

	// Re-verify safety guard right before replacing the binary.
	st = a.store.Snapshot()
	if !st.IsAutoUpdateEnabled(a.defaultEnabled) || st.Stage != state.StageOnline || st.Switching {
		a.logger.Printf("[auto-update] aborted before apply: state changed (enabled=%v, stage=%d, switching=%v)",
			st.IsAutoUpdateEnabled(a.defaultEnabled), st.Stage, st.Switching)
		return false
	}

	res, err := a.updater.PrepareUpdate(ctx, a.exePath)
	if err != nil {
		a.logger.Printf("[auto-update] update failed: %v", err)
		return false
	}
	if !res.Updated {
		a.logger.Printf("[auto-update] %s", res.Message)
		return false
	}

	a.logger.Printf("[auto-update] binary updated to sha256 %s; triggering in-place re-exec with rollback watch", res.NewShort)
	if a.onRestart != nil {
		a.onRestart(res.ExePath, res.BackupPath)
	}
	return true
}
