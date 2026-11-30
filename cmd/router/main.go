package main

import (
	"context"
	"errors"
	"flag"
	"fmt"
	"io"
	"log"
	"net/http"
	"os"
	"os/exec"
	"os/signal"
	"path/filepath"
	"sync"
	"syscall"
	"time"

	"github.com/zieru/llm-router-dashboard/internal/accounts"
	"github.com/zieru/llm-router-dashboard/internal/colab"
	"github.com/zieru/llm-router-dashboard/internal/config"
	"github.com/zieru/llm-router-dashboard/internal/control"
	"github.com/zieru/llm-router-dashboard/internal/dashboard"
	"github.com/zieru/llm-router-dashboard/internal/models"
	"github.com/zieru/llm-router-dashboard/internal/orchestrator"
	"github.com/zieru/llm-router-dashboard/internal/state"
	"github.com/zieru/llm-router-dashboard/internal/tunnel"
	"github.com/zieru/llm-router-dashboard/internal/updater"
)

func main() {
	envFile := flag.String("env", ".env", "Path to .env file")
	doUpdate := flag.Bool("update", false, "Check GitHub Releases for a newer linux/amd64 binary, verify checksum, update, and restart service")
	rollbackWatch := flag.Bool("rollback-watch", false, "Internal rollback watchdog")
	flag.Parse()

	if *rollbackWatch && flag.NArg() >= 3 {
		_ = updater.RollbackWatch(flag.Arg(0), flag.Arg(1), flag.Arg(2), 20*time.Second)
		return
	}

	if *doUpdate {
		ctx, cancel := context.WithTimeout(context.Background(), 3*time.Minute)
		defer cancel()
		_, msg, err := updater.New().Run(ctx, "")
		if err != nil {
			fmt.Fprintf(os.Stderr, "update failed: %v\n", err)
			os.Exit(1)
		}
		fmt.Println(msg)
		return
	}

	subcmd := "all"
	if flag.NArg() > 0 {
		subcmd = flag.Arg(0)
	}

	cfg, err := config.Load(*envFile)
	if err != nil {
		fmt.Fprintf(os.Stderr, "failed to load config: %v\n", err)
		os.Exit(1)
	}

	logger, logClose := setupLogger(cfg.OrchestratorLog)
	defer logClose()

	store, err := state.NewStore(cfg.StateFile)
	if err != nil {
		logger.Fatalf("failed to initialize state store: %v", err)
	}

	ctx, stop := signal.NotifyContext(context.Background(), syscall.SIGINT, syscall.SIGTERM)
	defer stop()

	var reexecMu sync.Mutex
	var reexecExe, reexecBak string
	triggerReexec := func(exePath, bakPath string) {
		reexecMu.Lock()
		reexecExe = exePath
		reexecBak = bakPath
		reexecMu.Unlock()
		logger.Printf("[updater] shutting down tunnel and HTTP servers for in-place re-exec (PID %d preserved)", os.Getpid())
		stop()
	}

	colabCli := colab.NewClient(cfg.ColabCLIBin, cfg.KeyringPython)
	colabCli.SetSSHKeyPath(cfg.SSHKeyPath)
	colabCli.SetModelContext(cfg.ModelContext)
	cachePath := "models_cache.json"
	if cfg.StateFile != "" {
		cachePath = filepath.Join(filepath.Dir(cfg.StateFile), "models_cache.json")
	}
	modelMgr := models.NewManager(cachePath)
	accountMgr := accounts.NewManager(cfg.VaultDir, cfg.ColabCLIBin)

	switch subcmd {
	case "orchestrator":
		orch := orchestrator.New(cfg, store, colabCli, nil, logger)
		orch.SetModelManager(modelMgr)
		ctrlSrv := control.NewServer(cfg.APIKey, store, orch, logger)
		ctrlSrv.SetModelManager(modelMgr)
		ctrlSrv.SetAccountManager(accountMgr)
		ctrlSrv.SetLogPath(cfg.OrchestratorLog)
		ctrlSrv.SetTunnelBaseURL(cfg.LocalTunnelBaseURL())
		ctrlSrv.SetOnUpdateRestart(triggerReexec)
		autoUpd := updater.NewAutoUpdater(updater.New(), store, cfg.AutoUpdate, cfg.AutoUpdateCheckInterval, logger, triggerReexec)
		var wg sync.WaitGroup
		wg.Add(3)
		go func() {
			defer wg.Done()
			orch.Run(ctx)
		}()
		go func() {
			defer wg.Done()
			serveHTTP(ctx, cfg.ControlAPIAddr, ctrlSrv.Handler(), logger, "control-api")
		}()
		go func() {
			defer wg.Done()
			autoUpd.Run(ctx)
		}()
		wg.Wait()

	case "tunnel":
		sup := tunnel.NewSupervisor(cfg, store, colabCli, logger)
		sup.Run(ctx)

	case "dashboard":
		dashSrv := dashboard.NewServer(cfg, store, logger)
		serveHTTP(ctx, cfg.DashboardAddr, dashSrv.Handler(), logger, "dashboard")

	case "all":
		sup := tunnel.NewSupervisor(cfg, store, colabCli, logger)
		orch := orchestrator.New(cfg, store, colabCli, sup, logger)
		orch.SetModelManager(modelMgr)
		ctrlSrv := control.NewServer(cfg.APIKey, store, orch, logger)
		ctrlSrv.SetModelManager(modelMgr)
		ctrlSrv.SetAccountManager(accountMgr)
		ctrlSrv.SetLogPath(cfg.OrchestratorLog)
		ctrlSrv.SetTunnelBaseURL(cfg.LocalTunnelBaseURL())
		ctrlSrv.SetOnUpdateRestart(triggerReexec)
		dashSrv := dashboard.NewServer(cfg, store, logger)
		autoUpd := updater.NewAutoUpdater(updater.New(), store, cfg.AutoUpdate, cfg.AutoUpdateCheckInterval, logger, triggerReexec)

		var wg sync.WaitGroup
		wg.Add(5)
		go func() {
			defer wg.Done()
			sup.Run(ctx)
		}()
		go func() {
			defer wg.Done()
			orch.Run(ctx)
		}()
		go func() {
			defer wg.Done()
			serveHTTP(ctx, cfg.ControlAPIAddr, ctrlSrv.Handler(), logger, "control-api")
		}()
		go func() {
			defer wg.Done()
			serveHTTP(ctx, cfg.DashboardAddr, dashSrv.Handler(), logger, "dashboard")
		}()
		go func() {
			defer wg.Done()
			autoUpd.Run(ctx)
		}()
		wg.Wait()

	default:
		fmt.Fprintf(os.Stderr, "unknown subcommand %q (expected: all | orchestrator | tunnel | dashboard)\n", subcmd)
		os.Exit(2)
	}

	reexecMu.Lock()
	exe, bak := reexecExe, reexecBak
	reexecMu.Unlock()
	if exe != "" {
		if bak != "" {
			healthURL := "http://" + cfg.ControlAPIAddr + "/api/health"
			watchCmd := exec.Command(bak, "-rollback-watch", exe, bak, healthURL)
			watchCmd.SysProcAttr = &syscall.SysProcAttr{Setsid: true}
			_ = watchCmd.Start()
		}
		logger.Printf("[updater] executing new binary %s (PID %d)", exe, os.Getpid())
		logClose()
		if err := syscall.Exec(exe, os.Args, os.Environ()); err != nil {
			fmt.Fprintf(os.Stderr, "re-exec failed: %v\n", err)
			os.Exit(1)
		}
	}
}

func setupLogger(logPath string) (*log.Logger, func()) {
	if logPath == "" {
		return log.New(os.Stdout, "", log.LstdFlags), func() {}
	}
	f, err := os.OpenFile(logPath, os.O_CREATE|os.O_WRONLY|os.O_APPEND, 0o640)
	if err != nil {
		return log.New(os.Stdout, "", log.LstdFlags), func() {}
	}
	mw := io.MultiWriter(os.Stdout, f)
	return log.New(mw, "", log.LstdFlags), func() { _ = f.Close() }
}

func serveHTTP(ctx context.Context, addr string, handler http.Handler, logger *log.Logger, name string) {
	srv := &http.Server{
		Addr:              addr,
		Handler:           handler,
		ReadHeaderTimeout: 10 * time.Second,
	}

	go func() {
		<-ctx.Done()
		shutCtx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
		defer cancel()
		_ = srv.Shutdown(shutCtx)
	}()

	logger.Printf("[%s] listening on http://%s", name, addr)
	if err := srv.ListenAndServe(); err != nil && !errors.Is(err, http.ErrServerClosed) {
		logger.Printf("[%s] server error: %v", name, err)
	}
}
