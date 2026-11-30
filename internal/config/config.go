package config

import (
	"bufio"
	"os"
	"strconv"
	"strings"
	"time"
)

// Config holds runtime configuration loaded from .env and environment variables.
type Config struct {
	EnvPath                 string
	VaultDir                string
	StateFile               string
	OrchestratorLog        string
	AccountCount           int
	ShiftMaxHours          float64
	PreProvisionBeforeHrs  float64
	SessionName            string
	ColabCLIBin            string
	ColabRuntimeDir        string
	KeyringPython          string
	SSHKeyPath             string
	TunnelLocalPort        int
	RemoteGatewayPort      int
	ControlAPIAddr         string
	DashboardAddr          string
	PublicEndpointURL      string
	APIKey                 string
	ModelName               string
	ModelContext            int
	AutoUpdate              bool
	AutoUpdateCheckInterval time.Duration
	ProbeInterval           time.Duration
	ProbeFailureThreshold   int
	ProvisionTimeout        time.Duration
	SetupTimeout            time.Duration
}

// Load reads .env (if present) and populates Config from environment variables.
func Load(envPath string) (*Config, error) {
	if envPath != "" {
		_ = loadDotEnv(envPath)
	}

	autoUpdateMins := getEnvInt("AUTO_UPDATE_CHECK_INTERVAL_MINUTES", 60)
	if autoUpdateMins <= 0 {
		autoUpdateMins = 60
	}

	cfg := &Config{
		EnvPath:                 envPath,
		VaultDir:                getEnv("VAULT_DIR", "vault"),
		StateFile:               getEnv("STATE_FILE", "state.json"),
		OrchestratorLog:         getEnv("ORCHESTRATOR_LOG", "orchestrator.log"),
		AccountCount:            getEnvInt("ACCOUNT_COUNT", 0),
		ShiftMaxHours:           getEnvFloat("SHIFT_MAX_HOURS", 3.5),
		PreProvisionBeforeHrs:   getEnvFloat("PRE_PROVISION_BEFORE_HOURS", 2.0),
		SessionName:             getEnv("SESSION_NAME", "colab_router_engine"),
		ColabCLIBin:             getEnv("COLAB_CLI_BIN", "colab"),
		ColabRuntimeDir:         getEnv("COLAB_RUNTIME_DIR", ".colab-accounts"),
		KeyringPython:           getEnv("KEYRING_PYTHON", "/home/zieru/colab-router/.venv/bin/python"),
		SSHKeyPath:              getEnv("SSH_KEY_PATH", "/home/zieru/.ssh/id_ed25519"),
		TunnelLocalPort:         getEnvInt("TUNNEL_LOCAL_PORT", 18000),
		RemoteGatewayPort:       getEnvInt("REMOTE_GATEWAY_PORT", 8000),
		ControlAPIAddr:          getEnv("CONTROL_API_ADDR", "127.0.0.1:18081"),
		DashboardAddr:           getEnv("DASHBOARD_ADDR", "127.0.0.1:18080"),
		PublicEndpointURL:       strings.TrimRight(getEnv("PUBLIC_ENDPOINT_URL", "http://127.0.0.1:18000/v1"), "/"),
		APIKey:                  getEnv("GDQ_API_KEY", ""),
		ModelName:               getEnv("MODEL_NAME", "qwen3-vl-8b-uncensored"),
		ModelContext:            getEnvInt("MODEL_CONTEXT", 32768),
		AutoUpdate:              getEnvBool("AUTO_UPDATE", true),
		AutoUpdateCheckInterval: time.Duration(autoUpdateMins) * time.Minute,
		ProbeInterval:           time.Duration(getEnvInt("TUNNEL_PROBE_INTERVAL_SEC", 60)) * time.Second,
		ProbeFailureThreshold:   getEnvInt("TUNNEL_PROBE_FAILURE_THRESHOLD", 3),
		ProvisionTimeout:        time.Duration(getEnvInt("PROVISION_TIMEOUT_SEC", 180)) * time.Second,
		SetupTimeout:            time.Duration(getEnvInt("SETUP_TIMEOUT_SEC", 1200)) * time.Second,
	}

	return cfg, nil
}

// ShiftDuration returns the configured shift duration.
func (c *Config) ShiftDuration() time.Duration {
	return time.Duration(c.ShiftMaxHours * float64(time.Hour))
}

// PreProvisionOffset returns how long before shift end pre-provisioning starts.
func (c *Config) PreProvisionOffset() time.Duration {
	return time.Duration(c.PreProvisionBeforeHrs * float64(time.Hour))
}

// LocalTunnelBaseURL returns the IPv4 local tunnel base URL.
func (c *Config) LocalTunnelBaseURL() string {
	return "http://127.0.0.1:" + strconv.Itoa(c.TunnelLocalPort)
}

func loadDotEnv(path string) error {
	f, err := os.Open(path)
	if err != nil {
		return err
	}
	defer f.Close()

	scanner := bufio.NewScanner(f)
	for scanner.Scan() {
		line := strings.TrimSpace(scanner.Text())
		if line == "" || strings.HasPrefix(line, "#") {
			continue
		}
		if strings.HasPrefix(line, "export ") {
			line = strings.TrimSpace(strings.TrimPrefix(line, "export "))
		}
		idx := strings.IndexByte(line, '=')
		if idx <= 0 {
			continue
		}
		key := strings.TrimSpace(line[:idx])
		val := strings.TrimSpace(line[idx+1:])
		if len(val) >= 2 && ((val[0] == '"' && val[len(val)-1] == '"') || (val[0] == '\'' && val[len(val)-1] == '\'')) {
			val = val[1 : len(val)-1]
		}
		if _, exists := os.LookupEnv(key); !exists {
			_ = os.Setenv(key, val)
		}
	}
	return scanner.Err()
}

func getEnv(key, fallback string) string {
	if v, ok := os.LookupEnv(key); ok && strings.TrimSpace(v) != "" {
		return strings.TrimSpace(v)
	}
	return fallback
}

func getEnvInt(key string, fallback int) int {
	if v, ok := os.LookupEnv(key); ok && strings.TrimSpace(v) != "" {
		if parsed, err := strconv.Atoi(strings.TrimSpace(v)); err == nil {
			return parsed
		}
	}
	return fallback
}

func getEnvFloat(key string, fallback float64) float64 {
	if v, ok := os.LookupEnv(key); ok && strings.TrimSpace(v) != "" {
		if parsed, err := strconv.ParseFloat(strings.TrimSpace(v), 64); err == nil {
			return parsed
		}
	}
	return fallback
}

func getEnvBool(key string, fallback bool) bool {
	if v, ok := os.LookupEnv(key); ok && strings.TrimSpace(v) != "" {
		switch strings.ToLower(strings.TrimSpace(v)) {
		case "1", "true", "yes", "on":
			return true
		case "0", "false", "no", "off":
			return false
		}
	}
	return fallback
}

// ReadEnvInt reads key directly from envPath (if present and valid), allowing
// runtime reloads of .env changes without restarting the router process.
func ReadEnvInt(envPath, key string, fallback int) int {
	if envPath != "" {
		if f, err := os.Open(envPath); err == nil {
			defer f.Close()
			scanner := bufio.NewScanner(f)
			for scanner.Scan() {
				line := strings.TrimSpace(scanner.Text())
				if line == "" || strings.HasPrefix(line, "#") {
					continue
				}
				if strings.HasPrefix(line, "export ") {
					line = strings.TrimSpace(strings.TrimPrefix(line, "export "))
				}
				idx := strings.IndexByte(line, '=')
				if idx <= 0 {
					continue
				}
				k := strings.TrimSpace(line[:idx])
				if k != key {
					continue
				}
				val := strings.TrimSpace(line[idx+1:])
				if len(val) >= 2 && ((val[0] == '"' && val[len(val)-1] == '"') || (val[0] == '\'' && val[len(val)-1] == '\'')) {
					val = val[1 : len(val)-1]
				}
				if parsed, pErr := strconv.Atoi(strings.TrimSpace(val)); pErr == nil {
					return parsed
				}
			}
		}
	}
	return getEnvInt(key, fallback)
}
