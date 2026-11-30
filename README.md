# Colab LLM Router & Dashboard (Go)

A simple, robust Go implementation of a multi-account Google Colab Tesla T4 LLM router with an OpenAI-compatible gateway and web dashboard. Designed to run directly on a Linux VPS without Docker, ngrok, or paid services.

## Features

- **Multi-account vault**: Discovers `vault/<name>/token.json` (enforcing mode `0600`) and rotates across `ACCOUNT_COUNT` accounts.
- **Free Tesla T4 provisioning**: Uses `google-colab-cli` (`colab new`) with fixed session name `colab_router_engine`, handling `Service Unavailable`, timeout orphan adoption, and `too many active sessions`.
- **Automated model setup**: Uploads `gateway.py` and `setup.sh` to install Ollama, download `mradermacher/Qwen-3-VL-8B-Instruct-heretic` (`Q4_K_M` + `mmproj Q8_0`), create the Ollama model with **dual `FROM` lines** (compatible with Ollama >= 0.34, `num_ctx 32768`), and start an OpenAI-compatible gateway on `127.0.0.1:8000` forwarding `tools` and `response_format` (JSON mode) and serving `/v1/models`, `/v1/chat/completions`, and `/ps`.
- **Self-healing SSH tunnel**: Forwards `127.0.0.1:18000 -> 127.0.0.1:8000` (explicit IPv4 to avoid `localhost` IPv6 `::1` connection refused errors) using `colab ssh --proxy-mode`, restarts on session changes, and probes `/v1/models` every minute (auto-restarting after 3 consecutive failures).
- **Make-before-break rotation**: Rotates every `SHIFT_MAX_HOURS` (default `3.5h`), pre-provisioning the next account 2 hours before rotation for zero-downtime switching, with break-before-make fallback and per-account exponential backoff (`5, 10, 20, 40, 60` minutes).
- **Web Dashboard & Control API**: 4-stage pipeline view, Gateway/GPU/Orchestrator/Session/Vault cards, shift progress bar, manual shift change with confirmation, and manual GPU claim.

## Prerequisites

- Go 1.24+
- `google-colab-cli` (`colab` on `PATH`)
- OpenSSH (`ssh`, `scp`)
- `nginx` (for public HTTPS/Bearer auth exposure at `llm.example.com/v1`)

## Setup

### 1. Environment (`.env`)

Copy `.env.example` to `.env` and set `GDQ_API_KEY`:

```bash
cp .env.example .env
# Edit .env and set GDQ_API_KEY
```

### 2. Vault Tokens

Place each Google account's OAuth token at `vault/<name>/token.json` with mode `600`:

```bash
mkdir -p vault/account1 vault/account2
chmod 700 vault/account1 vault/account2
chmod 600 vault/account1/token.json vault/account2/token.json
```

Set `ACCOUNT_COUNT` in `.env` to limit how many discovered accounts are used (`0` uses all).

### 3. Build

```bash
go build -o bin/router ./cmd/router
```

## Running

### Single-process mode (recommended)

Runs the orchestrator, tunnel supervisor, Control API (`127.0.0.1:18081`), and Dashboard (`127.0.0.1:18080`) together:

```bash
./bin/router all
```

### Separate processes (e.g. systemd)

You can also run each component independently (they coordinate via `state.json`):

```bash
./bin/router orchestrator   # Runs orchestrator loop + Control API (127.0.0.1:18081)
./bin/router tunnel         # Runs SSH tunnel supervisor + 1-min /v1/models probe
./bin/router dashboard      # Runs web UI (127.0.0.1:18080)
```

Logs are written to `orchestrator.log` (and stdout), and state is persisted in `state.json`.

### OpenRC Service (Alpine Linux)

Install the binary to `/usr/local/bin/router` and copy [deploy/openrc/colab-router](deploy/openrc/colab-router) to `/etc/init.d/colab-router`:

```sh
install -m 0755 router /usr/local/bin/router
install -m 0755 deploy/openrc/colab-router /etc/init.d/colab-router
rc-update add colab-router default
rc-service colab-router start
```

### Self-Update (`--update`)

To update the VPS binary from the `latest` GitHub Release (verifying `router.sha256` and restarting `colab-router` without touching `.env`, `state.json`, or `vault/`):

```sh
/usr/local/bin/router --update
```

### Nginx

See [deploy/nginx.conf](deploy/nginx.conf) for exposing `llm.example.com/v1` and proxying the dashboard. `nginx` only proxies requests to `127.0.0.1:18000` without checking tokens; Bearer authentication is handled by the gateway (and Control API) using `GDQ_API_KEY` configured in `.env`.

## Manual Controls & Control API (`127.0.0.1:18081`)

All Control API endpoints require `Authorization: Bearer <GDQ_API_KEY>`:

- `GET /api/health` — Returns current orchestrator state.
- `POST /api/trigger` — **Claim GPU now**: wakes the orchestrator and clears backoff so it immediately attempts to claim a GPU (never kills an already healthy running GPU session).
- `POST /api/shift` — **Manual shift change**: body `{"account_index": 1}`. Releases the current session and provisions with the chosen account (falling back to another account if usage-limited). Expect ~5–10 minutes of downtime while the new session boots.
- `POST /api/models/switch` — **Switch Model**: body `{"model_id": "..."}`. Downloads a T4-compatible GGUF model inside the active Colab session, unloads the old model from VRAM, creates the Ollama model (dual-`FROM` for vision), and loads it into VRAM.
- `GET /api/accounts/oauth-url` & `POST /api/accounts/add` — **Add Account**: generates the Google OAuth URL (`redirect_uri=http://localhost:8080`), exchanges the authorization code via direct POST, and saves `vault/shiftN/token.json` (mode `0600`).

In the web dashboard (`http://127.0.0.1:18080`), enter `GDQ_API_KEY` in the top bar to enable **Claim GPU now**, **Switch to this shift**, **Switch Model**, and **Tambah Akun**. The dashboard also displays live **Token Usage** (total & today input/output tokens from `/usage`).
