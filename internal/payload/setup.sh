#!/usr/bin/env bash
set -euo pipefail

WORKDIR="${COLAB_ROUTER_WORKDIR:-/root/.colab-router}"
MODEL_DIR="${WORKDIR}/models"
MODEL_NAME="${MODEL_NAME:-auto}"
MODEL_ALIAS="${MODEL_ALIAS:-}"
CONTEXT_LEN="${MODEL_CONTEXT:-32768}"

if [ -z "${MODEL_GGUF_URL:-}" ]; then
  MODEL_GGUF_URL="https://huggingface.co/mradermacher/Qwen-3-VL-8B-Instruct-heretic-GGUF/resolve/main/Qwen-3-VL-8B-Instruct-heretic.Q4_K_M.gguf"
  MMPROJ_GGUF_URL="${MMPROJ_GGUF_URL:-https://huggingface.co/mradermacher/Qwen-3-VL-8B-Instruct-heretic-GGUF/resolve/main/Qwen-3-VL-8B-Instruct-heretic.mmproj-Q8_0.gguf}"
else
  MMPROJ_GGUF_URL="${MMPROJ_GGUF_URL:-}"
fi

MODEL_FILE="${MODEL_DIR}/model.gguf"
MMPROJ_FILE="${MODEL_DIR}/mmproj.gguf"

mkdir -p "${MODEL_DIR}"

echo "[setup] Checking Ollama installation..."
if ! command -v ollama >/dev/null 2>&1; then
  if ! command -v zstd >/dev/null 2>&1; then
    echo "[setup] Installing zstd for Ollama extraction..."
    if command -v apt-get >/dev/null 2>&1; then
      DEBIAN_FRONTEND=noninteractive apt-get update -qq && DEBIAN_FRONTEND=noninteractive apt-get install -y -qq zstd
    fi
  fi
  echo "[setup] Installing Ollama..."
  curl -fsSL https://ollama.com/install.sh | sh
fi

if ! curl -fsS http://127.0.0.1:11434/api/tags >/dev/null 2>&1; then
  echo "[setup] Starting ollama serve (Flash Attention + KV Cache q8_0)..."
  OLLAMA_HOST=127.0.0.1:11434 OLLAMA_FLASH_ATTENTION=1 OLLAMA_KV_CACHE_TYPE=q8_0 \
    nohup ollama serve >/tmp/ollama.log 2>&1 &
  for _ in $(seq 1 30); do
    if curl -fsS http://127.0.0.1:11434/api/tags >/dev/null 2>&1; then
      break
    fi
    sleep 1
  done
fi

echo "[setup] Downloading model GGUF..."
curl -fL -C - --retry 5 --retry-delay 3 -o "${MODEL_FILE}" "${MODEL_GGUF_URL}"

if [ -n "${MMPROJ_GGUF_URL}" ]; then
  echo "[setup] Downloading mmproj GGUF..."
  curl -fL -C - --retry 5 --retry-delay 3 -o "${MMPROJ_FILE}" "${MMPROJ_GGUF_URL}"
  echo "[setup] Writing Modelfile with dual FROM lines (vision)..."
  cat > "${WORKDIR}/Modelfile" <<EOF
FROM ${MODEL_FILE}
FROM ${MMPROJ_FILE}
PARAMETER num_ctx ${CONTEXT_LEN}
EOF
else
  echo "[setup] Writing Modelfile (text-only)..."
  cat > "${WORKDIR}/Modelfile" <<EOF
FROM ${MODEL_FILE}
PARAMETER num_ctx ${CONTEXT_LEN}
EOF
fi

echo "[setup] Creating Ollama model ${MODEL_NAME}..."
ollama create "${MODEL_NAME}" -f "${WORKDIR}/Modelfile"

if [ -n "${MODEL_ALIAS}" ] && [ "${MODEL_ALIAS}" != "${MODEL_NAME}" ]; then
  echo "[setup] Registering alias ${MODEL_ALIAS} -> ${MODEL_NAME}..."
  ollama cp "${MODEL_NAME}" "${MODEL_ALIAS}" || echo "[setup] WARN: ollama cp ${MODEL_NAME} -> ${MODEL_ALIAS} failed (non-fatal)" >&2
fi

printf '%s' "${MODEL_NAME}" > "${WORKDIR}/active_model"
printf '%s' "${CONTEXT_LEN}" > "${WORKDIR}/active_context"

echo "[setup] Warming model into VRAM..."
curl -fsS http://127.0.0.1:11434/api/generate \
  -H "Content-Type: application/json" \
  -d "{\"model\":\"${MODEL_NAME}\",\"prompt\":\"\",\"keep_alive\":-1}" >/dev/null || true

echo "[setup] Verifying GPU offload via ollama ps..."
PS_OUT=$(ollama ps 2>/dev/null || true)
echo "${PS_OUT}"
if echo "${PS_OUT}" | grep -qi "CPU"; then
  echo "[setup] WARNING: Model tidak 100% GPU (sebagian layer jatuh ke CPU)!" >&2
fi

echo "[setup] Starting OpenAI-compatible gateway on 127.0.0.1:8000..."
pkill -f "gateway.py" >/dev/null 2>&1 || true
MODEL_NAME="${MODEL_NAME}" MODEL_CONTEXT="${CONTEXT_LEN}" GATEWAY_HOST="127.0.0.1" GATEWAY_PORT="8000" \
  nohup python3 "${WORKDIR}/gateway.py" >/tmp/colab_gateway.log 2>&1 &

for _ in $(seq 1 20); do
  if curl -fsS http://127.0.0.1:8000/v1/models >/dev/null 2>&1; then
    echo "[setup] Gateway is ready!"
    exit 0
  fi
  sleep 1
done

echo "[setup] Gateway failed to become ready" >&2
tail -n 30 /tmp/colab_gateway.log >&2 || true
exit 1
