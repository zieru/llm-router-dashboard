#!/usr/bin/env bash
set -euo pipefail

WORKDIR="${COLAB_ROUTER_WORKDIR:-/root/.colab-router}"
MODEL_DIR="${WORKDIR}/models"
MODEL_NAME="${MODEL_NAME:-qwen3-vl-8b-heretic}"
CONTEXT_LEN="${MODEL_CONTEXT:-32768}"

MODEL_GGUF_URL="${MODEL_GGUF_URL:-https://huggingface.co/mradermacher/Qwen-3-VL-8B-Instruct-heretic-GGUF/resolve/main/Qwen-3-VL-8B-Instruct-heretic.Q4_K_M.gguf}"
MMPROJ_GGUF_URL="${MMPROJ_GGUF_URL:-https://huggingface.co/mradermacher/Qwen-3-VL-8B-Instruct-heretic-GGUF/resolve/main/Qwen-3-VL-8B-Instruct-heretic.mmproj-Q8_0.gguf}"

MODEL_FILE="${MODEL_DIR}/model.Q4_K_M.gguf"
MMPROJ_FILE="${MODEL_DIR}/mmproj.Q8_0.gguf"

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
  echo "[setup] Starting ollama serve..."
  OLLAMA_HOST=127.0.0.1:11434 nohup ollama serve >/tmp/ollama.log 2>&1 &
  for _ in $(seq 1 30); do
    if curl -fsS http://127.0.0.1:11434/api/tags >/dev/null 2>&1; then
      break
    fi
    sleep 1
  done
fi

echo "[setup] Downloading model GGUF..."
curl -fL -C - --retry 5 --retry-delay 3 -o "${MODEL_FILE}" "${MODEL_GGUF_URL}"

echo "[setup] Downloading mmproj GGUF..."
curl -fL -C - --retry 5 --retry-delay 3 -o "${MMPROJ_FILE}" "${MMPROJ_GGUF_URL}"

echo "[setup] Writing Modelfile with dual FROM lines (Ollama >= 0.34 compatible)..."
cat > "${WORKDIR}/Modelfile" <<EOF
FROM ${MODEL_FILE}
FROM ${MMPROJ_FILE}
PARAMETER num_ctx ${CONTEXT_LEN}
EOF

echo "[setup] Creating Ollama model ${MODEL_NAME}..."
ollama create "${MODEL_NAME}" -f "${WORKDIR}/Modelfile"

echo "[setup] Warming model into VRAM..."
curl -fsS http://127.0.0.1:11434/api/generate \
  -H "Content-Type: application/json" \
  -d "{\"model\":\"${MODEL_NAME}\",\"prompt\":\"\",\"keep_alive\":-1}" >/dev/null || true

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
