#!/usr/bin/env python3
"""
Lightweight OpenAI-compatible gateway for Ollama running inside Google Colab.
Listens on 127.0.0.1:8000 (IPv4) and exposes:
  - GET  /v1/models
  - POST /v1/chat/completions (forwards tools, tool_choice, response_format, stream)
  - GET  /ps (GPU type, VRAM usage, model in VRAM, engine, context)
"""

import json
import os
import subprocess
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

OLLAMA_BASE = os.environ.get("OLLAMA_BASE_URL", "http://127.0.0.1:11434")
MODEL_NAME = os.environ.get("MODEL_NAME", "qwen3-vl-8b-heretic")
CONTEXT_LEN = int(os.environ.get("MODEL_CONTEXT", "32768"))
LISTEN_HOST = os.environ.get("GATEWAY_HOST", "127.0.0.1")
LISTEN_PORT = int(os.environ.get("GATEWAY_PORT", "8000"))


def query_nvidia_smi():
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.used,memory.total",
                "--format=csv,noheader,nounits",
            ],
            stderr=subprocess.DEVNULL,
            timeout=5,
        ).decode("utf-8", errors="replace").strip()
        if not out:
            return None
        line = out.splitlines()[0]
        parts = [p.strip() for p in line.split(",")]
        if len(parts) >= 3:
            return {
                "gpu_type": parts[0],
                "vram_used_mb": int(float(parts[1])),
                "vram_total_mb": int(float(parts[2])),
                "vram_used": f"{float(parts[1]) / 1024:.1f} GiB / {float(parts[2]) / 1024:.1f} GiB",
            }
    except Exception:
        pass
    return None


def query_ollama_ps():
    req = urllib.request.Request(f"{OLLAMA_BASE}/api/ps", method="GET")
    try:
        with urllib.request.urlopen(req, timeout=5) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except Exception:
        return {"models": []}


def query_ollama_version():
    req = urllib.request.Request(f"{OLLAMA_BASE}/api/version", method="GET")
    try:
        with urllib.request.urlopen(req, timeout=3) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            return f"Ollama {data.get('version', '')}".strip()
    except Exception:
        return "Ollama"


class GatewayHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, format, *args):
        pass

    def _send_json(self, code, payload):
        body = json.dumps(payload).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        path = self.path.split("?", 1)[0]
        if path in ("/v1/models", "/models"):
            self._handle_models()
        elif path in ("/ps", "/v1/ps"):
            self._handle_ps()
        elif path in ("/health", "/"):
            self._send_json(200, {"status": "ok", "model": MODEL_NAME})
        else:
            self._send_json(404, {"error": {"message": "not found"}})

    def do_POST(self):
        path = self.path.split("?", 1)[0]
        if path == "/v1/chat/completions":
            self._handle_chat_completions()
        else:
            self._send_json(404, {"error": {"message": "not found"}})

    def _handle_models(self):
        try:
            req = urllib.request.Request(f"{OLLAMA_BASE}/v1/models", method="GET")
            with urllib.request.urlopen(req, timeout=10) as resp:
                raw = resp.read()
                self.send_response(resp.status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)
        except Exception as exc:
            self._send_json(502, {"error": {"message": f"ollama unavailable: {exc}"}})

    def _handle_ps(self):
        gpu = query_nvidia_smi() or {
            "gpu_type": "Unknown",
            "vram_used_mb": 0,
            "vram_total_mb": 0,
            "vram_used": "N/A",
        }
        ps_data = query_ollama_ps()
        models = ps_data.get("models") or []
        model_in_vram = ""
        if models:
            model_in_vram = models[0].get("name") or models[0].get("model") or ""
        payload = {
            "gpu_type": gpu["gpu_type"],
            "vram_used": gpu["vram_used"],
            "vram_used_mb": gpu["vram_used_mb"],
            "vram_total_mb": gpu["vram_total_mb"],
            "model_in_vram": model_in_vram,
            "engine": query_ollama_version(),
            "context": CONTEXT_LEN,
            "models": models,
        }
        self._send_json(200, payload)

    def _handle_chat_completions(self):
        length = int(self.headers.get("Content-Length", "0"))
        raw_body = self.rfile.read(length) if length > 0 else b"{}"
        try:
            req_json = json.loads(raw_body.decode("utf-8"))
        except Exception as exc:
            self._send_json(400, {"error": {"message": f"invalid JSON: {exc}"}})
            return

        if not req_json.get("model"):
            req_json["model"] = MODEL_NAME

        # Ensure context length is respected via options if not explicitly overridden.
        options = req_json.setdefault("options", {})
        options.setdefault("num_ctx", CONTEXT_LEN)

        # Explicitly preserve tools, tool_choice, and response_format (JSON mode)
        # when forwarding to Ollama's OpenAI-compatible /v1/chat/completions endpoint.
        is_stream = bool(req_json.get("stream", False))
        forward_body = json.dumps(req_json).encode("utf-8")

        req = urllib.request.Request(
            f"{OLLAMA_BASE}/v1/chat/completions",
            data=forward_body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=600) as resp:
                if is_stream:
                    self.send_response(resp.status)
                    self.send_header("Content-Type", "text/event-stream")
                    self.send_header("Cache-Control", "no-cache")
                    self.send_header("Connection", "close")
                    self.end_headers()
                    while True:
                        chunk = resp.read(4096)
                        if not chunk:
                            break
                        self.wfile.write(chunk)
                        self.wfile.flush()
                else:
                    data = resp.read()
                    self.send_response(resp.status)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(data)))
                    self.end_headers()
                    self.wfile.write(data)
        except urllib.error.HTTPError as err:
            err_body = err.read()
            self.send_response(err.code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(err_body)))
            self.end_headers()
            self.wfile.write(err_body)
        except Exception as exc:
            self._send_json(502, {"error": {"message": f"upstream error: {exc}"}})


def main():
    server = ThreadingHTTPServer((LISTEN_HOST, LISTEN_PORT), GatewayHandler)
    print(f"colab-router gateway listening on http://{LISTEN_HOST}:{LISTEN_PORT}", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
