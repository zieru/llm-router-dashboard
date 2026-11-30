#!/usr/bin/env python3
"""
Lightweight OpenAI-compatible gateway for Ollama running inside Google Colab.
Listens on 127.0.0.1:8000 (IPv4) and exposes:
  - GET  /v1/models
  - POST /v1/chat/completions (forwards tools, tool_choice, response_format, stream)
  - GET  /ps (GPU type, VRAM usage, model in VRAM, engine, context)
  - GET  /usage (accumulated input/output token counts, overall and per day)
  - GET  /vm-stats (realtime GPU, VRAM, CPU, RAM, disk, uptime with ~2.5s cache)
"""

import datetime
import json
import os
import subprocess
import threading
import time
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

OLLAMA_BASE = os.environ.get("OLLAMA_BASE_URL", "http://127.0.0.1:11434")
DEFAULT_MODEL_NAME = os.environ.get("MODEL_NAME", "qwen3-vl-8b-uncensored")
ACTIVE_MODEL_FILE = os.environ.get("ACTIVE_MODEL_FILE", "/root/.colab-router/active_model")
ACTIVE_CONTEXT_FILE = os.environ.get("ACTIVE_CONTEXT_FILE", "/root/.colab-router/active_context")
USAGE_FILE = os.environ.get("USAGE_FILE", "/root/.colab-router/usage.json")
CONTEXT_LEN = int(os.environ.get("MODEL_CONTEXT", "32768"))
LISTEN_HOST = os.environ.get("GATEWAY_HOST", "127.0.0.1")
LISTEN_PORT = int(os.environ.get("GATEWAY_PORT", "8000"))

_usage_lock = threading.Lock()
_vm_stats_lock = threading.Lock()
_vm_stats_cache = {"ts": 0.0, "data": None}
_prev_cpu_sample = None
_start_monotonic = time.monotonic()


def get_active_context():
    try:
        with open(ACTIVE_CONTEXT_FILE, "r", encoding="utf-8") as f:
            val = int(f.read().strip())
            if val > 0:
                return val
    except Exception:
        pass
    return CONTEXT_LEN


def get_active_model():
    try:
        with open(ACTIVE_MODEL_FILE, "r", encoding="utf-8") as f:
            val = f.read().strip()
            if val:
                return val
    except Exception:
        pass
    return DEFAULT_MODEL_NAME


def _load_usage_unlocked():
    try:
        with open(USAGE_FILE, "r", encoding="utf-8") as f:
            data = json.load(f)
            if isinstance(data, dict):
                data.setdefault("total_in", 0)
                data.setdefault("total_out", 0)
                data.setdefault("daily", {})
                return data
    except Exception:
        pass
    return {"total_in": 0, "total_out": 0, "daily": {}}


def record_usage(tokens_in, tokens_out):
    if tokens_in <= 0 and tokens_out <= 0:
        return
    today = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d")
    with _usage_lock:
        data = _load_usage_unlocked()
        data["total_in"] = int(data.get("total_in", 0)) + int(tokens_in)
        data["total_out"] = int(data.get("total_out", 0)) + int(tokens_out)
        daily = data.setdefault("daily", {})
        day_entry = daily.setdefault(today, {"in": 0, "out": 0})
        day_entry["in"] = int(day_entry.get("in", 0)) + int(tokens_in)
        day_entry["out"] = int(day_entry.get("out", 0)) + int(tokens_out)
        data["updated_at"] = datetime.datetime.now(datetime.timezone.utc).isoformat()
        os.makedirs(os.path.dirname(USAGE_FILE) or ".", exist_ok=True)
        tmp = USAGE_FILE + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)
        os.replace(tmp, USAGE_FILE)


def get_usage():
    with _usage_lock:
        return _load_usage_unlocked()


def extract_token_counts(obj):
    if not isinstance(obj, dict):
        return 0, 0
    # Native Ollama fields (prompt_eval_count / eval_count)
    in_tok = int(obj.get("prompt_eval_count") or 0)
    out_tok = int(obj.get("eval_count") or 0)
    # OpenAI-compatible usage object
    usage = obj.get("usage")
    if isinstance(usage, dict):
        in_tok = max(in_tok, int(usage.get("prompt_tokens") or usage.get("prompt_eval_count") or 0))
        out_tok = max(out_tok, int(usage.get("completion_tokens") or usage.get("eval_count") or 0))
    return in_tok, out_tok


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


def _read_cpu_percent():
    global _prev_cpu_sample
    try:
        with open("/proc/stat", "r", encoding="utf-8") as f:
            line = f.readline().strip()
        parts = line.split()
        if parts[0] != "cpu":
            return 0.0
        vals = [int(x) for x in parts[1:]]
        idle = vals[3] + (vals[4] if len(vals) > 4 else 0)
        total = sum(vals)
        if _prev_cpu_sample is None:
            _prev_cpu_sample = (total, idle)
            return 0.0
        prev_total, prev_idle = _prev_cpu_sample
        _prev_cpu_sample = (total, idle)
        dt = total - prev_total
        di = idle - prev_idle
        if dt <= 0:
            return 0.0
        return round(max(0.0, min(100.0, (dt - di) * 100.0 / dt)), 1)
    except Exception:
        return 0.0


def _read_mem_mb():
    try:
        info = {}
        with open("/proc/meminfo", "r", encoding="utf-8") as f:
            for line in f:
                if ":" in line:
                    k, v = line.split(":", 1)
                    num = int(v.strip().split()[0])
                    info[k.strip()] = num
        total_kb = info.get("MemTotal", 0)
        avail_kb = info.get("MemAvailable", info.get("MemFree", 0))
        used_kb = max(0, total_kb - avail_kb)
        return used_kb // 1024, total_kb // 1024
    except Exception:
        return 0, 0


def _read_disk_gb():
    try:
        st = os.statvfs("/")
        total = st.f_blocks * st.f_frsize
        free = st.f_bavail * st.f_frsize
        used = max(0, total - free)
        gb = 1024 ** 3
        return round(used / gb, 1), round(total / gb, 1)
    except Exception:
        return 0.0, 0.0


def _read_uptime_seconds():
    try:
        with open("/proc/uptime", "r", encoding="utf-8") as f:
            return int(float(f.read().split()[0]))
    except Exception:
        return int(time.monotonic() - _start_monotonic)


def _query_nvidia_vm_stats():
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=utilization.gpu,temperature.gpu,power.draw,memory.used,memory.total",
                "--format=csv,noheader,nounits",
            ],
            stderr=subprocess.DEVNULL,
            timeout=5,
        ).decode("utf-8", errors="replace").strip()
        if not out:
            return {}
        parts = [p.strip() for p in out.splitlines()[0].split(",")]
        if len(parts) >= 5:
            def _num(s, default=0.0):
                try:
                    return float(s)
                except Exception:
                    return default
            return {
                "gpu_util_percent": round(_num(parts[0]), 1),
                "gpu_temp_c": round(_num(parts[1]), 1),
                "gpu_power_w": round(_num(parts[2]), 1),
                "vram_used_mb": int(_num(parts[3])),
                "vram_total_mb": int(_num(parts[4])),
            }
    except Exception:
        pass
    return {}


def get_vm_stats():
    now = time.monotonic()
    with _vm_stats_lock:
        if _vm_stats_cache["data"] is not None and (now - _vm_stats_cache["ts"]) < 2.5:
            return _vm_stats_cache["data"]

        gpu = _query_nvidia_vm_stats()
        ram_used, ram_total = _read_mem_mb()
        disk_used, disk_total = _read_disk_gb()
        data = {
            "gpu_util_percent": gpu.get("gpu_util_percent", 0.0),
            "gpu_temp_c": gpu.get("gpu_temp_c", 0.0),
            "gpu_power_w": gpu.get("gpu_power_w", 0.0),
            "vram_used_mb": gpu.get("vram_used_mb", 0),
            "vram_total_mb": gpu.get("vram_total_mb", 0),
            "cpu_percent": _read_cpu_percent(),
            "ram_used_mb": ram_used,
            "ram_total_mb": ram_total,
            "disk_used_gb": disk_used,
            "disk_total_gb": disk_total,
            "uptime_seconds": _read_uptime_seconds(),
        }
        _vm_stats_cache["ts"] = now
        _vm_stats_cache["data"] = data
        return data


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
        elif path in ("/usage", "/v1/usage"):
            self._send_json(200, get_usage())
        elif path in ("/vm-stats", "/v1/vm-stats"):
            self._send_json(200, get_vm_stats())
        elif path in ("/health", "/"):
            self._send_json(200, {"status": "ok", "model": get_active_model()})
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
        processor = ""
        gpu_percent = 0
        offload_warning = ""
        if models:
            m0 = models[0]
            model_in_vram = m0.get("name") or m0.get("model") or ""
            total_size = int(m0.get("size") or 0)
            vram_size = int(m0.get("size_vram") or 0)
            if total_size > 0:
                gpu_percent = min(100, max(0, round((vram_size * 100.0) / total_size)))
                cpu_percent = 100 - gpu_percent
                if cpu_percent == 0:
                    processor = "100% GPU"
                elif gpu_percent == 0:
                    processor = "100% CPU"
                    offload_warning = "WARNING: Model berjalan 100% CPU (tidak di GPU) — kecepatan sangat lambat!"
                else:
                    processor = f"{cpu_percent}%/{gpu_percent}% CPU/GPU"
                    offload_warning = f"WARNING: Model tidak 100% GPU ({processor}) — layer jatuh ke CPU, kecepatan turun drastis!"
        payload = {
            "gpu_type": gpu["gpu_type"],
            "vram_used": gpu["vram_used"],
            "vram_used_mb": gpu["vram_used_mb"],
            "vram_total_mb": gpu["vram_total_mb"],
            "model_in_vram": model_in_vram,
            "processor": processor,
            "gpu_percent": gpu_percent,
            "offload_warning": offload_warning,
            "engine": query_ollama_version(),
            "context": get_active_context(),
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
            req_json["model"] = get_active_model()

        options = req_json.setdefault("options", {})
        options.setdefault("num_ctx", get_active_context())

        is_stream = bool(req_json.get("stream", False))
        if is_stream:
            stream_opts = req_json.setdefault("stream_options", {})
            stream_opts.setdefault("include_usage", True)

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

                    in_tok = 0
                    out_tok = 0
                    buf = b""
                    while True:
                        chunk = resp.read(4096)
                        if not chunk:
                            break
                        self.wfile.write(chunk)
                        self.wfile.flush()
                        buf += chunk
                        while b"\n" in buf:
                            line_bytes, buf = buf.split(b"\n", 1)
                            line = line_bytes.decode("utf-8", errors="replace").strip()
                            if line.startswith("data:"):
                                payload_str = line[5:].strip()
                                if payload_str and payload_str != "[DONE]":
                                    try:
                                        evt = json.loads(payload_str)
                                        ci, co = extract_token_counts(evt)
                                        if ci > 0:
                                            in_tok = ci
                                        if co > 0:
                                            out_tok = co
                                    except Exception:
                                        pass
                    if in_tok > 0 or out_tok > 0:
                        record_usage(in_tok, out_tok)
                else:
                    data = resp.read()
                    try:
                        parsed = json.loads(data.decode("utf-8"))
                        ci, co = extract_token_counts(parsed)
                        record_usage(ci, co)
                    except Exception:
                        pass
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
