"""多后端检测：本地部署不只有 Ollama。

覆盖主流方式：
- Ollama（11434，/api/tags）
- LM Studio（1234，OpenAI 兼容 /v1/models）
- llama.cpp llama-server（8080，/health + /v1/models）
- vLLM（8000，OpenAI 兼容 /v1/models）
- 直接下载的 GGUF 文件（扫描常见目录，解析文件头做显存预算）
"""
from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from pathlib import Path

BACKENDS = [
    {"name": "Ollama", "base": "http://127.0.0.1:11434", "probe": "/api/tags", "kind": "ollama"},
    {"name": "LM Studio", "base": "http://127.0.0.1:1234", "probe": "/v1/models", "kind": "openai"},
    {"name": "llama.cpp", "base": "http://127.0.0.1:8080", "probe": "/health", "kind": "llama_cpp"},
    {"name": "vLLM", "base": "http://127.0.0.1:8000", "probe": "/v1/models", "kind": "openai"},
]


def _get_json(url: str, timeout: float = 2.0) -> dict | None:
    try:
        with urllib.request.urlopen(url, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except Exception:
        return None


def detect_backends() -> list[dict]:
    found = []
    for backend in BACKENDS:
        data = _get_json(backend["base"] + backend["probe"])
        if data is None:
            continue
        models: list[str] = []
        if backend["kind"] == "ollama":
            models = [m.get("name", "") for m in data.get("models", [])]
        elif backend["kind"] == "openai":
            models = [m.get("id", "") for m in data.get("data", [])]
        elif backend["kind"] == "llama_cpp":
            listing = _get_json(backend["base"] + "/v1/models") or {}
            models = [m.get("id", "") for m in listing.get("data", [])]
        found.append({**backend, "models": models})
    return found


def gguf_search_dirs() -> list[Path]:
    home = Path.home()
    candidates = [
        home / "Downloads", home / "models", home / ".cache" / "lm-studio" / "models",
        home / ".lmstudio" / "models", home / "AppData" / "Local" / "nomic.ai" / "GPT4All",
    ]
    extra = os.environ.get("LOCALPILOT_MODEL_DIRS", "")
    candidates += [Path(p) for p in extra.split(os.pathsep) if p]
    return [d for d in candidates if d.exists()]


def find_gguf_files(limit: int = 50) -> list[Path]:
    files: list[Path] = []
    for directory in gguf_search_dirs():
        try:
            files.extend(sorted(directory.rglob("*.gguf"))[:limit])
        except OSError:
            continue
    return files[:limit]
