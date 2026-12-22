"""Ollama 本地服务客户端：模型列表、运行状态、基准测试。"""
from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request
from dataclasses import asdict, dataclass

DEFAULT_BASE = os.environ.get("OLLAMA_BASE_URL", "http://127.0.0.1:11434")
BENCH_PROMPT = "用200字介绍一下湛江，包括地理位置、气候和特色美食。"


class OllamaError(RuntimeError):
    pass


def _request(base: str, path: str, payload: dict | None = None, timeout: float = 30) -> dict:
    url = base.rstrip("/") + path
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    req = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST" if payload is not None else "GET",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.URLError as exc:
        raise OllamaError(f"无法连接 Ollama（{url}）：{exc}。请确认 Ollama 正在运行。") from exc
    except (ValueError, UnicodeDecodeError) as exc:
        raise OllamaError(f"Ollama 返回内容无法解析：{exc}") from exc


def list_models(base: str = DEFAULT_BASE) -> list[dict]:
    """已下载模型：名称、文件大小（字节）、量化等级、参数量。"""
    raw = _request(base, "/api/tags")
    models = []
    for item in raw.get("models", []):
        details = item.get("details", {}) or {}
        models.append(
            {
                "name": item.get("name"),
                "size_bytes": item.get("size"),
                "parameter_size": details.get("parameter_size"),
                "quantization": details.get("quantization_level"),
                "family": details.get("family"),
            }
        )
    return models


def running_models(base: str = DEFAULT_BASE) -> list[dict]:
    """正在运行的模型：总占用、显存占用、上下文长度。"""
    raw = _request(base, "/api/ps")
    running = []
    for item in raw.get("models", []):
        running.append(
            {
                "name": item.get("name"),
                "size_bytes": item.get("size"),
                "size_vram_bytes": item.get("size_vram"),
                "context_length": item.get("context_length"),
                "expires_at": item.get("expires_at"),
            }
        )
    return running


@dataclass
class BenchResult:
    model: str
    num_ctx: int
    num_predict: int
    eval_tokens_per_sec: float | None
    prompt_eval_tokens_per_sec: float | None
    load_seconds: float | None
    total_seconds: float | None
    size_bytes: int | None = None
    size_vram_bytes: int | None = None
    cpu_offload_ratio: float | None = None
    response_preview: str = ""

    def to_dict(self) -> dict:
        return asdict(self)


def create_variant(
    new_model: str,
    base_model: str,
    num_ctx: int,
    temperature: float = 0.7,
    base: str = DEFAULT_BASE,
) -> dict:
    """通过 Ollama API 创建固化优化参数的模型变体（一键优化落地）。"""
    payload = {
        "model": new_model,
        "from": base_model,
        "parameters": {"num_ctx": num_ctx, "temperature": temperature},
        "stream": False,
    }
    return _request(base, "/api/create", payload, timeout=300)


def _rate(count: int | None, duration_ns: int | None) -> float | None:
    if not count or not duration_ns:
        return None
    return round(count / (duration_ns / 1e9), 2)


def benchmark(
    model: str,
    num_ctx: int = 8192,
    num_predict: int = 128,
    prompt: str = BENCH_PROMPT,
    base: str = DEFAULT_BASE,
    timeout: float = 600,
) -> BenchResult:
    """跑一次生成并测速，随后读取 /api/ps 拿到显存/CPU 分配。"""
    payload = {
        "model": model,
        "prompt": prompt,
        "stream": False,
        # 关闭思考模式，避免 Qwen3 等思考模型把生成额度耗在思考上导致正文为空
        "think": False,
        "options": {"num_ctx": num_ctx, "num_predict": num_predict, "temperature": 0},
    }
    started = time.time()
    raw = _request(base, "/api/generate", payload, timeout=timeout)
    wall = time.time() - started

    result = BenchResult(
        model=model,
        num_ctx=num_ctx,
        num_predict=num_predict,
        eval_tokens_per_sec=_rate(raw.get("eval_count"), raw.get("eval_duration")),
        prompt_eval_tokens_per_sec=_rate(
            raw.get("prompt_eval_count"), raw.get("prompt_eval_duration")
        ),
        load_seconds=round(raw["load_duration"] / 1e9, 2) if raw.get("load_duration") else None,
        total_seconds=round(raw["total_duration"] / 1e9, 2)
        if raw.get("total_duration")
        else round(wall, 2),
        response_preview=(raw.get("response") or "")[:120],
    )

    for item in running_models(base):
        # Ollama 对无标签模型名会补 :latest，如 localpilot-qwen3:latest
        if item["name"] in (model, f"{model}:latest") or (
            item["name"] and item["name"].removesuffix(":latest") == model
        ):
            result.size_bytes = item["size_bytes"]
            result.size_vram_bytes = item["size_vram_bytes"]
            if item["size_bytes"] and item["size_vram_bytes"] is not None:
                result.cpu_offload_ratio = round(
                    max(0.0, 1 - item["size_vram_bytes"] / item["size_bytes"]), 4
                )
            break
    return result


def delete_model(name: str, base: str = DEFAULT_BASE) -> dict:
    """删除一个 Ollama 模型（变体删除不影响共用权重的基础模型）。"""
    req = urllib.request.Request(
        f"{base}/api/delete",
        data=json.dumps({"model": name}).encode("utf-8"),
        headers={"Content-Type": "application/json"}, method="DELETE")
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            return {"deleted": name, "status": resp.status}
    except urllib.error.URLError as exc:
        raise OllamaError(f"删除失败：{exc}") from exc


def stop_model(name: str, base: str = DEFAULT_BASE) -> dict:
    """立即停止模型运行并释放显存（keep_alive=0），模型文件保留。"""
    payload = {"model": name, "keep_alive": 0}
    req = urllib.request.Request(
        f"{base}/api/generate",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"}, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            return {"stopped": name, "status": resp.status}
    except urllib.error.URLError as exc:
        raise OllamaError(f"停止失败：{exc}") from exc
