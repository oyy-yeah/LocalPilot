"""OpenAI 兼容后端压测：LM Studio / llama.cpp / vLLM 通用。

这些后端不暴露显存分配细节，所以只测生成速度与首 token 延迟，
显存判断交给 nvidia-smi 前后对比。
"""
from __future__ import annotations

import json
import time
import urllib.error
import urllib.request


class BenchError(RuntimeError):
    pass


def bench_openai(base_url: str, model: str, num_predict: int = 128,
                 prompt: str = "请用中文介绍湛江这座城市，包括地理、气候和特色美食。") -> dict:
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": num_predict,
        "stream": True,
    }
    req = urllib.request.Request(
        base_url.rstrip("/") + "/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    start = time.time()
    first_token_at = None
    chunks = 0
    text_parts: list[str] = []
    try:
        with urllib.request.urlopen(req, timeout=300) as resp:
            for raw in resp:
                line = raw.decode("utf-8", errors="replace").strip()
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    break
                try:
                    obj = json.loads(data)
                except json.JSONDecodeError:
                    continue
                delta = (obj.get("choices") or [{}])[0].get("delta", {})
                content = delta.get("content") or ""
                if content:
                    if first_token_at is None:
                        first_token_at = time.time()
                    chunks += 1
                    text_parts.append(content)
    except urllib.error.URLError as exc:
        raise BenchError(f"连接 {base_url} 失败：{exc}。请确认后端已启动。") from exc
    end = time.time()
    gen_seconds = end - (first_token_at or start)
    return {
        "base_url": base_url, "model": model,
        "ttft_seconds": round((first_token_at or end) - start, 2),
        "eval_tokens_per_sec": round(chunks / gen_seconds, 2) if gen_seconds > 0 else 0,
        "tokens": chunks, "total_seconds": round(end - start, 2),
        "response_preview": "".join(text_parts)[:120],
    }
