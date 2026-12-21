"""云端兜底路由：本地优先，失败/超长/不健康时自动上云。

路由规则（透明可解释）：
- 隐私模式开启 → 永远本地，失败也不上云
- 任务上下文超过本地安全上限 → 云端
- 本地后端不可达或生成超时 → 云端兜底
- 其余 → 本地
每次路由都报告走了哪条路、为什么、花了多少 token。
"""
from __future__ import annotations

import time

from . import cloud, ollama_client


def decide(prompt_chars: int, local_ctx_limit: int = 8192,
           privacy: bool = False, local_healthy: bool = True) -> dict:
    est_tokens = prompt_chars // 2  # 中文约 2 字/token 的粗估
    if privacy:
        return {"route": "local", "reason": "隐私模式：敏感数据不上云"}
    if not local_healthy:
        return {"route": "cloud", "reason": "本地后端不可达，云端兜底"}
    if est_tokens > local_ctx_limit * 0.8:
        return {"route": "cloud",
                "reason": f"任务约 {est_tokens} tokens，超过本地安全上下文 {local_ctx_limit} 的 80%"}
    return {"route": "local", "reason": "本地可承载，优先本地（零成本、保隐私）"}


def run(prompt: str, model: str, local_ctx_limit: int = 8192,
        privacy: bool = False, timeout: float = 60.0) -> dict:
    try:
        ollama_client.list_models()
        healthy = True
    except Exception:
        healthy = False
    decision = decide(len(prompt), local_ctx_limit, privacy, healthy)
    start = time.time()
    if decision["route"] == "local":
        try:
            bench = ollama_client.benchmark(model, num_ctx=local_ctx_limit,
                                            num_predict=256, prompt=prompt)
            return {**decision, "model": model,
                    "latency_seconds": round(time.time() - start, 2),
                    "eval_tokens_per_sec": bench.eval_tokens_per_sec,
                    "content": bench.response_preview, "cloud_tokens": 0}
        except Exception as exc:
            if privacy:
                raise
            decision = {"route": "cloud", "reason": f"本地生成失败（{exc}），云端兜底"}
    result = cloud.chat(prompt)
    usage = result.get("usage") or {}
    return {**decision, "model": result["model"],
            "latency_seconds": result["latency_seconds"],
            "content": result["content"],
            "cloud_tokens": usage.get("total_tokens")}
