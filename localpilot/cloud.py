"""OpenCSG 社区平台模型调用（核心功能：诊断解释与优化建议生成）。

接口为 OpenAI 兼容格式：
- Base URL: https://opencsg.com/aigateway/v1
- API Key: 在 OpenCSG 个人 API Key 设置中创建（gw-sk- 开头），
  通过环境变量 OPENCSG_API_KEY 注入，禁止写进代码或公开仓库。
- 模型名以平台模型页 Example request 中的 model 值为准，
  可用环境变量 OPENCSG_MODEL 覆盖。

每次调用写入脱敏记录（不含密钥与完整提示词），用于复赛提交的
平台模型调用记录与测试记录。
"""
from __future__ import annotations

import hashlib
import json
import os
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

BASE_URL = os.environ.get("OPENCSG_BASE_URL", "https://opencsg.com/aigateway/v1")
DEFAULT_MODEL = os.environ.get("OPENCSG_MODEL", "deepseek-v4.1-flash-1017")
LOG_PATH = Path(os.environ.get("LOCALPILOT_LOG_DIR", "logs")) / "cloud_calls.jsonl"


class CloudError(RuntimeError):
    pass


def _log(record: dict) -> None:
    try:
        LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
        with LOG_PATH.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")
    except OSError:
        pass  # 日志失败不影响主流程


def chat(prompt: str, model: str | None = None, timeout: float = 120,
         max_tokens: int = 800) -> dict:
    """调用平台模型，返回 {model, content, usage, latency_seconds}。

    推理型模型可能把 max_tokens 全花在 reasoning_content 上，content
    为空却不报错（2026-12-23 quant-compare --explain 实测）。空正文时
    放大额度、要求直接作答重试一次；仍为空则明确报错，不再静默返回 ""。
    """
    api_key = os.environ.get("OPENCSG_API_KEY")
    if not api_key:
        raise CloudError(
            "未设置 OPENCSG_API_KEY。请在 OpenCSG 个人 API Key 设置中创建密钥，"
            "然后在 PowerShell 中执行 $env:OPENCSG_API_KEY=\"gw-sk-...\" 后再运行。"
        )
    model = model or DEFAULT_MODEL
    started = time.time()
    record = {
        "time": datetime.now(timezone.utc).isoformat(),
        "provider": "opencsg",
        "model": model,
        "prompt_chars": len(prompt),
        "prompt_sha256": hashlib.sha256(prompt.encode("utf-8")).hexdigest()[:16],
    }
    attempts = [
        (prompt, max_tokens),
        (prompt + "\n直接给出最终回答，不要输出思考过程，控制在250字以内。",
         max_tokens * 3),
    ]
    finish_reason = None
    usage: dict = {}
    for attempt, (text, limit) in enumerate(attempts, start=1):
        payload = {
            "model": model,
            "messages": [{"role": "user", "content": text}],
            "stream": False,
            "max_tokens": limit,
        }
        req = urllib.request.Request(
            BASE_URL.rstrip("/") + "/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {api_key}",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                raw = json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            record.update(success=False, attempts=attempt, error=f"HTTP {exc.code}")
            _log(record)
            if exc.code == 402:
                raise CloudError(
                    "OpenCSG 调用失败：HTTP 402，账户余额或 Token 券不足。"
                    "请完成实名认证并提交赛事报名领取 Token 券，或在平台查看余额与券状态，不要直接充值。"
                ) from exc
            raise CloudError(f"OpenCSG 调用失败：HTTP {exc.code}，请检查密钥与模型名。") from exc
        except urllib.error.URLError as exc:
            record.update(success=False, attempts=attempt, error=str(exc))
            _log(record)
            raise CloudError(f"OpenCSG 调用失败：{exc}") from exc

        choices = raw.get("choices") or []
        choice = choices[0] if choices else {}
        finish_reason = choice.get("finish_reason")
        content = ((choice.get("message") or {}).get("content") or "").strip()
        usage = raw.get("usage") or {}
        if content:
            latency = round(time.time() - started, 2)
            record.update(
                success=True,
                attempts=attempt,
                finish_reason=finish_reason,
                content_chars=len(content),
                latency_seconds=latency,
                prompt_tokens=usage.get("prompt_tokens"),
                completion_tokens=usage.get("completion_tokens"),
                total_tokens=usage.get("total_tokens"),
            )
            _log(record)
            return {"model": model, "content": content, "usage": usage,
                    "latency_seconds": latency}

    record.update(success=False, attempts=len(attempts),
                  finish_reason=finish_reason, content_chars=0,
                  error="empty content")
    _log(record)
    raise CloudError(
        "OpenCSG 返回了空正文（finish_reason="
        f"{finish_reason}），重试一次仍为空。本地结果不受影响，可稍后再试 --explain。"
    )

def explain_diagnosis(diagnosis: dict, bench: dict | None = None) -> dict:
    """把本地诊断结果交给平台模型，生成通俗解释与优化建议。"""
    summary = {
        "title": diagnosis.get("title"),
        "findings": diagnosis.get("findings"),
        "recommendations": diagnosis.get("recommendations"),
        "eval_tokens_per_sec": (bench or {}).get("eval_tokens_per_sec"),
        "cpu_offload_ratio": (bench or {}).get("cpu_offload_ratio"),
    }
    prompt = (
        "你是本地大模型部署专家。以下是 LocalPilot 的实测诊断摘要，"
        "请用简洁中文解释瓶颈原因，并给出可执行的优化步骤（不超过250字）：\n"
        + json.dumps(summary, ensure_ascii=False)
    )
    return chat(prompt)
