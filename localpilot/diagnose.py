"""瓶颈诊断规则引擎：KV Cache 溢出、层卸载、上下文推荐、Modelfile 生成。

核心经验（实测）：本地推理慢不一定是模型大。上下文开太大时 KV Cache
挤爆显存，部分层被卸载到 CPU，生成速度可下降数倍。
RTX 4060 Laptop 8GB + Qwen3-8B Q4_K_M：40960 上下文 13.11 tok/s
（46% 层在 CPU），降到 8192 后 43.56 tok/s（100% GPU）。
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field

CTX_STEPS = [2048, 4096, 8192, 16384, 32768, 65536, 131072]
GIB = 1024**3


@dataclass
class Diagnosis:
    level: str  # ok / warn / critical
    title: str
    findings: list[str] = field(default_factory=list)
    recommendations: list[str] = field(default_factory=list)
    recommended_num_ctx: int | None = None
    cpu_offload_ratio: float | None = None

    def to_dict(self) -> dict:
        return asdict(self)


def estimate_kv_bytes_per_token(size_bytes: int, weights_bytes: int, num_ctx: int) -> float | None:
    """由总占用减去权重大小，估算每 token 的 KV Cache 占用。"""
    if num_ctx <= 0:
        return None
    kv_total = size_bytes - weights_bytes
    if kv_total <= 0:
        return None
    return kv_total / num_ctx


def recommend_num_ctx(
    vram_total_bytes: int,
    weights_bytes: int,
    kv_bytes_per_token: float | None,
    other_used_bytes: int = 0,
    safety_bytes: int = 256 * 1024**2,
) -> int | None:
    """在显存预算内推荐最大的常用上下文档位。

    预算 = 显存总量 - 其他程序占用（桌面/浏览器等）- 权重 - 安全余量。
    实测教训：忽略其他程序约 1.6 GiB 占用时，推荐器会误判 16384 可行，
    实际 18% 层被卸载、速度从 43.88 掉到 24.74 tokens/s。
    """
    if not kv_bytes_per_token:
        return None
    budget = vram_total_bytes - other_used_bytes - weights_bytes - safety_bytes
    if budget <= 0:
        return CTX_STEPS[0]
    max_ctx = budget / kv_bytes_per_token
    chosen = CTX_STEPS[0]
    for step in CTX_STEPS:
        if step <= max_ctx:
            chosen = step
    return chosen


def diagnose(
    *,
    vram_total_mib: int | None,
    vram_used_mib: int | None,
    model_name: str,
    weights_bytes: int | None,
    size_bytes: int | None,
    size_vram_bytes: int | None,
    num_ctx: int | None,
    eval_tokens_per_sec: float | None = None,
) -> Diagnosis:
    findings: list[str] = []
    recommendations: list[str] = []
    level = "ok"
    offload: float | None = None
    recommended: int | None = None

    if size_bytes and size_vram_bytes is not None:
        offload = round(max(0.0, 1 - size_vram_bytes / size_bytes), 4)
        gpu_pct = round((1 - offload) * 100)
        findings.append(
            f"模型总占用 {size_bytes / GIB:.1f} GiB，其中显存 {size_vram_bytes / GIB:.1f} GiB"
            f"（GPU {gpu_pct}% / CPU {100 - gpu_pct}%）。"
        )
        if offload > 0.05:
            level = "critical" if offload > 0.25 else "warn"
            findings.append(
                f"{round(offload * 100)}% 的层被卸载到 CPU 计算，这是生成变慢的主因。"
            )

    if weights_bytes and size_bytes and num_ctx:
        kv_per_token = estimate_kv_bytes_per_token(size_bytes, weights_bytes, num_ctx)
        if kv_per_token:
            findings.append(
                f"当前上下文 {num_ctx}，KV Cache 约占 "
                f"{(size_bytes - weights_bytes) / GIB:.1f} GiB"
                f"（约 {kv_per_token / 1024:.0f} KiB/token）。"
            )
            if vram_total_mib:
                other_used = 0
                if vram_used_mib is not None and size_vram_bytes is not None:
                    other_used = max(
                        0, vram_used_mib * 1024**2 - size_vram_bytes
                    )
                recommended = recommend_num_ctx(
                    vram_total_mib * 1024**2,
                    weights_bytes,
                    kv_per_token,
                    other_used_bytes=other_used,
                )

    if vram_total_mib and vram_used_mib is not None:
        usage = vram_used_mib / vram_total_mib
        findings.append(
            f"显存使用 {vram_used_mib} / {vram_total_mib} MiB（{usage:.0%}）。"
        )
        if usage > 0.95 and level == "ok":
            level = "warn"
            findings.append("显存接近占满，新增长上下文或并发请求容易溢出。")

    if eval_tokens_per_sec is not None:
        findings.append(f"实测生成速度 {eval_tokens_per_sec} tokens/s。")

    if offload and offload > 0.05:
        if recommended and num_ctx and recommended < num_ctx:
            recommendations.append(
                f"把上下文从 {num_ctx} 降到 {recommended}，让 KV Cache 回到显存预算内，"
                "模型层应可全部进入 GPU。"
            )
        recommendations.append(
            "或换更低量化版本（如 Q3_K_M）或更小参数模型，减小权重占用，为 KV Cache 留出空间。"
        )
    elif recommended and num_ctx and recommended > num_ctx:
        recommendations.append(
            f"显存仍有余量，上下文可提升到 {recommended}，适合长文档场景。"
        )

    if not recommendations:
        recommendations.append("当前配置健康，无需调整；可定期压测记录速度变化。")

    titles = {
        "ok": "配置健康",
        "warn": "存在性能风险",
        "critical": "显存溢出，层被卸载到 CPU",
    }
    return Diagnosis(
        level=level,
        title=f"{model_name}：{titles[level]}",
        findings=findings,
        recommendations=recommendations,
        recommended_num_ctx=recommended,
        cpu_offload_ratio=offload,
    )


def render_modelfile(base_model: str, num_ctx: int, temperature: float = 0.7) -> str:
    """生成可直接 `ollama create` 的 Modelfile，把优化配置固化下来。"""
    return (
        f"# LocalPilot 生成的优化配置\n"
        f"FROM {base_model}\n\n"
        f"PARAMETER num_ctx {num_ctx}\n"
        f"PARAMETER temperature {temperature}\n"
    )
