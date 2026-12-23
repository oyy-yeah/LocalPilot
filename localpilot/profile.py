"""硬件画像、显存去向、KV 溢出预测与配置档位。

对应产品定位「本地推理自动驾驶层」的三个核心能力：
1. 硬件画像：不只报型号，给显存带宽、能力分级、适合的模型规模
2. 显存去向：权重 / KV Cache / 框架开销 / 其他程序 / 余量分解
3. 溢出预测：运行前预测给定上下文与并发下是否溢出，提前预警
4. 配置档位：省显存 / 均衡 / 极限速度，可导出 JSON 分享复现
"""
from __future__ import annotations

import json
from pathlib import Path

# 常见消费级显卡显存带宽（GB/s，公开规格）
GPU_BANDWIDTH = {
    "4060 Laptop": 256, "4060": 272, "4070 Laptop": 256, "4070": 504,
    "4080": 717, "4090": 1008, "3060": 360, "3070": 448, "3080": 760,
    "3090": 936, "4070 Ti": 504, "4060 Ti": 288, "5060": 448, "5070": 672,
    "5080": 960, "5090": 1792, "7900 XTX": 960, "7800 XT": 624,
}


def gpu_profile(name: str, vram_total_mib: int) -> dict:
    bandwidth = next((v for k, v in GPU_BANDWIDTH.items() if k in name), None)
    vram_gib = vram_total_mib / 1024
    if vram_gib >= 20:
        tier, suitable = "旗舰", "32B Q4 / 14B Q8，长上下文与并发友好"
    elif vram_gib >= 14:
        tier, suitable = "高端", "14B Q4_K_M / 8B Q8，上下文可开 32K+"
    elif vram_gib >= 10:
        tier, suitable = "主流", "8B Q5_K_M / 14B Q3，上下文 16K 左右"
    elif vram_gib >= 7:
        tier, suitable = "入门独显", "8B Q4_K_M 上下文 8K，或 4B Q8"
    else:
        tier, suitable = "轻量", "3B–4B Q4，上下文 4K，或云端兜底"
    return {
        "name": name, "vram_total_mib": vram_total_mib,
        "bandwidth_gb_s": bandwidth, "tier": tier, "suitable": suitable,
        "decode_ceiling_note": (
            f"decode 速度上限约带宽/权重：8B Q4 权重约 4.7GB，理论上限约 {bandwidth // 5} tok/s"
            if bandwidth else None
        ),
    }


def vram_ledger(vram_total_mib: int, vram_used_mib: int, weights_bytes: int | None,
                num_ctx: int, kv_bytes_per_token: int | None) -> dict:
    weights_mib = (weights_bytes or 0) / 1024**2
    kv_mib = (kv_bytes_per_token or 0) * num_ctx / 1024**2
    framework_mib = 512  # CUDA context + 框架预留的经验值
    others_mib = max(vram_used_mib - weights_mib - kv_mib, 0)
    free_mib = vram_total_mib - vram_used_mib
    return {
        "total_mib": vram_total_mib,
        "weights_mib": round(weights_mib),
        "kv_cache_mib": round(kv_mib),
        "framework_mib": framework_mib,
        "other_programs_mib": round(others_mib),
        "free_mib": round(free_mib),
        "usage_percent": round(vram_used_mib / vram_total_mib * 100, 1) if vram_total_mib else None,
    }


def predict_overflow(vram_total_mib: int, others_mib: int, weights_bytes: int,
                     kv_bytes_per_token: int, num_ctx: int, concurrency: int = 1) -> dict:
    """运行前预测：给定上下文与并发，KV Cache 是否会溢出显存。"""
    budget_mib = vram_total_mib - others_mib - 512  # 框架预留
    weights_mib = weights_bytes / 1024**2
    kv_needed_mib = kv_bytes_per_token * num_ctx * concurrency / 1024**2
    total_needed = weights_mib + kv_needed_mib
    headroom = budget_mib - total_needed
    max_ctx = int((budget_mib - weights_mib) * 1024**2 / (kv_bytes_per_token * concurrency)) \
        if kv_bytes_per_token and concurrency else None
    if headroom < 0:
        level, advice = "overflow", "必然溢出：降上下文、开 KV 量化（q8_0 可减半）、降并发或换更低量化"
    elif headroom < 512:
        level, advice = "risky", "余量不足 512MiB：长对话或并发时易 OOM，建议降一档上下文"
    else:
        level, advice = "safe", "显存充足，可放心运行"
    return {
        "level": level, "advice": advice,
        "weights_mib": round(weights_mib), "kv_needed_mib": round(kv_needed_mib),
        "budget_mib": round(budget_mib), "headroom_mib": round(headroom),
        "max_safe_ctx": max_ctx, "num_ctx": num_ctx, "concurrency": concurrency,
    }


def config_profiles(model: str, recommended_ctx: int) -> dict:
    """三档配置：省显存 / 均衡 / 极限速度，可导出分享。"""
    return {
        "model": model,
        "profiles": {
            "省显存": {"num_ctx": max(recommended_ctx // 2, 2048), "kv_cache_type": "q8_0",
                       "note": "KV 量化减半占用，适合多任务并行"},
            "均衡": {"num_ctx": recommended_ctx, "kv_cache_type": "f16",
                     "note": "实测最优甜点位，速度与上下文平衡"},
            "极限速度": {"num_ctx": max(recommended_ctx // 2, 2048), "kv_cache_type": "f16",
                         "note": "短上下文换最快 decode，适合聊天/补全"},
        },
    }


def export_profile(profile: dict, path: str = "localpilot-profile.json") -> str:
    Path(path).write_text(json.dumps(profile, ensure_ascii=False, indent=2), encoding="utf-8")
    return path
