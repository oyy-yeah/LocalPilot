"""按显存推荐模型规模与量化等级：帮用户在下载前就选对。

估算：权重 ≈ 参数量 × 每参数字节数（Q4_K_M≈0.56，Q5_K_M≈0.69，Q8_0≈1.06，FP16=2）。
预留 KV Cache（8192 上下文约 1–1.5 GiB）与其他程序占用。
"""
from __future__ import annotations

QUANTS = {"Q3_K_M": 0.43, "Q4_K_M": 0.56, "Q5_K_M": 0.69, "Q6_K": 0.82, "Q8_0": 1.06, "FP16": 2.0}
SIZES_B = [1.5, 3, 4, 7, 8, 14, 32, 70]


def recommend(vram_total_mib: int, others_mib: int = 1536, kv_reserve_gib: float = 1.2) -> list[dict]:
    budget_gib = (vram_total_mib - others_mib) / 1024 - kv_reserve_gib - 0.25
    rows = []
    for size in SIZES_B:
        best = None
        for quant, bytes_per_param in QUANTS.items():
            weights = size * bytes_per_param
            if weights <= budget_gib:
                best = {"params_b": size, "quant": quant, "weights_gib": round(weights, 2)}
        rows.append({
            "params_b": size,
            "fits": best is not None,
            "best_quant": best["quant"] if best else None,
            "weights_gib": best["weights_gib"] if best else round(size * QUANTS["Q3_K_M"], 2),
        })
    return rows
