"""量化对比：固定上下文、同题压测不同量化等级，输出取舍结论。

回答「升一档量化值不值」：速度差多少、显存多占多少、
是否还全部留在 GPU（卸载比例是否为 0）。
"""
from __future__ import annotations


def compare_rows(rows: list[dict]) -> dict:
    """rows: [{model, eval_tokens_per_sec, size_vram_bytes, cpu_offload_ratio}]"""
    valid = [r for r in rows if r.get("eval_tokens_per_sec")]
    if not valid:
        return {"verdict": "没有有效压测数据"}
    fastest = max(valid, key=lambda r: r["eval_tokens_per_sec"])
    on_gpu = [r for r in valid if (r.get("cpu_offload_ratio") or 0) == 0]
    lines = []
    base = valid[0]
    for row in valid[1:]:
        delta = (row["eval_tokens_per_sec"] - base["eval_tokens_per_sec"]) \
            / base["eval_tokens_per_sec"] * 100
        offload = round((row.get("cpu_offload_ratio") or 0) * 100)
        lines.append(
            f"{row['model']} 相对 {base['model']}：速度 {delta:+.1f}%，"
            f"CPU 卸载 {offload}%")
        if offload > 0:
            lines.append("  ⚠ 已溢出显存：升量化把层挤到 CPU，速度代价通常不划算")
        elif abs(delta) < 15:
            lines.append("  仍 100% GPU 且速度代价小，质量更高的一档通常更值")
    return {
        "fastest": fastest["model"],
        "all_on_gpu": [r["model"] for r in on_gpu],
        "lines": lines,
        "verdict": "；".join(lines) if lines else f"仅 {fastest['model']} 一档数据",
    }


def format_table(rows: list[dict]) -> str:
    header = f"{'模型':<48} {'速度 tok/s':>10} {'显存占用':>10} {'CPU卸载':>8}"
    lines = [header, "-" * len(header)]
    for row in rows:
        vram = row.get("size_vram_bytes")
        vram_text = f"{vram / 1024**3:.2f} GiB" if vram else "?"
        offload = row.get("cpu_offload_ratio")
        offload_text = f"{offload:.0%}" if offload is not None else "?"
        speed = row.get("eval_tokens_per_sec")
        lines.append(f"{row['model']:<48} {speed or 0:>10.2f} {vram_text:>10} {offload_text:>8}")
    return "\n".join(lines)
