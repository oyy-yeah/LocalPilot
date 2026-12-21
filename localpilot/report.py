"""生成 Markdown 诊断报告，可直接用于参赛 PPT 素材与测试记录。"""
from __future__ import annotations

from datetime import datetime


def render_report(system: dict, models: list[dict], bench: dict | None, diagnosis: dict | None) -> str:
    lines = [
        "# LocalPilot 本地推理诊断报告",
        "",
        f"生成时间：{datetime.now().strftime('%Y-%m-%d %H:%M')}",
        "",
        "## 设备",
        "",
        f"- 系统：{system.get('os')}（{system.get('machine')}）",
        f"- CPU 核心：{system.get('cpu_count')}，内存：{system.get('memory_gb')} GB",
    ]
    for gpu in system.get("gpus", []):
        lines.append(
            f"- GPU：{gpu['name']}，显存 {gpu['vram_used_mib']} / {gpu['vram_total_mib']} MiB"
        )
    if not system.get("gpus"):
        lines.append("- GPU：未检测到 NVIDIA 显卡（或 nvidia-smi 不可用）")

    lines += ["", "## 本地模型", ""]
    if models:
        lines.append("| 模型 | 参数量 | 量化 | 文件大小 |")
        lines.append("|---|---|---|---|")
        for m in models:
            size = f"{m['size_bytes'] / 1024**3:.2f} GiB" if m.get("size_bytes") else "-"
            lines.append(
                f"| {m.get('name')} | {m.get('parameter_size') or '-'} "
                f"| {m.get('quantization') or '-'} | {size} |"
            )
    else:
        lines.append("未检测到 Ollama 模型。")

    if bench:
        lines += [
            "",
            "## 基准测试",
            "",
            f"- 模型：{bench['model']}，上下文：{bench['num_ctx']}，生成上限：{bench['num_predict']} tokens",
            f"- 生成速度：{bench.get('eval_tokens_per_sec')} tokens/s",
            f"- 预填充速度：{bench.get('prompt_eval_tokens_per_sec')} tokens/s",
            f"- 加载耗时：{bench.get('load_seconds')} s，总耗时：{bench.get('total_seconds')} s",
        ]
        if bench.get("cpu_offload_ratio") is not None:
            lines.append(f"- CPU 卸载比例：{bench['cpu_offload_ratio']:.0%}")

    if diagnosis:
        lines += ["", "## 诊断结论", "", f"**{diagnosis['title']}**", ""]
        lines += [f"- {item}" for item in diagnosis.get("findings", [])]
        lines += ["", "### 优化建议", ""]
        lines += [f"- {item}" for item in diagnosis.get("recommendations", [])]
        if diagnosis.get("recommended_num_ctx"):
            lines.append(f"- 推荐上下文：{diagnosis['recommended_num_ctx']}")

    lines.append("")
    return "\n".join(lines)
