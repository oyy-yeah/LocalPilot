"""运行时守护：监控显存、温度、功耗、利用率，异常告警。

检测降频风险（高温）、显存逼近上限（OOM 风险），
记录「这次为什么慢」的诊断日志。
"""
from __future__ import annotations

import time

from . import hardware, history


def check_once() -> dict:
    gpus = hardware.detect_gpus()
    if not gpus:
        return {"ok": False, "alerts": ["未检测到 NVIDIA 显卡"]}
    gpu = gpus[0]
    alerts = []
    vram_percent = gpu.vram_used_mib / gpu.vram_total_mib * 100 if gpu.vram_total_mib else 0
    if gpu.temperature_c is not None and gpu.temperature_c >= 85:
        alerts.append(f"温度 {gpu.temperature_c}°C 偏高，可能降频，建议改善散热或降功耗")
    elif gpu.temperature_c is not None and gpu.temperature_c >= 78:
        alerts.append(f"温度 {gpu.temperature_c}°C 接近降频区间")
    if vram_percent >= 95:
        alerts.append(f"显存占用 {vram_percent:.0f}%，OOM 风险高，建议降上下文或并发")
    elif vram_percent >= 90:
        alerts.append(f"显存占用 {vram_percent:.0f}%，余量紧张")
    return {
        "ok": not alerts, "alerts": alerts,
        "gpu": gpu.name, "vram_used_mib": gpu.vram_used_mib,
        "vram_total_mib": gpu.vram_total_mib, "vram_percent": round(vram_percent, 1),
        "temperature_c": gpu.temperature_c, "power_w": gpu.power_w,
        "util_percent": gpu.utilization_pct,
    }


def guard(seconds: int = 60, interval: int = 5, auto_stop: bool = False) -> list[dict]:
    samples = []
    end = time.time() + seconds
    while True:
        sample = check_once()
        sample["time"] = time.strftime("%H:%M:%S")
        samples.append(sample)
        status = "正常" if sample["ok"] else "告警：" + "；".join(sample["alerts"])
        print(f"[{sample['time']}] 显存 {sample.get('vram_used_mib')}/{sample.get('vram_total_mib')} MiB "
              f"({sample.get('vram_percent')}%) 温度 {sample.get('temperature_c')}°C "
              f"功耗 {sample.get('power_w')}W 利用率 {sample.get('util_percent')}% · {status}")
        if auto_stop and not sample["ok"] and (
                (sample.get("vram_percent") or 0) >= 98
                or (sample.get("temperature_c") or 0) >= 90):
            from . import ollama_client
            for item in ollama_client.running_models():
                try:
                    ollama_client.stop_model(item["name"])
                    print(f"已自动停止 {item['name']}，显存释放中。")
                except ollama_client.OllamaError as exc:
                    print(str(exc))
            break
        if time.time() >= end:
            break
        time.sleep(min(interval, max(end - time.time(), 0)))
    history.record("guard", {"samples": len(samples),
                             "alerts": sum(1 for s in samples if not s["ok"])})
    return samples
