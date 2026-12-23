"""LocalPilot 命令行入口。

用法（在 F:\\LocalPilot 目录下，PowerShell）：
  python -m localpilot doctor
  python -m localpilot bench --model <模型名> --num-ctx 40960
  python -m localpilot bench --model <模型名> --num-ctx 8192 --report
  python -m localpilot modelfile --model <模型名> --num-ctx 8192
  python -m localpilot cloud-test
  python -m localpilot serve --port 8765
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from . import backends, cloud, diagnose as diag, ledger as ledger_mod, gguf, guard as guard_mod, hardware, history, ollama_client, openai_bench, profile as profile_mod, quant as quant_mod, recommend as recommend_mod, router as router_mod, report as report_mod, web


def _print_json(data: dict) -> None:
    print(json.dumps(data, ensure_ascii=False, indent=2))


def cmd_doctor(_args) -> int:
    system = hardware.system_info()
    _print_json(system)
    try:
        print("\n本地模型：")
        for model in ollama_client.list_models():
            size = model["size_bytes"] / 1024**3 if model.get("size_bytes") else 0
            print(f"  {model['name']}  {model.get('parameter_size') or ''} "
                  f"{model.get('quantization') or ''}  {size:.2f} GiB")
        running = ollama_client.running_models()
        if running:
            print("\n正在运行：")
            for item in running:
                print(f"  {item['name']}  上下文 {item.get('context_length')}")
    except ollama_client.OllamaError as exc:
        print(f"\n{exc}", file=sys.stderr)
        return 1
    return 0


def cmd_diagnose(args) -> int:
    """一条命令诊断：人话结论 + 显存账本 + 修复建议。"""
    gpus = hardware.detect_gpus()
    if not gpus:
        print("未检测到 NVIDIA 显卡，无法诊断显存。", file=sys.stderr)
        return 1
    gpu = gpus[0]
    try:
        models = ollama_client.list_models()
    except ollama_client.OllamaError as exc:
        print(f"Ollama 没在运行：{exc}\n先启动 Ollama，再运行 diagnose。", file=sys.stderr)
        return 1
    if not models:
        print("Ollama 里还没有模型。先 ollama pull 一个，再来诊断。", file=sys.stderr)
        return 1
    model = args.model or models[0]["name"]
    weights = next((m.get("size_bytes") for m in models if m["name"] == model), None)
    print(f"正在诊断 {model}（记忆长度 {args.num_ctx} 字）…")
    bench = ollama_client.benchmark(model, num_ctx=args.num_ctx, num_predict=64)
    gpus = hardware.detect_gpus()
    gpu = gpus[0] if gpus else gpu
    diagnosis = diag.diagnose(
        vram_total_mib=gpu.vram_total_mib, vram_used_mib=gpu.vram_used_mib,
        model_name=model, weights_bytes=weights, size_bytes=bench.size_bytes,
        size_vram_bytes=bench.size_vram_bytes, num_ctx=args.num_ctx,
        eval_tokens_per_sec=bench.eval_tokens_per_sec)
    verdict = {"ok": "跑得顺。",
               "warn": "有点挤。",
               "critical": "被显存拖住了。"}[diagnosis.level]
    print(f"\n{verdict}")
    print(f"打字速度 {bench.eval_tokens_per_sec} 字/秒 · "
          f"显卡在干活的比例 {round((1 - (bench.cpu_offload_ratio or 0)) * 100)}%\n")
    rows = ledger_mod.build_ledger(
        vram_total_mib=gpu.vram_total_mib, vram_used_mib=gpu.vram_used_mib,
        weights_bytes=weights, size_bytes=bench.size_bytes,
        size_vram_bytes=bench.size_vram_bytes, num_ctx=args.num_ctx)
    print(ledger_mod.render_text(rows, gpu.vram_total_mib))
    if diagnosis.recommendations:
        print("\n可以这样修：")
        for rec in diagnosis.recommendations:
            print(f"  · {rec}")
    if diagnosis.recommended_num_ctx and diagnosis.level != "ok":
        print(f"\n一条命令修复：python -m localpilot optimize --model {model} --apply")
    if args.png:
        saved = ledger_mod.save_image(rows, gpu.vram_total_mib,
                                      "显存账本", verdict, args.png)
        print(f"\n账本图已保存 {saved}，可以发到群里。")
    if args.explain:
        summary = cloud.build_summary(model, bench.to_dict(), diagnosis.to_dict())
        print("\n将发送给云端模型的诊断摘要全文（只含硬件与配置数字，"
              "不含你的对话、文件路径和用户名）：")
        print(summary)
        result = cloud.explain(summary)
        print(f"\n云端解释（{result['model']}，{result['latency_seconds']}s）：")
        print(result["explanation"])
    return 0


def cmd_bench(args) -> int:
    try:
        bench = ollama_client.benchmark(args.model, num_ctx=args.num_ctx, num_predict=args.num_predict)
        models = {m["name"]: m for m in ollama_client.list_models()}
    except ollama_client.OllamaError as exc:
        print(str(exc), file=sys.stderr)
        return 1
    gpus = hardware.detect_gpus()
    gpu = gpus[0] if gpus else None
    diagnosis = diag.diagnose(
        vram_total_mib=gpu.vram_total_mib if gpu else None,
        vram_used_mib=gpu.vram_used_mib if gpu else None,
        model_name=args.model,
        weights_bytes=(models.get(args.model) or {}).get("size_bytes"),
        size_bytes=bench.size_bytes,
        size_vram_bytes=bench.size_vram_bytes,
        num_ctx=args.num_ctx,
        eval_tokens_per_sec=bench.eval_tokens_per_sec,
    )
    _print_json({"bench": bench.to_dict(), "diagnosis": diagnosis.to_dict()})
    history.record("bench", {"model": args.model, "num_ctx": args.num_ctx,
                             "eval_tokens_per_sec": bench.eval_tokens_per_sec,
                             "cpu_offload_ratio": bench.cpu_offload_ratio})

    if args.explain:
        try:
            result = cloud.explain_diagnosis(diagnosis.to_dict(), bench.to_dict())
            print(f"\n云端智能解释（{result['model']}，{result['latency_seconds']}s）：\n{result['content']}")
        except cloud.CloudError as exc:
            print(f"\n{exc}", file=sys.stderr)

    if args.report:
        text = report_mod.render_report(
            hardware.system_info(), list(models.values()), bench.to_dict(), diagnosis.to_dict()
        )
        out = Path(args.report)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(text, encoding="utf-8")
        print(f"\n报告已写入 {out}")
    return 0


def cmd_modelfile(args) -> int:
    text = diag.render_modelfile(args.model, args.num_ctx)
    out = Path(args.output)
    out.write_text(text, encoding="utf-8")
    print(f"已生成 {out}，固化配置运行：")
    print(f"  ollama create localpilot-qwen3 -f {out}")
    print("  ollama run localpilot-qwen3")
    return 0


def cmd_optimize(args) -> int:
    """一键优化：压测当前配置 → 诊断推荐上下文 → 生成 Modelfile（可选直接创建变体）。"""
    try:
        bench = ollama_client.benchmark(args.model, num_ctx=args.num_ctx)
        models = {m["name"]: m for m in ollama_client.list_models()}
    except ollama_client.OllamaError as exc:
        print(str(exc), file=sys.stderr)
        return 1
    gpus = hardware.detect_gpus()
    gpu = gpus[0] if gpus else None
    diagnosis = diag.diagnose(
        vram_total_mib=gpu.vram_total_mib if gpu else None,
        vram_used_mib=gpu.vram_used_mib if gpu else None,
        model_name=args.model,
        weights_bytes=(models.get(args.model) or {}).get("size_bytes"),
        size_bytes=bench.size_bytes,
        size_vram_bytes=bench.size_vram_bytes,
        num_ctx=args.num_ctx,
        eval_tokens_per_sec=bench.eval_tokens_per_sec,
    )
    recommended = diagnosis.recommended_num_ctx or args.num_ctx
    _print_json({"bench": bench.to_dict(), "diagnosis": diagnosis.to_dict()})

    modelfile = Path("Modelfile.localpilot")
    modelfile.write_text(diag.render_modelfile(args.model, recommended), encoding="utf-8")
    print(f"\n推荐上下文 {recommended}，Modelfile 已写入 {modelfile}")

    if args.apply:
        try:
            ollama_client.create_variant(args.new_model, args.model, recommended)
        except ollama_client.OllamaError as exc:
            print(f"创建变体失败：{exc}", file=sys.stderr)
            return 1
        print(f"已创建优化变体 {args.new_model}（num_ctx={recommended}），验证运行：")
        print(f"  python -m localpilot bench --model {args.new_model} --num-ctx {recommended}")
    else:
        print(f"固化配置运行：ollama create {args.new_model} -f {modelfile}")
        print("或加 --apply 由 LocalPilot 直接创建变体。")
    return 0


def pick_best(rows: list[dict]) -> dict | None:
    """从 sweep 结果中选最优配置：优先 100% GPU 中最快的，其次整体最快。"""
    if not rows:
        return None
    full_gpu = [r for r in rows if (r.get("cpu_offload_ratio") or 0) == 0]
    pool = full_gpu or rows
    fastest = max(r.get("eval_tokens_per_sec") or 0 for r in pool)
    # 速度在最快 95% 以内时，优先更大的上下文（更实用）
    near = [r for r in pool if (r.get("eval_tokens_per_sec") or 0) >= fastest * 0.95]
    return max(near, key=lambda r: r.get("num_ctx") or 0)


def cmd_sweep(args) -> int:
    """多档上下文自动扫描，找出速度与显存的最佳平衡点。"""
    contexts = [int(c) for c in args.contexts.split(",") if c.strip()]
    rows = []
    for ctx in contexts:
        try:
            bench = ollama_client.benchmark(args.model, num_ctx=ctx, num_predict=args.num_predict)
        except ollama_client.OllamaError as exc:
            print(f"num_ctx={ctx} 压测失败：{exc}", file=sys.stderr)
            continue
        row = {
            "num_ctx": ctx,
            "eval_tokens_per_sec": bench.eval_tokens_per_sec,
            "cpu_offload_ratio": bench.cpu_offload_ratio,
        }
        rows.append(row)
        offload = f"{bench.cpu_offload_ratio:.0%}" if bench.cpu_offload_ratio is not None else "?"
        print(f"num_ctx={ctx:<6} {bench.eval_tokens_per_sec:>6.2f} tok/s  CPU卸载 {offload}")
    best = pick_best(rows)
    if best:
        print(f"\n最优配置：num_ctx={best['num_ctx']}（{best['eval_tokens_per_sec']:.2f} tok/s）")
        print(f"固化运行：python -m localpilot optimize --model {args.model} --num-ctx {best['num_ctx']} --apply")
    history.record("sweep", {"model": args.model, "rows": rows, "best": best})
    _print_json({"sweep": rows, "best": best})
    return 0 if rows else 1


def cmd_backends(_args) -> int:
    """检测所有本地推理后端与 GGUF 模型文件。"""
    found = backends.detect_backends()
    if found:
        for item in found:
            print(f"{item['name']}（{item['base']}）：{len(item['models'])} 个模型")
            for model in item["models"]:
                print(f"  {model}")
    else:
        print("未检测到运行中的推理后端（Ollama / LM Studio / llama.cpp / vLLM）。")
    files = backends.find_gguf_files()
    if files:
        print(f"\n发现 {len(files)} 个 GGUF 模型文件：")
        for path in files:
            print(f"  {path}（{path.stat().st_size / 1024**3:.2f} GiB）")
        print("用 gguf 命令分析单个文件：python -m localpilot gguf --file <路径>")
    _print_json({"backends": found, "gguf_files": [str(p) for p in files]})
    return 0


def cmd_gguf(args) -> int:
    """解析 GGUF 文件头，估算 KV Cache 并推荐上下文（无需运行模型）。"""
    try:
        info = gguf.parse_gguf(args.file)
    except gguf.GGUFError as exc:
        print(str(exc), file=sys.stderr)
        return 1
    result = info.to_dict()
    gpus = hardware.detect_gpus()
    if gpus:
        gpu = gpus[0]
        others = max(gpu.vram_used_mib - 512, 0)
        result["vram_total_mib"] = gpu.vram_total_mib
        result["recommended_num_ctx"] = info.recommend_ctx(gpu.vram_total_mib, others)
    _print_json(result)
    if result.get("recommended_num_ctx"):
        print(f"\n在 {result['vram_total_mib']} MiB 显存上推荐上下文 {result['recommended_num_ctx']}"
              f"（KV Cache 约 {result['kv_kib_per_token']:.0f} KiB/token）")
        print("llama.cpp 启动示例：llama-server -m "
              f"\"{args.file}\" -c {result['recommended_num_ctx']} -ngl 99")
    return 0


def cmd_bench_openai(args) -> int:
    """压测 OpenAI 兼容后端（LM Studio / llama.cpp / vLLM）。"""
    try:
        result = openai_bench.bench_openai(args.base_url, args.model, num_predict=args.num_predict)
    except openai_bench.BenchError as exc:
        print(str(exc), file=sys.stderr)
        return 1
    history.record("bench-openai", result)
    _print_json(result)
    print(f"\n首 token 延迟 {result['ttft_seconds']}s，生成 {result['eval_tokens_per_sec']} tok/s")
    return 0


def cmd_recommend(_args) -> int:
    """按显存推荐可跑的模型规模与量化。"""
    gpus = hardware.detect_gpus()
    if not gpus:
        print("未检测到 NVIDIA 显卡。", file=sys.stderr)
        return 1
    gpu = gpus[0]
    rows = recommend_mod.recommend(gpu.vram_total_mib, others_mib=max(gpu.vram_used_mib, 1024))
    print(f"{gpu.name}（{gpu.vram_total_mib} MiB）可跑模型（预留 KV Cache 与其他程序）：")
    for row in rows:
        mark = "✓" if row["fits"] else "✗"
        detail = f"最高 {row['best_quant']}，权重约 {row['weights_gib']} GiB" if row["fits"] else f"最低 Q3_K_M 也需约 {row['weights_gib']} GiB"
        print(f"  {mark} {row['params_b']}B  {detail}")
    _print_json({"gpu": gpu.name, "vram_total_mib": gpu.vram_total_mib, "recommend": rows})
    return 0


def cmd_history(args) -> int:
    entries = history.load(limit=args.limit)
    if not entries:
        print("暂无压测历史，先跑一次 bench 或 sweep。")
        return 0
    for entry in entries:
        if entry["kind"] == "sweep" and entry.get("best"):
            print(f"{entry['time']}  sweep {entry.get('model','')}  最优 ctx={entry['best']['num_ctx']} "
                  f"{entry['best']['eval_tokens_per_sec']} tok/s")
        else:
            print(f"{entry['time']}  {entry['kind']} {entry.get('model','')}  "
                  f"ctx={entry.get('num_ctx','-')}  {entry.get('eval_tokens_per_sec','-')} tok/s")
    return 0


def cmd_profile(_args) -> int:
    """硬件画像 + 显存账本。"""
    gpus = hardware.detect_gpus()
    if not gpus:
        print("未检测到 NVIDIA 显卡。", file=sys.stderr)
        return 1
    gpu = gpus[0]
    prof = profile_mod.gpu_profile(gpu.name, gpu.vram_total_mib)
    ledger = profile_mod.vram_ledger(gpu.vram_total_mib, gpu.vram_used_mib, None, 8192, None)
    print(f"{prof['name']}｜{prof['tier']}｜显存 {gpu.vram_total_mib} MiB"
          + (f"｜带宽约 {prof['bandwidth_gb_s']} GB/s" if prof["bandwidth_gb_s"] else ""))
    print(f"适合：{prof['suitable']}")
    if prof["decode_ceiling_note"]:
        print(prof["decode_ceiling_note"])
    print(f"显存账本：已用 {gpu.vram_used_mib} / {gpu.vram_total_mib} MiB"
          f"（{ledger['usage_percent']}%），空闲 {ledger['free_mib']} MiB")
    _print_json({"profile": prof, "ledger": ledger})
    return 0


def cmd_predict(args) -> int:
    """KV Cache 溢出预测：运行前判断给定上下文/并发是否溢出。"""
    try:
        info = gguf.parse_gguf(args.file)
    except gguf.GGUFError as exc:
        print(str(exc), file=sys.stderr)
        return 1
    if not info.kv_bytes_per_token:
        print("无法从文件头估算 KV Cache（缺层数/KV 头数元数据）。", file=sys.stderr)
        return 1
    gpus = hardware.detect_gpus()
    if not gpus:
        print("未检测到 NVIDIA 显卡。", file=sys.stderr)
        return 1
    gpu = gpus[0]
    result = profile_mod.predict_overflow(
        gpu.vram_total_mib, max(gpu.vram_used_mib - 512, 0),
        info.file_size_bytes, info.kv_bytes_per_token, args.num_ctx, args.concurrency)
    _print_json(result)
    mark = {"safe": "✓ 安全", "risky": "⚠ 有风险", "overflow": "✗ 必然溢出"}[result["level"]]
    print(f"\n{mark}：权重 {result['weights_mib']} MiB + KV {result['kv_needed_mib']} MiB，"
          f"预算 {result['budget_mib']} MiB，余量 {result['headroom_mib']} MiB")
    print(result["advice"])
    return 0


def cmd_profiles(args) -> int:
    """生成三档配置并导出 JSON，可分享复现。"""
    data = profile_mod.config_profiles(args.model, args.num_ctx)
    path = profile_mod.export_profile(data, args.output)
    _print_json(data)
    print(f"\n配置档位已导出 {path}，可分享给同显卡用户直接复现。")
    return 0


def cmd_launch(args) -> int:
    """一键启动检查：后端健康 + 冒烟测试，失败给出回退建议。"""
    found = backends.detect_backends()
    if not found:
        print("未检测到运行中的推理后端。请先启动 Ollama / LM Studio / llama.cpp，"
              "或用 gguf 命令分析模型文件后按推荐参数启动。", file=sys.stderr)
        return 1
    for item in found:
        print(f"后端就绪：{item['name']}（{len(item['models'])} 个模型）")
    model = args.model or (found[0]["models"][0] if found[0]["models"] else None)
    if not model:
        print("后端已启动但未加载模型，请先拉取/加载一个模型。", file=sys.stderr)
        return 1
    print(f"冒烟测试：{model} …")
    try:
        if found[0]["kind"] == "ollama":
            bench = ollama_client.benchmark(model, num_ctx=args.num_ctx, num_predict=32,
                                            prompt="用一句话打招呼。")
            print(f"冒烟通过 ✓ 生成 {bench.eval_tokens_per_sec} tok/s，"
                  f"CPU 卸载 {round((bench.cpu_offload_ratio or 0) * 100)}%")
            print(f"回复：{bench.response_preview}")
        else:
            result = openai_bench.bench_openai(found[0]["base"], model, num_predict=32)
            print(f"冒烟通过 ✓ 首 token {result['ttft_seconds']}s，生成 {result['eval_tokens_per_sec']} tok/s")
    except Exception as exc:
        print(f"冒烟失败：{exc}", file=sys.stderr)
        print("回退建议：降上下文一档（sweep 找最优）、换更低量化，或检查显存是否被其他程序占满（profile 看账本）。")
        return 1
    return 0


def cmd_guard(args) -> int:
    """运行时守护：持续监控显存/温度/功耗并告警。"""
    print(f"守护监控 {args.seconds} 秒（每 {args.interval} 秒采样，Ctrl+C 停止）…")
    try:
        samples = guard_mod.guard(seconds=args.seconds, interval=args.interval,
                                  auto_stop=args.auto_stop)
    except KeyboardInterrupt:
        print("已停止。")
        return 0
    alerts = sum(1 for s in samples if not s["ok"])
    print(f"监控结束：{len(samples)} 次采样，{alerts} 次告警。")
    return 0


def cmd_route(args) -> int:
    """智能路由：本地优先，超长/失败自动云端兜底，全程透明。"""
    try:
        result = router_mod.run(args.prompt, args.model, local_ctx_limit=args.num_ctx,
                                privacy=args.privacy)
    except Exception as exc:
        print(f"路由执行失败：{exc}", file=sys.stderr)
        return 1
    history.record("route", {"route": result["route"], "reason": result["reason"]})
    _print_json(result)
    where = "本地" if result["route"] == "local" else "云端"
    print(f"\n本次走{where}：{result['reason']}")
    return 0


def cmd_setup(args) -> int:
    """首次运行一条命令：检测 → 画像 → 推荐 → 扫描 → 固化 → 冒烟。"""
    steps = ["硬件检测", "能力画像", "模型推荐", "多档扫描", "固化配置", "冒烟测试"]
    def step(i):
        print(f"\n[{i}/{len(steps)}] {steps[i-1]} …")
    step(1)
    gpus = hardware.detect_gpus()
    if not gpus:
        print("未检测到 NVIDIA 显卡，无法继续。", file=sys.stderr)
        return 1
    gpu = gpus[0]
    print(f"  {gpu.name}，显存 {gpu.vram_total_mib} MiB")
    step(2)
    prof = profile_mod.gpu_profile(gpu.name, gpu.vram_total_mib)
    print(f"  {prof['tier']}｜适合：{prof['suitable']}")
    step(3)
    rows = recommend_mod.recommend(gpu.vram_total_mib, others_mib=max(gpu.vram_used_mib, 1024))
    fits = [r for r in rows if r["fits"]]
    if fits:
        top = fits[-1]
        print(f"  这张卡最高可跑 {top['params_b']}B {top['best_quant']}")
    found = backends.detect_backends()
    ollama = next((b for b in found if b["kind"] == "ollama"), None)
    if not ollama or not ollama["models"]:
        print("\n未检测到 Ollama 已加载模型。先拉取一个模型再重跑 setup，"
              "或用 backends/gguf 命令走直接下载路线。")
        return 1
    model = args.model or ollama["models"][0]
    print(f"  使用模型：{model}")
    step(4)
    sweep_rows = []
    for ctx in (4096, 8192, 16384, 32768, 40960):
        bench = ollama_client.benchmark(model, num_ctx=ctx, num_predict=64)
        sweep_rows.append({"num_ctx": ctx, "eval_tokens_per_sec": bench.eval_tokens_per_sec,
                           "cpu_offload_ratio": bench.cpu_offload_ratio})
        print(f"  ctx={ctx:<6} {bench.eval_tokens_per_sec:>6.2f} tok/s  "
              f"卸载 {round((bench.cpu_offload_ratio or 0) * 100)}%")
    best = pick_best(sweep_rows)
    history.record("sweep", {"model": model, "rows": sweep_rows, "best": best})
    print(f"  最优上下文：{best['num_ctx']}")
    step(5)
    variant = args.new_model
    try:
        ollama_client.create_variant(variant, model, best["num_ctx"])
        print(f"  已固化变体 {variant}（num_ctx={best['num_ctx']}）")
    except Exception as exc:
        print(f"  固化失败：{exc}，可稍后用 optimize --apply 重试")
        variant = model
    profile_mod.export_profile(profile_mod.config_profiles(model, best["num_ctx"]))
    print("  三档配置已导出 localpilot-profile.json")
    step(6)
    bench = ollama_client.benchmark(variant, num_ctx=best["num_ctx"], num_predict=32,
                                    prompt="用一句话打招呼。")
    print(f"  冒烟通过 ✓ {bench.eval_tokens_per_sec} tok/s")
    print(f"\n全部完成。日常使用：ollama run {variant}，或打开仪表盘 python -m localpilot serve")
    return 0


def cmd_drift(args) -> int:
    """配置漂移检测：当前速度 vs 历史基线，偏差过大提示重新固化。"""
    entries = [e for e in history.load(limit=200)
               if e.get("kind") == "bench" and e.get("model") == args.model
               and e.get("num_ctx") == args.num_ctx]
    bench = ollama_client.benchmark(args.model, num_ctx=args.num_ctx, num_predict=64)
    current = bench.eval_tokens_per_sec
    history.record("bench", {"model": args.model, "num_ctx": args.num_ctx,
                             "eval_tokens_per_sec": current,
                             "cpu_offload_ratio": bench.cpu_offload_ratio})
    if not entries:
        print(f"当前 {current} tok/s，已记录为基线。以后运行 drift 即可对比。")
        return 0
    baseline = max(e["eval_tokens_per_sec"] for e in entries)
    delta = (current - baseline) / baseline * 100 if baseline else 0
    print(f"历史最佳 {baseline} tok/s（{len(entries)} 条记录），当前 {current} tok/s，偏差 {delta:+.1f}%")
    if delta <= -10:
        print("⚠ 配置已漂移：速度下降超过 10%，可能因驱动/CUDA/模型更新或后台占用。"
              "建议重跑 sweep 重新固化，并用 guard 检查温度与显存。")
    elif delta >= 10:
        print("速度提升超过 10%，可以尝试升一档上下文（sweep 验证）。")
    else:
        print("✓ 配置稳定，无明显漂移。")
    return 0


def cmd_quant_compare(args) -> int:
    """量化对比：固定上下文同题压测，比较速度/显存/卸载。"""
    models = [m.strip() for m in args.models.split(",") if m.strip()]
    rows = []
    for model in models:
        print(f"压测 {model}（num_ctx={args.num_ctx}）…")
        try:
            bench = ollama_client.benchmark(model, num_ctx=args.num_ctx,
                                            num_predict=args.num_predict)
        except ollama_client.OllamaError as exc:
            print(f"{model} 压测失败：{exc}", file=sys.stderr)
            continue
        rows.append({"model": model,
                     "eval_tokens_per_sec": bench.eval_tokens_per_sec,
                     "prompt_eval_tokens_per_sec": bench.prompt_eval_tokens_per_sec,
                     "size_bytes": bench.size_bytes,
                     "size_vram_bytes": bench.size_vram_bytes,
                     "cpu_offload_ratio": bench.cpu_offload_ratio})
    if not rows:
        return 1
    print("\n" + quant_mod.format_table(rows))
    result = quant_mod.compare_rows(rows)
    print("\n结论：" + result["verdict"])
    history.record("quant-compare", {"num_ctx": args.num_ctx, "rows": rows,
                                     "verdict": result["verdict"]})
    if args.explain:
        summary = ("量化对比实测（固定 num_ctx=" + str(args.num_ctx) + "）："
                   + "; ".join(f"{r['model']} {r['eval_tokens_per_sec']} tok/s "
                               f"卸载 {round((r['cpu_offload_ratio'] or 0) * 100)}%"
                               for r in rows)
                   + "。请解释量化等级取舍：质量、速度、显存三者如何权衡，"
                     "给消费级显卡用户的选择建议（不超过250字，直接给结论）。")
        try:
            explanation = cloud.chat(summary)
            print("\n云端解释（OpenCSG 平台模型）：\n" + explanation["content"])
            result["cloud_explanation"] = explanation["content"]
        except Exception as exc:
            print(f"云端解释失败：{exc}", file=sys.stderr)
    _print_json({"quant_compare": rows, "result": result})
    return 0


def cmd_cloud_test(args) -> int:
    try:
        result = cloud.chat(args.prompt)
    except cloud.CloudError as exc:
        print(str(exc), file=sys.stderr)
        return 1
    _print_json(result)
    print("\n调用记录已写入 logs/cloud_calls.jsonl（脱敏，不含密钥）。")
    return 0


def cmd_serve(args) -> int:
    web.serve(host=args.host, port=args.port)
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="localpilot", description="本地模型的显存账本与溢出诊断")
    sub = parser.add_subparsers(dest="command", required=True)

    diagnose_cmd = sub.add_parser("diagnose", help="一条命令诊断：为什么慢/为什么爆显存 + 显存账本")
    diagnose_cmd.add_argument("--model", default=None, help="模型名，默认第一个")
    diagnose_cmd.add_argument("--num-ctx", type=int, default=8192)
    diagnose_cmd.add_argument("--png", default=None, help="把账本导出成图片，如 ledger.png")
    diagnose_cmd.add_argument("--explain", action="store_true",
                              help="把诊断摘要发给 OpenCSG 云端模型生成修复步骤")
    diagnose_cmd.set_defaults(func=cmd_diagnose)
    sub.add_parser("doctor", help="检测设备、显存与本地模型").set_defaults(func=cmd_doctor)

    bench = sub.add_parser("bench", help="基准测试并诊断瓶颈")
    bench.add_argument("--model", required=True)
    bench.add_argument("--num-ctx", type=int, default=8192)
    bench.add_argument("--num-predict", type=int, default=128)
    bench.add_argument("--explain", action="store_true", help="调用 OpenCSG 平台模型生成解释")
    bench.add_argument("--report", nargs="?", const="reports/latest.md", help="生成 Markdown 报告")
    bench.set_defaults(func=cmd_bench)

    modelfile = sub.add_parser("modelfile", help="生成固化优化配置的 Modelfile")
    modelfile.add_argument("--model", required=True)
    modelfile.add_argument("--num-ctx", type=int, default=8192)
    modelfile.add_argument("--output", default="Modelfile.localpilot")
    modelfile.set_defaults(func=cmd_modelfile)

    optimize = sub.add_parser("optimize", help="一键优化：压测、诊断、生成并固化推荐配置")
    optimize.add_argument("--model", required=True)
    optimize.add_argument("--num-ctx", type=int, default=40960, help="当前配置上下文（压测起点）")
    optimize.add_argument("--new-model", default="localpilot-qwen3")
    optimize.add_argument("--apply", action="store_true", help="直接创建优化变体模型")
    optimize.set_defaults(func=cmd_optimize)

    sweep = sub.add_parser("sweep", help="多档上下文自动扫描，找最优配置")
    sweep.add_argument("--model", required=True)
    sweep.add_argument("--contexts", default="4096,8192,16384,32768,40960")
    sweep.add_argument("--num-predict", type=int, default=64)
    sweep.set_defaults(func=cmd_sweep)

    sub.add_parser("backends", help="检测 Ollama/LM Studio/llama.cpp/vLLM 与 GGUF 文件").set_defaults(func=cmd_backends)

    gguf_cmd = sub.add_parser("gguf", help="解析 GGUF 文件并推荐上下文")
    gguf_cmd.add_argument("--file", required=True)
    gguf_cmd.set_defaults(func=cmd_gguf)

    bench_oa = sub.add_parser("bench-openai", help="压测 LM Studio/llama.cpp/vLLM（OpenAI 兼容）")
    bench_oa.add_argument("--base-url", required=True, help="如 http://127.0.0.1:1234")
    bench_oa.add_argument("--model", required=True)
    bench_oa.add_argument("--num-predict", type=int, default=128)
    bench_oa.set_defaults(func=cmd_bench_openai)

    sub.add_parser("recommend", help="按显存推荐模型规模与量化").set_defaults(func=cmd_recommend)

    hist = sub.add_parser("history", help="查看压测历史")
    hist.add_argument("--limit", type=int, default=20)
    hist.set_defaults(func=cmd_history)

    sub.add_parser("profile", help="硬件画像与显存账本").set_defaults(func=cmd_profile)

    predict = sub.add_parser("predict", help="KV Cache 溢出预测（运行前）")
    predict.add_argument("--file", required=True, help="GGUF 模型文件路径")
    predict.add_argument("--num-ctx", type=int, default=8192)
    predict.add_argument("--concurrency", type=int, default=1)
    predict.set_defaults(func=cmd_predict)

    profiles = sub.add_parser("profiles", help="生成三档配置并导出 JSON")
    profiles.add_argument("--model", required=True)
    profiles.add_argument("--num-ctx", type=int, default=8192)
    profiles.add_argument("--output", default="localpilot-profile.json")
    profiles.set_defaults(func=cmd_profiles)

    launch = sub.add_parser("launch", help="一键启动检查与冒烟测试")
    launch.add_argument("--model", default=None)
    launch.add_argument("--num-ctx", type=int, default=8192)
    launch.set_defaults(func=cmd_launch)

    guard_cmd = sub.add_parser("guard", help="运行时守护监控")
    guard_cmd.add_argument("--seconds", type=int, default=60)
    guard_cmd.add_argument("--interval", type=int, default=5)
    guard_cmd.add_argument("--auto-stop", action="store_true",
                           help="显存≥98%% 或温度≥90°C 时自动停止正在运行的模型")
    guard_cmd.set_defaults(func=cmd_guard)

    route = sub.add_parser("route", help="智能路由：本地优先，云端兜底")
    route.add_argument("--prompt", required=True)
    route.add_argument("--model", required=True)
    route.add_argument("--num-ctx", type=int, default=8192)
    route.add_argument("--privacy", action="store_true", help="隐私模式：永不上云")
    route.set_defaults(func=cmd_route)

    setup = sub.add_parser("setup", help="首次运行一条命令全流程")
    setup.add_argument("--model", default=None)
    setup.add_argument("--new-model", default="localpilot-qwen3")
    setup.set_defaults(func=cmd_setup)

    drift = sub.add_parser("drift", help="配置漂移检测")
    drift.add_argument("--model", required=True)
    drift.add_argument("--num-ctx", type=int, default=8192)
    drift.set_defaults(func=cmd_drift)

    quant = sub.add_parser("quant-compare", help="量化对比：固定上下文同题压测")
    quant.add_argument("--models", required=True, help="逗号分隔的模型名")
    quant.add_argument("--num-ctx", type=int, default=8192)
    quant.add_argument("--num-predict", type=int, default=128)
    quant.add_argument("--explain", action="store_true", help="让 OpenCSG 平台模型解释取舍")
    quant.set_defaults(func=cmd_quant_compare)

    cloud_test = sub.add_parser("cloud-test", help="测试 OpenCSG 平台模型调用")
    cloud_test.add_argument("--prompt", default="用一句话介绍本地大模型推理的优势。")
    cloud_test.set_defaults(func=cmd_cloud_test)

    serve = sub.add_parser("serve", help="启动 Web 仪表盘")
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8765)
    serve.set_defaults(func=cmd_serve)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
