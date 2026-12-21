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

from . import backends, cloud, diagnose as diag, gguf, hardware, ollama_client, report as report_mod, web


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
    parser = argparse.ArgumentParser(prog="localpilot", description="本地推理调优 Agent")
    sub = parser.add_subparsers(dest="command", required=True)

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
