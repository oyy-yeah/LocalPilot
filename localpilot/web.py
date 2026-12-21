"""LocalPilot Web 仪表盘：标准库 http.server，零依赖。

本地运行：python -m localpilot serve --port 8765
后续上服务器时同一入口即可，云端部署只展示界面与云端模型功能，
硬件检测/压测在用户本地 Agent 上完成。
"""
from __future__ import annotations

import json
import os
import time
from collections import defaultdict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

from . import backends, cloud, diagnose as diag, hardware, ollama_client

PAGE = """<!DOCTYPE html>
<html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>LocalPilot · 本地推理调优 Agent</title>
<style>
:root{--ink:#000;--near:#212121;--mut:#93939f;--border:#d9d9dd;--border-l:#e5e7eb;--snow:#fafafa;--blue:#1863dc;--purple:#9b60aa;--ok:#0a7d4f;--warn:#b25e00;--bad:#c62828}
*{box-sizing:border-box}
body{margin:0;background:#fff;color:var(--near);font-family:Inter,Arial,"Microsoft YaHei",ui-sans-serif,system-ui,sans-serif;font-weight:400}
.wrap{max-width:1080px;margin:0 auto;padding:0 24px}
nav{display:flex;justify-content:space-between;align-items:center;padding:20px 0;border-bottom:1px solid var(--border-l)}
.logo{font-size:20px;color:var(--ink);letter-spacing:-.3px}
.logo b{font-weight:500}
.tag{font-family:ui-monospace,Menlo,Consolas,monospace;font-size:12px;letter-spacing:.28px;text-transform:uppercase;color:var(--mut)}
.hero{padding:64px 0 48px}
.hero h1{font-family:Georgia,"Songti SC","SimSun",serif;font-size:60px;font-weight:400;line-height:1.05;letter-spacing:-1.2px;color:var(--ink);margin:12px 0 16px}
.hero p{font-size:18px;line-height:1.4;color:var(--near);max-width:640px;margin:0}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(300px,1fr));gap:16px;padding-bottom:16px}
.card{background:#fff;border:1px solid var(--border-l);border-radius:22px;padding:28px}
.card .tag{display:block;margin-bottom:14px}
.big{font-size:40px;letter-spacing:-.5px;color:var(--ink);line-height:1.1}
.mut{color:var(--mut);font-size:14px;line-height:1.6}
.bar{height:6px;background:#f2f2f2;border-radius:9999px;overflow:hidden;margin:14px 0 10px}
.bar i{display:block;height:100%;background:var(--ink);border-radius:9999px;transition:width .6s}
section{padding:40px 0}
h2.sec{font-size:32px;font-weight:400;letter-spacing:-.32px;color:var(--ink);margin:8px 0 20px}
.row{display:flex;gap:12px;flex-wrap:wrap;align-items:center;margin:16px 0}
select{background:#fff;color:var(--near);border:1px solid var(--border);border-radius:9999px;padding:10px 16px;font-size:14px}
select:focus{outline:2px solid var(--blue);border-color:var(--purple)}
button{font-size:14px;font-weight:500;border-radius:9999px;padding:11px 22px;cursor:pointer;border:1px solid transparent;background:transparent;color:var(--ink)}
button:hover{color:var(--blue);opacity:.85}
button:focus{outline:2px solid var(--blue)}
button.cta{background:var(--ink);color:#fff}
button.cta:hover{background:var(--blue);color:#fff;opacity:1}
button:disabled{opacity:.4;cursor:default}
pre{white-space:pre-wrap;background:var(--snow);border:1px solid var(--border-l);border-radius:22px;padding:20px 24px;font-size:14px;line-height:1.7;color:var(--near)}
.ok{color:var(--ok)}.warn{color:var(--warn)}.critical{color:var(--bad)}
.band{background:linear-gradient(135deg,#17171c 0%,#2a1454 55%,#4a1d7a 100%);color:#fff;border-radius:22px;padding:44px 40px;margin:24px 0 56px}
.band .tag{color:#c9b8e8}
.band h2{font-family:Georgia,"Songti SC",serif;font-size:40px;font-weight:400;letter-spacing:-.8px;margin:10px 0 8px}
.band p{color:#ddd6f3;font-size:16px;line-height:1.5;max-width:620px}
.band button.cta{background:#fff;color:var(--ink)}
.band button.cta:hover{background:var(--blue);color:#fff}
.band select{background:transparent;color:#fff;border-color:#6b5a99}
.band select option{color:#000}
.sweep-row{display:grid;grid-template-columns:110px 1fr 170px;gap:16px;align-items:center;padding:10px 0;border-bottom:1px solid rgba(255,255,255,.14);font-size:14px}
.sweep-row:last-child{border-bottom:0}
.sweep-track{height:14px;background:rgba(255,255,255,.14);border-radius:9999px;overflow:hidden}
.sweep-fill{height:100%;background:#fff;border-radius:9999px;transition:width .8s}
.sweep-row.best .sweep-fill{background:#7db4ff}
.sweep-row.best .ctx{color:#7db4ff}
.badge{display:inline-block;background:var(--blue);color:#fff;border-radius:9999px;padding:2px 10px;font-size:12px;margin-left:8px}
.off{color:#c9b8e8}
footer{border-top:1px solid var(--border-l);padding:28px 0 44px}
@media(max-width:640px){.hero h1{font-size:40px}.band{padding:32px 22px}.sweep-row{grid-template-columns:84px 1fr 130px}}
</style></head><body><div class="wrap">
<nav><div class="logo"><b>LocalPilot</b></div><div class="tag">Local Inference Tuning Agent</div></nav>
<header class="hero">
<span class="tag">面向消费级显卡</span>
<h1>让本地大模型<br>跑在它该有的速度。</h1>
<p>自动检测硬件、压测、诊断 KV Cache 溢出，一键固化最优配置；复杂问题交给 OpenCSG 云端模型解释。本地优先，云端兜底。</p>
</header>
<div class="grid">
 <div class="card"><span class="tag">Device · 设备</span><div id="sys" class="mut">检测中…</div></div>
 <div class="card"><span class="tag">VRAM · 显存</span><div id="gpu" class="mut">检测中…</div></div>
 <div class="card"><span class="tag">Models · 本地模型</span><div id="models" class="mut">检测中…</div></div>
 <div class="card"><span class="tag">Backends · 推理后端</span><div id="backends" class="mut">检测中…</div></div>
</div>
<section>
<span class="tag">Benchmark · 基准测试</span>
<h2 class="sec">压测与瓶颈诊断</h2>
<div class="card">
<div class="row">
 <select id="model"></select>
 <label class="mut">上下文 <select id="ctx">
  <option>2048</option><option>4096</option><option selected>8192</option>
  <option>16384</option><option>32768</option><option>40960</option></select></label>
 <button id="run" class="cta">开始压测</button>
 <button id="explain" disabled>云端智能解释</button>
</div>
<div id="result" class="mut">选择模型与上下文后开始压测。建议先用默认大上下文测一次，再用推荐值对比。</div>
</div>
</section>
<div class="band">
<span class="tag">Sweep · 多档扫描</span>
<h2>一条命令，找到甜点位。</h2>
<p>自动扫描五档上下文，比较生成速度与 CPU 卸载比例，直接给出最优配置。</p>
<div class="row">
 <select id="sweep-model"></select>
 <button id="sweep-run" class="cta">开始扫描</button>
</div>
<div id="sweep-result"><p style="color:#c9b8e8">扫描约需 1–2 分钟，结果将以图表呈现。</p></div>
</div>
<footer><span class="tag">LocalPilot · 开放引力 OPC 先锋挑战赛（盐城站）参赛作品 · github.com/oyy-yeah/LocalPilot</span></footer>
</div><script>
const $=id=>document.getElementById(id);let last=null;
async function load(){
 const d=await (await fetch('api/doctor')).json();
 const s=d.system;$('sys').innerHTML=`<div class="big">${s.os}</div><p class="mut">CPU 核心 ${s.cpu_count} · 内存 ${s.memory_gb} GB</p>`;
 const g=s.gpus[0];
 $('gpu').innerHTML=g?`<div class="big">${g.vram_used_mib}<span style="font-size:18px;color:var(--mut)"> / ${g.vram_total_mib} MiB</span></div>
  <div class="bar"><i style="width:${g.vram_used_mib/g.vram_total_mib*100}%"></i></div><p class="mut">${g.name}</p>`:'未检测到 NVIDIA 显卡';
 $('models').innerHTML=d.models.length?d.models.map(m=>`<div style="color:var(--ink)">${m.name}</div><p class="mut">${m.parameter_size||''} ${m.quantization||''}</p>`).join(''):'未检测到 Ollama 模型';
 const bk=(d.backends||[]).map(b=>`<div style="color:var(--ink)">${b.name} <span class="mut">${b.base}</span></div><p class="mut">${b.models.length} 个模型</p>`).join('');
 const gg=(d.gguf_files||[]).length?`<p class="mut">GGUF 文件 ${d.gguf_files.length} 个</p>`:'';
 $('backends').innerHTML=(bk||'<p class="mut">未检测到 Ollama / LM Studio / llama.cpp / vLLM</p>')+gg;
 const opts=d.models.map(m=>`<option>${m.name}</option>`).join('');
 $('model').innerHTML=opts;$('sweep-model').innerHTML=opts;
}
$('run').onclick=async()=>{
 $('run').disabled=true;$('result').textContent='压测中，模型生成需要一些时间…';
 const q=new URLSearchParams({model:$('model').value,num_ctx:$('ctx').value});
 const d=await (await fetch('api/bench?'+q)).json();last=d;$('run').disabled=false;
 if(d.error){$('result').textContent=d.error;return}
 const b=d.bench,g=d.diagnosis;$('explain').disabled=false;
 $('result').innerHTML=`<div class="big">${b.eval_tokens_per_sec}<span style="font-size:18px;color:var(--mut)"> tokens/s</span></div>
 <p class="mut">预填充 ${b.prompt_eval_tokens_per_sec} tokens/s · CPU 卸载 ${Math.round((b.cpu_offload_ratio||0)*100)}%</p>
 <p class="${g.level}">${g.title}</p><pre>${g.findings.join('\\n')}\\n\\n建议：\\n${g.recommendations.join('\\n')}</pre>`;
};
$('explain').onclick=async()=>{
 $('explain').disabled=true;
 const r=await fetch('api/explain',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(last)});
 const d=await r.json();$('explain').disabled=false;
 $('result').innerHTML+=`<pre>${d.error||d.content}</pre>`;
};
$('sweep-run').onclick=async()=>{
 $('sweep-run').disabled=true;
 $('sweep-result').innerHTML='<p style="color:#c9b8e8">扫描中，五档上下文逐档压测…</p>';
 const q=new URLSearchParams({model:$('sweep-model').value});
 const d=await (await fetch('api/sweep?'+q)).json();$('sweep-run').disabled=false;
 if(d.error){$('sweep-result').innerHTML=`<p>${d.error}</p>`;return}
 const max=Math.max(...d.sweep.map(r=>r.eval_tokens_per_sec));
 $('sweep-result').innerHTML=d.sweep.map(r=>`
  <div class="sweep-row ${d.best&&r.num_ctx===d.best.num_ctx?'best':''}">
   <div class="ctx">ctx ${r.num_ctx}${d.best&&r.num_ctx===d.best.num_ctx?'<span class="badge">最优</span>':''}</div>
   <div class="sweep-track"><div class="sweep-fill" style="width:${r.eval_tokens_per_sec/max*100}%"></div></div>
   <div>${r.eval_tokens_per_sec.toFixed(2)} tok/s <span class="off">· 卸载 ${Math.round((r.cpu_offload_ratio||0)*100)}%</span></div>
  </div>`).join('')+(d.best?`<p style="margin-top:18px">最优配置 num_ctx=${d.best.num_ctx}，固化运行：<br><code>python -m localpilot optimize --model ${$('sweep-model').value} --num-ctx ${d.best.num_ctx} --apply</code></p>`:'');
};
load();
</script></body></html>
"""


DEMO = os.environ.get("LOCALPILOT_DEMO") == "1"
_DEMO_MODEL = "modelscope.cn/Qwen/Qwen3-8B-GGUF:Q4_K_M"
_DEMO_SWEEP = [
    {"num_ctx": 4096, "eval_tokens_per_sec": 42.53, "cpu_offload_ratio": 0.0},
    {"num_ctx": 8192, "eval_tokens_per_sec": 40.89, "cpu_offload_ratio": 0.0},
    {"num_ctx": 16384, "eval_tokens_per_sec": 25.88, "cpu_offload_ratio": 0.1757},
    {"num_ctx": 32768, "eval_tokens_per_sec": 14.02, "cpu_offload_ratio": 0.3847},
    {"num_ctx": 40960, "eval_tokens_per_sec": 12.38, "cpu_offload_ratio": 0.4571},
]


def _demo_doctor() -> dict:
    return {
        "demo": True,
        "system": {
            "os": "Windows 11（演示数据）", "machine": "AMD64", "python": "3.14.2",
            "cpu_count": 20, "memory_gb": 15.6,
            "gpus": [{"name": "NVIDIA GeForce RTX 4060 Laptop GPU",
                      "vram_total_mib": 8188, "vram_used_mib": 7359,
                      "vram_free_mib": 829, "util_percent": 92,
                      "temperature_c": 68, "power_w": 95.0}],
        },
        "models": [{"name": _DEMO_MODEL, "size_bytes": 5029118464,
                    "parameter_size": "8.2B", "quantization": "Q4_K_M"},
                   {"name": "localpilot-qwen3:latest", "size_bytes": 5029118464,
                    "parameter_size": "8.2B", "quantization": "Q4_K_M"}],
        "running": [], "ollama_error": None,
        "backends": [{"name": "Ollama", "base": "http://127.0.0.1:11434", "kind": "ollama",
                      "models": ["localpilot-qwen3:latest", _DEMO_MODEL]}],
        "gguf_files": [],
    }


def _doctor() -> dict:
    if DEMO:
        return _demo_doctor()
    system = hardware.system_info()
    try:
        models = ollama_client.list_models()
        running = ollama_client.running_models()
        error = None
    except ollama_client.OllamaError as exc:
        models, running, error = [], [], str(exc)
    return {
        "system": system, "models": models, "running": running, "ollama_error": error,
        "backends": backends.detect_backends(),
        "gguf_files": [str(p) for p in backends.find_gguf_files()],
    }


def _bench(model: str, num_ctx: int) -> dict:
    if DEMO:
        row = min(_DEMO_SWEEP, key=lambda r: abs(r["num_ctx"] - num_ctx))
        bench_dict = {
            "model": model, "num_ctx": num_ctx, "num_predict": 128,
            "eval_tokens_per_sec": row["eval_tokens_per_sec"],
            "prompt_eval_tokens_per_sec": 143.16, "load_seconds": 0.01,
            "total_seconds": 3.1, "size_bytes": 5988784536,
            "size_vram_bytes": 5988784536 if row["cpu_offload_ratio"] == 0 else 6229642444,
            "cpu_offload_ratio": row["cpu_offload_ratio"],
            "response_preview": "（演示数据，来自 RTX 4060 Laptop 实测）",
        }
        diagnosis = diag.diagnose(
            vram_total_mib=8188, vram_used_mib=7359, model_name=model,
            weights_bytes=5029118464, size_bytes=bench_dict["size_bytes"],
            size_vram_bytes=bench_dict["size_vram_bytes"], num_ctx=num_ctx,
            eval_tokens_per_sec=row["eval_tokens_per_sec"],
        )
        return {"bench": bench_dict, "diagnosis": diagnosis.to_dict(), "demo": True}
    bench = ollama_client.benchmark(model, num_ctx=num_ctx)
    models = {m["name"]: m for m in ollama_client.list_models()}
    gpus = hardware.detect_gpus()
    gpu = gpus[0] if gpus else None
    diagnosis = diag.diagnose(
        vram_total_mib=gpu.vram_total_mib if gpu else None,
        vram_used_mib=gpu.vram_used_mib if gpu else None,
        model_name=model,
        weights_bytes=(models.get(model) or {}).get("size_bytes"),
        size_bytes=bench.size_bytes,
        size_vram_bytes=bench.size_vram_bytes,
        num_ctx=num_ctx,
        eval_tokens_per_sec=bench.eval_tokens_per_sec,
    )
    return {"bench": bench.to_dict(), "diagnosis": diagnosis.to_dict()}


def _sweep(model: str) -> dict:
    if DEMO:
        return {"sweep": _DEMO_SWEEP, "best": _DEMO_SWEEP[1], "demo": True}
    rows = []
    for ctx in (4096, 8192, 16384, 32768, 40960):
        bench = ollama_client.benchmark(model, num_ctx=ctx, num_predict=64)
        rows.append({
            "num_ctx": ctx,
            "eval_tokens_per_sec": bench.eval_tokens_per_sec,
            "cpu_offload_ratio": bench.cpu_offload_ratio,
        })
    full_gpu = [r for r in rows if (r["cpu_offload_ratio"] or 0) == 0]
    pool = full_gpu or rows
    fastest = max(r["eval_tokens_per_sec"] or 0 for r in pool)
    near = [r for r in pool if (r["eval_tokens_per_sec"] or 0) >= fastest * 0.95]
    best = max(near, key=lambda r: r["num_ctx"]) if near else None
    return {"sweep": rows, "best": best}


_rate_hits: dict[str, list[float]] = defaultdict(list)
_rate_day: list[float] = []


def _rate_ok(ip: str) -> bool:
    now = time.time()
    _rate_hits[ip] = [t for t in _rate_hits[ip] if now - t < 3600]
    _rate_day[:] = [t for t in _rate_day if now - t < 86400]
    if len(_rate_hits[ip]) >= 5 or len(_rate_day) >= 50:
        return False
    _rate_hits[ip].append(now)
    _rate_day.append(now)
    return True


class Handler(BaseHTTPRequestHandler):
    def _send_json(self, data: dict, status: int = 200) -> None:
        body = json.dumps(data, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:  # noqa: N802
        parsed = urlparse(self.path)
        try:
            if parsed.path == "/":
                body = PAGE.encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            elif parsed.path == "/api/doctor":
                self._send_json(_doctor())
            elif parsed.path == "/api/bench":
                query = parse_qs(parsed.query)
                model = (query.get("model") or [""])[0]
                num_ctx = int((query.get("num_ctx") or ["8192"])[0])
                if not model:
                    self._send_json({"error": "缺少 model 参数"}, 400)
                else:
                    self._send_json(_bench(model, num_ctx))
            elif parsed.path == "/api/sweep":
                query = parse_qs(parsed.query)
                model = (query.get("model") or [""])[0]
                if not model:
                    self._send_json({"error": "缺少 model 参数"}, 400)
                else:
                    self._send_json(_sweep(model))
            else:
                self._send_json({"error": "not found"}, 404)
        except Exception as exc:  # 界面层兜底，错误以 JSON 返回
            self._send_json({"error": str(exc)}, 500)

    def do_POST(self) -> None:  # noqa: N802
        if urlparse(self.path).path != "/api/explain":
            self._send_json({"error": "not found"}, 404)
            return
        try:
            length = int(self.headers.get("Content-Length") or 0)
            if length > 16384:
                self._send_json({"error": "请求体过大"}, 413)
                return
            payload = json.loads(self.rfile.read(length) or b"{}")
            if DEMO and os.environ.get("LOCALPILOT_DEMO_CLOUD") == "1":
                ip = self.headers.get("X-Real-IP") or self.client_address[0]
                if not _rate_ok(ip):
                    self._send_json({"error": "演示站云端解释已达限流（每 IP 每小时 5 次 / 全站每天 50 次），请稍后再试。"}, 429)
                    return
            if DEMO and os.environ.get("LOCALPILOT_DEMO_CLOUD") != "1":
                # 公开演示站默认返回真实调用的缓存解释，避免访客刷 Token 券
                self._send_json({
                    "model": "deepseek-v4.1-flash-1017（缓存的真实调用结果）",
                    "latency_seconds": 5.37,
                    "content": "瓶颈原因：模型已100%在GPU、无CPU卸载，生成约44 tok/s说明算力与卸载策略正常；"
                               "真正限制是显存余量仅约767 MiB（91%占用），长上下文、并发或更大批次时易触发OOM/降速。\n\n"
                               "可执行步骤：\n1. 当前配置保持不动，作为健康基线。\n"
                               "2. 将上下文长度、批大小、并发数设上限，压测时保持显存≤85%–90%。\n"
                               "3. 定期用固定提示压测并记录tokens/s与显存峰值。\n"
                               "4. 若长上下文/并发导致OOM，优先降上下文或并发，其次降批次；必要时换更小量化版本。\n"
                               "5. 监控KV Cache增长，避免余量被吃满。",
                })
                return
            result = cloud.explain_diagnosis(payload.get("diagnosis") or {}, payload.get("bench"))
            self._send_json(result)
        except Exception as exc:
            self._send_json({"error": str(exc)}, 500)

    def log_message(self, *args) -> None:
        pass


def serve(host: str = "127.0.0.1", port: int = 8765) -> None:
    server = ThreadingHTTPServer((host, port), Handler)
    print(f"LocalPilot 已启动：http://{host}:{port}（Ctrl+C 停止）")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        server.shutdown()
