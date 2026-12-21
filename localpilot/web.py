"""LocalPilot Web 仪表盘：标准库 http.server，零依赖。

本地运行：python -m localpilot serve --port 8765
后续上服务器时同一入口即可，云端部署只展示界面与云端模型功能，
硬件检测/压测在用户本地 Agent 上完成。
"""
from __future__ import annotations

import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

from . import cloud, diagnose as diag, hardware, ollama_client

PAGE = """<!DOCTYPE html>
<html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>LocalPilot · 本地推理调优 Agent</title>
<style>
:root{--bg:#06283d;--card:#0a3a56;--ink:#eaf6ff;--mut:#9fc6dd;--acc:#37c8f0;--warn:#ffb454;--bad:#ff7a7a;--ok:#5ee0a0}
*{box-sizing:border-box}body{margin:0;font-family:system-ui,"Microsoft YaHei",sans-serif;background:linear-gradient(180deg,#041c2c,#06283d);color:var(--ink)}
.wrap{max-width:960px;margin:0 auto;padding:28px 18px 48px}
h1{font-size:28px;margin:0}h1 span{color:var(--acc)}.sub{color:var(--mut);margin:6px 0 22px}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(260px,1fr));gap:14px}
.card{background:var(--card);border:1px solid #14506f;border-radius:14px;padding:16px}
.card h2{font-size:15px;margin:0 0 10px;color:var(--acc)}
.big{font-size:30px;font-weight:700}.mut{color:var(--mut);font-size:13px;line-height:1.7}
button{background:var(--acc);color:#032233;border:0;border-radius:9px;padding:9px 16px;font-weight:700;cursor:pointer}
button:disabled{opacity:.5}select,input{background:#06283d;color:var(--ink);border:1px solid #14506f;border-radius:8px;padding:8px}
.bar{height:10px;background:#06283d;border-radius:6px;overflow:hidden;margin:8px 0}
.bar i{display:block;height:100%;background:var(--acc)}
pre{white-space:pre-wrap;background:#041c2c;border-radius:10px;padding:12px;font-size:13px;line-height:1.7;overflow:auto}
.ok{color:var(--ok)}.warn{color:var(--warn)}.critical{color:var(--bad)}
.row{display:flex;gap:10px;flex-wrap:wrap;align-items:center;margin:10px 0}
</style></head><body><div class="wrap">
<h1>Local<span>Pilot</span></h1>
<p class="sub">面向消费级显卡的本地大模型推理调优 Agent · 本地检测压测 + OpenCSG 云端智能建议</p>
<div class="grid">
 <div class="card"><h2>设备</h2><div id="sys" class="mut">检测中…</div></div>
 <div class="card"><h2>显存</h2><div id="gpu" class="mut">检测中…</div></div>
 <div class="card"><h2>本地模型</h2><div id="models" class="mut">检测中…</div></div>
</div>
<div class="card" style="margin-top:14px"><h2>基准测试与诊断</h2>
<div class="row">
 <select id="model"></select>
 <label class="mut">上下文 <select id="ctx">
  <option>2048</option><option>4096</option><option selected>8192</option>
  <option>16384</option><option>32768</option><option>40960</option></select></label>
 <button id="run">开始压测</button>
 <button id="explain" disabled>云端智能解释</button>
</div>
<div id="result" class="mut">选择模型与上下文后开始压测。建议先用默认大上下文测一次，再用推荐值对比。</div>
</div>
</div><script>
const $=id=>document.getElementById(id);let last=null;
async function load(){
 const d=await (await fetch('/api/doctor')).json();
 const s=d.system;$('sys').innerHTML=`系统：${s.os}<br>CPU 核心：${s.cpu_count} · 内存：${s.memory_gb} GB`;
 const g=s.gpus[0];
 $('gpu').innerHTML=g?`<div class="big">${g.vram_used_mib} / ${g.vram_total_mib} MiB</div>
  <div class="bar"><i style="width:${g.vram_used_mib/g.vram_total_mib*100}%"></i></div>${g.name}`:'未检测到 NVIDIA 显卡';
 $('models').innerHTML=d.models.length?d.models.map(m=>`${m.name}<br><span class="mut">${m.parameter_size||''} ${m.quantization||''}</span>`).join('<hr>'):'未检测到 Ollama 模型';
 $('model').innerHTML=d.models.map(m=>`<option>${m.name}</option>`).join('');
}
$('run').onclick=async()=>{
 $('run').disabled=true;$('result').textContent='压测中，模型生成需要一些时间…';
 const q=new URLSearchParams({model:$('model').value,num_ctx:$('ctx').value});
 const d=await (await fetch('/api/bench?'+q)).json();last=d;$('run').disabled=false;
 if(d.error){$('result').textContent=d.error;return}
 const b=d.bench,g=d.diagnosis;$('explain').disabled=false;
 $('result').innerHTML=`<div class="big">${b.eval_tokens_per_sec} tokens/s</div>
 <p class="mut">预填充 ${b.prompt_eval_tokens_per_sec} tokens/s · CPU 卸载 ${Math.round((b.cpu_offload_ratio||0)*100)}%</p>
 <p class="${g.level}"><b>${g.title}</b></p><pre>${g.findings.join('\\n')}\\n\\n建议：\\n${g.recommendations.join('\\n')}</pre>`;
};
$('explain').onclick=async()=>{
 $('explain').disabled=true;
 const r=await fetch('/api/explain',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(last)});
 const d=await r.json();$('explain').disabled=false;
 $('result').innerHTML+=`<pre>${d.error||d.content}</pre>`;
};
load();
</script></body></html>"""


def _doctor() -> dict:
    system = hardware.system_info()
    try:
        models = ollama_client.list_models()
        running = ollama_client.running_models()
        error = None
    except ollama_client.OllamaError as exc:
        models, running, error = [], [], str(exc)
    return {"system": system, "models": models, "running": running, "ollama_error": error}


def _bench(model: str, num_ctx: int) -> dict:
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
            payload = json.loads(self.rfile.read(length) or b"{}")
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
