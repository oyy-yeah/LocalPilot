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

from . import backends, cloud, diagnose as diag, hardware, ledger as ledger_mod, ollama_client

PAGE = """<!DOCTYPE html>
<html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>LocalPilot — 本地模型的显存去向与溢出诊断</title>
<link rel="preconnect" href="https://fonts.googleapis.com">
<link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600&display=swap" rel="stylesheet">
<style>
:root{--ink:#0a0a0a;--paper:#f4f4f2;--mut:#6e6e69;--line:#dcdcd8;--accent:#1e4fd8;--deep:#062a47;--ok:#0a7d4f;--warn:#b25e00;--bad:#c62828}
*{box-sizing:border-box;margin:0}
html{scroll-behavior:smooth}
body{background:var(--paper);color:var(--ink);font-family:Inter,Arial,"Microsoft YaHei",ui-sans-serif,system-ui,sans-serif;overflow-x:hidden}
#progress{position:fixed;top:0;left:0;height:2px;background:var(--accent);width:0;z-index:98}
.wrap{max-width:1240px;margin:0 auto;padding:0 32px}
nav{position:sticky;top:0;z-index:50;display:flex;justify-content:space-between;align-items:center;padding:18px max(32px,calc(50vw - 620px));margin:0 calc(50% - 50vw);background:rgba(244,244,242,.85);-webkit-backdrop-filter:blur(14px) saturate(1.5);backdrop-filter:blur(14px) saturate(1.5);border-bottom:1px solid var(--line);color:var(--ink)}
.logo{font-size:18px;font-weight:600;letter-spacing:-.02em}
.tag{font-family:ui-monospace,Menlo,Consolas,monospace;font-size:11px;letter-spacing:.18em;text-transform:uppercase;color:var(--mut)}
.nav-links{display:flex;gap:28px}
.nav-links a{color:var(--ink);text-decoration:none;font-size:14px;font-weight:500;position:relative;padding:4px 0}
.nav-links a::after{content:'';position:absolute;left:0;bottom:0;height:2px;width:0;background:var(--accent);transition:width .35s cubic-bezier(.22,1,.36,1)}
.nav-links a:hover::after,.nav-links a.active::after{width:100%}
.hero{padding:9vh 0 6vh}
.hero .tag{display:block;margin-bottom:28px}
h1{font-size:clamp(56px,10.5vw,148px);line-height:1.04;font-weight:600;letter-spacing:-.012em}
h1 .line{display:block;overflow:hidden}
h1 .line span{display:inline-block;transform:translateY(110%);animation:rise 1s cubic-bezier(.22,1,.36,1) forwards}
h1 .line:nth-child(2) span{animation-delay:.12s}
h1 em{font-style:normal;color:transparent;-webkit-text-stroke:1.5px var(--ink)}
@keyframes rise{to{transform:translateY(0)}}
.hero p{margin-top:36px;font-size:19px;line-height:1.55;max-width:560px;color:#3d3d3a;opacity:0;animation:fade 1s .5s forwards}
@keyframes fade{to{opacity:1}}
.hero-cta{display:flex;gap:14px;flex-wrap:wrap;margin-top:42px;opacity:0;animation:fade 1s .7s forwards}
a.btn{display:inline-block;font-size:15px;font-weight:500;border-radius:999px;padding:14px 30px;border:1px solid var(--ink);background:transparent;color:var(--ink);text-decoration:none;transition:background .3s,color .3s,border-color .3s,transform .15s;will-change:transform}
a.btn.cta{background:var(--ink);color:var(--paper)}
a.btn:hover{background:var(--accent);border-color:var(--accent);color:#fff}
a.btn:active{transform:scale(.97)}
.big,.result-num,.m-val,.sea-num{font-variant-numeric:tabular-nums}
.marquee{border-top:1px solid var(--line);border-bottom:1px solid var(--line);padding:14px 0;overflow:hidden;white-space:nowrap;margin:4vh 0 0}
.marquee:hover div{animation-play-state:paused}
.marquee div{display:inline-block;animation:scroll 22s linear infinite;font-family:ui-monospace,monospace;font-size:12px;letter-spacing:.2em;text-transform:uppercase;color:var(--mut)}
@keyframes scroll{to{transform:translateX(-50%)}}
.reveal{opacity:0;transform:translateY(36px);transition:opacity .9s cubic-bezier(.22,1,.36,1),transform .9s cubic-bezier(.22,1,.36,1)}
.reveal.in{opacity:1;transform:none}
.grid{display:grid;grid-template-columns:repeat(4,1fr);border-left:1px solid var(--line);margin:8vh 0 0}
.cell{border-right:1px solid var(--line);border-top:1px solid var(--line);border-bottom:1px solid var(--line);padding:28px 24px 36px;min-height:210px;position:relative;transition:background .4s,color .4s}
.cell:hover{background:var(--ink);color:var(--paper)}
.cell:hover .mut{color:#b9b9b4}.cell:hover .tag{color:#b9b9b4}
.cell .idx{position:absolute;top:24px;right:24px;font-family:ui-monospace,monospace;font-size:11px;color:var(--mut)}
.big{font-size:clamp(30px,3.4vw,44px);font-weight:600;letter-spacing:-.015em;line-height:1.08;margin:52px 0 12px;overflow-wrap:break-word}
.entry{margin-top:44px}.entry+.entry{margin-top:24px}
.entry .big{font-size:22px;line-height:1.3;letter-spacing:-.01em;margin:0 0 6px}
.mut{color:var(--mut);font-size:14px;line-height:1.6;transition:color .4s}
.bar{height:3px;background:var(--line);margin:16px 0 6px;overflow:hidden}
.bar i{display:block;height:100%;background:var(--accent);width:0;transition:width 1.2s cubic-bezier(.22,1,.36,1)}
section{padding:11vh 0 0}
.sec-head{display:flex;align-items:baseline;gap:24px;border-bottom:1px solid var(--ink);padding-bottom:18px}
.sec-head .no{font-family:ui-monospace,monospace;font-size:12px;color:var(--accent)}
h2{font-size:clamp(38px,5.5vw,72px);font-weight:600;letter-spacing:-.015em;line-height:1.08}
.row{display:flex;gap:14px;flex-wrap:wrap;align-items:center;margin:36px 0}
select{background:transparent;color:var(--ink);border:1px solid var(--ink);border-radius:999px;padding:12px 20px;font-size:14px;cursor:pointer;transition:background .3s,color .3s}
select:hover{background:var(--ink);color:var(--paper)}
button{font-size:14px;font-weight:500;border-radius:999px;padding:13px 28px;cursor:pointer;border:1px solid var(--ink);background:transparent;color:var(--ink);transition:background .3s,color .3s,transform .15s;will-change:transform}
button.cta{background:var(--ink);color:var(--paper)}
button:hover{background:var(--accent);border-color:var(--accent);color:#fff}
button:active{transform:scale(.97)}
button:disabled{opacity:.35;cursor:default}
@media(prefers-reduced-motion:reduce){
 *,*::before,*::after{animation-duration:.15s!important;transition-duration:.15s!important}
 h1 .line span{transform:none}.hero p{opacity:1}.hero-cta{opacity:1}
 .reveal{opacity:1;transform:none}
 .marquee div{animation:none}
 button:active{transform:none}}
.result-num{font-size:clamp(72px,11vw,160px);font-weight:600;letter-spacing:-.04em;line-height:1}
.result-num small{font-size:20px;color:var(--mut);letter-spacing:0}
pre{white-space:pre-wrap;border-top:1px solid var(--line);padding:24px 0;font-size:15px;line-height:1.75;color:#3d3d3a;margin-top:28px}
.ok{color:var(--ok)}.warn{color:var(--warn)}.critical{color:var(--bad)}
.sweep-row{display:grid;grid-template-columns:120px 1fr 200px;gap:20px;align-items:center;padding:22px 0;border-bottom:1px solid var(--line);font-size:15px;transition:padding-left .35s}
.sweep-row:hover{padding-left:14px}
.sweep-row .ctx{font-family:ui-monospace,monospace}
.sweep-track{height:2px;background:var(--line);position:relative}
.sweep-fill{position:absolute;left:0;top:-1px;height:4px;background:var(--ink);width:0;transition:width 1.1s cubic-bezier(.22,1,.36,1)}
.sweep-row.best .sweep-fill{background:var(--accent)}
.sweep-row.best .ctx{color:var(--accent);font-weight:600}
.badge{display:inline-block;background:var(--accent);color:#fff;border-radius:999px;padding:3px 12px;font-size:12px;margin-left:10px;vertical-align:2px}
.feat-grid{display:grid;grid-template-columns:repeat(3,1fr);border-left:1px solid var(--line);margin-top:48px}
.feat{display:flex;flex-direction:column;min-height:248px;border-right:1px solid var(--line);border-bottom:1px solid var(--line);padding:30px 26px 34px;transition:background .4s,color .4s}
.feat:nth-child(-n+3){border-top:1px solid var(--line)}
.feat:hover{background:var(--ink);color:var(--paper)}
.feat:hover .mut{color:#b9b9b4}.feat:hover .tag{color:#a8bcff}.feat:hover .cmd{color:#b9b9b4}
.feat h3{font-size:24px;font-weight:600;letter-spacing:-.015em;margin:28px 0 10px}
.feat .cmd{margin-top:auto;padding-top:30px;font-family:ui-monospace,Menlo,Consolas,monospace;font-size:12px;color:var(--mut);letter-spacing:.02em;transition:color .4s}
.view{animation:viewin .7s cubic-bezier(.22,1,.36,1)}
@keyframes viewin{from{opacity:0;transform:translateY(28px)}to{opacity:1;transform:none}}
@media(max-width:900px){.feat-grid{grid-template-columns:repeat(2,1fr)}.nav-links{gap:16px}}
@media(max-width:560px){.feat-grid{grid-template-columns:1fr}}
.metric{padding:20px 0;border-bottom:1px solid var(--line)}
.metric .m-head{display:flex;justify-content:space-between;align-items:baseline;gap:16px}
.metric .m-name{font-size:16px;font-weight:600}
.metric .m-val{font-family:ui-monospace,monospace;font-size:14px;color:var(--mut)}
.metric .m-track{height:8px;background:var(--line);border-radius:999px;margin:12px 0 8px;overflow:hidden}
.metric .m-fill{height:100%;background:var(--ink);border-radius:999px;width:0;transition:width 1.2s cubic-bezier(.22,1,.36,1)}
.metric.ledger-est .m-fill{background:var(--accent)}.metric.ledger-res .m-fill{background:var(--mut)}
.metric.good .m-fill{background:var(--ok)}.metric.warn-m .m-fill{background:var(--warn)}.metric.bad-m .m-fill{background:var(--bad)}
.opt-panel{border:1px solid var(--ink);border-radius:22px;padding:28px;margin-top:36px;animation:viewin .6s cubic-bezier(.22,1,.36,1)}
.opt{display:flex;gap:14px;align-items:flex-start;padding:16px 0;border-bottom:1px solid var(--line);cursor:pointer}
.opt:last-of-type{border-bottom:0}
.opt input{width:20px;height:20px;accent-color:var(--accent);margin-top:2px;cursor:pointer}
.opt b{font-size:16px}.opt p{margin-top:4px}
.sea{margin:11vh calc(50% - 50vw) 0;background:var(--deep);color:#eef4fa;padding:11vh max(32px,calc(50vw - 620px));position:relative;overflow:hidden}
.sea .tag{color:#8fb8d8}
.sea h2{margin:22px 0 16px}
.sea .lead{color:#c7d9e8;font-size:17px;line-height:1.65;max-width:560px}
.sea .waves{position:absolute;right:-40px;top:28px;width:540px;max-width:70vw;opacity:.35;pointer-events:none}
.sea-bars{margin-top:56px;max-width:840px;position:relative}
.sea-row{display:grid;grid-template-columns:190px 1fr 160px;gap:24px;align-items:center;padding:22px 0;border-top:1px solid rgba(238,244,250,.16)}
.sea-row:last-child{border-bottom:1px solid rgba(238,244,250,.16)}
.sea-name{font-size:17px;font-weight:600}.sea-name small{display:block;color:#8fb8d8;font-weight:400;font-size:13px;margin-top:5px}
.sea-track{height:6px;background:rgba(238,244,250,.14);border-radius:999px;overflow:hidden}
.sea-fill{height:100%;width:0;border-radius:999px;background:#7fb2e5;transition:width 1.2s cubic-bezier(.22,1,.36,1)}
.sea-row.dim .sea-fill{background:#3d6a8f}
.sea.in .sea-fill{width:var(--w)}
.sea-num{font-size:30px;font-weight:600;text-align:right}.sea-num small{font-size:13px;color:#8fb8d8;font-weight:400}
.sea a.more{display:inline-block;margin-top:46px;color:#eef4fa;border:1px solid rgba(238,244,250,.45);border-radius:999px;padding:13px 28px;text-decoration:none;font-size:14px;font-weight:500;transition:background .3s,color .3s}
.sea a.more:hover{background:#eef4fa;color:var(--deep)}
footer{margin-top:14vh;border-top:1px solid var(--ink);padding:44px 0 48px}
.foot-word{font-size:clamp(56px,9vw,118px);font-weight:600;letter-spacing:-.02em;line-height:1;color:transparent;-webkit-text-stroke:1.5px #c4c4be;margin-bottom:38px;user-select:none}
.foot-row{display:flex;justify-content:space-between;flex-wrap:wrap;gap:12px}
.spin{display:inline-block;width:14px;height:14px;border:2px solid var(--line);border-top-color:var(--ink);border-radius:50%;animation:sp .7s linear infinite;vertical-align:-2px;margin-right:8px}
@keyframes sp{to{transform:rotate(360deg)}}
@media(max-width:900px){.grid{grid-template-columns:repeat(2,1fr)}.sweep-row{grid-template-columns:84px 1fr 140px}}
@media(max-width:640px){nav{flex-direction:column;align-items:flex-start;gap:12px;padding:16px 20px}.nav-links{gap:18px;flex-wrap:wrap}.hero{padding:7vh 0 5vh}.feat{min-height:0}.sea{padding:9vh 20px}.sea-row{grid-template-columns:112px 1fr 98px;gap:14px}.sea-num{font-size:22px}}
@media(max-width:560px){.grid{grid-template-columns:1fr}.wrap{padding:0 20px}}
</style></head><body>
<div id="progress"></div>
<div class="wrap">
<nav><div class="logo"><a href="#/" style="color:inherit;text-decoration:none">LocalPilot®</a></div>
<div class="nav-links"><a href="#/">首页</a><a href="#/bench">显存去向</a><a href="#/sweep">多档扫描</a><a href="#/quant">量化对比</a><a href="#/machine">本机数据</a><a href="#/assistant">助手</a><a href="#/history">历史</a><a href="#/start">第一次来</a></div></nav>
<div class="view" id="view-home"><header class="hero">
<span class="tag">Ollama · 显存去向 · 溢出诊断</span>
<h1><span class="line"><span>让本地大模型</span></span><span class="line"><span>跑出它<em>该有</em>的速度</span></span></h1>
<div class="hero-cta"><a class="btn cta magnetic" href="#/bench">量一量</a><a class="btn magnetic" href="#/quant">Q4，还是 Q5</a></div>
</header>
<div class="marquee"><div id="mq"></div></div>
<div class="grid reveal">
 <div class="cell"><span class="tag">Device · 设备</span><span class="idx">01</span><div id="sys"></div></div>
 <div class="cell"><span class="tag">VRAM · 显存</span><span class="idx">02</span><div id="gpu"></div></div>
 <div class="cell"><span class="tag">Models · 本地模型</span><span class="idx">03</span><div id="models"></div></div>
 <div class="cell"><span class="tag">Backends · 推理后端</span><span class="idx">04</span><div id="backends"></div></div>
</div>
<section class="reveal"><div class="sec-head"><span class="no">/ 00</span><h2>安静地，做完这些事</h2></div>
<div class="feat-grid" id="feat-grid-home"></div></section></div>
<div class="view" id="view-bench" hidden><section>
<div class="sec-head"><span class="no">/ 01</span><h2>量一量，它跑多快</h2></div>
<div class="row">
 <select id="model"></select>
 <label class="mut">上下文 <select id="ctx">
  <option>2048</option><option>4096</option><option selected>8192</option>
  <option>16384</option><option>32768</option><option>40960</option></select></label>
 <button id="run" class="cta magnetic">开始压测</button>
 <button id="explain" class="magnetic" disabled>云端智能解释</button>
</div>
<div id="result" class="mut">选一个模型，选一段上下文。先让它用默认的方式跑，再换推荐值——差距自己会说话。</div>
<h3 style="font-size:26px;margin:72px 0 6px">运行之前</h3>
<div class="row"><label class="mut">上下文 <select id="predict-ctx"><option>4096</option><option selected>8192</option><option>16384</option><option>32768</option><option>40960</option></select></label>
<button id="predict-run">预判</button><span id="predict-result" class="mut"></span></div>
</section></div><div class="view" id="view-sweep" hidden><section>
<div class="sec-head"><span class="no">/ 02</span><h2>五档之间，找平衡</h2></div>
<div class="row">
 <select id="sweep-model"></select>
 <button id="sweep-run" class="cta magnetic">开始扫描</button>
 <span class="mut">五档上下文，依次量过 · 约 1–2 分钟</span>
</div>
<div id="sweep-result"><p class="mut">结果会排成一列，最合适的那一档，自己会亮起来。</p></div>
</section></div>
<div class="view" id="view-quant" hidden><section>
<div class="sec-head"><span class="no">/ 03</span><h2>量化对比</h2></div>
<div class="row"><button id="quant-run" class="cta magnetic">同题对比</button><span class="mut">同样的题，两种分量</span></div>
<div id="quant-result"></div>
<h3 style="font-size:26px;margin:72px 0 6px">您的显卡更适合的模型参数</h3>
<div id="recommend-result"></div>
<h3 style="font-size:26px;margin:72px 0 6px">值得一试</h3>
<div id="models-result"></div>
</section></div>
<div class="view" id="view-machine" hidden><section>
<div class="sec-head"><span class="no">/ 04</span><h2>我的电脑</h2></div>
<div id="gguf-body"></div><div id="machine-body"><p class="mut"><span class="spin"></span>读取中…大概 2 分钟</p></div>
</section></div>
<div class="view" id="view-assistant" hidden><section>
<div class="sec-head"><span class="no">/ 05</span><h2>助手</h2></div>
<div id="chat-log" style="min-height:46vh;padding:36px 0">
<p class="mut">把报错粘贴过来，我翻译成人话</p>
</div>
<div class="row" style="border:1px solid var(--ink);border-radius:999px;padding:6px 6px 6px 24px">
<input id="chat-input" placeholder="消息" style="flex:1;border:0;background:transparent;font-size:15px;outline:none;color:var(--ink)">
<select id="chat-model" style="border:0;padding:8px 4px;font-size:13px">
<option value="deepseek-v4.1-flash-1017">DeepSeek Flash</option>
</select>
<select id="route-mode" style="border:0;padding:8px 4px;font-size:13px"><option value="auto">本地优先</option><option value="cloud">只用云端</option><option value="privacy">隐私模式</option></select><select id="chat-effort" style="border:0;padding:8px 4px;font-size:13px">
<option value="low">快速</option><option value="medium" selected>均衡</option><option value="high">深入</option>
</select>
<button id="chat-send" class="cta">发送</button>
</div>
</section></div>
<div class="view" id="view-history" hidden><section>
<div class="sec-head"><span class="no">/ 06</span><h2>历史</h2></div>
<div id="history-body"><p class="mut">读取中…</p></div>
</section></div>
<div class="view" id="view-start" hidden><section>
<div class="sec-head"><span class="no">/ 07</span><h2>第一次来</h2></div>
<p class="mut">三步。不用懂原理。</p>
<div class="metric"><div class="m-head"><span class="m-name">一 · 装 Ollama，拉一个模型</span></div>
<p class="mut">去 ollama.com 下载安装，然后终端里跑 <code>ollama pull qwen3:8b</code>。大概 5GB，泡杯水等它。</p></div>
<div class="metric"><div class="m-head"><span class="m-name">二 · 量一量</span></div>
<p class="mut">去<a href="#/bench">显存去向</a>页点开始。它会告诉你跑多快，显存去哪了。</p></div>
<div class="metric"><div class="m-head"><span class="m-name">三 · 慢就优化，报错就问</span></div>
<p class="mut">慢了点「帮我优化」。看不懂的报错，粘贴到<a href="#/assistant">助手</a>页。</p></div>
</section></div>
<footer><div class="foot-word">LocalPilot</div><div class="foot-row"><span class="tag">LocalPilot — 本地模型的显存去向与溢出诊断</span><span class="tag">github.com/oyy-yeah/LocalPilot</span></div></footer>
</div><script>
const $=id=>document.getElementById(id);let last=null;
const words="LEDGER — DIAGNOSE — EXPLAIN — OPTIMIZE — ";
$('mq').textContent=words.repeat(6);

addEventListener('scroll',()=>{const h=document.documentElement;
 $('progress').style.width=(h.scrollTop/(h.scrollHeight-h.clientHeight)*100)+'%'},{passive:true});
const io=new IntersectionObserver(es=>es.forEach(e=>{if(e.isIntersecting){e.target.classList.add('in');io.unobserve(e.target)}}),{threshold:0,rootMargin:'0px 0px -8% 0px'});
document.querySelectorAll('.reveal').forEach(el=>io.observe(el));
setTimeout(()=>document.querySelectorAll('.reveal').forEach(el=>{const r=el.getBoundingClientRect();if(r.top<innerHeight)el.classList.add('in')}),600);
document.querySelectorAll('.magnetic').forEach(btn=>{
 btn.addEventListener('mousemove',e=>{const r=btn.getBoundingClientRect();
  btn.style.transform=`translate(${(e.clientX-r.left-r.width/2)*.25}px,${(e.clientY-r.top-r.height/2)*.35}px)`});
 btn.addEventListener('mouseleave',()=>btn.style.transform='');});
function countUp(el,target,dec=2){const t0=performance.now(),dur=1100;
 function step(t){const p=Math.min((t-t0)/dur,1),e=1-Math.pow(1-p,3);
  el.textContent=(target*e).toFixed(dec);if(p<1)requestAnimationFrame(step)}
 requestAnimationFrame(step)}
async function load(){
 const d=await (await fetch('api/doctor')).json();
 const s=d.system;$('sys').innerHTML=`<div class="big">${s.os}</div><p class="mut">CPU 核心 ${s.cpu_count??'—'} · 内存 ${s.memory_gb??'—'} GB</p>`;
 const g=s.gpus[0];
 $('gpu').innerHTML=g?`<div class="big"><span id="vram-n">0</span><span style="font-size:16px;color:var(--mut)"> / ${g.vram_total_mib} MiB</span></div>
  <div class="bar"><i id="vram-bar"></i></div><p class="mut">${g.name}</p>`:'<div class="big">—</div><p class="mut">未检测到 NVIDIA 显卡</p>';
 if(g){countUp($('vram-n'),g.vram_used_mib,0);
  requestAnimationFrame(()=>$('vram-bar').style.width=(g.vram_used_mib/g.vram_total_mib*100)+'%');}
 const wbr=t=>t.replace(/([:-])/g,'$1<wbr>');
 $('models').innerHTML=d.models.length?d.models.map(m=>`<div class="entry"><div class="big">${wbr(m.name.split('/').pop())}</div><p class="mut">${m.parameter_size||''} ${m.quantization||''}</p></div>`).join(''):'<div class="big">—</div><p class="mut">未检测到 Ollama 模型</p>';
 const bk=(d.backends||[]).map(b=>`<div class="entry"><div class="big">${b.name}</div><p class="mut">${b.base} · ${b.models.length} 个模型</p></div>`).join('')
  +(d.backends&&d.backends.length?'<p class="mut" style="margin-top:26px">本地运行 · 数据不出这台电脑</p>':'');
 const gg=(d.gguf_files||[]).length?`<p class="mut">GGUF 文件 ${d.gguf_files.length} 个</p>`:'';
 $('backends').innerHTML=(bk||'<div class="big">—</div><p class="mut">未检测到推理后端</p>')+gg;
 const opts=d.models.map(m=>`<option>${m.name}</option>`).join('');
 $('model').innerHTML=opts;$('sweep-model').innerHTML=opts;
}
$('run').onclick=async()=>{
 $('run').disabled=true;$('result').innerHTML='<span class="spin"></span>压测中，模型生成需要一些时间…';
 const q=new URLSearchParams({model:$('model').value,num_ctx:$('ctx').value});
 const d=await (await fetch('api/bench?'+q)).json();last=d;$('run').disabled=false;
 if(d.error){$('result').textContent=d.error;return}
 const b=d.bench,g=d.diagnosis,m=d.metrics||{};$('explain').disabled=false;
 const pct=(v,max)=>max?Math.min(v/max*100,100):0;
 const lvl=p=>p>=85?'good':p>=60?'warn-m':'bad-m';
 const speedPct=pct(m.speed,m.speed_ceiling);
 const vramPct=pct(m.vram_used_mib,m.vram_total_mib);
 const gpuPct=(m.gpu_ratio||0)*100;
 const ctxPct=pct(m.num_ctx,m.ctx_max);
 const verdict=g.level==='ok'?'跑得顺。':g.level==='warn'?'有点挤。':'被显存拖住了。';
 const metric=(name,val,p,note,cls)=>`<div class="metric ${cls}"><div class="m-head"><span class="m-name">${name}</span><span class="m-val">${val}</span></div><div class="m-track"><div class="m-fill" data-w="${p}"></div></div></div>`;
 const ledgerRows=(d.ledger||[]).map(r=>{const p=d.vram_total_mib?r.mib/d.vram_total_mib*100:0;
  const cls=r.kind==='估算'?'ledger-est':r.kind==='预留'?'ledger-res':'';
  return `<div class="metric ${cls}"><div class="m-head"><span class="m-name">${r.name}</span><span class="m-val">${r.mib} MiB · ${p.toFixed(1)}% · ${r.kind}</span></div><div class="m-track"><div class="m-fill" data-w="${p}"></div></div></div>`;}).join('');
 $('result').innerHTML=`<div class="result-num"><span id="speed-n">0</span><small> 字/秒</small></div>
 <p style="font-size:20px;font-weight:600;margin:18px 0 8px">${verdict}</p>`
 +metric('打字速度',`${m.speed??'—'} / 这台电脑最多约 ${m.speed_ceiling??'—'} 字每秒`,speedPct,
   speedPct>=75?'已经接近这台电脑的上限了。':'离上限还有距离，多半是显存不够用。',lvl(speedPct))
 +metric('显存占用',`${m.vram_used_mib??'—'} / ${m.vram_total_mib??'—'} MiB`,vramPct,
   vramPct>=92?'快满了。再开别的软件，或者把记忆调长，就容易卡。':vramPct>=85?'已经用了九成。日常够用，但别再往里塞了。':'还有余量，日常使用够了。',vramPct>=92?'bad-m':vramPct>=85?'warn-m':'good')
 +metric('显卡在干活的比例',`${Math.round(gpuPct)}%`,gpuPct,
   gpuPct>=99?'模型全部住在显卡里，这是最快的状态。':'有一部分被挤到内存里慢慢算，这是变慢的主因。',lvl(gpuPct))
 +metric('能记住多长的对话',`${m.num_ctx} / 最多 ${m.ctx_max} 字`,ctxPct,
   '记得越长，占的显存越多。够用就好，不必拉满。','good')
 +`<h3 style="font-size:26px;margin:56px 0 6px">显存去向</h3><p class="mut" style="margin-bottom:12px">实测 · 估算 · 预留</p>`+ledgerRows
 +`<div class="row"><button id="opt-open" class="cta magnetic">帮我优化</button>
   <button id="detail-toggle">看详细数据</button>
   <button id="export-png">导出图片</button><button id="export-csv">导出 CSV</button></div>
   <div id="opt-panel"></div><div id="detail" hidden style="margin-top:36px">${g.findings.map(f=>`<div class="metric"><span style="font-size:17px">${f}</span></div>`).join('')}<p class="tag" style="margin:32px 0 4px">建议</p>${g.recommendations.map(f=>`<div class="metric"><span style="font-size:17px">${f}</span></div>`).join('')}</div>`;
 countUp($('speed-n'),b.eval_tokens_per_sec);
 requestAnimationFrame(()=>setTimeout(()=>document.querySelectorAll('.m-fill')
  .forEach(f=>f.style.width=f.dataset.w+'%'),60));
 $('export-csv').onclick=()=>{
  const rows=[['名称','MiB','占比','类型'],...(d.ledger||[]).map(r=>[r.name,r.mib,(r.mib/d.vram_total_mib*100).toFixed(1)+'%',r.kind])];
  const csv='\ufeff'+rows.map(r=>r.join(',')).join('\\n');
  const a=document.createElement('a');
  a.href=URL.createObjectURL(new Blob([csv],{type:'text/csv'}));
  a.download='vram.csv';a.click();
 };
 $('export-png').onclick=()=>{
  const c=document.createElement('canvas');c.width=900;c.height=120+(d.ledger||[]).length*90;
  const x=c.getContext('2d');
  x.fillStyle='#f4f4f2';x.fillRect(0,0,c.width,c.height);
  x.fillStyle='#0a0a0a';x.font='600 34px sans-serif';x.fillText('显存去向',48,64);
  (d.ledger||[]).forEach((r,i)=>{
   const y=120+i*90;
   x.font='20px sans-serif';x.fillStyle='#0a0a0a';x.fillText(r.name,48,y);
   x.fillStyle='#8a8a86';x.fillText(r.mib+' MiB · '+r.kind,620,y);
   x.fillStyle='#dcdcd8';x.fillRect(48,y+16,804,10);
   x.fillStyle=r.kind==='估算'?'#2b4bff':r.kind==='预留'?'#8a8a86':'#0a0a0a';
   x.fillRect(48,y+16,804*r.mib/d.vram_total_mib,10);
  });
  const a=document.createElement('a');a.href=c.toDataURL('image/png');
  a.download='vram.png';a.click();
 };
 $('detail-toggle').onclick=()=>{const el=$('detail');el.hidden=!el.hidden;
  $('detail-toggle').textContent=el.hidden?'看详细数据':'收起详细数据';};
 $('opt-open').onclick=async()=>{
  const rec=g.recommended_num_ctx||8192;
  $('opt-open').disabled=true;$('opt-open').innerHTML='<span class="spin"></span>优化中…';
  const r=await fetch('api/optimize',{method:'POST',headers:{'Content-Type':'application/json'},
   body:JSON.stringify({model:$('model').value,options:['ctx','profiles'],recommended_ctx:rec})});
  const d2=await r.json();
  $('opt-open').disabled=false;$('opt-open').textContent='帮我优化';
  $('opt-panel').innerHTML=`<div class="opt-panel" style="position:relative">
   <button id="opt-close" aria-label="关闭" style="position:absolute;top:18px;right:18px;border:0;padding:6px 12px;font-size:20px;line-height:1">×</button>
   <p style="font-size:24px;font-weight:600;margin-bottom:6px">${d2.error?'没成':'优化完成'}</p>
   <pre>${d2.error||d2.done.join('\\n')}</pre><div id="profile-cards"></div></div>`;
  $('opt-close').onclick=()=>$('opt-panel').innerHTML='';
  if(!d2.error)loadProfiles(rec);
 };
};
$('explain').onclick=async()=>{
 $('explain').disabled=true;$('explain').innerHTML='<span class="spin"></span>云端解释中…';
 const r=await fetch('api/explain',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(last)});
 const d=await r.json();$('explain').disabled=false;$('explain').textContent='云端智能解释';
 $('result').innerHTML+=`<pre>${d.error||d.content}</pre>`;
};
$('sweep-run').onclick=async()=>{
 $('sweep-run').disabled=true;$('sweep-result').innerHTML='<p class="mut"><span class="spin"></span>扫描中，五档依次压测…</p>';
 const q=new URLSearchParams({model:$('sweep-model').value});
 const d=await (await fetch('api/sweep?'+q)).json();$('sweep-run').disabled=false;
 if(d.error){$('sweep-result').textContent=d.error;return}
 const max=Math.max(...d.sweep.map(r=>r.eval_tokens_per_sec));
 $('sweep-result').innerHTML=d.sweep.map(r=>`<div class="sweep-row ${r.num_ctx===d.best.num_ctx?'best':''}">
  <span class="ctx">ctx ${r.num_ctx}${r.num_ctx===d.best.num_ctx?'<span class="badge">最优</span>':''}</span>
  <span class="sweep-track"><span class="sweep-fill" data-w="${r.eval_tokens_per_sec/max*100}"></span></span>
  <span>${r.eval_tokens_per_sec.toFixed(2)} tok/s · 卸载 ${Math.round((r.cpu_offload_ratio||0)*100)}%</span></div>`).join('')
  +`<p class="mut" style="margin-top:24px">最优配置 num_ctx=${d.best.num_ctx}，固化运行：python -m localpilot optimize --apply</p>`;
 requestAnimationFrame(()=>setTimeout(()=>document.querySelectorAll('.sweep-fill')
  .forEach(f=>f.style.width=f.dataset.w+'%'),60));
};
const FEATURES=[
 ["显存去向","显存去哪了","权重、对话记忆、其他开销、剩余空间。实测、估算、预留，各自标明。","diagnose"],
 ["溢出诊断","慢，总有原因","速度与卸载一起量，溢出在哪里，一眼可见；还没运行，也能预知。","predict"],
 ["检测画像","先看清这张卡","带宽、分级、显存的去向。下载之前，心里先有数。","profile"],
 ["多档扫描","五档之间","上下文一档档试过去，速度与空间的平衡点，自己浮出来。","sweep"],
 ["量化对比","Q4，还是 Q5","同样的题，两种分量。升一档值不值，数字不撒谎。","quant-compare"],
 ["配置固化","把答案留下来","调好的配置固化成变体，下次打开，还是这个速度。","modelfile"],
 ["运行时守护","夜里也有人看着","温度、显存、漂移——出问题之前，先有一声提醒。","guard"],
 ["多后端","以 Ollama 为主","LM Studio、llama.cpp、vLLM 为实验性支持。","backends"],
 ["云端兜底","本地优先","跑不动的长题，透明地交给云端；不想上云的，永远留在本地。","route"]
];
const featHTML=FEATURES.map((f,i)=>`<div class="feat"><div><span class="tag">${f[0]}</span><span class="idx" style="float:right;font-family:ui-monospace,monospace;font-size:11px;color:var(--mut)">${String(i+1).padStart(2,'0')}</span></div><h3>${f[1]}</h3><p class="mut">${f[2]}</p><div class="cmd">localpilot ${f[3]}</div></div>`).join('');
$('feat-grid-home').innerHTML=featHTML;
function route(){
 const h=location.hash.replace('#/','')||'home';
 const name=['home','bench','sweep','quant','machine','assistant','history','start'].includes(h)?h:'home';
 document.querySelectorAll('.view').forEach(v=>v.hidden=v.id!=='view-'+name);
 document.querySelectorAll('.nav-links a').forEach(a=>
  a.classList.toggle('active',a.getAttribute('href')==='#/'+(name==='home'?'':name)||(name==='home'&&a.getAttribute('href')==='#/')));
 scrollTo({top:0,behavior:'instant'});
 document.querySelectorAll('#view-'+name+' .reveal').forEach(el=>el.classList.add('in'));
}
$('predict-run').onclick=async()=>{
 const d=await (await fetch('api/predict?num_ctx='+$('predict-ctx').value)).json();
 const mark={safe:'✓ 安全',risky:'⚠ 有风险',overflow:'✗ 必然溢出'}[d.level];
 $('predict-result').textContent=d.error||(mark?mark+' · 余量 '+d.headroom_mib+' MiB':'暂时读不到');
};
$('quant-run').onclick=async()=>{
 $('quant-run').disabled=true;$('quant-run').innerHTML='<span class="spin"></span>对比中…';
 const d=await (await fetch('api/quant')).json();
 $('quant-run').disabled=false;$('quant-run').textContent='同题对比';
 if(d.error||!d.rows||!d.rows.length){$('quant-result').innerHTML='<p class="mut">'+(d.error||'暂时读不到')+'</p>';return}
 const max=Math.max(...d.rows.map(r=>r.speed));
 $('quant-result').innerHTML=d.rows.map((r,i)=>`
  <div class="metric" style="padding:36px 0">
   <div class="m-head"><span style="font-size:clamp(28px,3.4vw,44px);font-weight:600;letter-spacing:-.03em">${r.model}</span><span class="m-val">显卡 ${r.gpu}% · 上下文 8192 字</span></div>
   <div class="result-num" style="font-size:clamp(56px,8vw,110px);margin:14px 0">${r.speed}<small> 字/秒</small></div>
   <div class="m-track" style="height:14px"><div class="m-fill" style="width:0" data-w="${r.speed/max*100}"></div></div>
   <div class="m-head" style="margin-top:14px"><span class="m-val">显存 ${r.vram_mib??'—'} / ${d.vram_total_mib??'—'} MiB</span><span class="m-val">权重 ${r.weights_gib} GiB</span></div>
   <div class="m-track"><div class="m-fill" style="width:0;background:${r.gpu>=99?'var(--ink)':'var(--warn)'}" data-w="${d.vram_total_mib?(r.vram_mib||0)/d.vram_total_mib*100:0}"></div></div>
  </div>`).join('')
  +(d.rows.length>1?`<p class="mut" style="margin-top:20px">慢了 ${Math.round((1-d.rows[1].speed/d.rows[0].speed)*100)}% · 多占 ${(d.rows[1].weights_gib-d.rows[0].weights_gib).toFixed(2)} GiB</p>`:'');
 requestAnimationFrame(()=>setTimeout(()=>document.querySelectorAll('#quant-result .m-fill')
  .forEach(f=>f.style.width=f.dataset.w+'%'),60));
};
(async()=>{const d=await (await fetch('api/recommend')).json();
 if(!d.rows){$('recommend-result').innerHTML='<p class="mut">暂时读不到</p>';return}
 $('recommend-result').innerHTML=d.rows.map((r,i)=>`<div class="metric"><div class="m-head"><span class="m-name"><span class="tag" style="margin-right:14px">0${i+1}</span>${r.params_b}B${r.params_b===8?'<span class="badge">适合</span>':''}</span><span class="m-val">${r.fits?r.best_quant+' · 约 '+r.weights_gib+' GiB':'装不下'}</span></div><div class="m-track"><div class="m-fill" style="width:${r.fits?Math.min(r.weights_gib/8*100,100):100}%;${r.fits?'':'background:var(--line)'}"></div></div></div>`).join('');})();
(async()=>{const d=await (await fetch('api/models')).json();
 if(!d.models){$('models-result').innerHTML='<p class="mut">暂时读不到</p>';return}
 $('models-result').innerHTML=d.models.map(m=>`<div class="metric"><div class="m-head"><span class="m-name" style="font-size:20px">${m.name}${m.fits?'<span class="badge">装得下</span>':''}</span><span class="m-val">${m.params} · ${m.quant} · ${m.weights_gib} GiB</span></div><div class="m-head" style="margin-top:8px"><span class="mut">${m.note}</span><a href="${m.url}" target="_blank" rel="noopener" style="color:var(--accent);font-size:14px">官网 →</a></div></div>`).join('');})();
async function loadProfiles(rec){
 const el=$('profile-cards');if(!el)return;
 const d=await (await fetch('api/profiles?'+new URLSearchParams({model:$('model').value,recommended_ctx:rec}))).json();
 if(!d.profiles){el.innerHTML='<p class="mut">暂时读不到</p>';return}
 el.innerHTML='<p style="font-size:17px;font-weight:600;margin:28px 0 4px">三档配置</p><p class="mut">点一档，立刻切换</p>'
  +Object.entries(d.profiles).map(([name,cfg])=>`<div class="metric"><div class="m-head"><span class="m-name">${name}</span><span class="m-val">上下文 ${cfg.num_ctx} 字</span></div><div class="row" style="margin-top:10px"><button class="profile-apply" data-name="${name}" data-ctx="${cfg.num_ctx}">切换到这一档</button><span class="mut" id="profile-state-${name}"></span></div></div>`).join('');
 el.querySelectorAll('.profile-apply').forEach(btn=>btn.onclick=async()=>{
  btn.disabled=true;btn.innerHTML='<span class="spin"></span>切换中…';
  const r=await fetch('api/apply-profile',{method:'POST',headers:{'Content-Type':'application/json'},
   body:JSON.stringify({model:$('model').value,profile:btn.dataset.name,num_ctx:+btn.dataset.ctx})});
  const d2=await r.json();btn.disabled=false;btn.textContent='切换到这一档';
  el.querySelectorAll('[id^="profile-state-"]').forEach(x=>x.textContent='');
  $('profile-state-'+btn.dataset.name).textContent=d2.error||'当前档位';
 });
}
let historyLoaded=false;
async function loadHistory(){
 if(historyLoaded)return;historyLoaded=true;
 const d=await (await fetch('api/history')).json();
 const rows=(d.entries||[]).filter(e=>e.speed&&e.num_ctx);
 if(!rows.length){$('history-body').innerHTML='<p class="mut">还没有记录。跑一次压测，这里就有第一行了</p>';return;}
 const W=1100,H=520,P={l:70,r:30,t:40,b:60};
 const xs=rows.map(e=>Math.log2(e.num_ctx)),ys=rows.map(e=>e.speed);
 const x0=Math.min(...xs)-0.5,x1=Math.max(...xs)+0.5,y1=Math.max(...ys)*1.15;
 const X=v=>P.l+(v-x0)/(x1-x0)*(W-P.l-P.r);
 const Y=v=>H-P.b-v/y1*(H-P.t-P.b);
 let g='';
 for(let i=0;i<=4;i++){const v=y1/4*i;g+=`<line x1="${P.l}" y1="${Y(v)}" x2="${W-P.r}" y2="${Y(v)}" stroke="#dcdcd8"/><text x="${P.l-10}" y="${Y(v)+4}" text-anchor="end" font-size="13" fill="#8a8a86">${v.toFixed(0)}</text>`;}
 [4096,8192,16384,32768,40960].forEach(c=>{if(Math.log2(c)>=x0&&Math.log2(c)<=x1)g+=`<text x="${X(Math.log2(c))}" y="${H-P.b+26}" text-anchor="middle" font-size="13" fill="#8a8a86">${c}</text>`;});
 const sorted=[...rows].sort((a,b)=>a.num_ctx-b.num_ctx);
 const scatterRows=rows.filter(e=>e.vram_mib);
 const scatter=scatterRows.length?`<p class="mut">显存占用 vs 速度</p><svg viewBox="0 0 1100 360" style="width:100%;height:auto;display:block">${scatterRows.map(e=>{const cx=70+e.vram_mib/9000*1000,cy=300-e.speed/60*260;return `<circle cx="${cx}" cy="${cy}" r="6" fill="#2b4bff"><title>${e.vram_mib} MiB · ${e.speed} 字/秒</title></circle>`;}).join('')}<text x="70" y="345" font-size="13" fill="#8a8a86">显存 MiB</text></svg>`:'';
 const line=sorted.map(e=>`${X(Math.log2(e.num_ctx))},${Y(e.speed)}`).join(' ');
 const best=rows.reduce((a,b)=>a.speed>b.speed?a:b);
 const latest=rows[rows.length-1];
 const drop=best.speed?((best.speed-latest.speed)/best.speed*100):0;
 const driftLine=latest===best
  ?`<p class="mut" id="drift-line">最近一次就是最快的一次，配置稳定</p>`
  :drop>10
   ?`<p id="drift-line" style="color:#c33">最近 ${latest.speed} 字/秒，比最好成绩慢了 ${drop.toFixed(0)}%。可能漂移了，去显存去向页重新量一量</p>`
   :`<p class="mut" id="drift-line">最近 ${latest.speed} 字/秒，离最好成绩差 ${drop.toFixed(0)}%，还在正常范围</p>`;
 const dots=rows.map(e=>{const cx=X(Math.log2(e.num_ctx)),cy=Y(e.speed);const isBest=e===best;
  return `<circle cx="${cx}" cy="${cy}" r="${isBest?7:5}" fill="${isBest?'#2b4bff':'#0a0a0a'}"><title>${e.time} · ${e.speed} 字/秒 · 上下文 ${e.num_ctx} 字</title></circle>
  <text x="${cx+12}" y="${cy-10}" font-size="14" font-weight="${isBest?'700':'400'}" fill="${isBest?'#2b4bff':'#0a0a0a'}">${e.speed}</text>`;}).join('');
 $('history-body').innerHTML=`
 ${driftLine}
 <p class="mut" style="margin-bottom:8px">速度（字/秒）随上下文长度变化 · 蓝点是最快的一次 · 悬停看时间</p>
 <svg viewBox="0 0 ${W} ${H}" style="width:100%;height:auto;display:block">
 ${g}
 <polyline points="${line}" fill="none" stroke="#0a0a0a" stroke-width="2"/>
 ${dots}
 <text x="${P.l}" y="24" font-size="14" fill="#8a8a86">字/秒</text>
 <text x="${W-P.r}" y="${H-8}" text-anchor="end" font-size="14" fill="#8a8a86">上下文长度（字）</text>
 </svg>${scatter}`+rows.slice().reverse().map(e=>`<div class="metric"><div class="m-head"><span class="m-name">${e.time}</span><span class="m-val">${e.speed} 字/秒 · 上下文 ${e.num_ctx} 字</span></div></div>`).join('');
}
function onRoute(){route();if(location.hash==='#/machine')loadMachine();if(location.hash==='#/history')loadHistory();}
addEventListener('hashchange',onRoute);onRoute();
let machineLoaded=false;
async function loadMachine(force){
 if(machineLoaded&&!force)return;machineLoaded=true;
 const cached=localStorage.getItem('localpilot-machine-v2');
 if(cached&&!force){
  const {html,at}=JSON.parse(cached);
  $('machine-body').innerHTML=html+`<div class="row"><span class="mut">缓存于 ${new Date(at).toLocaleString()}</span><button id="machine-refresh">重新扫描</button></div>`;
  document.querySelectorAll('#machine-body .m-fill').forEach(f=>f.style.width=f.dataset.w+'%');
  $('machine-refresh').onclick=()=>{machineLoaded=false;$('machine-body').innerHTML='<p class="mut"><span class="spin"></span>重新扫描中…大概 2 分钟</p>';loadMachine(true);};
  return;
 }
 const d=await (await fetch('api/doctor')).json();const s=d.system,g=s.gpus[0]||{};
 const bar=(name,val,p,cls='')=>`<div class="metric ${cls}"><div class="m-head"><span class="m-name">${name}</span><span class="m-val">${val}</span></div><div class="m-track"><div class="m-fill" data-w="${Math.min(p,100)}"></div></div></div>`;
 let html=`<div class="grid reveal in">
  <div class="cell"><span class="tag">System · 系统</span><div class="big">${s.os}</div><p class="mut">${s.machine} · Python ${s.python}</p></div>
  <div class="cell"><span class="tag">CPU / Memory</span><div class="big">${s.cpu_count} 核</div><p class="mut">内存 ${s.memory_gb} GB</p></div>
  <div class="cell"><span class="tag">GPU · 显卡</span><div class="big" style="font-size:26px;margin:52px 0 6px">${g.name||'—'}</div><p class="mut">显存 ${g.vram_total_mib||'—'} MiB</p></div>
  <div class="cell"><span class="tag">State · 当前状态</span><div class="big">${g.temperature_c??'—'}°C</div><p class="mut">功耗 ${g.power_w??'—'} W · 利用率 ${(g.utilization_pct??g.util_percent)??'—'}%</p></div></div>`;
 html+=`<h3 style="font-size:26px;margin:64px 0 6px">显存</h3>`
  +(g.vram_total_mib?bar('已用',`${g.vram_used_mib??'—'} / ${g.vram_total_mib} MiB`,(g.vram_used_mib||0)/g.vram_total_mib*100,'warn-m')
  +bar('空闲',`${g.vram_free_mib??'—'} MiB`,(g.vram_free_mib||0)/g.vram_total_mib*100,'good')
  +bar('利用率',`${(g.utilization_pct??g.util_percent)??'—'}%`,(g.utilization_pct??g.util_percent)||0)
  :'<p class="mut">未检测到 NVIDIA 显卡</p>');
 html+=`<h3 style="font-size:26px;margin:64px 0 6px">本地模型</h3>`
  +d.models.map(m=>bar(m.name.split('/').pop(),`${m.parameter_size||''} ${m.quantization||''} · ${(m.size_bytes/1073741824).toFixed(2)} GiB`,m.size_bytes/1073741824/8*100)
   +`<div class="row" style="margin:-6px 0 14px"><button class="model-delete" data-name="${m.name}">删除这个模型</button><span class="mut" id="del-${CSS.escape(m.name)}"></span></div>`).join('');
 html+=`<h3 style="font-size:26px;margin:64px 0 6px">推理后端</h3>`
  +(d.backends||[]).map(b=>`<div class="metric"><div class="m-head"><span class="m-name">${b.name}</span><span class="m-val">${b.base} · ${b.models.length} 个模型</span></div></div>`).join('');
 const model=d.models[0]?d.models[0].name:'';
 if(model){
  const sw=await (await fetch('api/sweep?'+new URLSearchParams({model}))).json();
  if(sw.sweep){const max=Math.max(...sw.sweep.map(r=>r.eval_tokens_per_sec));
   html+=`<h3 style="font-size:26px;margin:64px 0 6px">五档速度</h3>`
    +sw.sweep.map(r=>bar('上下文 '+r.num_ctx+' 字',r.eval_tokens_per_sec.toFixed(2)+' 字/秒 · 卸载 '+Math.round((r.cpu_offload_ratio||0)*100)+'%',r.eval_tokens_per_sec/max*100,r.num_ctx===sw.best.num_ctx?'ledger-est':'')).join('');}
 }
 $('machine-body').innerHTML=html+`<div class="row"><button id="machine-refresh">重新扫描</button></div>`;
 const guardRow=document.createElement('div');
 guardRow.innerHTML=`<h3 style="font-size:26px;margin:64px 0 6px">守护</h3><div class="row"><button id="guard-toggle">开启守护</button><span class="mut" id="guard-state"></span></div>`;
 $('machine-body').appendChild(guardRow);
 let guardTimer=null;
 $('guard-toggle').onclick=()=>{
  if(guardTimer){clearInterval(guardTimer);guardTimer=null;$('guard-toggle').textContent='开启守护';$('guard-state').textContent='';return;}
  $('guard-toggle').textContent='关闭守护';
  const tick=async()=>{const d=await (await fetch('api/guard')).json();
   $('guard-state').textContent=d.ok?'一切安静':'⚠ '+((d.alerts||[]).join('；')||d.error||'暂时读不到');};
  tick();guardTimer=setInterval(tick,5000);
 };
 $('machine-body').querySelectorAll('.model-delete').forEach(btn=>btn.onclick=async()=>{
  if(!confirm('删除 '+btn.dataset.name+'？原模型不受影响。'))return;
  btn.disabled=true;
  const r=await fetch('api/delete-model',{method:'POST',headers:{'Content-Type':'application/json'},
   body:JSON.stringify({model:btn.dataset.name})});
  const d2=await r.json();
  if(d2.error){btn.disabled=false;alert(d2.error);return;}
  localStorage.removeItem('localpilot-machine-v2');machineLoaded=false;loadMachine(true);
 });
 localStorage.setItem('localpilot-machine-v2',JSON.stringify({html,at:Date.now()}));
 $('machine-refresh').onclick=()=>{machineLoaded=false;$('machine-body').innerHTML='<p class="mut"><span class="spin"></span>重新扫描中…大概 2 分钟</p>';loadMachine(true);};
 requestAnimationFrame(()=>setTimeout(()=>document.querySelectorAll('#machine-body .m-fill')
  .forEach(f=>f.style.width=f.dataset.w+'%'),60));
}

const chatHistory=[];
function md(t){
 let h=t.replace(/&/g,'&amp;').replace(/</g,'&lt;');
 h=h.replace(/\\*\\*([^*]+)\\*\\*/g,'<strong>$1</strong>');
 h=h.replace(/`([^`]+)`/g,'<code style="font-family:ui-monospace,monospace;background:var(--line);padding:1px 6px;border-radius:4px">$1</code>');
 h=h.split('\\n').map(line=>{
  if(/^\\s*[-*] /.test(line))return '<p style="padding-left:18px">· '+line.replace(/^\\s*[-*] /,'')+'</p>';
  if(/^\\s*\\d+[.、] /.test(line))return '<p style="padding-left:18px">'+line+'</p>';
  return line?'<p>'+line+'</p>':'<p style="height:10px"></p>';
 }).join('');
 return h;
}
let chatSending=false;
async function sendChat(){
 const text=$('chat-input').value.trim();if(!text||chatSending)return;
 chatSending=true;$('chat-send').disabled=true;
 $('chat-input').value='';
 $('chat-log').innerHTML+=`<div style="display:flex;justify-content:flex-end;margin:18px 0"><div style="max-width:72%;background:var(--ink);color:var(--paper);border-radius:18px;padding:12px 18px;font-size:15px;line-height:1.6">${text.replace(/</g,'&lt;')}</div></div>`;
 $('chat-log').innerHTML+='<p class="mut" id="chat-wait"><span class="spin"></span>思考中…</p>';
 chatHistory.push({role:'user',content:text});
 try{
  const r=await fetch('api/chat',{method:'POST',headers:{'Content-Type':'application/json'},
   body:JSON.stringify({messages:chatHistory,model:$('chat-model').value,effort:$('chat-effort').value,route:$('route-mode').value})});
  const d=await r.json();
  $('chat-wait').remove();
  const reply=d.content||d.error||'—';
  if(d.content)chatHistory.push({role:'assistant',content:reply});
  $('chat-log').innerHTML+=`<div style="display:flex;justify-content:flex-start;margin:18px 0"><div style="max-width:82%;font-size:15px;line-height:1.7">${md(reply)}</div></div>`;
 }catch(e){$('chat-wait').textContent='没连上，再试一次';}
 chatSending=false;$('chat-send').disabled=false;
 scrollTo({top:document.body.scrollHeight,behavior:'smooth'});
}
$('chat-send').onclick=sendChat;
$('chat-input').addEventListener('keydown',e=>{if(e.key==='Enter')sendChat();});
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
                      "vram_free_mib": 829, "utilization_pct": 92,
                      "temperature_c": 68, "power_w": 95.0}],
        },
        "models": [{"name": _DEMO_MODEL, "size_bytes": 5029118464,
                    "parameter_size": "8.2B", "quantization": "Q4_K_M"},
                   {"name": "modelscope.cn/Qwen/Qwen3-8B-GGUF:Q5_K_M",
                    "size_bytes": 5850000000,
                    "parameter_size": "8.2B", "quantization": "Q5_K_M"},
                   {"name": "localpilot-qwen3:latest", "size_bytes": 5029118464,
                    "parameter_size": "8.2B", "quantization": "Q4_K_M"}],
        "running": [], "ollama_error": None,
        "backends": [{"name": "Ollama", "base": "http://127.0.0.1:11434", "kind": "ollama",
                      "models": ["localpilot-qwen3:latest", _DEMO_MODEL,
                                 "modelscope.cn/Qwen/Qwen3-8B-GGUF:Q5_K_M"]}],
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


def _metrics(bench: dict, vram_used, vram_total, weights_bytes) -> dict:
    ceiling = round(256e9 / weights_bytes, 1) if weights_bytes else None
    return {
        "speed": bench.get("eval_tokens_per_sec"), "speed_ceiling": ceiling,
        "vram_used_mib": vram_used, "vram_total_mib": vram_total,
        "gpu_ratio": round(1 - (bench.get("cpu_offload_ratio") or 0), 3),
        "num_ctx": bench.get("num_ctx"), "ctx_max": 40960,
    }


def _optimize(model: str, options: list, recommended_ctx) -> dict:
    """按用户勾选执行优化；未勾选的项目不动。"""
    done = []
    if DEMO:
        labels = {"ctx": f"已把上下文长度调到 {recommended_ctx or 8192}，并固化为专属版本（演示）",
                  "profiles": "已生成省显存 / 均衡 / 极限速度三档配置（演示）"}
        return {"done": [labels[o] for o in options if o in labels], "demo": True}
    if "ctx" in options and recommended_ctx:
        ollama_client.create_variant("localpilot-optimized", model, int(recommended_ctx))
        done.append(f"已把上下文长度调到 {recommended_ctx}，固化为 localpilot-optimized")
    if "profiles" in options:
        from . import profile as profile_mod
        profile_mod.export_profile(profile_mod.config_profiles(model, int(recommended_ctx or 8192)))
        done.append("已生成三档配置 localpilot-profile.json")
    return {"done": done}


def _bench(model: str, num_ctx: int) -> dict:
    if DEMO:
        if "Q5_K_M" in model:
            bench_dict = {
                "model": model, "num_ctx": num_ctx, "num_predict": 64,
                "eval_tokens_per_sec": 26.41,
                "prompt_eval_tokens_per_sec": 120.0, "load_seconds": 0.01,
                "total_seconds": 3.1, "size_bytes": 7230000000,
                "size_vram_bytes": 6200000000, "cpu_offload_ratio": 0.14,
                "response_preview": "（演示数据，来自 RTX 4060 Laptop 实测）",
            }
            diagnosis = diag.diagnose(
                vram_total_mib=8188, vram_used_mib=7608, model_name=model,
                weights_bytes=5850000000, size_bytes=bench_dict["size_bytes"],
                size_vram_bytes=bench_dict["size_vram_bytes"], num_ctx=num_ctx,
                eval_tokens_per_sec=26.41)
            return {"bench": bench_dict, "diagnosis": diagnosis.to_dict(),
                    "demo": True,
                    "metrics": _metrics(bench_dict, 7608, 8188, 5850000000),
                    "ledger": ledger_mod.build_ledger(
                        vram_total_mib=8188, vram_used_mib=7608,
                        weights_bytes=5850000000,
                        size_bytes=bench_dict["size_bytes"],
                        size_vram_bytes=bench_dict["size_vram_bytes"],
                        num_ctx=num_ctx),
                    "vram_total_mib": 8188}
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
        return {"bench": bench_dict, "diagnosis": diagnosis.to_dict(), "demo": True,
                "metrics": _metrics(bench_dict, 7359, 8188, 5029118464),
                "ledger": ledger_mod.build_ledger(
                    vram_total_mib=8188, vram_used_mib=7359,
                    weights_bytes=5029118464, size_bytes=bench_dict["size_bytes"],
                    size_vram_bytes=bench_dict["size_vram_bytes"], num_ctx=num_ctx),
                "vram_total_mib": 8188}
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
    bench_dict = bench.to_dict()
    return {"bench": bench_dict, "diagnosis": diagnosis.to_dict(),
            "metrics": _metrics(bench_dict, gpu.vram_used_mib if gpu else None,
                                gpu.vram_total_mib if gpu else None,
                                (models.get(model) or {}).get("size_bytes")),
            "ledger": ledger_mod.build_ledger(
                vram_total_mib=gpu.vram_total_mib if gpu else 0,
                vram_used_mib=gpu.vram_used_mib if gpu else 0,
                weights_bytes=(models.get(model) or {}).get("size_bytes"),
                size_bytes=bench_dict.get("size_bytes"),
                size_vram_bytes=bench_dict.get("size_vram_bytes"), num_ctx=num_ctx),
            "vram_total_mib": gpu.vram_total_mib if gpu else None}


def _quant_row(name: str, bench, weights_bytes, gpu) -> dict:
    """量化对比一行：显存读显卡实测，权重读模型文件大小。

    BenchResult 没有 vram_used_mib 字段（旧代码误读会直接报错），
    权重也不能用 bench.size_bytes（含 KV 的总占用）冒充。
    """
    return {
        "model": "Qwen3-8B " + name.split(":")[-1],
        "speed": bench.eval_tokens_per_sec,
        "gpu": round((1 - (bench.cpu_offload_ratio or 0)) * 100),
        "vram_mib": gpu.vram_used_mib if gpu else None,
        "weights_gib": round((weights_bytes or 0) / 1073741824, 2),
    }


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


_rate_hits: dict[tuple[str, str], list[float]] = defaultdict(list)
_rate_day: dict[str, list[float]] = defaultdict(list)


def _rate_ok(ip: str, bucket: str = "explain",
             per_ip_hour: int = 5, per_day: int = 50) -> bool:
    now = time.time()
    key = (bucket, ip)
    _rate_hits[key] = [t for t in _rate_hits[key] if now - t < 3600]
    _rate_day[bucket] = [t for t in _rate_day[bucket] if now - t < 86400]
    if len(_rate_hits[key]) >= per_ip_hour or len(_rate_day[bucket]) >= per_day:
        return False
    _rate_hits[key].append(now)
    _rate_day[bucket].append(now)
    return True


# 助手页模型选择列表与后端白名单保持一致，避免公开接口被拿去调任意模型
_CHAT_MODELS = {"deepseek-v4.1-flash-1017"}
_CHAT_EFFORT = {  # 思考强度 -> (附加要求, max_tokens)
    "low": ("只给结论和步骤，越短越好，不超过150字。", 300),
    "medium": ("回答简洁，不超过250字。", 600),
    "high": ("深入分析，给出原理和备选方案，不超过600字。", 1000),
}


def _assistant_request(payload: dict) -> tuple[list[dict], str | None, int]:
    """把前端聊天记录整理成云端多轮消息：保留最近 12 条，清洗角色与长度。"""
    history = []
    for item in payload.get("messages") or []:
        if not isinstance(item, dict):
            continue
        role = item.get("role")
        content = str(item.get("content") or "").strip()
        if role in ("user", "assistant") and content:
            history.append({"role": role, "content": content[:4000]})
    history = history[-12:]
    if not history or history[-1]["role"] != "user":
        raise ValueError("先说点什么吧")
    effort_note, max_tokens = _CHAT_EFFORT.get(
        payload.get("effort"), _CHAT_EFFORT["medium"])
    system = ("你是 LocalPilot 助手，陪本地部署大模型的新手聊天。"
              "语气轻松自然，像朋友一样，先正常聊。"
              "如果用户粘贴了报错或日志，就切换到翻译模式："
              "用简洁中文说清发生了什么，再给可执行的修复步骤。"
              "选模型、调参数这类问题直接给建议。" + effort_note)
    model = payload.get("model")
    return ([{"role": "system", "content": system}] + history,
            model if model in _CHAT_MODELS else None, max_tokens)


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
            elif parsed.path == "/api/library":
                self._send_json({"note": "实时筛选在本地运行，演示站为精选清单",
                                 "models": []})
            elif parsed.path == "/api/gguf":
                if DEMO:
                    self._send_json({"files": [{"name": "Qwen3-8B-Q4_K_M.gguf",
                        "arch": "qwen3", "layers": 36, "kv_kib_per_token": 144,
                        "recommend_ctx": 8192}], "demo": True})
                else:
                    from . import backends as backends_mod
                    from . import gguf as gguf_mod
                    out = []
                    for f in backends_mod.find_gguf_files(20):
                        try:
                            info = gguf_mod.parse_gguf(f)
                            d = info.to_dict(); d["name"] = f.name
                            out.append(d)
                        except Exception:
                            continue
                    self._send_json({"files": out,
                                     "backends": backends_mod.detect_backends()})
            elif parsed.path == "/api/history":
                if DEMO:
                    self._send_json({"entries": [
                        {"time": "2026-12-21 14:02", "kind": "bench", "speed": 12.38, "num_ctx": 40960},
                        {"time": "2026-12-21 14:20", "kind": "bench", "speed": 40.89, "num_ctx": 8192},
                        {"time": "2026-12-22 10:31", "kind": "bench", "speed": 26.41, "num_ctx": 8192},
                        {"time": "2026-12-23 08:54", "kind": "quant", "speed": 46.42, "num_ctx": 8192},
                    ], "demo": True})
                else:
                    from . import history as history_mod
                    self._send_json({"entries": history_mod.load(50)})
            elif parsed.path == "/api/guard":
                if DEMO:
                    self._send_json({"ok": False, "alerts": ["显存占用 90%，余量紧张"],
                                     "vram_percent": 89.9, "temperature_c": 68,
                                     "power_w": 95.0, "util_percent": 92, "demo": True})
                else:
                    from . import guard as guard_mod
                    self._send_json(guard_mod.check_once())
            elif parsed.path == "/api/predict":
                query = parse_qs(parsed.query)
                ctx = int((query.get("num_ctx") or ["8192"])[0])
                weights = int((query.get("weights_bytes") or ["5029118464"])[0])
                from . import profile as profile_mod
                self._send_json(profile_mod.predict_overflow(
                    8188, 1648, weights, 165 * 1024, ctx, 1))
            elif parsed.path == "/api/recommend":
                from . import recommend as recommend_mod
                self._send_json({"rows": recommend_mod.recommend(8188)})
            elif parsed.path == "/api/quant":
                if DEMO:
                    self._send_json({"rows": [
                        {"model": "Qwen3-8B Q4_K_M", "speed": 40.89, "gpu": 100,
                         "vram_mib": 7291, "weights_gib": 4.68},
                        {"model": "Qwen3-8B Q5_K_M", "speed": 26.41, "gpu": 86,
                         "vram_mib": 7608, "weights_gib": 5.45}],
                        "vram_total_mib": 8188, "demo": True})
                else:
                    rows = []
                    weights = {m["name"]: m.get("size_bytes")
                               for m in ollama_client.list_models()}
                    for name in ("modelscope.cn/Qwen/Qwen3-8B-GGUF:Q4_K_M",
                                 "modelscope.cn/Qwen/Qwen3-8B-GGUF:Q5_K_M"):
                        b = ollama_client.benchmark(name, num_ctx=8192, num_predict=64)
                        gpus = hardware.detect_gpus()
                        rows.append(_quant_row(name, b, weights.get(name),
                                               gpus[0] if gpus else None))
                    gpus = hardware.detect_gpus()
                    self._send_json({"rows": rows,
                                     "vram_total_mib": gpus[0].vram_total_mib if gpus else None})
            elif parsed.path == "/api/models":
                self._send_json({"models": [
                    {"name": "Qwen3-8B", "params": "8B", "quant": "Q4_K_M",
                     "weights_gib": 4.68, "fits": True,
                     "note": "中文与代码均衡", "url": "https://ollama.com/library/qwen3"},
                    {"name": "Llama 3.1-8B", "params": "8B", "quant": "Q4_K_M",
                     "weights_gib": 4.7, "fits": True,
                     "note": "英文生态成熟", "url": "https://ollama.com/library/llama3.1"},
                    {"name": "DeepSeek-R1-Distill-7B", "params": "7B", "quant": "Q4_K_M",
                     "weights_gib": 4.1, "fits": True,
                     "note": "推理链见长", "url": "https://ollama.com/library/deepseek-r1"},
                    {"name": "Gemma3-4B", "params": "4B", "quant": "Q4_K_M",
                     "weights_gib": 2.5, "fits": True,
                     "note": "轻量，多模态", "url": "https://ollama.com/library/gemma3"},
                    {"name": "Qwen3-14B", "params": "14B", "quant": "Q4_K_M",
                     "weights_gib": 8.2, "fits": False,
                     "note": "这张卡装不下", "url": "https://ollama.com/library/qwen3"},
                ]})
            elif parsed.path == "/api/profiles":
                query = parse_qs(parsed.query)
                model = (query.get("model") or [""])[0]
                rec = int((query.get("recommended_ctx") or ["8192"])[0])
                from . import profile as profile_mod
                self._send_json(profile_mod.config_profiles(model, rec))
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
        if urlparse(self.path).path == "/api/chat":
            try:
                length = int(self.headers.get("Content-Length") or 0)
                if length > 32768:
                    self._send_json({"error": "内容太长了，分段发吧"}, 413)
                    return
                payload = json.loads(self.rfile.read(length) or b"{}")
                messages, model, max_tokens = _assistant_request(payload)
                if payload.get("route") == "privacy":
                    if DEMO:
                        self._send_json({"content": "隐私模式不上云。演示站没有本地模型，"
                                         "在自己电脑上运行就能用本地模型回答。"})
                        return
                    try:
                        local_models = ollama_client.list_models()
                        if not local_models:
                            raise RuntimeError("本地还没有模型")
                        bench = ollama_client.benchmark(
                            local_models[0].name, num_ctx=8192,
                            num_predict=256, prompt=messages[-1]["content"])
                        self._send_json({"content": bench.response_preview or "—"})
                    except Exception as exc:
                        self._send_json({"content": f"隐私模式只走本地，但本地没跑起来：{exc}"})
                    return
                if DEMO:
                    # 公开演示站与云端解释一样带限流，避免访客刷 Token 券；
                    # 对话需要多轮，额度比单次解释放宽
                    if os.environ.get("LOCALPILOT_DEMO_CLOUD") != "1":
                        self._send_json({"error": "演示站未开启云端助手，"
                                         "本地运行并设置 OPENCSG_API_KEY 后可用。"}, 503)
                        return
                    ip = self.headers.get("X-Real-IP") or self.client_address[0]
                    if not _rate_ok(ip, bucket="chat",
                                    per_ip_hour=20, per_day=200):
                        self._send_json({"error": "聊得有点快，歇一会儿再来"
                                         "（每 IP 每小时 20 条 / 全站每天 200 条）。"}, 429)
                        return
                from . import cloud as cloud_mod
                result = cloud_mod.chat_messages(messages, model=model,
                                                 max_tokens=max_tokens)
                self._send_json({"content": result["content"] or "—"})
            except ValueError as exc:
                self._send_json({"error": str(exc)}, 400)
            except Exception as exc:
                self._send_json({"error": str(exc)}, 500)
            return
        if urlparse(self.path).path == "/api/delete-model":
            try:
                length = int(self.headers.get("Content-Length") or 0)
                payload = json.loads(self.rfile.read(min(length, 16384)) or b"{}")
                name = payload.get("model", "")
                if DEMO:
                    self._send_json({"done": f"已删除 {name}（演示）", "demo": True})
                else:
                    self._send_json(ollama_client.delete_model(name))
            except Exception as exc:
                self._send_json({"error": str(exc)}, 500)
            return
        if urlparse(self.path).path == "/api/apply-profile":
            try:
                length = int(self.headers.get("Content-Length") or 0)
                payload = json.loads(self.rfile.read(min(length, 16384)) or b"{}")
                name = payload.get("profile", "均衡")
                ctx = int(payload.get("num_ctx") or 8192)
                model = payload.get("model", "")
                if DEMO:
                    self._send_json({"done": f"已切换到「{name}」档（上下文 {ctx} 字）（演示）",
                                     "demo": True})
                else:
                    ollama_client.create_variant("localpilot-optimized", model, ctx)
                    self._send_json({"done": f"已切换到「{name}」档，优化版模型 localpilot-optimized 已更新（上下文 {ctx} 字）"})
            except Exception as exc:
                self._send_json({"error": str(exc)}, 500)
            return
        if urlparse(self.path).path == "/api/optimize":
            try:
                length = int(self.headers.get("Content-Length") or 0)
                payload = json.loads(self.rfile.read(min(length, 16384)) or b"{}")
                self._send_json(_optimize(payload.get("model", ""),
                                          payload.get("options") or [],
                                          payload.get("recommended_ctx")))
            except Exception as exc:
                self._send_json({"error": str(exc)}, 500)
            return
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
