<p align="center"><img src="assets/banner.svg" alt="LocalPilot" width="100%"></p>

# LocalPilot — Ollama 爆显存（OOM）诊断与显存账本

本地模型的显存账本与溢出诊断。跑着跑着突然 out of memory，不知道显存去哪了？一条命令看懂。

```powershell
python -m localpilot diagnose --png ledger.png
```

输出人话结论 + 显存账本 + 修复建议：

```
它被显存拖住了。调一调，速度能回来一大截。
打字速度 12.38 字/秒 · 显卡在干活的比例 54%

显存账本（你的显存去哪了）
模型权重            4796 MiB  58.6% [实测]
对话记忆（40960 字）  4575 MiB  55.9% [估算]  ← 溢出的主因
其他程序与框架开销    1648 MiB  20.1% [预留]
剩余空间             829 MiB  10.1% [实测]
```

账本数字分三档标注：**实测**（传感器读数）、**估算**（总占用减权重）、**预留**（框架开销区间）。不装懂，误差写在脸上。

诊断之后，修复是一条命令：

```powershell
python -m localpilot optimize --model <模型名> --apply   # 调到平衡点并固化
python -m localpilot diagnose --explain                  # 云端模型生成人话修复步骤
```

实测案例（RTX 4060 Laptop 8GB + Qwen3-8B Q4_K_M）：默认 40960 上下文仅 12.38 tokens/s，诊断定位为对话记忆溢出、46% 被挤到 CPU；调至 8192 后 40.89 tokens/s，约 3.3 倍，模型全部住进显卡。

## 隐私契约

云端解释只发送诊断摘要：硬件型号、配置参数、显存分解数字。**不含你的对话内容、文件路径、用户名和模型权重。**发送前会打印摘要全文让你确认；默认不自动上传。

## 快速开始（三步）

前提：电脑有 NVIDIA 显卡，已装 [Ollama](https://ollama.com) 并拉过一个模型（如 `ollama pull qwen3:8b`），已装 Python 3.10+。

**第一步** 下载本项目：点 GitHub 页面右上角绿色 **Code** 按钮 → **Download ZIP**，解压到任意文件夹。

**第二步** 在解压出的文件夹里打开终端（Windows：在文件夹空白处右键 → 在终端中打开）。

**第三步** 运行诊断：

```powershell
python -m localpilot diagnose --png ledger.png
```

看到人话结论和显存账本，就成功了。想用网页版：

```powershell
python -m localpilot serve
```

浏览器打开 http://127.0.0.1:8765 。零第三方依赖；账本 PNG 导出可选 Pillow，没有则自动存 SVG。

在线演示（作者本机实测数据回放）：http://115.29.166.209/localpilot/

## 全部功能（附属命令）

### 检测与画像
- **硬件检测**（`doctor`）：GPU 型号、显存总量/占用、内存、系统信息
- **硬件画像 + 显存账本**（`profile`）：显存带宽、能力分级、适合的模型规模与量化、decode 速度理论上限，显存去向一目了然
- **模型推荐**（`recommend`）：按显存预算推荐能跑的模型规模与量化等级，下载前就选对
- **多后端检测**（`backends`）：Ollama、LM Studio、llama.cpp（llama-server）、vLLM 四种主流部署方式一键识别，并扫描常见目录中的 GGUF 模型文件

### 压测与诊断
- **基准测试**（`bench`）：指定上下文与生成长度，测生成速度、预填充速度、CPU 卸载比例，自动诊断瓶颈
- **量化对比**（`quant-compare`）：固定上下文同题压测 Q4/Q5/Q8 等量化等级，比较速度、显存占用与 CPU 卸载，判断升一档量化值不值（`--explain` 云端解释取舍）
- **多档扫描**（`sweep`）：多档上下文自动扫描，找出速度与上下文兼顾的最优配置
- **OpenAI 兼容后端压测**（`bench-openai`）：LM Studio / llama.cpp / vLLM 等后端测首 token 延迟与生成速度
- **GGUF 解析**（`gguf`）：直接下载模型文件的用户不用运行模型，解析文件头（架构、层数、KV 头数、量化等级）即可算显存预算、推荐上下文并给出 llama.cpp 启动命令
- **KV Cache 溢出预测**（`predict`）：运行前判断给定上下文与并发下是否必然溢出，给出最大安全上下文，溢出前预警而不是 OOM 后报错
- **瓶颈诊断**：规则引擎识别 KV Cache 溢出与层卸载，按显存预算（扣除其他程序占用与安全余量）推荐上下文档位

### 固化与守护
- **一键优化**（`optimize`）：压测 → 诊断 → 生成 Modelfile，`--apply` 直接创建优化变体模型
- **配置档位**（`profiles`）：省显存 / 均衡 / 极限速度三档配置导出 JSON，可复现、可分享
- **一键启动 + 冒烟测试**（`launch`）：自动检测后端、选已加载模型、发短 prompt 验证能跑通，失败给回退建议
- **运行时守护**（`guard`）：持续采样显存、温度、功耗、利用率，温度 ≥85°C 告警降频风险、显存 ≥95% 告警 OOM 风险
- **配置漂移检测**（`drift`）：与历史最佳基线对比，速度下降超 10% 判定漂移并提示重新固化
- **压测历史**（`history`）：每次 bench / sweep 自动落盘，回看速度趋势
- **诊断报告**（`bench --report`）：Markdown 报告，可直接用作测试记录与演示素材

### 云端兜底（OpenCSG 社区平台模型）
- **智能解释**（`bench --explain`）：把结构化诊断摘要（不含用户数据与 prompt 内容）交给平台模型，生成人话解释与优化步骤
- **智能路由**（`route`）：本地优先；任务超长、本地不可达或生成失败时自动走云端。每次透明报告走了哪条路、为什么、云端花了多少 token；`--privacy` 隐私模式永不上云
- 调用记录脱敏写入 `logs/cloud_calls.jsonl`（时间、模型、延迟、token 用量，不含密钥与完整提示词）

## OpenCSG 平台模型配置

在 OpenCSG 个人 API Key 设置中创建密钥（gw-sk- 开头），通过环境变量注入，禁止写入代码：

```powershell
$env:OPENCSG_API_KEY="gw-sk-你的密钥"
$env:OPENCSG_MODEL="deepseek-v4.1-flash-1017"   # 以平台模型页 Example request 为准
python -m localpilot cloud-test
python -m localpilot bench --model <模型名> --num-ctx 8192 --explain
python -m localpilot route --prompt "用一句话介绍湛江" --model localpilot-qwen3
```

## 命令一览

| 命令 | 作用 |
|---|---|
| `setup` | 首次运行一条命令全流程 |
| `doctor` | 检测设备、显存与本地模型 |
| `profile` | 硬件画像与显存账本 |
| `recommend` | 按显存推荐模型规模与量化 |
| `backends` | 检测 Ollama / LM Studio / llama.cpp / vLLM 与 GGUF 文件 |
| `bench` | 基准测试并诊断瓶颈（`--explain` 云端解释，`--report` 出报告） |
| `sweep` | 多档上下文自动扫描，找最优配置 |
| `quant-compare` | 量化对比：固定上下文同题压测 |
| `bench-openai` | 压测 OpenAI 兼容后端 |
| `gguf` | 解析 GGUF 文件并推荐上下文 |
| `predict` | KV Cache 溢出预测（运行前） |
| `optimize` | 一键优化：压测、诊断、生成并固化推荐配置 |
| `modelfile` | 生成固化优化配置的 Modelfile |
| `profiles` | 生成三档配置并导出 JSON |
| `launch` | 一键启动检查与冒烟测试 |
| `guard` | 运行时守护监控 |
| `drift` | 配置漂移检测 |
| `history` | 查看压测历史 |
| `route` | 智能路由：本地优先，云端兜底（`--privacy` 永不上云） |
| `cloud-test` | 测试 OpenCSG 平台模型调用 |
| `serve` | 启动 Web 仪表盘 |

## 测试

```powershell
python -m unittest discover -s tests -v
```

## 架构

```
localpilot/
  hardware.py       GPU/内存/系统检测（nvidia-smi）
  profile.py        硬件画像与显存账本
  recommend.py      按显存推荐模型规模与量化
  backends.py       多后端检测（Ollama/LM Studio/llama.cpp/vLLM/GGUF 文件）
  ollama_client.py  Ollama 模型状态与基准测试
  openai_bench.py   OpenAI 兼容后端压测
  gguf.py           GGUF 文件头解析与显存预算
  quant.py          量化对比与取舍结论
  diagnose.py       瓶颈诊断、溢出预测、上下文推荐、Modelfile 生成
  router.py         本地优先 / 云端兜底路由
  guard.py          运行时守护监控
  history.py        压测历史落盘与趋势
  cloud.py          OpenCSG 平台模型调用与脱敏记录
  report.py         Markdown 诊断报告
  web.py            Web 仪表盘（标准库 http.server）
  cli.py            命令行入口
```

部署形态：本地 Agent 负责硬件检测与压测；Web 界面可部署到服务器提供演示入口，云端模型功能在服务器侧调用（带限流）。

