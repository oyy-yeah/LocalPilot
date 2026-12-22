# LocalPilot

面向消费级显卡的本地大模型推理调优 Agent——本地推理的“自动驾驶”层。

许多学生和独立开发者想在笔记本上本地运行大模型，但 8GB 左右显存常导致生成卡顿、模型层被卸载到 CPU，用户难以判断问题来自量化等级、上下文长度还是 KV Cache 溢出。LocalPilot 把“检测 → 推荐 → 压测 → 诊断 → 固化 → 守护”这条链路自动化：先看清你的硬件能跑什么，再实测找到最优配置并固化下来，本地跑不动时透明地路由到 OpenCSG 社区平台模型兜底。

实测案例（RTX 4060 Laptop 8GB + Qwen3-8B Q4_K_M）：默认 40960 上下文时生成速度 13.33 tokens/s，46% 的层被卸载至 CPU；诊断为 KV Cache 溢出并将上下文调整为 8192 后，速度提升至 43.88 tokens/s（约 3.3 倍），模型全部进入 GPU。五档上下文扫描（4096 / 8192 / 16384 / 32768 / 40960）确认 8192 为该机器的最优档位。

## 快速开始

零第三方依赖，Python 3.10+ 即可。新用户一条命令完成全流程（硬件检测 → 能力画像 → 模型推荐 → 五档扫描 → 固化变体并导出三档配置 → 冒烟测试）：

```powershell
python -m localpilot setup
```

或分步使用：

```powershell
python -m localpilot doctor        # 检测设备、显存与本地模型
python -m localpilot profile       # 硬件画像与显存账本
python -m localpilot recommend     # 按显存推荐模型规模与量化
python -m localpilot sweep --model modelscope.cn/Qwen/Qwen3-8B-GGUF:Q4_K_M
python -m localpilot optimize --model modelscope.cn/Qwen/Qwen3-8B-GGUF:Q4_K_M --apply
python -m localpilot serve --port 8765
```

浏览器打开 http://127.0.0.1:8765 使用 Web 仪表盘（设备 / 显存 / 本地模型 / 推理后端四张卡片 + 压测诊断）。

## 功能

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

## 参赛信息

开放引力 OPC 先锋挑战赛（盐城站）。原有基础：本地推理实测与诊断经验；赛期新增：本项目全部功能。
