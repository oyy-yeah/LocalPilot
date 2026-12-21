# LocalPilot

面向消费级显卡的本地大模型推理调优 Agent。

许多学生和独立开发者想在笔记本上本地运行大模型，但 8GB 左右显存常导致生成卡顿、模型层被卸载到 CPU，用户难以判断问题来自量化等级、上下文长度还是 KV Cache 溢出。LocalPilot 自动检测硬件与模型状态、基准测试、诊断瓶颈、生成优化配置，并通过 OpenCSG 社区平台模型提供智能解释与建议——本地优先、云端兜底。

实测案例（RTX 4060 Laptop 8GB + Qwen3-8B Q4_K_M）：默认 40960 上下文时生成速度 13.11 tokens/s，46% 的层被卸载至 CPU；诊断为 KV Cache 溢出并将上下文调整为 8192 后，速度提升至 43.56 tokens/s（约 3.3 倍），模型全部进入 GPU。

## 功能

- **硬件检测**：GPU 型号、显存总量/占用、内存、系统信息
- **模型状态**：Ollama 已下载模型与正在运行模型（总占用、显存占用、上下文）
- **基准测试**：指定上下文与生成长度，测生成速度、预填充速度、CPU 卸载比例
- **瓶颈诊断**：规则引擎识别 KV Cache 溢出与层卸载，按显存预算推荐上下文档位
- **配置固化**：一键生成 Modelfile，把优化参数固化为可复用模型
- **云端智能解释**：调用 OpenCSG 社区平台模型（OpenAI 兼容接口）解释诊断并给出优化步骤，调用记录脱敏留存
- **Web 仪表盘**：深海蓝界面，设备/显存/模型卡片 + 压测诊断
- **诊断报告**：Markdown 报告，可直接用作测试记录与演示素材

## 快速开始

零第三方依赖，Python 3.10+ 即可。在项目目录下（PowerShell）：

```powershell
python -m localpilot doctor
python -m localpilot bench --model modelscope.cn/Qwen/Qwen3-8B-GGUF:Q4_K_M --num-ctx 40960
python -m localpilot bench --model modelscope.cn/Qwen/Qwen3-8B-GGUF:Q4_K_M --num-ctx 8192 --report
python -m localpilot optimize --model modelscope.cn/Qwen/Qwen3-8B-GGUF:Q4_K_M --apply
python -m localpilot sweep --model modelscope.cn/Qwen/Qwen3-8B-GGUF:Q4_K_M
python -m localpilot serve --port 8765
```

浏览器打开 http://127.0.0.1:8765 使用仪表盘。

## OpenCSG 平台模型配置

在 OpenCSG 个人 API Key 设置中创建密钥（gw-sk- 开头），通过环境变量注入，禁止写入代码：

```powershell
$env:OPENCSG_API_KEY="gw-sk-你的密钥"
$env:OPENCSG_MODEL="deepseek-v4.1-flash-1017"   # 以平台模型页 Example request 为准
python -m localpilot cloud-test
python -m localpilot bench --model <模型名> --num-ctx 8192 --explain
```

调用记录写入 `logs/cloud_calls.jsonl`（含时间、模型、延迟、token 用量，不含密钥与完整提示词）。

## 测试

```powershell
python -m unittest discover -s tests -v
```

## 架构

```
localpilot/
  hardware.py       GPU/内存/系统检测（nvidia-smi）
  ollama_client.py  Ollama 模型状态与基准测试
  diagnose.py       瓶颈诊断规则、上下文推荐、Modelfile 生成
  cloud.py          OpenCSG 平台模型调用与脱敏记录
  report.py         Markdown 诊断报告
  web.py            Web 仪表盘（标准库 http.server）
  cli.py            命令行入口
```

部署形态：本地 Agent 负责硬件检测与压测；Web 界面可部署到服务器提供演示入口，云端模型功能在服务器侧调用。

## 参赛信息

开放引力 OPC 先锋挑战赛（盐城站）。原有基础：本地推理实测与诊断经验；赛期新增：本项目全部功能。
