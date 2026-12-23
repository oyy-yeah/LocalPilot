> [!IMPORTANT]
> 最新动态(2026.12.23): 网页版新增「助手」页，报错粘贴过去翻译成人话；量化对比独立成页。演示站 http://115.29.166.209/localpilot/

<div align="center">

# 本地模型显存账本 (LocalPilot)

![python](https://img.shields.io/badge/Python-3.10%2B-blue) ![deps](https://img.shields.io/badge/依赖-零第三方-green) ![license](https://img.shields.io/badge/License-MIT-lightgrey) ![demo](https://img.shields.io/badge/演示站-在线-orange)

**如果这个工具帮你省了查报错的时间，点个 Star 吧。欢迎 PR。**

</div>

> [!NOTE]
> 1. 前提：NVIDIA 显卡 + 已装 Ollama 并拉过一个模型 + Python 3.10 以上。没有显卡的话大概用不上。
> 2. 云端解释和助手要 OpenCSG 的 API Key（gw-sk- 开头），通过环境变量 `OPENCSG_API_KEY` 注入。密钥别写进代码，我吃过亏就不展开了。

我电脑是 RTX 4060 Laptop，8GB 显存。第一次跑 Qwen3-8B 的时候它慢得离谱，一秒十来个字。我以为是模型不行。后来才发现，是默认上下文 40960 把显存撑爆了，一半层被挤到 CPU 上慢慢算。

这个工具就是为这种时候写的。一条命令，它告诉你显存去哪了。

| 功能（⭐= 近期新增） | 描述 |
|---|---|
| 显存账本 | 权重、对话记忆、其他开销、剩余空间，一笔一笔排开。数字分实测/估算/预留三档，误差写在脸上 |
| 一条命令诊断 | `python -m localpilot diagnose --png ledger.png`，人话结论 + 账本图 |
| 一键优化 | 调到平衡点并固化成变体。原模型不动，变体不好删掉就行 |
| ⭐ 助手 | 网页版对话页。报错粘贴过去，云端模型翻译成人话。本地模型没下好也能用 |
| ⭐ 量化对比 | 同一道题比 Q4 和 Q5。我测下来 8GB 卡升 Q5 慢了四成，可能你的卡不一样，自己测 |
| 多档扫描 | 上下文一档档试过去，找速度和记忆的平衡点 |
| 运行前预判 | 会不会爆显存，先算再说 |
| 模型推荐 | 按显存推荐能跑的规模。下载前先问它，省得下完 5GB 才发现跑不动 |
| 运行时守护 | 盯着显存和温度。顶到 98% 可以自动停模型，默认不开 |
| 云端解释 | 诊断摘要发给平台模型生成修复步骤。发送前全文打印，你看过再决定 |
| 智能路由 | 本地优先，跑不动才走云端。走了哪条路它会明说 |

我自己那台机器，上下文从 40960 调到 8192，速度 12.38 涨到 40.89。大概 3.3 倍。模型全住进显卡了。就这一下。

# Installation

### 安装方法I：直接运行 (Windows, Linux or MacOS) ⭐推荐

1. **下载**：点 GitHub 页面右上角绿色 **Code** 按钮 → **Download ZIP**，解压。或者 `git clone https://github.com/oyy-yeah/LocalPilot.git`
2. **打开终端**：在解压出的文件夹里，Windows 右键 → 在终端中打开
3. **运行诊断**：

```powershell
python -m localpilot diagnose --png ledger.png
```

看到账本就成了。想要网页版：

```powershell
python -m localpilot serve
```

浏览器开 http://127.0.0.1:8765 。零第三方依赖，这点我挺坚持的。账本导出 PNG 要 Pillow，没有的话自动存 SVG，也能看。

### 安装方法II：云端解释配置（可选）

去 OpenCSG 个人设置里建 API Key，然后：

```powershell
$env:OPENCSG_API_KEY=<redacted>
python -m localpilot cloud-test
```

<details>
<summary>云端会发什么出去？点击展开</summary>

只有诊断摘要：硬件型号、配置参数、显存分解数字。你的对话内容不在里面，文件路径也不在，用户名也不在。发送前摘要全文会打印出来。默认不自动上传。

</details>

# Advanced Usage

### I：命令一览

| 命令 | 作用 |
|---|---|
| `diagnose` | 一条命令诊断，带账本 |
| `doctor` | 检测设备、显存与本地模型 |
| `profile` | 硬件画像与显存账本 |
| `recommend` | 按显存推荐模型规模与量化 |
| `backends` | 检测 Ollama / LM Studio / llama.cpp / vLLM |
| `bench` | 基准测试并诊断瓶颈 |
| `sweep` | 多档上下文扫描 |
| `quant-compare` | 量化对比 |
| `predict` | 运行前溢出预判 |
| `optimize` | 一键优化并固化 |
| `profiles` | 三档配置 |
| `guard` | 运行时守护 |
| `history` | 压测历史 |
| `route` | 本地优先，云端兜底 |
| `cloud-test` | 测试平台模型调用 |
| `serve` | 启动 Web 仪表盘 |

### II：测试

```powershell
python -m unittest discover -s tests -v
```

# Updates

### I：动态

1. 助手页上线：报错翻译 + 选模型建议，云端模型带限流
2. 量化对比独立成页，附模型推荐和官网链接
3. 本机数据页：缓存、删模型、守护开关
4. 账本诊断页：一键优化 + 三档配置切换

### II：版本

- version 0.3: 助手页、量化对比页、守护自动停止
- version 0.2: 显存账本、diagnose 旗舰命令、网页版重做
- version 0.1: 压测、扫描、固化，基础功能

已知问题：演示站是作者本机实测数据回放，不是你的机器。想看自己的数据，本地跑 serve。

### III：参考与学习

```
# Ollama: https://ollama.com
# OpenCSG: https://opencsg.com
```

代码都在 `localpilot/` 里，一个文件管一件事。`web.py` 最大，因为页面也塞在里面。我觉得这样挺好，下载下来就能跑，不用装一堆东西。
