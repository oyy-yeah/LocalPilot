<p align="center"><img src="assets/banner.svg" alt="LocalPilot" width="100%"></p>

# LocalPilot

我电脑是 RTX 4060 Laptop，8GB 显存。第一次跑 Qwen3-8B 的时候它慢得离谱，一秒十来个字。我以为是模型不行。后来才发现，是默认上下文 40960 把显存撑爆了，一半层被挤到 CPU 上慢慢算。

这个工具就是为这种时候写的。一条命令，它告诉你显存去哪了。

```powershell
python -m localpilot diagnose --png ledger.png
```

```
它被显存拖住了。调一调，速度能回来一大截。
打字速度 12.38 字/秒 · 显卡在干活的比例 54%

显存账本（你的显存去哪了）
模型权重            4796 MiB  58.6% [实测]
对话记忆（40960 字）  4575 MiB  55.9% [估算]  ← 溢出的主因
其他程序与框架开销    1648 MiB  20.1% [预留]
剩余空间             829 MiB  10.1% [实测]
```

账本里的数字我分了三档。实测是传感器读的，估算是算出来的，预留是框架开销的大概区间。误差就写在脸上，不装懂。

看懂之后修起来也简单：

```powershell
python -m localpilot optimize --model <模型名> --apply
```

我自己那台机器，上下文从 40960 调到 8192，速度 12.38 涨到 40.89，大概 3.3 倍。模型全住进显卡了。就这一下。

还有个云端解释。把诊断摘要发给 OpenCSG 的平台模型，它用人话给你修复步骤。发之前摘要全文会打印出来，你看过再决定。里面只有硬件型号、配置参数和显存数字。你的对话内容不在里面，文件路径也不在。

## 怎么跑起来

前提就三样。NVIDIA 显卡，装了 Ollama 并拉过一个模型，Python 3.10 以上。

下载这个仓库，解压。在文件夹里打开终端，跑：

```powershell
python -m localpilot diagnose --png ledger.png
```

看到账本就成了。想要网页版就 `python -m localpilot serve`，浏览器开 http://127.0.0.1:8765 。零第三方依赖，这点我挺坚持的。账本导出 PNG 要 Pillow，没有的话自动存 SVG，也能看。

在线演示在这：http://115.29.166.209/localpilot/ 。是我本机实测数据的回放，点一点大概就知道长什么样。

## 还能干什么

诊断是主角。其他的都是配角，我简单列一下。

`doctor` 看设备和模型。`profile` 给显卡画像，顺便算速度上限。`recommend` 按显存推荐能跑的模型规模，下载前先问它，省得下完 5GB 才发现跑不动。`sweep` 把上下文一档档试过去找平衡点。`quant-compare` 同一道题比 Q4 和 Q5，我测下来 8GB 卡升 Q5 慢了四成，质量还没见涨，可能你的卡不一样，自己测。

`predict` 是运行前预判。会不会爆，先算再说。`guard` 盯着显存和温度，顶到 98% 可以自动停模型，默认不开，要加 `--auto-stop`。`history` 存历次压测结果。`route` 本地优先，跑不动才走云端，走了哪条路它会明说。

网页版里还有个助手。报错粘贴过去，它翻译成人话。本地模型没下好的时候也能用，因为它接的是云端。

## 云端模型怎么配

去 OpenCSG 个人设置里建一个 API Key，gw-sk- 开头。然后：

```powershell
$env:OPENCSG_API_KEY=<redacted>
python -m localpilot cloud-test
```

密钥别写进代码。我吃过亏就不展开了。

## 命令一览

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

## 测试

```powershell
python -m unittest discover -s tests -v
```

代码都在 `localpilot/` 里，一个文件管一件事。`web.py` 最大，因为页面也塞在里面。我觉得这样挺好，下载下来就能跑，不用装一堆东西。
