# LocalPilot 正式作品 PPT 大纲（8 页）

赛事要求：6–10 页 PPT，说明目标用户、核心功能、模型接入方式、测试方案与结果、赛期进展。

## 第 1 页 · 封面
- LocalPilot——面向消费级显卡的本地大模型推理调优 Agent
- 副标题：让 8GB 显存笔记本也能把本地大模型跑顺
- 参赛者 / 岭南师范学院 / 开放引力 OPC 先锋挑战赛（盐城站）
- 深海蓝视觉（与 GitHub 主页、仪表盘一致）

## 第 2 页 · 痛点：本地模型为什么跑不动
- 目标用户：学生、独立开发者，隐私与成本驱动本地部署
- 8GB 显存笔记本跑 8B 模型：默认上下文 40960 时仅 13.3 tok/s，46% 层卸载到 CPU
- 用户不知道问题出在量化、上下文还是 KV Cache，只能盲试参数

## 第 3 页 · 解决方案：五步闭环
- 硬件检测 → 自动压测 → 瓶颈诊断 → 一键优化 → 云端智能解释
- 本地优先、云端兜底：诊断数据脱敏后交 OpenCSG 平台模型解释
- 配仪表盘截图（docs/dashboard.png）

## 第 4 页 · 核心技术
- 零第三方依赖 Python，nvidia-smi + Ollama API 采集真实运行状态
- KV Cache 显存预算模型：显存总量 − 其他程序占用 − 权重 − 安全余量 → 推荐上下文
- 一键生成 Modelfile 并创建优化变体，配置固化不丢失
- OpenCSG AI Gateway（OpenAI 兼容）调用 deepseek-v4.1-flash-1017，密钥环境变量注入、调用记录脱敏

## 第 5 页 · 实测数据（核心页）
- 三档上下文对比图（docs/benchmark-20261221.png）
- 40960：13.33 tok/s，CPU 卸载 46% → 8192：43.88 tok/s，100% GPU，约 3.3 倍
- 16384 仍溢出（24.74 tok/s，卸载 18%），证明推荐算法找到的是真 optimum
- 优化变体复测 44.05–44.09 tok/s

## 第 6 页 · 模型接入与调用记录
- 接入方式：https://opencsg.com/aigateway/v1，模型 deepseek-v4.1-flash-1017
- 成功调用记录：cloud-test 3.15s / 157 tokens；bench --explain 5.37s 返回诊断解释
- 成本说明：单次解释约数百 tokens，Token 券可覆盖大量调用；本地压测零成本

## 第 7 页 · 赛期进展与完成度
- 2026-12-21 一天内完成 MVP：doctor / bench / diagnose / optimize / cloud-test / serve 六命令
- 7 个单元测试通过；GitHub 开源：github.com/oyy-yeah/LocalPilot
- 已有 2 份以上真实测试记录（docs/测试记录-20261221.md）

## 第 8 页 · 展望
- 量化版本自动对比（Q3/Q4/Q5）、多模型推荐
- 任务路由：本地算力不足时复杂任务自动上云
- 面向更多消费级显卡的配置库，社区共享调优经验

## 待补素材
- [ ] 演示视频（2–3 分钟：doctor → optimize → bench --explain → 仪表盘）
- [ ] 仪表盘新逻辑截图（重启 serve 后）
- [ ] 演示链接（服务器上线后填）
