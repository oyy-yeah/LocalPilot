# Day 3 测试记录：量化对比（Q4_K_M vs Q5_K_M）

- 日期：
- 设备：RTX 4060 Laptop 8GB
- 固定条件：num_ctx 8192，num_predict 128，同一 prompt
- 命令：`python -m localpilot quant-compare --models "modelscope.cn/Qwen/Qwen3-8B-GGUF:Q4_K_M,modelscope.cn/Qwen/Qwen3-8B-GGUF:Q5_K_M" --num-ctx 8192 --explain`

| 量化 | 速度 tok/s | 显存占用 | CPU 卸载 |
|---|---|---|---|
| Q4_K_M |  |  |  |
| Q5_K_M |  |  |  |

结论（Q5 是否仍 100% GPU、速度差多少、值不值）：
