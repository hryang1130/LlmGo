# LlmGo 分阶段实验

`engine/` 只保留模型、分页 KV、连续批调度、服务与对应单测等核心引擎代码。
按里程碑组织的验收、诊断、压测和实验脚本统一放在本目录。

| 阶段 | 脚本 | 用途 |
|---|---|---|
| M0 | `M0/align_hf.py` | 与 HF transformers 逐步对齐 logits |
| M0 | `M0/debug_layers.py` | 定位 embed、各层、norm 与 logits 的数值分歧 |
| M0 | `M0/diag_cache.py` | 检查全量重算、缓存 decode 与 KV 写入一致性 |
| M0 | `M0/bootstrap_gpu.sh` | 在 CUDA 主机初始化环境并执行 M0 验收 |
| M1 | `M1/check_batch.py` | 验证批量 decode 与逐条 decode 一致且页账归零 |
| M1 | `M1/bench.py` | 对执行器发并发流式请求并统计 TTFT/ITL/goodput |
| M2 | — | 预留 Decode 融合 kernel 与 paged attention 验收脚本 |
| M3 | `M3/bench_schedule.py` | 用调度器对照 naive / 固定预算 / 自适应预算下的短请求 ITL 与长请求 TTFT |
| M4 | `M4/bench_interference.py` | 比较整段与分块长输入对活跃 Decode 的影响 |
| M4 | `M4/diag_chunk_prefill.py` | 拆分 gather、mask SDPA 与 lm_head 耗时，定位分块 prefill 瓶颈 |
| M5 | `M5/compare_engines.py` | 最终对比 baseline vs optimized：突发干扰、前缀缓存、容量抢占、HTTP 压测 |
| M4 | `M4/bench_prefix_cache.py` | 多轮前缀缓存对照：无共享、公共系统提示、4 轮会话、前缀修改与隔离域 |

所有 Python 脚本都从仓库根目录以模块方式运行，以便直接复用 `engine` 包：

```bash
python -m experiment.M0.align_hf --model models/Qwen3-0.6B --tokens 32
python -m experiment.M1.check_batch --model models/Qwen3-0.6B --steps 8
python -m experiment.M1.bench --num-requests 32 --concurrency 8 \
  --prompt-lens 64,256,768 --max-tokens 64
python -m experiment.M4.diag_chunk_prefill --model models/Qwen3-0.6B
python -m experiment.M3.bench_schedule --model models/Qwen3-0.6B
python -m experiment.M4.bench_prefix_cache --model models/Qwen3-0.6B
python -m experiment.M5.compare_engines --model models/Qwen3-0.6B
```

M4 实验模块由根目录的 `python run.py` 调用（离线流程自检加 `--smoke-test`），
统一入口负责参数解析、输出目录和结果打包。核心引擎回归测试位于 `engine/tests/`。
