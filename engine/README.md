# LlmGo Engine（二期）：自研单卡推理执行器

替换一期 llama-server 的自研推理后端。设计文档：[`../docs/archive/03-single-gpu-fused-pd-engine.md`](../docs/archive/03-single-gpu-fused-pd-engine.md)。

本目录只保留核心引擎；按里程碑拆分的验收、诊断、压测与实验脚本统一放在
[`../experiment/`](../experiment/README.md)。

## 当前进度：M1 完成；M3 调度核心（fixed / adaptive 预算）已实现

| 模块 | 文件 | 状态 |
|---|---|---|
| 分页 KV 池 / BlockManager | `cache.py` | ✅ 引用计数、跨页 slot、补齐行跳过、`pages_for` 准入查询 |
| 批量 KV gather | `cache.py::gather_batched` | ✅ 按页表 batch gather + `seq_lens` mask（M2 换 paged attention 内核） |
| Qwen3 前向 | `models/qwen3.py` | ✅ `KVBatch` 统一 prefill / 批量 decode；prefill 支持分块与历史前缀，末块才计算 logits |
| 请求状态机 | `batch.py` | ✅ WAITING→PREFILLING→RUNNING→FINISHED/ABORTED，事件队列 + 每请求 TTFT/ITL |
| 连续批调度 | `scheduler.py` | ✅ naive（M1 基线）/ fixed / adaptive：token 预算 + chunked prefill 与 decode 同轮混跑、页预留准入、防饥饿、取消回收、页账与指标 |
| 多轮前缀缓存 | `prefix_cache.py` | ✅ 完整页哈希链、隔离域、请求/缓存引用分离、LRU/FIFO/成本淘汰、页版本；`--prefix-cache off\|lru\|fifo\|cost` |
| Profile 预设 | `profiles.py` | ✅ `--profile baseline`（naive + 无缓存）或 `--profile optimized`（fixed512 + LRU + 抢占重算）；默认 optimized |
| 可插拔后端 | `backends/` | ✅ `AttentionBackend` 抽象 + Torch 参考实现；FlashInfer/FlashKernels 延迟导入且不可用时启动失败；`--backend`、`--kv-cache-dtype`、`--cuda-graph` |
| OpenAI 兼容执行器 | `server.py` | ✅ `/v1/chat/completions`（SSE）、`/v1/completions`、`/healthz`、`/metrics`，仅标准库 |
| 负载发生器 | `../experiment/M1/bench.py` | ✅ 闭环并发、TTFT/ITL/goodput 统计、JSONL + summary |
| 网关切换 | `server/main.go` | ✅ `ENGINE_URL` 指向上游（兼容旧 `LLAMA_SERVER_URL`），/health 探测复用 |
| 单请求入口（兼容） | `llm.py` | ✅ 仍供 `../experiment/M0/align_hf.py` 与诊断脚本使用 |
| 单元测试 | `tests/` | ✅ 83 项（模型/分块前向、分页 KV、批量 decode 等价、调度与预算、前缀缓存、后端与 SSE 契约，纯 CPU 小模型） |
| 批量 decode 等价性 | `../experiment/M1/check_batch.py` | ✅ 4 条不同长度（含跨页）批量 vs 逐条，argmax 全一致 |
| M4 单卡干扰实验 | `../experiment/M4/bench_interference.py` | ✅ 整段/分块长输入对照，由根目录 `run.py` 调用 |

M0 修复记录：物理槽分配曾在每层 attention 内执行，28 层使 `num_tokens`
按 28 倍增长，decode 从缓存 gather 出错乱序列（prefill 用局部 K/V 不受影响，
故只有逐 token 对齐能暴露）。现已改为每次 forward 分配一次，并加回归测试。

## M1 的设计边界（为什么这样切）

- **prefill 与 decode 不同步混跑**：一步要么整段 prefill 一条新请求，要么批量 decode 全部运行中序列。
  这条"朴素"边界正是 M3 用 token 预算 + chunked prefill 打破的地方，A/B/C 消融才有可分离的贡献。
- **不做 CUDA Graph**：M1 的 decode 每步都要按页表从池里 gather，形状随 batch 与序列长度变化，
  graph 收益有限；等 M2 把 gather 换成 paged attention 内核后，再在固定 batch 桶上做 graph 更合理。
- **attention 仍是 SDPA + mask**：正确性优先。M2 的融合 kernel 会替换 decode 预处理段，接口已按
  `q/k/v proj → 逐头 QK-Norm → RoPE → 写 cache` 的顺序留好。
- **页不足时的行为**：准入前校验 `need + reserve_pages`；decode 需要新页而池空时，该请求以
  `kv_exhausted` 结束并回收页（计入 `metrics.requests.kv_exhausted`），不阻塞整个 batch。

## 运行

```bash
# 单机起服务（默认即实测最佳配置：fixed512 分块调度 + LRU 前缀缓存 + padded 前缀 attention）
# 浏览器打开 http://127.0.0.1:8081/ 使用内置 WebUI（对话 / 压测 / 实时指标）
python -m engine.server --model models/Qwen3-4B --device cuda --dtype bfloat16 \
    --num-pages 64 --page-size 256 --max-batch-size 8 --port 8081
# 需要 M1 基线时显式切回 naive + 关闭前缀缓存
python -m engine.server --model models/Qwen3-4B --device cuda --dtype bfloat16 \
    --schedule naive --prefix-cache off
# 分块前缀 attention 可选 padded（默认）或 split；诊断/调度实验同样支持 --prefix-attn
python -m engine.server --model models/Qwen3-4B --device cuda --dtype bfloat16 \
    --schedule fixed --chunk-cap 512 --prefix-attention split

# 网关指过来（一期 web/工作流界面照常可用）
ENGINE_URL=http://127.0.0.1:8081 go run ./server

# 压测
python -m experiment.M1.bench --num-requests 32 --concurrency 8 --prompt-lens 64,256,768 --max-tokens 64
```

Qwen3-4B BF16 在 16GB 卡（如 RTX 4080）上请使用默认 `--num-pages 64`（KV 约 2.25 GiB）；
`--num-pages 256` 的 KV 约 9 GiB，与 4B 权重叠加会超出 16GB。显存不足时可用
Qwen3-1.7B（通过 `--model` 指定本地目录）；Qwen3-8B BF16 权重约 15.2 GiB，不适合 16GB 卡。

一键环境 + 全量验收（HKU CS GPU Farm，Slurm）：

```bash
bash experiment/M0/bootstrap_gpu.sh                   # M0 环境与对齐
GPU_FARM_PASS=... "D:/Aconda/anaconda3/python.exe" tools/remote.py -s tools/farm_m1.sh
```

M1 验收标准：`pytest engine/tests` 全绿；`python -m experiment.M1.check_batch` 批量/逐条 argmax 全一致且页账归零；
`bench` 并发 8 相对并发 1 出现吞吐提升且在 SLO 内；取消后 `metrics.kv.free_pages` 回到总量。

## 路线图

- **M2** decode 预处理融合 Triton kernel（`--decode-preprocess original|fused`）+ paged attention 内核，脚本放入 `experiment/M2/`
- **M3** 单进程内 PD 分离调度（token 预算 + chunked prefill 混跑）+ 容量感知准入细化，脚本放入 `experiment/M3/`；调度器核心 fixed/adaptive 与页预留单测已落地，抢占重算与实验脚本待补
- **M4** vLLM / llama.cpp 双基线对照与投递材料，脚本放入 `experiment/M4/`
