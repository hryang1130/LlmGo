# 单卡自研推理引擎：Prefill/Decode 分离调度与 Decode 算子融合

> **历史方案，已归档于 2026-12-16。** 当前开发请看 [LlmGo 推理服务与调度](../01-llmgo-serving.md) 和 [FlashKernels 计算后端](../02-flashkernels.md)。下文保留当时的目标、路径和排期，旧命令只供追溯。

**开发目标**　基于自有仓库 [LlmGo](../../README.zh-CN.md) 二期改造：保留其 Go 网关、OpenAI 兼容接口、评测与实验对比基建，**用自研 Python 推理执行器替换 llama-server**，在一张 GPU 上服务 Qwen3。调度层在**单进程内**实现 Prefill/Decode 分离：分队列、token 预算、容量感知准入、取消与额度对账；算子层实现 Q/K 逐头 RMSNorm + RoPE + 分页 KV 写入的 Triton 融合 kernel。回答两个问题：混合负载下 PD 分离调度能把短请求的 ITL 尾延迟压多少；算子融合在减少 kernel 启动和中间张量读写后，能否穿透 attention 与 MLP 开销体现到整步耗时。主模型 Qwen3-0.6B（迭代快）与 Qwen3-1.7B（容量故事），BF16，主目标卡 RTX 4090 24 GB，4060 Ti 8 GB 作受限环境复测，结果分表报告。

**与 LlmGo 一期的关系**　一期完成了训练→SFT→GGUF 量化→llama.cpp 部署的全链路，推理后端是 llama-server。本期把后端换成自研执行器：模型从 HF 权重直接加载（不再走 GGUF），接口契约不变（OpenAI 兼容 + SSE），网关侧只改上游地址与取消语义。llama-server 同时保留为第二个对照基线（A 组之外记为 A′，测 llama.cpp 单请求与批处理数字）。一期的 `eval.py`、`compare.py`、`bench/` 实验 JSON 规范直接复用。

**为什么不是同卡双 vLLM 实例**　同卡拆 P/D 两份实例要付两份权重、两套 KV 池和 KV 交接开销，且交接链路是框架既有能力，自有代码只剩网关胶水。单进程内的 PD 分离是 chunked prefill 思想的推广：调度器自己决定每步喂多少 prefill token、放行哪些请求，保留全部调度收益，没有交接成本，且调度器和算子每一行都是自己的。vLLM 单实例只作为对照基线跑一次。

**第一个可验证的问题**　让几条短请求持续 decode，随后注入几条长输入。观察短请求的输出停顿发生在哪一段：等待长 prefill 占用 GPU、等待 KV 页分配，还是调度器不放行。PD 分离调度能改变新请求的放行时机和每步的 prefill token 预算，但已发射的 kernel 会继续执行——改善幅度需要与"本引擎朴素连续批"和"vLLM 单实例"两个基线实测对照。

## 1. 架构

```text
流式客户端 → Go 网关（LlmGo 现有，Gin）→ 准入控制（额度/队列）
                                            │
                                    调度器（每步决策）
                                      │           │
                                P 队列        D 运行集
                                      │           │
                               prefill step   decode step（融合 kernel）
                                      │           │
                                      └── 共享分页 KV 池 ──┘
              （自研 Python 执行器进程，OpenAI 兼容 + SSE，替换 llama-server）
```

执行器单进程、单 KV 池。Prefill 与 decode 在同一引擎内分队列调度，每步按 token 预算混合执行（或按策略严格分离），无跨进程 KV 传输。attention 使用 FlashAttention（flash-attn 库）——**唯一自写的 kernel 是 decode 预处理融合**，把算子工作量约束在可完成的范围。

| 模块 | 来源 | 负责的工作 | 最小接口或产物 |
|---|---|---|---|
| Go 网关 | **复用改造** LlmGo `server/` | OpenAI 兼容路由、SSE 转发、请求 ID、断连取消 | 上游指向自研执行器；取消语义透传；每请求一条最终记录 |
| 模型前向 | 新增 | 加载 HF Qwen3 权重，eager 前向，分页 KV 读写 | 与 HF 逐层 logits 对齐报告 |
| 分页 KV 管理 | 新增 | 页分配、引用计数、取消回收、可分配页数查询 | block manager，页数账目可对账 |
| 融合 kernel | 新增 | decode 预处理的 Q/K norm + RoPE + KV 写入 | `--decode-preprocess original|fused` 开关 |
| 调度器 | 新增 | P/D 分队列、token 预算、准入、取消、状态机 | 三种策略可切换：朴素连续批 / 固定在途+按页准入 / 自适应预算 |
| 执行器 HTTP 服务 | 新增 | Python 侧 OpenAI 兼容接口 + SSE，供网关代理 | 与 llama-server 接口契约对齐，网关无感知切换 |
| 压测与分析 | **复用改造** LlmGo `pipeline/eval.py`、`compare.py` | 固定种子轨迹回放、事件 JSONL、统计脚本 | TTFT/ITL/goodput 曲线与对照表，沿用 `out/experiments/*.json` 规范 |

## 2. 阶段一：最小可用引擎（M0–M1）

先求对，再求快。范围刻意收窄：只支持 Qwen3 dense、BF16、TP=1、单卡。

1. 记录驱动、GPU、PyTorch、Triton、flash-attn 版本与权重 revision。加载 Qwen3-0.6B，单请求 eager 前向，与 HF `transformers` 在相同 prompt、贪心解码下逐层对齐 logits：保存首 token、后续 32 个 token、逐步 logit 最大误差与首个分歧位置。
2. 实现分页 KV（默认 256-token 页）与 block manager：分配、引用计数、释放、碎片统计。覆盖 slot 跨页（255/256/257）、两个物理页交换、取消后页回收的单元测试。
3. 朴素连续批：每轮把运行集所有请求各推进一步，新请求到达即做完整 prefill 后加入。**M1 不做 CUDA Graph**：这一阶段的 decode 每步按页表从池里 gather、形状随 batch 与序列长度变化，graph 收益有限；等 M2 把 gather 换成 paged attention 内核后，再在固定 batch 桶上捕获（列为 M2 可选项）。prefill 与 decode 不在同一步混跑，这条"朴素"边界由 M3 的 token 预算 + chunked prefill 打破——消融时 C 组相对 B 组的增益才可归因。
4. 执行器在 `8081` 提供非流式 JSON 与 SSE（对齐 llama-server 契约），逐请求唯一 ID，断连触发取消；Go 网关上游从 llama-server 切到执行器（环境变量 `ENGINE_URL`，兼容旧 `LLAMA_SERVER_URL`），保留原有 OpenAI 兼容入口与工作流界面。**M1 完成标准：经 Go 网关流式可用，取消、重复完成事件、超时的回归用例通过，页账目可核对。** 落地文件：`engine/scheduler.py`（迭代级调度/准入/取消/指标）、`engine/server.py`（标准库 HTTP+SSE）、`experiment/M1/bench.py`（闭环压测）、`engine/batch.py`（请求状态机）、`engine/core.py`（内核窄接口，便于 FakeCore 单测）。

## 3. 阶段二：Decode 预处理融合 kernel（M2）

融合 Q/K 逐头 RMSNorm、RoPE 与分页 KV 写入，一步完成"投影结束至 Q/KV 就绪"。Qwen3-0.6B：16 Q heads、8 KV heads、head dim 128。

```python
fused_qk_rope_store(
    qkv, positions, q_weight, k_weight, cos_sin_cache,
    slot_mapping, k_cache, v_cache, q_out, eps,
)
```

| 输入或输出 | 约定 |
|---|---|
| `qkv` | BF16，`[B, (Hq + 2*Hkv)*D]`，来自同一次投影；行跨度取 tensor stride，Q/K/V 段起点 0、Hq×D、(Hq+Hkv)×D |
| `positions`、`slot_mapping` | 各 B 个整数；逻辑 RoPE 位置与物理槽分别传入，padding 行 slot 为 −1 |
| `k_cache`、`v_cache` | `[num_pages, page_size, Hkv, D]`，slot 整除得页号、取余得页内位置 |
| `q_out` | BF16，`[B, Hq, D]`；补齐行写零并跳过该行全部 KV 写入 |

**数值约定。** 逐头 FP32 求平方均值与 `rsqrt(mean(x²) + eps)`，归一化结果转回 BF16 乘权重；RoPE 转 FP32 做 `u*cos - v*sin` / `v*cos + u*sin` 后写回 BF16；V 直接复制。先按这些舍入边界复现，再单列"保留更多中间精度"的精度/性能实验。

**实现要点。** grid 取 `(token, q_or_k_head)`，每个 program 处理一个完整 head；每个 KV 头只由一个 program 写入，避免 GQA 下两个 Q 头重复写同一 KV 头；`slot == -1` 在设备端跳过，不允许主机读 slot 造成同步。Prefill、KV 未分配、形状不支持时回退原路径。eager 与 CUDA Graph 各自验证，复用 graph bucket 的持久缓冲。

**正确性验收。** 独立小型 PyTorch 参考显式写出逐头公式与物理页寻址，初始 cache 预填非零哨兵，每次执行后同时检查 Q、K、V 和**未写区域**。

| 场景 | 判定 |
|---|---|
| 数值：batch 1/4/16，全零/随机/放大输入，非单位权重，非零 RoPE 位置 | 无 NaN/Inf；V 按位相等；BF16 Q/K 起始门限 `rtol=0.02, atol=0.02`，记录最大绝对误差与相对 L2 |
| 分页写入：slot 跨页、交换物理页、相同逻辑位置落不同物理页 | 目标页与参考一致，其余缓存按位不变 |
| CUDA Graph：含补齐行的 bucket 捕获，重放更换 positions/slot/有效长度 | 补齐行对历史 KV 零写入，有效 Q 与 eager 对齐 |
| 模型集成：固定 token 逐步对齐 logits，贪心多步生成，覆盖跨页 | 逐步 logit 最大误差、top-1 一致率、首个分歧位置；写错页/重复写入必须修复 |

## 4. 阶段三：PD 分离调度与准入控制（M3）

调度器维护 `queued → reserved → prefilling → decoding → done`，每个事件带 `request_id`、`attempt_id` 和单调时钟。取消、超时、失败从任意活动状态进清理流程，多个异步协程只能结算同一次额度。

**每步调度决策。** D 运行集优先保证（已承诺的生成不能饿死）；P 队列按剩余 token 预算放行，预算即"本轮新增的 prefill token 上限"。三种可切换策略：朴素连续批（无分离，基线）、固定预算 + 按页准入、自适应预算。

| 时点 | 执行动作 | 释放条件 |
|---|---|---|
| 放行前 | 以 tokenizer 实际输入长度估算输入页数 `ceil(prompt_tokens / B)`，为输出跨页预留余量，记入待确认额度 | P 未开始时取消可立即撤销本地额度 |
| P 完成 | 转入 D 运行集，预计占用转已确认占用 | 对齐同一状态快照，避免重复扣页 |
| 结束或断连 | 归还额度，向执行器发取消，拒绝迟到的旧尝试事件 | 引擎确认或租约清理后结束，超时未确认记入待核对表 |

**自适应调节。** D 在滚动窗口内的输出间隔超过目标时下调 prefill 预算，连续数窗恢复后逐档提高；给最老的可容纳请求保留下一次放行机会；单个超容量请求在入口明确返回原因。每次阻塞记录触发源（显存/预算/队列上限），两条规则分别关闭做消融。

## 5. 性能实验

| 组别 | 配置 | 回答的问题 |
|---|---|---|
| A | vLLM 单实例（同版本、同模型、同卡、独立调参轨迹选 token 预算） | 生产框架在同硬件上的强基线 |
| A′ | LlmGo 一期 llama-server（同模型 GGUF BF16/F16，`-ngl 99`） | 一期部署链路的基线，体现二期提升 |
| B | 本引擎朴素连续批 | 自己的引擎底座差距多大 |
| C | B + PD 分离调度（固定预算+按页准入），随后加自适应预算 | 调度贡献多少 |
| D | C + 融合 kernel | 算子贡献多少 |
| E（扩展） | D 换静态校准 FP8 KV | 省 KV 后瓶颈是否迁移 |

统一模型、采样规则、物理卡、总显存预算、客户端轨迹与输出长度。三种轨迹：均匀负载、短请求稳定时注入长请求、长输出占满 D。输入 128–512（短）与 2K–4K（长），输出 128 token。校准与正式测量用不同种子，正式流量按计划到达。每配置至少独立回放三次。

**算子微基准。** 在相同输入、slot 序列与输出合同上测"投影结束至 Q/KV 就绪"完整区间，编译与预热在计时区外，同 stream events 批量计时，另做 Graph replay；矩阵为 original/fused × batch 1/4/16 × eager/graph，batch 3 验证补齐。Nsight Systems 独立采样一次区分 kernel 执行与空隙，计时组关闭 profiler。

**指标口径。** TTFT 从实际发送到首个有效 token；ITL 取相邻有效 token 到达差；TPOT 仅对输出 ≥2 token 的请求计算。按长短请求分别报 TTFT P95、ITL P99、完成率。goodput 为窗口内成功完成且满足预设 TTFT/TPOT 门限的请求数除以统一测量时长。证据保留客户端到达/发送/输出时间、调度器放行、P 完成、D 分配、结束原因与页数；画"对齐长请求到达时刻的逐 token 时间线"和"到达率—goodput 曲线"。

## 6. 里程碑与交付物

| 里程碑 | 完成标准 | 预估 |
|---|---|---|
| M0　前向对齐 | HF logits 对齐报告、分页 KV 单元测试、单请求流式 | 1 周 |
| M1　连续批与网关接入 | 朴素连续批（CUDA Graph 顺延至 M2）；Go 网关上游切换到自研执行器；取消/重复事件/超时回归通过，页账可对 | 1 周 |
| M2　融合 kernel | 数值/分页/Graph/集成四类验收通过，微基准矩阵首轮数据 | 1–2 周 |
| M3　PD 分离调度 | 三种策略可切换，同一轨迹复现真实容量或尾延迟瓶颈 | 1–2 周 |
| M4　对照与材料 | A/A′/B/C/D 组对照图、原始 JSONL、失败/退化案例、复现命令 | 1 周 |

全程约 5–7 周（业余）。任何里程碑超支时，砍 E 组和 1.7B，保 A–D 对照完整。

简历只填实测结论，建议句式（作为 LlmGo 项目的二期深化，也可独立成条）：

> 将 LlmGo 推理后端从 llama.cpp 替换为自研单卡执行器（PyTorch/Triton/CUDA Graph）：调度层实现单进程内 Prefill/Decode 分离与容量感知准入，算子层融合 Q/K RMSNorm + RoPE + 分页 KV 写入；混合负载下相比朴素连续批，短请求 ITL P99 从 [A] 到 [B]，长请求 TTFT P95 为 [C]，goodput [D] req/s；decode 预处理区间由 [E] 降至 [F] μs，整步 [G]→[H] ms；与 vLLM 单实例及 llama.cpp 基线对照 [差距及原因]。

## 附：本文档与 01/02 的关系

- 01（同卡 vLLM 双实例 PD）：vLLM 双实例方案废弃，其调度状态机、准入公式、goodput 口径并入本文档第 4、5 节；vLLM 仅保留为 A 组基线。
- 02（基于 llmgo-cuda 的算子融合）：kernel 接口、数值约定与验收矩阵并入本文档第 3 节；目标引擎从 llmgo-cuda 改为基于 LlmGo 的自研执行器（llmgo-cuda 非自有代码，仅作实现参考）。
