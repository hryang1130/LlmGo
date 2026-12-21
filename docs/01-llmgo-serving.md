# LlmGo 开发文档 · 单卡推理服务与混合负载调度

**项目一 · 服务与调度**　｜　2026-12-16　｜　代码基线 `LlmGo@e425a45`　｜　[项目二 · FlashKernels](02-flashkernels.md)

短对话正在逐字输出时，几条长文档请求同时到达。这个项目要测清楚，给每轮 Prefill 设置预算，能减少多少输出停顿，长请求为此要多等多久。在多轮编程助手场景下，再测复用相同代码前缀能节省多少计算和显存。

**第一项交付**是用同一条请求轨迹和同一个 Torch 后端，对比整段 Prefill 与分块 Prefill。先保存两组可复现的数据，再接入新的计算后端。单张 GPU、单个 Python 执行器、一份权重、一个 KV 池就能完成这组实验。

[当前怎么跑](#run) · [开发顺序](#plan) · [调度与页管理](#scheduler) · [多轮缓存](#prefix) · [后端接入](#backend) · [压测与验收](#bench)

## 1. 当前代码能做什么

| 入口 | 已有能力 | 下一个改动 |
|---|---|---|
| [Go 网关](../server/main.go) 与 [Python HTTP 服务](../engine/server.py) | 流式聊天、执行器纯文本补全、断连取消、健康检查 | 网关按原请求路径转发，贯通请求 ID，区分首帧与首个有效输出 |
| [Scheduler](../engine/scheduler.py) 与 [Request](../engine/batch.py) | 每轮接纳整段 Prefill，或批量推进 Decode，支持基础准入与取消 | 记录分块游标、预留页和执行计划，把所有状态变更收回调度线程 |
| [ModelCore](../engine/core.py) 与 [Qwen3Attention](../engine/models/qwen3.py) | HF 权重、独立 Q/K/V 投影、单序列整段 Prefill、批量 Decode | 增加带历史前缀的 Prefill，抽出逐层 Decode 后端 |
| [KVCache](../engine/cache.py) | 页分配、引用计数、slot 写入、按页 gather | 区分活跃、可淘汰、空闲页，支持完整前缀页共享 |
| [压测器](../experiment/M1/bench.py) | 固定并发闭环请求、SSE、JSONL 汇总 | 新增开环回放，校正计时和 token 计数 |

当前 M1 的 [CPU 测试](../engine/tests/) 已在本工作区通过 19 项，覆盖小模型批量前向、页表、调度与取消。运行环境为 Python 3.12、PyTorch 2.8.0 CPU。本文后续里程碑均为待开发项，未给出 GPU 性能结论。

<a id="run"></a>
## 2. 复现 M1

以下命令从 `LlmGo/` 根目录执行，使用 Bash。CPU 测试需要 PyTorch、pytest。GPU 运行还需与驱动匹配的 CUDA 版 PyTorch、Transformers、safetensors，以及本地 HF 模型目录。先检查目录下的 `config.json`、tokenizer 与权重分片。用实际下载的模型 revision 建立实验记录。

```bash
# 无需权重，先做 CPU 回归
python -m pytest engine/tests -q

# 有 CUDA 和本地权重时，直接启动执行器
python -m engine.server --model models/Qwen3-0.6B \
  --device cuda --dtype bfloat16 --host 127.0.0.1 --port 8081 \
  --page-size 256 --num-pages 64 --max-model-len 4096 --max-batch-size 8
```

另开终端，先测执行器端口 8081。看到流式内容、结束原因和 `[DONE]` 后，再跑小规模闭环测试。

```bash
curl -fsS http://127.0.0.1:8081/healthz
curl -N -sS http://127.0.0.1:8081/v1/completions \
  -H 'Content-Type: application/json' \
  -d '{"prompt":"Explain a KV cache in one sentence.","temperature":0,"max_tokens":32,"stream":true}'
python -m experiment.M1.bench --host 127.0.0.1 --port 8081 --num-requests 16 \
  --concurrency 4 --prompt-lens 64,256,768 --max-tokens 32
curl -fsS http://127.0.0.1:8081/metrics
```

网关的 `go.mod` 在 `server/` 下。单独启动网关后，用 `8080/v1/chat/completions` 验证聊天链路。

```bash
cd server
ENGINE_URL=http://127.0.0.1:8081 go run .
```

**复现边界**　当前网关把两个补全路由都发往上游聊天路径。修复前，纯文本压测直连 8081。当前压测器把第一条可解析 SSE 数据当首 token，还用非空文本帧计数。闭环结果只用于检查服务通断，正式实验按第 7 节重测。

<a id="plan"></a>
## 3. 开发顺序与交付物

| 阶段 | 先做哪件事 | 通过条件 |
|---|---|---|
| M1.5　固定实验基线 | 保存实际 token 长度与到达时刻，修复空帧计时、网关路径与终态判断 | 同一轨迹可重放，空首帧、合帧、半途断流、超时均有测试，生成一份 M1 原始报告 |
| M2　可插拔后端 | 在 Attention 层提取 Torch 参考实现，保留 `EngineCoreProtocol` | 没安装 FlashKernels 仍可启动。重构前后用同一组 token 逐步对齐，验证一层只写一次 KV |
| M3　混合调度 | 先做跨块等价性，再做固定预算、页准入、自适应控制和抢占重算 | 通过第 4 节边界用例，画出长请求注入前后的逐 token 时间线 |
| M4　多轮缓存 | 完整页哈希、引用、淘汰、复用成本调度 | 冷缓存、热缓存、无共享三种输入均与禁用缓存的结果对齐，跨会话隔离通过 |
| M5　后端联调 | 接入项目二 K2 的 BF16 路径，再接 K4 Graph 和 K5 FP8 | 报告中能独立回答调度、后端、Graph、量化各贡献多少 |

M2 完成后，M3、M4 可以继续用 Torch 开发。FlashKernels 只需消费固定张量样例，两个项目互不阻塞。建议按单人业余 **8–12 周**估算整体工作量，前 2 周完成 M1.5、M2 与 K0，接下来 4–6 周交替实现 M3、M4 和 K1–K3，余下时间做 K4、K5 与 M5。时间紧时先保留 BF16 的两组独立对照，推迟成本调度、动态量化和第二个模型。

<a id="scheduler"></a>
## 4. 单卡混合调度

```text
Go 网关 → HTTP 线程 → 提交 / 取消事件 → 调度线程
                                         ├─ Decode 运行集 → 批量生成一步
                                         └─ Prefill 队列 → 用剩余预算处理输入块
                                                  ↓
                                  ModelCore · 同一模型与分页 KV 池
```

这里的 P/D 指同一执行器内 Prefill 和 Decode 分队列、分时执行。第一版允许一轮中先发一个 Decode batch，再顺序发若干 Prefill chunk。日志分别记录两段耗时。跨卡 KV 传输、两个独立实例和单次混合前向均不在首版范围。

### 4.1 一次请求如何推进

- HTTP 线程只入队。调度线程独占请求状态、页表和采样。事件键为 `(request_id, attempt_id)`，终态只能结算一次，迟到事件丢弃并计数。
- 状态沿 `WAITING → PREFILLING → RUNNING → FINISHED` 推进，任一活动状态都可进入 `ABORTED`。抢占时转 `RECOMPUTING`，保留已发出的 token，重建后回到 `RUNNING`。
- `prefill_cursor` 表示已经进入 KV 的输入长度，包含复用的完整页。`seq.num_tokens` 表示已写 KV 的总长度。刚采样发出的 token 在下一次前向才写入，等待写入的 `next_token` 不能重复追加。
- 每次 forward 只由引擎分配一次 slot，所有层共用。先保留写前游标，成功后提交进度。异常时释放本次新页，部分写入的尾页不得发布到前缀索引。等待 GPU 使用结束后才能复用释放的物理页。

### 4.2 分块 Prefill 的正确性

给 `ModelCore` 增加 `prefill_chunk(seq, ids, past, is_last)`。设本块长度为 `T`，写前历史长度为 `past`。每层只投影新块，RoPE 使用 `past + arange(T)`。本块第 `i` 个 Query 能读取历史 KV 与当前块中 `key_pos <= past + i` 的内容。可以先按页取历史再拼当前 K/V，但不要把已写入的当前块又拼一遍。

| 4096 token 输入，块长 512 | Query 长度 | 可读 KV 总长 | 逻辑位置 | 采样 |
|---|---:|---:|---|---|
| 第 1 块 | 512 | 512 | 0–511 | 否 |
| 第 3 块 | 512 | 1536 | 1024–1535 | 否 |
| 第 8 块 | 512 | 4096 | 3584–4095 | 只采样末位置一次 |

Torch 参考路径使用显式布尔可见性掩码并关闭 `is_causal`。对于非方阵，[PyTorch SDPA](https://docs.pytorch.org/docs/stable/generated/torch.nn.functional.scaled_dot_product_attention) 的默认因果掩码按左上角对齐，直接套用会遮住历史。测试长度选 `1、255、256、257、513`，块长选 `1、127、256、512`。逐层比较有效 KV、末位置 logits 和后续 16 步固定输入的输出。另测中途取消、跨页和前缀命中后的首块。

### 4.3 每轮预算与公平性

```text
1. 排空取消与超时事件，回收已安全释放的页。
2. 为活跃 Decode 预留本轮跨页增长，每条推进 1 个 token。
3. P_budget = min(P_cap, max(0, step_cap - 本轮 Decode token 数))。
4. 在可容纳请求中先选超时等待者，再按当前策略选取其余请求。
5. 每次消费 min(剩余输入, P_budget, chunk_cap)，记录游标与阻塞原因。
6. 结算本轮页数与耗时。下一轮再使用控制器更新的 P_cap。
```

初始候选参数为 `step_cap=2048`、`chunk_cap=512`、`P_cap=512`，Decode 每轮最多为 `max_batch_size`。配置校验要求 `step_cap >= max_batch_size + P_min`。完整的运行集占满所有序列位时，先等出空位，不能单靠提升 token 预算解决。超时等待者优先拿下一个可用位。记录最久等待、跳过次数及无法放行的原因。

| 策略 | 控制规则 |
|---|---|
| 整段基线 | 保留 M1 行为，独立记录其准入规则 |
| 固定预算 | 对 128、256、512、1024、2048 在校准轨迹上选优，冻结后再评测 |
| 自适应预算 | 每 500 ms 统计活跃短请求的引擎侧 ITL P95，至少 32 个间隔。超过目标时预算减半，连续 3 窗低于目标的 80% 时加 128，其余保持。裁剪到 128–2048，样本不足不累积恢复窗口 |
| 防饥饿 | 可放行请求等待超过 2 秒时，下一轮先分给最老者最多 128 个 token，计入同一预算。没有 Decode 时可用满剩余步预算 |

这些数值用于启动实验。另记正在生成但尚未吐出下一 token 的最长停顿，避免控制器因没有新样本而忽略长时间阻塞。对比时同时观察长请求 TTFT、短请求 ITL 和排队长度，避免只改善其中一项。

### 4.4 显存准入与抢占

令 `P` 为每页 token 数，`n` 为已写 token 数，`a` 为当前持有页数。继续写 `t` 个 token 还需 `max(0, ceil((n+t)/P) - a)` 页。对分块中的请求先计算剩余输入，避免重复预留整条 prompt。

- **首次准入**先锁住命中的前缀，再对剩余输入保留完整页额度。令 `available = free + evictable - reserved_unallocated - decode_growth`。预留只计尚未分配的页，实际分配时同步冲销。`decode_growth` 按运行集下一步确实跨页的条数计算。先驱逐无活跃引用的缓存页，再分配。
- **账目不变量**为 `free + evictable + pinned = total`。物理页按页号去重。共享页可能有多个请求引用，计入 pinned 一次。逻辑预留单独记录。没有缓存时，全部请求结束后 free 应恢复到 total。开启缓存时，清空索引后再做同样断言。
- **空间不足**时，超出模型长度或单请求物理上限的请求在入口拒绝。可恢复的不足先暂停新准入，必要时抢占可释放私有页且重算成本低的请求。保留 prompt 与已输出 token，恢复时重放到最后一个待写 token 之前，禁止重新推送旧输出。对单请求限制重试次数，无法推进时明确终止并记录原因。
- **最小故障测试**用 3 页小池制造两条序列同轮跨页、取消后立即复用、重复取消、重算中断、旧尝试迟到。检查无负引用、无重复输出、最终无泄漏。单独报告抢占次数、重算 token 和失败率。

<a id="prefix"></a>
## 5. 多轮 Agent 的前缀复用

用版本固定的代码片段和工具返回值构造四轮会话。依次提交仓库上下文、搜索结果、文件内容、测试输出。每次工具等待期间释放请求持有的引用，保留可淘汰缓存。客户端携带完整历史重新提交，服务端以实际 token 序列判定复用。

1. 仅发布所有层都完成的整页。键包含模型与 tokenizer 版本、缓存格式与 scale 版本、隔离域、父页摘要和本页 token IDs。按前缀顺序匹配，哈希命中后核对内容。参考 [vLLM 前缀缓存设计](https://docs.vllm.ai/en/latest/design/prefix_caching/)。
2. 共享整页只读，尾页私有。只缓存 KV 时要留至少一个输入 token 计算首个 logits。允许复用的页数上限为 `floor((prompt_len-1)/P)`。例如输入 512、页长 256，即使两页全命中也只复用第一页。
3. 默认 LRU，逐出活跃引用为零的缓存页。缓存索引持有的引用与请求引用分开记。驱逐时先移除索引再释放，重用页号时递增版本，旧引用不得访问新内容。
4. 对照 FIFO 与 LRU，再尝试按 `历史命中次数 × 估计节省的 Prefill 时间 / 占用字节` 排序淘汰。调度层独立比较 FIFO 与按剩余输入短者优先，两者使用相同的最长等待保护。每次实验只改变一条规则。

评测同时包含完全无共享、共同系统提示、四轮会话和前缀中途修改。分别报告冷启动与预热数据，记录复用 token 占输入 token 的比例、实际重算量、缓存驻留页和 TTFT。跨隔离域同文本必须零命中，共享请求中途取消不得改变其他请求结果。

<a id="backend"></a>
## 6. 接入第二个项目

**唯一接入点**在 `Qwen3Attention.forward` 的 Q/K/V 投影之后、输出投影之前。调度器继续调用 `ModelCore`。在 `engine/backends/` 规划 `base.py`、`torch_backend.py`、`flashinfer_backend.py`、`flashkernels_backend.py`。默认安装只依赖 Torch 路径，其他实现按配置延迟导入。

| 调用位置 | LlmGo 负责 | FlashKernels 负责 |
|---|---|---|
| 启动 | 选定后端、精度、页大小，分配全层 KV 和工作区，检查能力 | 暴露支持的 dtype、形状、布局和工作区需求 |
| Prefill | 算绝对位置和因果 attention，提供旋转后的 K 与原 V | `store_prefill` 按相同格式写当前块，FP8 时使用约定的 scale |
| Decode | 构建一次页表、槽号与有效长度，每层传入三份独立投影 | `prepare_qkv` 写 Q 和当前 KV，`decode_attention` 读取完整有效 KV |
| 结束 | 采样、SSE、取消、缓存发布与物理页回收 | 只操作传入张量，不能推进游标、分配页或释放页 |

形状、类型、补齐和 FP8 语义以 [FlashKernels 接口 v1](02-flashkernels.md#contract) 为准。首个联调样例用 `B=2, P=256, seq_lens=[257,3], slots=[256,514]`，详见对方文档。两边用同一份固定 seed 样例检查页映射。

**计划中的开关**为 `--backend torch|flashinfer|flashkernels`、`--kv-cache-dtype bf16|fp8_e4m3fn`、`--schedule naive|fixed|adaptive`、`--prefix-cache off|lru|fifo|cost`、`--cuda-graph off|decode`。M1 尚不识别这些参数。指定后端不可用时在启动阶段明确失败。只有显式开启回退才允许更换路径，日志记录请求值与生效值。已写 FP8 的池不能在请求中途切到 BF16 读取逻辑。

**Graph 归属**由 LlmGo 管理模型级捕获、持久输入和 batch 桶。对相同 bucket 重放时只更新输入张量内容。页分配、计划选择与采样留在捕获外，禁止把现有 `bool(valid.any())`、`int(seq_lens.max())` 或动态布尔索引带入捕获区。先通过 [K4 补齐回放测试](02-flashkernels.md#graph)，再测模型级 Graph。

<a id="bench"></a>
## 7. 正式压测与结论

### 7.1 先保存轨迹，再运行服务

正式回放用单调时钟按绝对计划时间发出请求，不等待上一条结束。记录客户端实际发送延迟。校准与正式测试分开选种子。每份轨迹保存模型和 tokenizer revision、输入文本或可复现的 token 文件、对话模板、每条请求的实际长度、目标输出上限及缓存隔离域。示例为计划新增的 `trace.jsonl` 记录，时间单位为毫秒。

```json
{"id":"r17","at_ms":1500,"session":"s3","turn":2,"prompt_ref":"prompts/r17.json","input_tokens":2048,"max_tokens":128,"class":"long"}
```

| 场景 | 初始设置 | 观察重点 |
|---|---|---|
| 混合稳态 | 80% 短输入 128–512，20% 长输入 2048–3968，输出上限 128 | 提高到达率，找排队开始持续增长的区间 |
| 突发干扰 | 复用固定时间线，短请求稳定输出后在预设时间插入 2–4 条长请求 | 以注入时刻对齐短请求的逐 token 停顿 |
| 容量压力 | 缩小 KV 页池，增加输出长度，保持输入与输出之和不超模型上限 | 抢占、重算、拒绝和跨页峰值 |
| 多轮会话 | 4 轮，重放相同工具返回内容和等待间隔 | 命中收益、缓存污染与其他会话的等待 |

初版 `max_model_len=4096`，所以输出 128 时长输入最多 3968。逐请求记录计划到达、实际发送、首个非空内容、末个内容、结束时间、实际 token 数与结束原因。引擎独立记录每个 token 的生成时刻、各轮预算、输入块、页数、缓存命中与抢占。用请求 ID 关联，两台机器的单调时钟不能直接相减。

### 7.2 统计口径

- **TTFT** 从实际发送到收到首个有效内容。跳过角色帧、空帧和终止帧。另报计划到发送的延迟，排查压测器排队。
- **ITL** 取逐 token 时间差，按短、长请求分别汇总 P99。引擎内部与客户端观测分表。只有 SSE 帧且无法还原逐 token 时刻时，标为帧间隔。不要把帧数当 token 数。
- **TPOT** 对实际输出 `N >= 2` 的请求计算 `(末个输出时间 - 首个输出时间)/(N-1)`。以尾帧 usage 或引擎记录取 N。缺计数和单 token 请求单列，不能自动判为达标。合帧时需注明客户端近似值，同时报告引擎侧结果。
- **Goodput** 为完整成功且同时满足预设 TTFT、TPOT 门限的请求数，除以从首个计划到达到测量窗口结束或最后一条终态中较晚者的秒数。实验前固定门限、超时与排空上限。拒绝、异常、超时、缺尾帧、未排空都计入总请求，不计入达标数。主动取消的故障注入单独统计。保留旧版 TTFT + ITL 指标时必须另起字段。
- **统计用例** 给定 10 秒窗口且无额外排空，5 条请求中 2 条达标、1 条超时、1 条超出 TPOT、1 条拒绝，结果应为 0.2 req/s。首个 SSE 空帧在 5 ms、首个内容在 80 ms 时，TTFT 必须为 80 ms。

### 7.3 每组对比只改变一个变量

| 组别 | 对照设计 | 应交付的证据 |
|---|---|---|
| S0 → S1 | Torch、BF16、无前缀复用。整段改为固定预算分块，保持准入一致 | 突发时序图、短请求 ITL P99 与长请求 TTFT P95 |
| S1 → S2 | 固定分块下单独打开按页预留和抢占，再逐项拆开 | 页占用曲线、重算与失败原因 |
| S2 → S3 | 仅切换为自适应预算，另关掉防饥饿做消融 | 预算变化、振荡、最长等待、达标吞吐 |
| S3 → S4 | 固定调度并打开前缀缓存，再比较淘汰策略 | 冷热对照、无共享退化、复用比例 |
| S4 → S5 | 固定调度与页表策略，分别接 Torch、FlashInfer、FlashKernels | 逐步 logits、Decode 整步耗时、吞吐和生效后端 |
| 外部基线 | 单实例 vLLM 用独立轨迹调参，沿用相同硬件、模型与服务预算。可加 llama.cpp 同权重转换版 | 整体差距独立呈现，记录后端差异、实际输出长度和是否经过网关 |

每配置至少独立回放 3 次，保存每轮原始数据、样本数、中位数及范围。主表统一 GPU、模型与 tokenizer revision、采样、服务路径和显存预算。不同 GPU 分表。若只有客户端帧信息，跨框架只比较共同可观测指标。Graph 和 FP8 按 [项目二实验矩阵](02-flashkernels.md#experiments) 单列。

## 8. 交付检查

- [ ] 在 `out/experiments/<run_id>/` 保存 `manifest.json`、`trace.jsonl`、`requests.jsonl`、`steps.jsonl`、`summary.json` 和复现命令。清单记录两个仓库提交、依赖、GPU、内存、配置与种子。
- [ ] 一张突发时序图、一张到达率与 goodput 曲线、一张缓存命中与实际重算量表。附至少一个收益变小或退化的场景。
- [ ] 完成重放、取消、页泄漏和固定 token 数值回归。验收时展示禁用 FlashKernels 也能运行的版本。
- [ ] 简历只填实测数据。示例为“在单卡 [GPU] 自研 Qwen3 推理服务，实现分块 Prefill 与容量准入。在 [负载]、相同 [后端] 下，相比 [基线]，短请求 ITL P99 从 [A] 变为 [B]，长请求 TTFT P95 为 [C]，达标吞吐为 [D] req/s。”
