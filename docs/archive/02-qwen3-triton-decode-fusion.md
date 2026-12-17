# Qwen3 Decode 的 Triton 算子融合

> **历史方案，已归档于 2026-12-16。** 当前开发请看 [LlmGo 推理服务与调度](../01-llmgo-serving.md) 和 [FlashKernels 计算后端](../02-flashkernels.md)。下文保留当时的目标、路径和排期，旧命令只供追溯。

**开发目标**　在工作区现有 LlmGo CUDA 引擎中，把 Qwen3 单步 Decode 的 Q/K 逐头 RMSNorm、RoPE 和分页 KV 写入分两步融合。验证减少 kernel 启动和中间张量读写后，哪些 batch 获益，以及收益能否穿透 attention、MLP 和采样开销，体现到整模型每步耗时上。

**起始配置**　主模型用 Qwen3-0.6B、BF16、TP=1，每个请求每步输入一个 token，16 个 Q heads、8 个 KV heads、head dim 128。按现有项目面向的 RTX 4060 Ti 8 GB 设计，可在单张 4090 复测。不同 GPU 的结果分表报告。已有引擎实现了分页 Decode Attention；本项目开发的是 attention 之前的预处理和缓存写入。[现有项目说明与安装步骤](../../llmgo-cuda_unused/README.md) · [Qwen3-0.6B 配置](https://huggingface.co/Qwen/Qwen3-0.6B/blob/main/config.json)

## 1. 第一天先复现原路径

按仓库 README 建立 Linux 或 WSL2 环境并下载模型，保存源码版本、权重 revision、驱动、PyTorch、Triton、FlashAttention、GPU 和可用显存。以下是在工作区已有的命令，从 `llmgo-cuda/` 执行。所有新增模式均属于后续开发接口。

```bash
python -m pytest -q tests
python example.py --model models/Qwen3-0.6B --eager
python bench.py --model models/Qwen3-0.6B --decode-backend flash \
  --batch-size 4 --prompt-tokens 512 --output-tokens 128 --runs 5 \
  --report out/experiments/flash-original-graph.json
```

先抓一段完成编译和预热后的 Decode 时间线，标出 QKV 投影、两次 RMSNorm、RoPE、KV 写入及 attention。记录目标区间在一个 Decode step 中的耗时占比 f。若加速仅作用于该区间，则整步可获得的理想加速上界约为 `1 / (1 - f)`（串行、其余耗时固定的估算）。这能帮助解释算子加快但整模型变化很小的结果。

| 现有入口 | 当前行为 | 计划改动 |
|---|---|---|
| [Qwen3Attention.forward](../../llmgo-cuda_unused/llmgo_cuda/models/qwen3.py) | QKV 投影 → split/view → 独立 Q/K norm → rotary → attention → 输出投影 | 在投影后选择原版、部分融合或完整融合路径 |
| [RMSNorm](../../llmgo-cuda_unused/llmgo_cuda/layers/layernorm.py) 与 [RotaryEmbedding](../../llmgo-cuda_unused/llmgo_cuda/layers/rotary_embedding.py) | 原版已有 `torch.compile`；现有 RoPE 对 head 的前半和后半配对 | 作为语义和性能基线，直接读取同一权重与 cos/sin 表 |
| [Attention.forward](../../llmgo-cuda_unused/llmgo_cuda/layers/attention.py) | 用 slot 写入 K/V，再调用 flash 或 Triton paged decode | 抽出“从已更新的 cache 执行 Decode”的公共入口；每条路径恰好写入一次 |
| [ModelRunner](../../llmgo-cuda_unused/llmgo_cuda/engine/model_runner.py) 与 [Config](../../llmgo-cuda_unused/llmgo_cuda/config.py) | 分配缓存、构建 slot、捕获与重放 CUDA Graph；已有 `decode_backend` | 新增独立的预处理模式，模型构建时传递并在 capture 前固定 |
| [bench.py](../../llmgo-cuda_unused/bench.py) 与 [compare.py](../../llmgo-cuda_unused/compare.py) | 已有整批、Decode 吞吐和实验 JSON 对比 | 增加预处理模式、step 时间分布、编译状态和可区分的实验标签 |

## 2. 接口与数值约定

拟在 `llmgo_cuda/layers/` 增加融合实现。以一层为单位，完整融合提供下列调用形态。调用方准备输出缓冲，原地写入两个缓存。部分融合的输出为旋转后的 Q/K 以及原始 V 视图，继续走已有写入路径。

```python
fused_qk_rope_store(
    qkv, positions, q_weight, k_weight, cos_sin_cache,
    slot_mapping, k_cache, v_cache, q_out, eps,
)
```

| 输入或输出 | 约定 |
|---|---|
| `qkv` | BF16，形状 `[B, (Hq + 2*Hkv)*D]`；来自同一次投影。行跨度取 tensor stride，头内元素连续，Q/K/V 各段起点分别为 0、Hq×D、(Hq+Hkv)×D |
| `positions`、`slot_mapping` | 各 B 个整数；前者选择 RoPE 位置，后者标识缓存的物理 token 槽。padding 行的 slot 为 −1。逻辑位置与物理槽分别传入 |
| `q_weight`、`k_weight`、`eps` | 两个逐维权重向量长度均为 D，分别应用于所有 Q 头和 K 头；eps 读取对应模型配置 |
| `cos_sin_cache` | 复用模型表 `[max_position, 1, D]`，前后两半分别为 cos 和 sin，运算前按原路径提升精度 |
| `k_cache`、`v_cache` | 层内缓存形状为 `[num_pages, page_size, Hkv, D]`。slot 除以 page_size 得物理页号，余数为页内 token 位置；遵守原布局和 stride |
| `q_out` | BF16，形状 `[B, Hq, D]`。有效行写入旋转后的 Q；补齐行写零，跳过该行全部 KV 写入 |

**保留舍入位置。** 对每个头以 FP32 求平方均值和 `rsqrt(mean(x²) + eps)`。现有 RMSNorm 将归一化结果转回输入 dtype，再乘对应权重，输出为 BF16。RoPE 把该结果转 FP32，拆成前半 u 和后半 v，计算 `u*cos - v*sin` 与 `v*cos + u*sin`，最后写回 BF16。先按这些边界复现实际基线，逐层检查编译后输出；之后若要保留更多中间精度，单列精度与性能实验。V 直接复制原始投影结果。

## 3. 按三种执行路径开发

1. **Original。** 固定 attention 后端为 `flash`，保留项目已有 compile 行为，保存原始基线。建议新选项为 `--decode-preprocess original|norm-rope|norm-rope-store`，默认 original。现有 `--decode-backend` 继续选择真正执行 attention 的后端。
2. **Norm + RoPE。** 第一版 Triton grid 可用 `(token, q_or_k_head)`，每个 program 处理一个完整 head，进行归约、加权、半头旋转，写 Q/K 输出。V 采用原视图。先验证单层再接入整模型；这一版隔离合并两次 norm 与 RoPE 的收益。
3. **Norm + RoPE + KV store。** Q 头负责写 `q_out`。每个 KV 头只由一个 program 负责，把旋转后的 K 和原 V 写到 slot 指定的位置，确保 GQA 的两个 Q 头不会重复写同一个 KV 头。对同一批同时有效的请求，写入目标 slot 必须互异；block manager 负责共享只读页的生命周期。仅收集当前 token 的 K/V，不序列化历史页。最后直接调用共用的 Decode attention 入口。

**回退条件。** 在 Prefill、模型预热尚未分配 KV、输入 dtype/layout/head 形状不支持或相应模型没有 Q/K norm 时，沿用原路径。设备端处理 `slot == -1`，避免主机读取 slot 导致同步。先复用已有 buffer、stream 和 graph bucket；若增加持久缓冲，按 bucket 在 capture 前准备。普通 Eager 和 CUDA Graph 各自验证。已有 Flash/Triton 两个 attention 后端都应能读取本步更新后的缓存，正式加速比固定其中一个后端。

## 4. 正确性验收

开发时使用两个参考。独立的小型 PyTorch 参考显式写出逐头公式、BF16 舍入和物理页寻址；仓库原版用于集成对照。为每种模式克隆相同的初始 cache，预填非零哨兵。每次执行后同时检查 Q、K、V 和未写区域。

| 场景 | 具体用例 | 判定 |
|---|---|---|
| 数值与布局 | batch 1/4/16，全零、随机和放大输入，非单位 norm 权重，真实 QKV 行 stride，非零 RoPE 位置 | 无 NaN/Inf；V 按位相等。对 BF16 Q/K，起始门限 `rtol=0.02, atol=0.02`，同时记录最大绝对误差和相对 L2；超限定位到具体层与舍入步骤 |
| 分页写入 | 使用仓库默认 256-token 页，覆盖 slot 255、256、257，交换两个物理页顺序，相同逻辑位置落在不同物理页 | 目标页元素与参考一致；其余缓存按位不变；覆盖旧槽后的再次读取正确 |
| CUDA Graph | 用含补齐行的 bucket 捕获，重放时更换 positions、slot 和有效长度；第二次把原有效行改成 −1 | 补齐行对历史 KV 零写入；有效 Q 与 eager 对齐；重放一直使用本次的输入和页映射 |
| 模型集成 | 相同 prompt 和固定后续 token 按步对齐 logits，另跑贪心多步生成；覆盖 token 跨页与两个 attention 后端 | 保存逐步 logit 最大误差、top-1 一致率和首个分歧。出现分歧时比较前两名间隔并追踪第一处偏差；写错页、重复写入或未解释的系统性偏差必须修复 |

小型参考的门限是首轮测试设置。记录固定测试集和原始误差分布，门限变更需要可复现的误差解释。已有 [分页 Decode 测试](../../llmgo-cuda_unused/tests/test_paged_decode.py) 可借用页表与 Graph 回放样例；为新增算子补上 slot 写入与 untouched-cache 断言。

## 5. 公平计时与验收材料

**算子微基准。** 在相同 BF16 输入、slot 序列、布局和输出合同上，测“投影结束至 Q/KV 就绪”的完整区间。Original 和部分融合都包含其独立 KV 写入，完整融合含直接写入。编译、预热、分配输入和重置数据放在计时区间外。用同一 CUDA stream 的 events 批量计时，另做 Graph replay；报告每次调用的中位耗时、波动和 kernel 数，标明是否重用热 cache。小算子会受 CPU 发射影响，用 Nsight Systems 一次独立采样区分 kernel 执行时间与空隙。

| 维度 | 首轮范围 |
|---|---|
| 微基准主矩阵 | 三种路径 × batch 1/4/16 × eager/graph。另加 batch 3 验证补齐，batch 8 作为调优留出形状 |
| 模型测量 | 固定 FlashAttention、模型版本、seed、KV 页预算和 128 个输出 token；输入 256 与 1024，batch 1 和 4 起步，显存允许再扩至 16 |
| 统计 | 去掉编译与首轮热身，每配置至少 5 个独立测量窗口；同一输入交替跑各模式。报告单段 μs、整步 P50/P95 ms、Decode token/s、整批耗时和峰值显存 |
| 解释 | 根据实测列出减少的 kernel 数、消失的临时 K 张量、投入的额外寄存器或缓冲。若标注带宽，区分按逻辑字节数估算的有效带宽与 profiler 的实测设备流量 |

当前 `bench.py` 提供整批统计，采样温度为 0.6。正确性用独立的贪心/固定 token 驱动；为逐步耗时另加测量字段，注明 wall time 含主机调度或只覆盖 GPU 区间。正式比较时清理明显的显存容量差异；某形状装不下就记录 OOM 和可运行范围。使用不同实验标签生成 JSON，使 [对比脚本](../../llmgo-cuda_unused/compare.py) 能识别每种模式。

| 里程碑 | 交付物 |
|---|---|
| M0　建立基线 | 安装记录、目标 GPU 的一次原版运行、原路径各段时间线 |
| M1　实现部分融合 | 单层数值参考、Norm + RoPE kernel、首轮微基准 |
| M2　接入分页 KV 写入 | 全融合模式、引擎开关、页边界与 Graph 重放测试、固定 token 的模型一致性报告 |
| M3　解释整模型结果 | 一条复现命令、各模式原始 JSON、算子与整步两张对照表、至少一个收益变小的形状及原因 |

简历可写为“在 Qwen3-0.6B Decode 路径实现 Q/K RMSNorm、RoPE 和分页 KV 写入融合；在 [GPU、batch、执行模式] 下，目标区间由 [A] 降至 [B] μs，整步由 [C] 变为 [D] ms，通过跨页与 Graph 重放校验”。数值填本项目实测；比较对象写明为原仓库的编译路径。生产框架已有相关融合，可对照其支持条件与性能边界。[vLLM 融合设计](https://docs.vllm.ai/en/stable/design/fusions/)
