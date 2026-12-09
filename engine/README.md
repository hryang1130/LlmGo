# LlmGo Engine（二期）：自研单卡推理执行器

替换一期 llama-server 的自研推理后端。设计文档：[`../../docs/03-single-gpu-fused-pd-engine.md`](../../docs/03-single-gpu-fused-pd-engine.md)。

## 当前进度：M0 完成（2026-12-09，RTX 4090）

| 模块 | 文件 | 状态 |
|---|---|---|
| 分页 KV 池 / BlockManager | `cache.py` | ✅ 引用计数、跨页 slot、补齐行跳过 |
| RMSNorm / RoPE / SDPA | `layers.py` | ✅ 数值约定与 HF 一致 |
| Qwen3 前向（加载 HF 权重） | `models/qwen3.py` | ✅ 逐头 QK-Norm + RoPE + 分页写入 |
| 单请求生成入口 | `llm.py` | ✅ 贪心流式 + 每步 logits 钩子 |
| 单元测试 | `tests/` | ✅ 9 passed |
| HF logits 对齐 | `align_hf.py` | ✅ 3 prompts × 16 token，top-1 1.000，max\|Δlogit\| 3e-6 |
| 逐层/缓存诊断 | `debug_layers.py`、`diag_cache.py` | ✅ 定位过 num_tokens 重复递增 bug |

M0 修复记录：物理槽分配曾在每层 attention 内执行，28 层使 `num_tokens`
按 28 倍增长，decode 从缓存 gather 出错乱序列（prefill 用局部 K/V 不受影响，
故只有逐 token 对齐能暴露）。现已改为每次 forward 分配一次，并加回归测试。

## 运行

一条命令（任意有 CUDA 的机器，torch 2.8 + Python 3.12）：

```bash
bash engine/scripts/bootstrap_gpu.sh   # 装环境 + 下模型 + pytest + 对齐
```

HKU CS GPU Farm（Slurm）：

```bash
srun -p q-4090 --gres=gpu:1 --time=01:00:00 --pty bash   # 交互
python -m pytest engine/tests -q
python -m engine.align_hf --model models/Qwen3-0.6B --tokens 32
```

验收标准（doc 03 M0）：HF logits 对齐 top-1 一致率 100%、fp32 max_abs_err ~1e-3 量级、
分页 KV 单元测试全过、单请求流式生成。

## 路线图

- **M1** 连续批 + CUDA Graph + Go 网关上游切换（`server/` 复用）
- **M2** decode 预处理融合 Triton kernel（`--decode-preprocess original|fused`）
- **M3** 单进程内 PD 分离调度 + 容量感知准入
- **M4** vLLM / llama.cpp 双基线对照与投递材料
