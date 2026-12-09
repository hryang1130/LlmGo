# LlmGo Engine（二期）：自研单卡推理执行器

替换一期 llama-server 的自研推理后端。设计文档：[`../../docs/03-single-gpu-fused-pd-engine.md`](../../docs/03-single-gpu-fused-pd-engine.md)。

## 当前进度：M0 代码就绪，待 GPU 环境验收

| 模块 | 文件 | 状态 |
|---|---|---|
| 分页 KV 池 / BlockManager | `cache.py` | ✅ 引用计数、跨页 slot、补齐行跳过 |
| RMSNorm / RoPE / SDPA | `layers.py` | ✅ 数值约定与 HF 一致 |
| Qwen3 前向（加载 HF 权重） | `models/qwen3.py` | ✅ 逐头 QK-Norm + RoPE + 分页写入 |
| 单请求生成入口 | `llm.py` | ✅ 贪心流式 + 每步 logits 钩子 |
| 单元测试 | `tests/` | ⏳ 待 GPU 环境跑 |
| HF logits 对齐 | `align_hf.py` | ⏳ 待 GPU 环境跑（CPU fp32 亦可） |

## 在租卡环境跑通（约 10 分钟）

```bash
git clone <本仓库> && cd LlmGo
bash engine/scripts/bootstrap_gpu.sh   # 装环境 + 下模型 + pytest + 对齐
```

验收标准（doc 03 M0）：HF logits 对齐报告（top-1 一致率 100%，fp32 下 max_abs_err < 1e-3 量级）、分页 KV 单元测试全过、单请求流式生成。

## 路线图

- **M1** 连续批 + CUDA Graph + Go 网关上游切换（`server/` 复用）
- **M2** decode 预处理融合 Triton kernel（`--decode-preprocess original|fused`）
- **M3** 单进程内 PD 分离调度 + 容量感知准入
- **M4** vLLM / llama.cpp 双基线对照与投递材料
