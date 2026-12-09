"""LlmGo 自研推理执行器（二期）。

单卡 Qwen3 推理引擎：分页 KV、连续批处理（后续）、单进程内
Prefill/Decode 分离调度（后续）、decode 预处理融合 kernel（后续）。

M0 范围：HF 权重加载 + eager 前向 + 分页 KV + 单请求贪心生成，
CPU fp32 可运行，用于与 HF transformers 逐层对齐 logits。
"""

from .config import EngineConfig
from .llm import LLM, SamplingParams

__all__ = ["EngineConfig", "LLM", "SamplingParams"]
