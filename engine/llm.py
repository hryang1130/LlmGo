"""单请求入口（M0 的验收路径，M1 起仅为兼容保留）。

真正的服务链路走 `scheduler.py` + `server.py`；这里保持简单的同步生成，
供 experiment/M0/align_hf.py 做 HF logits 对齐、以及内核诊断脚本复用。

两种模式：
  贪心（temperature=0）：与 HF greedy 逐步可比，对齐用；
  采样（temperature>0）：按 batch.py 的同一套采样逻辑。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterator

import torch

from .config import EngineConfig
from .core import ModelCore


@dataclass
class SamplingParams:
    max_tokens: int = 32
    temperature: float = 0.0  # 0 = 贪心


class LLM:
    def __init__(self, config: EngineConfig) -> None:
        self.config = config
        self.core = ModelCore(config)

    @property
    def tokenizer(self):
        return self.core.tokenizer

    @torch.no_grad()
    def generate(
        self,
        prompt: str,
        sampling: SamplingParams | None = None,
        logits_hook=None,  # callable(step_idx, logits[1, vocab])，对齐脚本用
    ) -> Iterator[int]:
        """逐 token yield token_id。结束后释放 KV 页。"""
        sampling = sampling or SamplingParams()
        ids = self.tokenizer.encode(prompt)
        if len(ids) + sampling.max_tokens > self.config.kv_capacity_tokens:
            raise ValueError("超出 KV 池容量")
        seq = self.core.new_seq()
        try:
            logits = self.core.prefill(seq, ids)  # [vocab]
            if logits_hook:
                logits_hook(0, logits.unsqueeze(0))
            next_id = self._sample(logits, sampling.temperature)
            yield next_id
            for step in range(1, sampling.max_tokens):
                if next_id == self.tokenizer.eos_token_id:
                    break
                logits = self.core.decode([seq], [next_id])[0]
                if logits_hook:
                    logits_hook(step, logits.unsqueeze(0))
                next_id = self._sample(logits, sampling.temperature)
                yield next_id
        finally:
            seq.release()

    @staticmethod
    def _sample(logits: torch.Tensor, temperature: float) -> int:
        if temperature <= 0:
            return int(logits.argmax(-1))
        probs = torch.softmax(logits.float() / temperature, dim=-1)
        return int(torch.multinomial(probs, 1))
