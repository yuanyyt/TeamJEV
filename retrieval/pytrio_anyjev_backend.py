from __future__ import annotations

import asyncio
from typing import Sequence

import numpy as np
import pytrio as trio


class PyTRIOBackend:
    def __init__(
        self,
        sampling_client: trio.SamplingClient,
        model_name: str = "Qwen/Qwen3.5-4B",
        *,
        max_concurrency: int = 16,
        topk_probe: int = 20,
    ) -> None:
        if max_concurrency < 1 or topk_probe < 1:
            raise ValueError("max_concurrency 与 topk_probe 必须为正整数")
        self.client = sampling_client
        self.name = model_name
        self.tokenizer = sampling_client.get_tokenizer()
        self.max_concurrency = max_concurrency
        self.topk_probe = topk_probe
        self.sample_calls = 0
        self.fallback_logprob_calls = 0

    async def _score_one(
        self,
        prompt: str,
        ids: Sequence[int],
        semaphore: asyncio.Semaphore,
    ) -> np.ndarray:
        if not ids:
            raise ValueError("候选 token_ids 不能为空")
        prompt_ids = self.tokenizer.encode(prompt, add_special_tokens=False)
        if not prompt_ids:
            raise ValueError("编码后的 prompt 不能为空")

        probe_ids = prompt_ids + [int(ids[0])]
        topk = min(len(ids), self.topk_probe)
        async with semaphore:
            response = await self.client.sample_async(
                prompt=trio.ModelInput.from_ints(probe_ids),
                num_samples=1,
                sampling_params=trio.SamplingParams(max_tokens=1),
                include_prompt_logprobs=True,
                topk_prompt_logprobs=topk,
            )
            self.sample_calls += 1

        if response.input_tokens != len(probe_ids):
            raise ValueError(f"本地与远端输入长度不一致: {len(probe_ids)} vs {response.input_tokens}")
        topk_map = dict(response.topk_prompt_logprobs[-1] or ())

        resolved: dict[int, float] = {}
        missing: list[int] = []
        for raw_tid in ids:
            tid = int(raw_tid)
            if tid in topk_map:
                resolved[tid] = float(topk_map[tid])
            else:
                missing.append(tid)

        if missing:
            async def fetch_exact(tid: int) -> tuple[int, float]:
                async with semaphore:
                    logprobs = await self.client.compute_logprobs_async(
                        trio.ModelInput.from_ints(prompt_ids + [tid])
                    )
                    self.fallback_logprob_calls += 1
                value = logprobs[-1]
                if value is None:
                    raise RuntimeError(f"compute_logprobs 返回空值: token_id={tid}")
                return tid, float(value)

            exact_pairs = await asyncio.gather(*(fetch_exact(tid) for tid in missing))
            for tid, value in exact_pairs:
                resolved[tid] = value

        return np.asarray([resolved[int(tid)] for tid in ids], dtype=np.float64)

    async def _score_batch_async(
        self,
        prompts: Sequence[str],
        token_ids: Sequence[Sequence[int]],
    ) -> list[np.ndarray]:
        if len(prompts) != len(token_ids):
            raise ValueError("prompts 与 token_ids 数量不一致")
        semaphore = asyncio.Semaphore(self.max_concurrency)
        return list(
            await asyncio.gather(
                *(self._score_one(prompt, ids, semaphore) for prompt, ids in zip(prompts, token_ids))
            )
        )

    def next_token_logprobs(
        self,
        prompts: Sequence[str],
        token_ids: Sequence[Sequence[int]],
    ) -> list[np.ndarray]:
        return asyncio.run(self._score_batch_async(prompts, token_ids))
