from __future__ import annotations

import math
import time

import pytrio as trio

from data import Encoder


def score(sampling_client: trio.SamplingClient, encoder: Encoder,
          query: str, agents: list[dict], *, max_input_tokens: int) -> dict:
    encoded = encoder.encode(query, agents)
    if len(encoded["ids"]) > max_input_tokens:
        raise ValueError(f"输入长度 {len(encoded['ids'])} 超过限制 {max_input_tokens}")
    started = time.perf_counter()
    response = sampling_client.sample(
        prompt=trio.ModelInput.from_ints(encoded["ids"]),
        num_samples=1,
        sampling_params=trio.SamplingParams(max_tokens=1),
        include_prompt_logprobs=True,
        topk_prompt_logprobs=len(agents),
    ).result()
    latency = time.perf_counter() - started
    if response.input_tokens != len(encoded["ids"]):
        raise ValueError("本地与远端的输入 token 数量不一致")
    logprobs = dict(response.topk_prompt_logprobs[encoded["marker"]])
    if not logprobs:
        raise ValueError("决策位置缺少候选 logprob")
    floor = min(logprobs.values()) - 10.0
    symbol_ids = [encoder._one_token(symbol) for symbol in encoded["symbols"]]
    values = [logprobs.get(symbol_id, floor) for symbol_id in symbol_ids]
    shift = max(values)
    numerators = [math.exp(value - shift) for value in values]
    total = sum(numerators)
    scores = {agent_id: value / total for agent_id, value in zip(encoded["agent_ids"], numerators)}
    expected_score = sum(index * scores[agent_id] for index, agent_id in enumerate(encoded["agent_ids"]))
    return {"scores": scores, "latency_seconds": latency,
            "expected_score": expected_score,
            "prediction": max(scores, key=scores.__getitem__),
            "candidate_coverage": sum(symbol_id in logprobs for symbol_id in symbol_ids) / len(symbol_ids),
            "input_tokens": len(encoded["ids"]), "truncated_descriptions": encoded["truncated"]}
