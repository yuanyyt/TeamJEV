from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pytrio as trio

from prepare_data import read_jsonl


MARKER = "decision"
SYSTEM = (
    "For the request, select the best agent from the listed levels. "
    "Each level has a unique answer symbol. Return the symbol of the best level."
)


def describe_agent(agent: dict) -> str:
    tools = agent["tools"]
    parts = []
    for tool in tools:
        if isinstance(tool, dict):
            parts.append(f"{tool.get('name', '')}: {tool.get('description', '')}")
        else:
            parts.append(str(tool))
    return f"Backbone LLM: {agent['llm']}\nToolkit: {'; '.join(parts) if parts else 'none'}"


class Encoder:
    def __init__(self, tokenizer, description_tokens: int = 80):
        if description_tokens < 1:
            raise ValueError("description_tokens 必须为正整数")
        self.tokenizer = tokenizer
        self.description_tokens = description_tokens
        self.marker_id = self._one_token(MARKER)
        self.symbols = sorted(
            (word for word in tokenizer.get_vocab()
             if re.fullmatch(r"[a-z]{3}", word)
             and len(tokenizer.encode(word, add_special_tokens=False)) == 1),
            key=tokenizer.get_vocab().__getitem__,
        )

    def _one_token(self, value: str) -> int:
        ids = self.tokenizer.encode(value, add_special_tokens=False)
        if len(ids) != 1:
            raise ValueError(f"{value} 必须编码为单个 token")
        return ids[0]

    def encode(self, query: str, agents: list[dict]) -> dict:
        if not agents:
            raise ValueError("候选 agent 不能为空")
        if len(agents) > len(self.symbols):
            raise ValueError("候选 agent 数量超过单 token 符号数量")
        lines = [f"Request: {query}", "Agents:"]
        truncated = 0
        for index, agent in enumerate(agents):
            description = describe_agent(agent)
            ids = self.tokenizer.encode(description, add_special_tokens=False)
            if len(ids) > self.description_tokens:
                description = self.tokenizer.decode(ids[:self.description_tokens], skip_special_tokens=True)
                truncated += 1
            lines.append(f"{self.symbols[index]} = {agent['id']}: {description}")
        messages = [
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": "\n".join(lines)},
            {"role": "assistant", "content": json.dumps({"score": MARKER})},
        ]
        rendered = self.tokenizer.apply_chat_template(messages, tokenize=False)
        prefix = self.tokenizer.apply_chat_template(
            messages[:-1], tokenize=False, add_generation_prompt=True,
            enable_thinking=False)
        ids = self.tokenizer.encode(rendered, add_special_tokens=False)
        prefix_ids = self.tokenizer.encode(prefix, add_special_tokens=False)
        if ids[:len(prefix_ids)] != prefix_ids:
            raise ValueError("assistant 前缀与完整输入不一致")
        markers = [i for i in range(len(prefix_ids), len(ids)) if ids[i] == self.marker_id]
        if len(markers) != 1:
            raise ValueError("score 决策位置数量不为一")
        return {"ids": ids, "marker": markers[0], "truncated": truncated,
                "agent_ids": [agent["id"] for agent in agents],
                "symbols": self.symbols[:len(agents)]}

    def datum(self, query: str, agents: list[dict], answer_id: str) -> trio.Datum:
        encoded = self.encode(query, agents)
        if answer_id not in encoded["agent_ids"]:
            raise ValueError("目标 agent 不在候选目录中")
        targets = list(encoded["ids"][1:])
        weights = np.zeros(len(targets), dtype=np.float32)
        symbol = encoded["symbols"][encoded["agent_ids"].index(answer_id)]
        targets[encoded["marker"] - 1] = self._one_token(symbol)
        weights[encoded["marker"] - 1] = 1.0
        return trio.Datum(
            model_input=trio.ModelInput.from_ints(encoded["ids"][:-1]),
            loss_fn_inputs={"target_tokens": np.asarray(targets, dtype=np.int64),
                            "weights": weights},
        )


def load_prepared(directory: Path, split: str) -> tuple[list[dict], list[dict]]:
    return read_jsonl(directory / "agents.jsonl"), read_jsonl(directory / f"{split}.jsonl")
