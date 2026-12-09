from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from prepare_data import read_jsonl


AGENTSELECT_PARTS = ("part1", "part2", "part3")
AGENTSELECT_SPLITS = ("sft", "rl", "valid", "test")


@dataclass
class DecisionOption:
    name: str
    criterion: str | None = None


@dataclass
class DecisionExample:
    example_id: str
    state_text: str
    query: str
    options: list[DecisionOption]
    target_masses: list[float] | None = None
    images: list[Any] | None = None
    part: str | None = None
    source: str | None = None

    def normalized_targets(self) -> list[float]:
        if self.target_masses is None:
            raise ValueError("当前决策样本未提供监督目标")
        if len(self.target_masses) != len(self.options):
            raise ValueError("监督目标长度与选项数量不一致")
        if any(value < 0.0 for value in self.target_masses):
            raise ValueError("监督质量不能为负数")
        total = sum(self.target_masses)
        if total <= 0.0:
            raise ValueError("监督质量总和必须为正数")
        return [value / total for value in self.target_masses]


def format_prefix_prompt(state_text: str, query: str) -> str:
    sections = []
    if state_text.strip():
        sections.append(f"State:\n{state_text.strip()}")
    sections.append(f"Query:\n{query.strip()}")
    sections.append("Evaluate the following candidate option for this decision:")
    return "\n\n".join(sections) + "\n"


def format_option_suffix(option: DecisionOption) -> str:
    if option.criterion and option.criterion.strip():
        return f"Option: {option.name}\nCriterion: {option.criterion.strip()}"
    return f"Option: {option.name}"


def load_llm_profiles(path: Path) -> dict[str, dict]:
    rows = read_jsonl(path)
    return {row["name"]: row for row in rows}


def load_tool_profiles(path: Path) -> dict[str, dict]:
    rows = read_jsonl(path)
    return {row["name"]: row for row in rows}


def format_agent_option(
    agent: dict,
    llm_profiles: dict[str, dict] | None = None,
    tool_profiles: dict[str, dict] | None = None,
) -> DecisionOption:
    parts: list[str] = []
    llm_name = agent.get("llm")
    if llm_name:
        profile = (llm_profiles or {}).get(llm_name)
        if profile:
            strengths = ", ".join(profile.get("strengths") or [])
            parts.append(
                f"Backbone LLM: {profile['name']}\n"
                f"Description: {profile.get('description', '')}\n"
                f"Strengths: {strengths}"
            )
        else:
            parts.append(f"Backbone LLM: {llm_name}")

    tools = agent.get("tools") or []
    if tools:
        tool_lines = []
        for tool in tools:
            if isinstance(tool, dict):
                t_name = str(tool.get("name", ""))
                t_desc = str(tool.get("description", ""))
            else:
                t_name = str(tool)
                t_desc = str(((tool_profiles or {}).get(t_name) or {}).get("description", ""))
            tool_lines.append(f"{t_name}: {t_desc}" if t_desc else t_name)
        parts.append("Toolkit: " + "; ".join(tool_lines))

    criterion = "\n".join(parts) if parts else "No backbone or tools specified"
    return DecisionOption(name=str(agent["id"]), criterion=criterion)


def build_agentselect_decision(
    record: dict,
    candidate_agents: list[dict],
    llm_profiles: dict[str, dict] | None = None,
    tool_profiles: dict[str, dict] | None = None,
    part: str | None = None,
    soft_weights: dict[str, float] | None = None,
) -> DecisionExample:
    if not candidate_agents:
        raise ValueError("候选 agent 列表不能为空")
    options = [format_agent_option(agent, llm_profiles, tool_profiles) for agent in candidate_agents]
    positives = set(record.get("positives") or [])
    target_masses: list[float] | None = None
    if positives or soft_weights is not None:
        if soft_weights is not None:
            target_masses = [float(soft_weights.get(agent["id"], 0.0)) for agent in candidate_agents]
        else:
            target_masses = [1.0 if agent["id"] in positives else 0.0 for agent in candidate_agents]
    return DecisionExample(
        example_id=str(record["id"]),
        state_text=str(record["query"]),
        query="Select the best agent configuration for this request.",
        options=options,
        target_masses=target_masses,
        part=part,
        source=record.get("source"),
    )


def load_agentselect_split(
    data_root: Path,
    split: str,
    parts: tuple[str, ...] = AGENTSELECT_PARTS,
) -> tuple[dict[str, dict[str, dict]], list[tuple[str, dict]]]:
    if split not in AGENTSELECT_SPLITS:
        raise ValueError(f"不支持的数据切分: {split}")
    agents_by_part: dict[str, dict[str, dict]] = {}
    records: list[tuple[str, dict]] = []
    for part in parts:
        part_dir = data_root / part
        agents = read_jsonl(part_dir / "agents.jsonl")
        agents_by_part[part] = {str(row["id"]): row for row in agents}
        split_rows = read_jsonl(part_dir / f"{split}.jsonl")
        for row in split_rows:
            records.append((part, row))
    return agents_by_part, records
