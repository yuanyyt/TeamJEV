from __future__ import annotations

import argparse
import io
import json
from pathlib import Path
import random
import zipfile

from prepare_data import read_jsonl


PARTS = ("PartI", "PartII", "PartIII")
POS_TOPK_BY_PART = {"PartI": 10, "PartII": 1, "PartIII": 5}


def _read_zip_jsonl(archive: zipfile.ZipFile, member: str) -> list[dict]:
    with archive.open(member) as raw, io.TextIOWrapper(raw, encoding="utf-8", newline="\n") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def _write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")


def _write_pretty_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def stratified_split(
    part_qids: dict[str, list[str]],
    valid_ratio: float = 0.2,
    seed: int = 42,
) -> dict[str, dict[str, list[str]]]:
    rng = random.Random(seed)
    splits: dict[str, dict[str, list[str]]] = {}
    for part in PARTS:
        qids = list(part_qids[part])
        rng.shuffle(qids)
        n_valid = int(len(qids) * valid_ratio)
        if len(qids) >= 5 and n_valid == 0:
            n_valid = 1
        splits[part] = {"train": qids[n_valid:], "valid": qids[:n_valid]}
    return splits


def count_pos_pairs(rankings: dict[str, list[str]], qids: list[str], topk: int, valid_agents: set[str]) -> int:
    total = 0
    for qid in qids:
        ranked = rankings.get(qid, [])
        total += sum(1 for aid in ranked[:topk] if aid in valid_agents)
    return total


def build_cf_dataset(zip_path: Path, output_dir: Path, part1_dir: Path) -> dict:
    part_qids: dict[str, list[str]] = {}
    part_rankings: dict[str, dict[str, list[str]]] = {}
    part_agents: dict[str, set[str]] = {}
    part_stats: dict[str, dict] = {}

    with zipfile.ZipFile(zip_path) as archive:
        tools_rows = _read_zip_jsonl(archive, "Dataset/tools.jsonl")
        llms_rows = _read_zip_jsonl(archive, "Dataset/llms.jsonl")

        tools_map = {
            row["name"]: {"name": row["name"], "description": row.get("description", "")}
            for row in tools_rows
        }
        llms_map = {row["name"]: row for row in llms_rows}
        _write_json(output_dir / "Tools" / "merge.json", tools_map)
        _write_json(output_dir / "LLMs" / "merge.json", llms_map)

        for part in PARTS:
            agents_rows = _read_zip_jsonl(archive, f"Dataset/{part}/agents.jsonl")
            queries_rows = _read_zip_jsonl(archive, f"Dataset/{part}/queries.jsonl")
            rankings_rows = _read_zip_jsonl(archive, f"Dataset/{part}/rankings.jsonl")

            agents_map: dict[str, dict] = {}
            for row in agents_rows:
                aid = str(row["agent_id"])
                llm = row.get("llm") or ""
                tools = row.get("tools") or []
                agents_map[aid] = {"M": {"name": llm, "id": llm}, "T": {"tools": tools}}

            questions_map = {str(row["query_id"]): {"input": str(row["query"])} for row in queries_rows}
            rankings_map = {
                str(row["query_id"]): [str(aid) for aid in row["agent_ids"]]
                for row in rankings_rows
            }

            _write_json(output_dir / part / "agents" / "merge.json", agents_map)
            _write_json(output_dir / part / "questions" / "merge.json", questions_map)
            _write_json(output_dir / part / "rankings" / "merge.json", {"rankings": rankings_map})

            ranked_qids = sorted(qid for qid in questions_map if qid in rankings_map)
            part_qids[part] = ranked_qids
            part_rankings[part] = rankings_map
            part_agents[part] = set(agents_map.keys())
            part_stats[part] = {
                "agents": len(agents_map),
                "queries": len(questions_map),
                "ranked_queries": len(ranked_qids),
                "pos_topk": POS_TOPK_BY_PART[part],
            }

    paper_splits = stratified_split(part_qids, valid_ratio=0.2, seed=42)
    paper_summary: dict[str, dict] = {}
    for part in PARTS:
        train_q = paper_splits[part]["train"]
        valid_q = paper_splits[part]["valid"]
        train_pairs = count_pos_pairs(part_rankings[part], train_q, POS_TOPK_BY_PART[part], part_agents[part])
        paper_summary[part] = {
            **part_stats[part],
            "train_queries": len(train_q),
            "valid_queries": len(valid_q),
            "train_pos_pairs": train_pairs,
        }

    _write_pretty_json(
        output_dir / "splits" / "paper_80_20_seed42.json",
        {
            "protocol": "stratified_train_valid_split(valid_ratio=0.2, seed=42)",
            "summary": paper_summary,
            "splits": paper_splits,
        },
    )

    # 同步导出与本地 data/part1（sft+rl=80%, valid=10%, test=10%）无泄露一致的划分
    part1_sft = [row["id"] for row in read_jsonl(part1_dir / "sft.jsonl")]
    part1_rl = [row["id"] for row in read_jsonl(part1_dir / "rl.jsonl")]
    part1_valid = [row["id"] for row in read_jsonl(part1_dir / "valid.jsonl")]
    part1_test = [row["id"] for row in read_jsonl(part1_dir / "test.jsonl")]
    part1_train = part1_sft + part1_rl

    if set(part1_train) & (set(part1_valid) | set(part1_test)):
        raise ValueError("Part I 训练集与验证/测试集存在重叠")
    if set(part1_train) | set(part1_valid) | set(part1_test) != set(part_qids["PartI"]):
        raise ValueError("Part I 本地划分与原始数据查询集合不一致")

    teamjev_splits = {
        "PartI": {"train": part1_train, "valid": part1_valid, "test": part1_test},
        "PartII": {"train": paper_splits["PartII"]["train"], "valid": paper_splits["PartII"]["valid"]},
        "PartIII": {"train": paper_splits["PartIII"]["train"], "valid": paper_splits["PartIII"]["valid"]},
    }
    part1_train_pairs = count_pos_pairs(part_rankings["PartI"], part1_train, POS_TOPK_BY_PART["PartI"], part_agents["PartI"])
    _write_pretty_json(
        output_dir / "splits" / "teamjev_no_leak_80_20.json",
        {
            "protocol": "PartI uses local sft+rl (80%) / valid (10%) / test (10%); PartII & PartIII use 80/20 seed=42",
            "part1_train_pos_pairs": part1_train_pairs,
            "splits": teamjev_splits,
        },
    )

    manifest = {
        "source_zip": zip_path.as_posix(),
        "output_dir": output_dir.as_posix(),
        "tools_count": len(tools_map),
        "llms_count": len(llms_map),
        "paper_80_20_seed42": paper_summary,
        "teamjev_part1": {
            "train_queries": len(part1_train),
            "valid_queries": len(part1_valid),
            "test_queries": len(part1_test),
            "train_pos_pairs": part1_train_pairs,
        },
    }
    _write_pretty_json(output_dir / "manifest.json", manifest)
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="将 Dataset_update.zip 转换为 AgentComposition CF 训练格式并生成划分")
    parser.add_argument("--zip", dest="zip_path", type=Path, default=Path("data/Dataset_update.zip"))
    parser.add_argument("--output", type=Path, default=Path("data/cf_dataset"))
    parser.add_argument("--part1-dir", type=Path, default=Path("data/part1"))
    args = parser.parse_args()
    manifest = build_cf_dataset(args.zip_path, args.output, args.part1_dir)
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
