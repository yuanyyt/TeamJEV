from __future__ import annotations

import argparse
import json
import random
import zipfile
from pathlib import Path

import yaml


SPLITS = ("sft", "rl", "valid", "test")
COUNTS = (50, 30, 10, 10)
REPLAY_PERCENT = 10
SEED = 42
DATASET_URL = "https://drive.google.com/uc?id=1YyuE6GLp_p73PGE5emAmPrnpSrRVlpxi"
POSITIVE_COUNTS = {"part1": 10, "part2": 1, "part3": 5}
SOURCE_DIRS = {"part1": "PartI", "part2": "PartII", "part3": "PartIII"}


def read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def field(row: dict, *names: str):
    for name in names:
        if name in row:
            return row[name]
    raise ValueError(f"缺少字段 {names}: {row}")


def load_dataset(source: Path, part: str) -> tuple[list[dict], list[dict], dict[str, list[str]]]:
    if part not in POSITIVE_COUNTS:
        raise ValueError(f"未知数据部分: {part}")
    agents_raw = read_jsonl(source / "agents.jsonl")
    queries_raw = read_jsonl(source / "queries.jsonl")
    rankings_raw = read_jsonl(source / "rankings.jsonl")
    agents = []
    for row in agents_raw:
        agent_id = str(field(row, "agent_id", "id", "aid"))
        config = row.get("yaml", row.get("config", row))
        if isinstance(config, str):
            config = yaml.safe_load(config)
        if not isinstance(config, dict):
            raise ValueError(f"agent {agent_id} 配置无效")
        llm = field(config, "llm", "model", "backbone_llm", "backbone")
        tools = config.get("tools", config.get("toolkit", []))
        if not isinstance(tools, list):
            raise ValueError(f"agent {agent_id} 的 toolkit 应为列表")
        agents.append({"id": agent_id, "llm": llm, "tools": tools})
    queries = [{"id": str(field(row, "query_id", "id", "qid")),
                "text": str(field(row, "query", "text"))} for row in queries_raw]
    rankings = {}
    for row in rankings_raw:
        query_id = str(field(row, "query_id", "qid", "id"))
        ranked = field(row, "agent_ids", "ranking", "rankings", "agents")
        rankings[query_id] = [str(item["agent_id"] if isinstance(item, dict) else item) for item in ranked]
    agent_ids = [agent["id"] for agent in agents]
    query_ids = [query["id"] for query in queries]
    agent_id_set = set(agent_ids)
    query_id_set = set(query_ids)
    if len(set(agent_ids)) != len(agent_ids) or len(set(query_ids)) != len(query_ids):
        raise ValueError("agent 或 query 编号重复")
    if not set(rankings) <= query_id_set:
        raise ValueError("ranking 与 query 编号不一致")
    if part == "part1" and set(rankings) != query_id_set:
        raise ValueError("ranking 与 query 编号不一致")
    queries = [query for query in queries if query["id"] in rankings]
    for query_id, ranked in rankings.items():
        if not ranked or len(set(ranked)) != len(ranked) or not set(ranked) <= agent_id_set:
            raise ValueError(f"query {query_id} 的排名无效")
    return agents, queries, rankings


def load_part1(source: Path) -> tuple[list[dict], list[dict], dict[str, list[str]]]:
    return load_dataset(source, "part1")


def write_jsonl(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")


def prepare(source: Path, output: Path, part: str = "part1", seed: int = SEED) -> dict:
    agents, queries, rankings = load_dataset(source, part)
    ordered = sorted(queries, key=lambda row: row["id"])
    random.Random(seed).shuffle(ordered)
    total = len(ordered)
    b_sft = total * COUNTS[0] // 100
    b_rl = total * (COUNTS[0] + COUNTS[1]) // 100
    b_valid = total * (COUNTS[0] + COUNTS[1] + COUNTS[2]) // 100
    n_replay = total * REPLAY_PERCENT // 100

    sft_rows = ordered[:b_sft]
    rl_primary_rows = ordered[b_sft:b_rl]
    rl_replay_rows = sft_rows[:n_replay]
    valid_rows = ordered[b_rl:b_valid]
    test_rows = ordered[b_valid:]

    output.mkdir(parents=True, exist_ok=True)
    write_jsonl(output / "agents.jsonl", sorted(agents, key=lambda row: row["id"]))

    def format_rows(rows: list[dict], source_tag: str | None = None) -> list[dict]:
        items = []
        for row in rows:
            item = {
                "id": row["id"],
                "query": row["text"],
                "positives": rankings[row["id"]][:POSITIVE_COUNTS[part]],
            }
            if source_tag is not None:
                item["source"] = source_tag
            items.append(item)
        return items

    write_jsonl(output / "sft.jsonl", format_rows(sft_rows))
    write_jsonl(
        output / "rl.jsonl",
        format_rows(rl_primary_rows, "primary") + format_rows(rl_replay_rows, "sft_replay"),
    )
    write_jsonl(output / "valid.jsonl", format_rows(valid_rows))
    write_jsonl(output / "test.jsonl", format_rows(test_rows))

    report = {
        "part": part,
        "positive_count": POSITIVE_COUNTS[part],
        "seed": seed,
        "agents": len(agents),
        "queries": total,
        "splits": {
            "sft": len(sft_rows),
            "rl_primary": len(rl_primary_rows),
            "rl_replay": len(rl_replay_rows),
            "rl": len(rl_primary_rows) + len(rl_replay_rows),
            "valid": len(valid_rows),
            "test": len(test_rows),
        },
    }
    (output / "manifest.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, help="Dataset_update.zip 或 PartI 目录；省略时下载新版数据")
    parser.add_argument("--part", choices=tuple(POSITIVE_COUNTS), default="part1")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()
    output = args.output or Path("data") / args.part
    source_path = args.source
    if source_path is None:
        source_path = output.parent / "Dataset_update.zip"
        source_path.parent.mkdir(parents=True, exist_ok=True)
        if not source_path.exists():
            import gdown

            downloaded = gdown.download(DATASET_URL, str(source_path), quiet=False, fuzzy=True)
            if downloaded is None:
                raise RuntimeError("数据集下载失败")
    if source_path.is_dir():
        part_dir = source_path / SOURCE_DIRS[args.part]
        source = part_dir if part_dir.is_dir() else source_path
    else:
        with zipfile.ZipFile(source_path) as archive:
            names = archive.namelist()
            prefix = next(name.removesuffix("queries.jsonl") for name in names
                          if name.endswith(f"{SOURCE_DIRS[args.part]}/queries.jsonl"))
            target = output.parent / "raw" / args.part
            target.mkdir(parents=True, exist_ok=True)
            for filename in ("queries.jsonl", "agents.jsonl", "rankings.jsonl"):
                (target / filename).write_bytes(archive.read(prefix + filename))
        source = target
    print(json.dumps(prepare(source, output, args.part, seed=args.seed), ensure_ascii=False))


if __name__ == "__main__":
    main()
