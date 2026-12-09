from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import random
import re
import time

from dotenv import load_dotenv
import numpy as np
from openai import OpenAI, RateLimitError
from rank_bm25 import BM25Okapi

from retrieval.metrics import DEFAULT_CUTOFFS, aggregate_metrics, compute_metrics
from data import load_prepared
from prepare_data import read_jsonl, write_jsonl


TOKEN_PATTERN = re.compile(r"[a-z0-9]+|[\u4e00-\u9fff]")
DEFAULT_RRF_K_VALUES = (1, 5, 10, 20, 40, 60, 100)
DEFAULT_RRF_VEC_WEIGHTS = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)


def tokenize(text: str) -> list[str]:
    return TOKEN_PATTERN.findall(text.lower())


def load_llm_profiles(path: Path) -> dict[str, dict]:
    rows = read_jsonl(path)
    if not rows:
        raise ValueError(f"模型档案文件为空: {path}")
    return {row["name"]: row for row in rows}


def format_agent_profile(agent: dict, llm_profiles: dict[str, dict]) -> str:
    llm_name = agent["llm"]
    if llm_name not in llm_profiles:
        raise KeyError(f"模型档案中缺少模型: {llm_name}")
    profile = llm_profiles[llm_name]
    strengths = ", ".join(profile["strengths"])
    return f"Name: {profile['name']}\nDescription: {profile['description']}\nStrengths: {strengths}"


def load_openai_client() -> OpenAI:
    load_dotenv()
    api_key = os.getenv("API_KEY")
    base_url = os.getenv("BASE_URL")
    if not api_key or not base_url:
        raise ValueError(".env 中缺少 API_KEY 或 BASE_URL 配置")
    return OpenAI(api_key=api_key, base_url=base_url, max_retries=6)


def fetch_embeddings(
    client: OpenAI,
    model: str,
    texts: list[str],
    batch_size: int,
    workers: int,
    label: str = "texts",
) -> np.ndarray:
    if not texts:
        raise ValueError("待编码文本列表不能为空")
    batches = [texts[start:start + batch_size] for start in range(0, len(texts), batch_size)]

    def embed_batch(batch: list[str]) -> list[list[float]]:
        for attempt in range(7):
            try:
                response = client.embeddings.create(model=model, input=batch)
                ordered = sorted(response.data, key=lambda item: item.index)
                if len(ordered) != len(batch):
                    raise RuntimeError(f"向量接口返回数量异常: 期望 {len(batch)}，实际 {len(ordered)}")
                return [item.embedding for item in ordered]
            except RateLimitError:
                if attempt == 6:
                    raise
                time.sleep(min(2 ** (attempt + 1), 60))
        raise RuntimeError("向量接口重试耗尽")

    vectors: list[list[float]] = []
    with ThreadPoolExecutor(max_workers=workers) as executor:
        for batch_index, batch_vectors in enumerate(executor.map(embed_batch, batches), start=1):
            vectors.extend(batch_vectors)
            if batch_index % 25 == 0 or batch_index == len(batches):
                print(f"已完成 {label} 编码: {batch_index}/{len(batches)} 批 ({len(vectors)}/{len(texts)})", flush=True)

    matrix = np.asarray(vectors, dtype=np.float32)
    if matrix.shape[0] != len(texts) or not np.isfinite(matrix).all():
        raise RuntimeError("向量矩阵形状或数值无效")
    return matrix


def l2_normalize(matrix: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    if np.any(norms == 0):
        raise ValueError("存在零向量，无法进行 L2 归一化")
    return matrix / norms


def rank_from_scores(agent_ids: list[str], scores: np.ndarray) -> list[str]:
    # agent_ids 已按字典序排列，稳定排序保证分数相同时按 agent_id 升序
    order = np.argsort(-scores, kind="mergesort")
    return [agent_ids[index] for index in order]


def run_embedding_baseline(
    agents: list[dict],
    agent_texts: list[str],
    records: list[dict],
    model: str,
    batch_size: int,
    workers: int,
    output_dir: Path,
    force_embed: bool,
) -> dict:
    started = time.perf_counter()
    agent_ids = [agent["id"] for agent in agents]
    query_ids = [record["id"] for record in records]
    cache_path = output_dir / "raw" / "embeddings_cache.npz"

    if cache_path.exists() and not force_embed:
        cached = np.load(cache_path, allow_pickle=False)
        if (
            "agent_texts" in cached
            and list(cached["agent_ids"]) == agent_ids
            and list(cached["agent_texts"]) == agent_texts
            and list(cached["query_ids"]) == query_ids
            and str(cached["model"]) == model
        ):
            agent_matrix = cached["agent_embeddings"]
            query_matrix = cached["query_embeddings"]
        else:
            agent_matrix, query_matrix = _compute_and_cache_embeddings(
                agents, agent_texts, records, model, batch_size, workers, cache_path
            )
    else:
        agent_matrix, query_matrix = _compute_and_cache_embeddings(
            agents, agent_texts, records, model, batch_size, workers, cache_path
        )

    sim_matrix = l2_normalize(query_matrix) @ l2_normalize(agent_matrix).T
    raw_rows: list[dict] = []
    metric_rows: list[dict[str, float]] = []
    for row_index, record in enumerate(records):
        row_scores = sim_matrix[row_index]
        ranked = rank_from_scores(agent_ids, row_scores)
        score_map = {agent_ids[col]: float(row_scores[col]) for col in range(len(agent_ids))}
        raw_rows.append({"query_id": record["id"], "ranking": ranked, "scores": score_map})
        metric_rows.append(compute_metrics(ranked, set(record["positives"]), DEFAULT_CUTOFFS))

    write_jsonl(output_dir / "raw" / "embedding_scores.jsonl", raw_rows)
    elapsed = time.perf_counter() - started
    report = {
        "group": "embedding",
        "model": model,
        "embedding_dim": int(agent_matrix.shape[1]),
        "num_queries": len(records),
        "num_agents": len(agents),
        "elapsed_seconds": elapsed,
        "metrics": aggregate_metrics(metric_rows),
    }
    _write_json(output_dir / "metrics" / "embedding.json", report)
    return report


def _compute_and_cache_embeddings(
    agents: list[dict],
    agent_texts: list[str],
    records: list[dict],
    model: str,
    batch_size: int,
    workers: int,
    cache_path: Path,
) -> tuple[np.ndarray, np.ndarray]:
    client = load_openai_client()
    query_texts = [record["query"] for record in records]
    print(f"正在请求向量接口: model={model}, agents={len(agent_texts)}, queries={len(query_texts)}", flush=True)
    agent_matrix = fetch_embeddings(client, model, agent_texts, batch_size=batch_size, workers=workers, label="agents")
    query_matrix = fetch_embeddings(client, model, query_texts, batch_size=batch_size, workers=workers, label="queries")
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        cache_path,
        model=np.asarray(model),
        agent_ids=np.asarray([agent["id"] for agent in agents]),
        agent_texts=np.asarray(agent_texts),
        query_ids=np.asarray([record["id"] for record in records]),
        agent_embeddings=agent_matrix,
        query_embeddings=query_matrix,
    )
    return agent_matrix, query_matrix


def run_random_baseline(
    agents: list[dict],
    records: list[dict],
    seed: int,
    output_dir: Path,
) -> dict:
    started = time.perf_counter()
    agent_ids = [agent["id"] for agent in agents]
    rng = random.Random(seed)
    raw_rows: list[dict] = []
    metric_rows: list[dict[str, float]] = []
    for record in records:
        ranked = agent_ids.copy()
        rng.shuffle(ranked)
        raw_rows.append({"query_id": record["id"], "ranking": ranked})
        metric_rows.append(compute_metrics(ranked, set(record["positives"]), DEFAULT_CUTOFFS))

    write_jsonl(output_dir / "raw" / "random_scores.jsonl", raw_rows)
    elapsed = time.perf_counter() - started
    report = {
        "group": "random",
        "seed": seed,
        "num_queries": len(records),
        "num_agents": len(agents),
        "elapsed_seconds": elapsed,
        "metrics": aggregate_metrics(metric_rows),
    }
    _write_json(output_dir / "metrics" / "random.json", report)
    return report


def run_bm25_baseline(
    agents: list[dict],
    agent_texts: list[str],
    records: list[dict],
    output_dir: Path,
) -> dict:
    started = time.perf_counter()
    agent_ids = [agent["id"] for agent in agents]
    corpus_tokens = [tokenize(text) for text in agent_texts]
    bm25 = BM25Okapi(corpus_tokens)

    raw_rows: list[dict] = []
    metric_rows: list[dict[str, float]] = []
    for record in records:
        query_tokens = tokenize(record["query"])
        row_scores = np.asarray(bm25.get_scores(query_tokens), dtype=np.float64)
        ranked = rank_from_scores(agent_ids, row_scores)
        score_map = {agent_ids[col]: float(row_scores[col]) for col in range(len(agent_ids))}
        raw_rows.append({"query_id": record["id"], "ranking": ranked, "scores": score_map})
        metric_rows.append(compute_metrics(ranked, set(record["positives"]), DEFAULT_CUTOFFS))

    write_jsonl(output_dir / "raw" / "bm25_scores.jsonl", raw_rows)
    elapsed = time.perf_counter() - started
    report = {
        "group": "bm25",
        "algorithm": "BM25Okapi",
        "num_queries": len(records),
        "num_agents": len(agents),
        "elapsed_seconds": elapsed,
        "metrics": aggregate_metrics(metric_rows),
    }
    _write_json(output_dir / "metrics" / "bm25.json", report)
    return report


def build_rank_matrix(raw_rows: list[dict], query_ids: list[str], agent_ids: list[str]) -> np.ndarray:
    agent_to_col = {agent_id: col for col, agent_id in enumerate(agent_ids)}
    row_by_qid = {row["query_id"]: row["ranking"] for row in raw_rows}
    if len(row_by_qid) != len(query_ids):
        raise ValueError("原始记录数量与查询数量不一致")
    matrix = np.empty((len(query_ids), len(agent_ids)), dtype=np.int32)
    for row_index, query_id in enumerate(query_ids):
        ranking = row_by_qid[query_id]
        if len(ranking) != len(agent_ids):
            raise ValueError(f"查询 {query_id} 的排序长度异常")
        for rank_position, agent_id in enumerate(ranking, start=1):
            matrix[row_index, agent_to_col[agent_id]] = rank_position
    return matrix


def evaluate_rrf_params(
    rank_vec: np.ndarray,
    rank_bm25: np.ndarray,
    agent_ids: list[str],
    positives_list: list[set[str]],
    k: int,
    w_vec: float,
    w_bm25: float,
) -> tuple[dict[str, float], np.ndarray]:
    rrf_scores = (w_vec / (k + rank_vec)) + (w_bm25 / (k + rank_bm25))
    metric_rows: list[dict[str, float]] = []
    for row_index, positives in enumerate(positives_list):
        ranked = rank_from_scores(agent_ids, rrf_scores[row_index])
        metric_rows.append(compute_metrics(ranked, positives, DEFAULT_CUTOFFS))
    return aggregate_metrics(metric_rows), rrf_scores


def run_rrf_stage(
    agents: list[dict],
    records: list[dict],
    output_dir: Path,
    k_values: tuple[int, ...] = DEFAULT_RRF_K_VALUES,
    vec_weights: tuple[float, ...] = DEFAULT_RRF_VEC_WEIGHTS,
) -> tuple[dict, list[dict]]:
    started = time.perf_counter()
    agent_ids = [agent["id"] for agent in agents]
    query_ids = [record["id"] for record in records]
    positives_list = [set(record["positives"]) for record in records]

    emb_raw = read_jsonl(output_dir / "raw" / "embedding_scores.jsonl")
    bm25_raw = read_jsonl(output_dir / "raw" / "bm25_scores.jsonl")
    rank_vec = build_rank_matrix(emb_raw, query_ids, agent_ids)
    rank_bm25 = build_rank_matrix(bm25_raw, query_ids, agent_ids)

    grid_results: list[dict] = []
    best_entry: dict | None = None
    best_scores: np.ndarray | None = None
    best_key = (-1.0, -1.0, -1.0)

    for k in k_values:
        for w_vec in vec_weights:
            w_bm25 = round(1.0 - w_vec, 4)
            agg, rrf_scores = evaluate_rrf_params(
                rank_vec, rank_bm25, agent_ids, positives_list, k=k, w_vec=w_vec, w_bm25=w_bm25
            )
            entry = {
                "k": k,
                "w_embedding": w_vec,
                "w_bm25": w_bm25,
                "metrics": agg,
            }
            grid_results.append(entry)
            sort_key = (agg["ndcg@10"], agg["mrr@10"], agg["recall@10"])
            if sort_key > best_key:
                best_key = sort_key
                best_entry = entry
                best_scores = rrf_scores

    if best_entry is None or best_scores is None:
        raise RuntimeError("RRF 参数网格为空")

    grid_results.sort(
        key=lambda item: (
            item["metrics"]["ndcg@10"],
            item["metrics"]["mrr@10"],
            item["metrics"]["recall@10"],
        ),
        reverse=True,
    )

    raw_rows: list[dict] = []
    for row_index, record in enumerate(records):
        row_scores = best_scores[row_index]
        ranked = rank_from_scores(agent_ids, row_scores)
        score_map = {agent_ids[col]: float(row_scores[col]) for col in range(len(agent_ids))}
        raw_rows.append({"query_id": record["id"], "ranking": ranked, "scores": score_map})
    write_jsonl(output_dir / "raw" / "rrf_scores.jsonl", raw_rows)

    elapsed = time.perf_counter() - started
    rrf_report = {
        "group": "rrf",
        "selected_params": {
            "k": best_entry["k"],
            "w_embedding": best_entry["w_embedding"],
            "w_bm25": best_entry["w_bm25"],
        },
        "selection_criterion": "ndcg@10 (tie-breakers: mrr@10, recall@10)",
        "num_grid_candidates": len(grid_results),
        "num_queries": len(records),
        "num_agents": len(agents),
        "elapsed_seconds": elapsed,
        "metrics": best_entry["metrics"],
    }
    _write_json(output_dir / "metrics" / "rrf.json", rrf_report)
    _write_json(
        output_dir / "metrics" / "rrf_grid_search.json",
        {
            "k_values": list(k_values),
            "vec_weights": list(vec_weights),
            "selection_criterion": rrf_report["selection_criterion"],
            "best": best_entry,
            "grid": grid_results,
        },
    )
    return rrf_report, grid_results


def write_summary(output_dir: Path, data_dir: Path, split: str) -> dict:
    groups = ("embedding", "random", "bm25", "rrf")
    reports = {
        name: json.loads((output_dir / "metrics" / f"{name}.json").read_text(encoding="utf-8"))
        for name in groups
    }
    grid_data = json.loads((output_dir / "metrics" / "rrf_grid_search.json").read_text(encoding="utf-8"))
    summary = {
        "dataset": f"{data_dir.as_posix()}/{split}.jsonl",
        "num_queries": reports["embedding"]["num_queries"],
        "num_agents": reports["embedding"]["num_agents"],
        "groups": reports,
    }
    _write_json(output_dir / "metrics" / "summary.json", summary)

    md_lines = [
        "# Part I 测试集推荐系统基线与 RRF 融合评测报告",
        "",
        "## 实验配置",
        "",
        "| 配置项 | 参数值 |",
        "| --- | --- |",
        f"| 数据集 | `{data_dir.as_posix()}/{split}.jsonl` |",
        f"| 查询数量 | {summary['num_queries']} |",
        f"| 候选 Agent 数量 | {summary['num_agents']} |",
        "| 候选文本输入 | `name + description + strengths`（来源 `data/llms.jsonl`） |",
        f"| 向量模型 | `{reports['embedding']['model']}` (dim={reports['embedding']['embedding_dim']}) |",
        f"| 随机组种子 | `{reports['random']['seed']}` |",
        f"| BM25 算法 | `{reports['bm25']['algorithm']}` |",
        f"| RRF 参数网格 | `k` ∈ `{grid_data['k_values']}`, `w_embedding` ∈ `{grid_data['vec_weights']}` |",
        (
            f"| RRF 选定参数 | `k={reports['rrf']['selected_params']['k']}`, "
            f"`w_embedding={reports['rrf']['selected_params']['w_embedding']}`, "
            f"`w_bm25={reports['rrf']['selected_params']['w_bm25']}` |"
        ),
        "",
        "## 核心指标对比（@10 与全量 MRR）",
        "",
        "| 实验组 | NDCG@10 | MRR@10 | MAP@10 | Recall@10 | Precision@10 | F1@10 | HitRate@10 | MRR (Full) |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]

    display_names = {
        "embedding": "Embedding (`qwen3.7-text-embedding-flash`)",
        "random": f"Random (`seed={reports['random']['seed']}`)",
        "bm25": "BM25 (`BM25Okapi`)",
        "rrf": (
            f"RRF (`k={reports['rrf']['selected_params']['k']}`, "
            f"`w_emb={reports['rrf']['selected_params']['w_embedding']}`, "
            f"`w_bm25={reports['rrf']['selected_params']['w_bm25']}`)"
        ),
    }

    for name in groups:
        m = reports[name]["metrics"]
        md_lines.append(
            f"| {display_names[name]} | {m['ndcg@10']:.4f} | {m['mrr@10']:.4f} | {m['map@10']:.4f} | "
            f"{m['recall@10']:.4f} | {m['precision@10']:.4f} | {m['f1@10']:.4f} | "
            f"{m['hit_rate@10']:.4f} | {m['mrr']:.4f} |"
        )

    md_lines.extend(["", "## 多截断位置指标明细（@1 / @5 / @10 / @20）", ""])
    for cutoff in DEFAULT_CUTOFFS:
        md_lines.extend([
            f"### @{cutoff}",
            "",
            f"| 实验组 | NDCG@{cutoff} | MRR@{cutoff} | MAP@{cutoff} | Recall@{cutoff} | Precision@{cutoff} | F1@{cutoff} | HitRate@{cutoff} |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ])
        for name in groups:
            m = reports[name]["metrics"]
            md_lines.append(
                f"| {display_names[name]} | {m[f'ndcg@{cutoff}']:.4f} | {m[f'mrr@{cutoff}']:.4f} | "
                f"{m[f'map@{cutoff}']:.4f} | {m[f'recall@{cutoff}']:.4f} | {m[f'precision@{cutoff}']:.4f} | "
                f"{m[f'f1@{cutoff}']:.4f} | {m[f'hit_rate@{cutoff}']:.4f} |"
            )
        md_lines.append("")

    md_lines.extend([
        "## RRF 参数挑选结果（Top 10 组合）",
        "",
        f"挑选准则：`{grid_data['selection_criterion']}`，共评估 {len(grid_data['grid'])} 组参数。",
        "",
        "| 排名 | k | w_embedding | w_bm25 | NDCG@10 | MRR@10 | MAP@10 | Recall@10 | HitRate@10 |",
        "| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    for rank_idx, item in enumerate(grid_data["grid"][:10], start=1):
        m = item["metrics"]
        md_lines.append(
            f"| {rank_idx} | {item['k']} | {item['w_embedding']:.1f} | {item['w_bm25']:.1f} | "
            f"{m['ndcg@10']:.4f} | {m['mrr@10']:.4f} | {m['map@10']:.4f} | "
            f"{m['recall@10']:.4f} | {m['hit_rate@10']:.4f} |"
        )

    md_lines.extend([
        "",
        "## 结果产物目录",
        "",
        "- `raw/embedding_scores.jsonl`：向量检索每条查询的原始余弦相似度与全量排序",
        "- `raw/bm25_scores.jsonl`：BM25 每条查询的原始打分与全量排序",
        "- `raw/random_scores.jsonl`：随机种子组每条查询的全量排序",
        "- `raw/rrf_scores.jsonl`：最优 RRF 参数每条查询的融合打分与全量排序",
        "- `raw/embeddings_cache.npz`：向量接口返回的原始向量矩阵缓存",
        "- `metrics/embedding.json`、`metrics/random.json`、`metrics/bm25.json`、`metrics/rrf.json`：各组指标明细",
        "- `metrics/rrf_grid_search.json`：RRF 参数网格全部评测记录",
        "- `metrics/summary.json`：四组横向汇总 JSON",
        "",
    ])

    (output_dir / "summary.md").write_text("\n".join(md_lines), encoding="utf-8")
    return summary


def _write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Part I 推荐系统基线与 RRF 融合评测")
    parser.add_argument("stage", choices=("first-pass", "rrf", "all"), default="all", nargs="?")
    parser.add_argument("--data", type=Path, default=Path("data/part1"))
    parser.add_argument("--llms", type=Path, default=Path("data/llms.jsonl"))
    parser.add_argument("--split", choices=("valid", "test"), default="test")
    parser.add_argument("--model", default="qwen3.7-text-embedding-flash")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--batch-size", type=int, default=10)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--output-dir", type=Path, default=Path("results/part1_test"))
    parser.add_argument("--force-embed", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    agents, records = load_prepared(args.data, args.split)
    agents = sorted(agents, key=lambda row: row["id"])
    (args.output_dir / "raw").mkdir(parents=True, exist_ok=True)
    (args.output_dir / "metrics").mkdir(parents=True, exist_ok=True)

    if args.stage in ("first-pass", "all"):
        llm_profiles = load_llm_profiles(args.llms)
        agent_texts = [format_agent_profile(agent, llm_profiles) for agent in agents]
        emb_report = run_embedding_baseline(
            agents, agent_texts, records, model=args.model, batch_size=args.batch_size,
            workers=args.workers, output_dir=args.output_dir, force_embed=args.force_embed,
        )
        print("Embedding:", json.dumps(emb_report["metrics"], ensure_ascii=False), flush=True)
        rand_report = run_random_baseline(agents, records, seed=args.seed, output_dir=args.output_dir)
        print("Random:", json.dumps(rand_report["metrics"], ensure_ascii=False), flush=True)
        bm25_report = run_bm25_baseline(agents, agent_texts, records, output_dir=args.output_dir)
        print("BM25:", json.dumps(bm25_report["metrics"], ensure_ascii=False), flush=True)

    if args.stage in ("rrf", "all"):
        rrf_report, _ = run_rrf_stage(agents, records, output_dir=args.output_dir)
        print("RRF:", json.dumps(rrf_report["selected_params"], ensure_ascii=False),
              json.dumps(rrf_report["metrics"], ensure_ascii=False), flush=True)
        write_summary(args.output_dir, args.data, args.split)


if __name__ == "__main__":
    main()
