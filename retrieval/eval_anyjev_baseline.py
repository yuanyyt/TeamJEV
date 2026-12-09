from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

from anyjev import Decider, Question
import pytrio as trio

from data import load_prepared
from prepare_data import read_jsonl
from retrieval.metrics import aggregate_metrics, compute_metrics
from retrieval.pytrio_anyjev_backend import PyTRIOBackend


QUESTION_TEXT = "Select the single best backbone LLM for handling the user request."


def load_llm_profiles(path: Path) -> dict[str, dict]:
    rows = read_jsonl(path)
    if not rows:
        raise ValueError(f"模型档案为空: {path}")
    return {row["name"]: row for row in rows}


def format_option_text(llm_name: str, llm_profiles: dict[str, dict], max_desc_chars: int = 160) -> str:
    profile = llm_profiles.get(llm_name)
    if not profile:
        raise KeyError(f"llms.jsonl 中缺少模型档案: {llm_name}")
    desc = (profile.get("description") or "").strip()
    if len(desc) > max_desc_chars:
        desc = desc[:max_desc_chars].rstrip() + "..."
    strengths = ", ".join((profile.get("strengths") or [])[:5])
    return f"{llm_name} | {desc} | Strengths: {strengths}"


def rerank_with_probs(cf_ranking: list[str], top_k: int, probs: list[float]) -> list[str]:
    if len(probs) != top_k:
        raise ValueError(f"概率数量 {len(probs)} 与 top_k={top_k} 不一致")
    head = cf_ranking[:top_k]
    tail = cf_ranking[top_k:]
    # 概率相同时保留原 CF 顺序
    order = sorted(range(top_k), key=lambda i: (-float(probs[i]), i))
    return [head[i] for i in order] + tail


def load_existing_records(path: Path) -> dict[str, dict]:
    if not path.exists():
        return {}
    out: dict[str, dict] = {}
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                row = json.loads(line)
                out[row["query_id"]] = row
    return out


def append_jsonl(path: Path, row: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(row, ensure_ascii=False) + "\n")


def evaluate_level(
    level: str,
    decider: Decider,
    records: list[dict],
    cf_rankings: dict[str, list[str]],
    aid_to_llm: dict[str, str],
    llm_profiles: dict[str, dict],
    top_k: int,
    max_desc_chars: int,
    raw_path: Path,
    cutoffs: tuple[int, ...],
) -> dict:
    existing = load_existing_records(raw_path)
    metric_rows: list[dict[str, float]] = []
    flips = 0
    shifts_total = 0
    shifts_count = 0
    started = time.perf_counter()

    for idx, record in enumerate(records, start=1):
        qid = record["id"]
        positives = set(record["positives"])
        cf_ranked = cf_rankings[qid]
        if qid in existing:
            row = existing[qid]
            ranked = row["ranking"]
        else:
            head_ids = cf_ranked[:top_k]
            options = tuple(format_option_text(aid_to_llm[aid], llm_profiles, max_desc_chars) for aid in head_ids)
            question = Question(kind="choice", text=QUESTION_TEXT, options=options, name="best_agent")
            decision_set = decider.decide(record["query"], [question], level=level)
            decision = decision_set["best_agent"]
            probs = [float(p) for p in decision.probs]
            ranked = rerank_with_probs(cf_ranked, top_k, probs)
            diag = dict(decision.diagnostics) if isinstance(decision.diagnostics, dict) else {}
            row = {
                "query_id": qid,
                "level": level,
                "top_k": top_k,
                "top_ids": head_ids,
                "probs": probs,
                "ranking": ranked,
                "diagnostics": {
                    k: (float(v) if isinstance(v, (int, float)) else v)
                    for k, v in diag.items()
                    if isinstance(v, (int, float, bool, str))
                },
            }
            append_jsonl(raw_path, row)

        metric_rows.append(compute_metrics(ranked, positives, cutoffs=cutoffs))
        diag_row = row.get("diagnostics") or {}
        if diag_row.get("order_flip_l0"):
            flips += 1
        if "shifts_used" in diag_row:
            shifts_total += int(diag_row["shifts_used"])
            shifts_count += 1
        if idx % 10 == 0 or idx == len(records):
            agg_now = aggregate_metrics(metric_rows)
            print(
                f"[{level}] {idx}/{len(records)} | NDCG@10={agg_now['ndcg@10']:.4f} "
                f"R@10={agg_now['recall@10']:.4f} MRR@10={agg_now['mrr@10']:.4f} "
                f"Hit@10={agg_now['hit_rate@10']:.4f}",
                flush=True,
            )

    elapsed = time.perf_counter() - started
    return {
        "level": level,
        "num_queries": len(records),
        "top_k": top_k,
        "elapsed_seconds": elapsed,
        "order_flip_rate": flips / len(records) if records else 0.0,
        "mean_shifts_used": shifts_total / shifts_count if shifts_count else 1.0,
        "metrics": aggregate_metrics(metric_rows),
    }


def write_summary(output_dir: Path, report: dict) -> None:
    groups = report["groups"]
    cutoffs = tuple(report["cutoffs"])
    lines = [
        "# PyTRIO（Qwen/Qwen3.5-4B）AnyJev 无训练基线小范围评测报告",
        "",
        "## 实验配置",
        "",
        "| 配置项 | 参数值 |",
        "| --- | --- |",
        f"| 数据集 | `{report['dataset']}`（前 {report['num_queries']} 条查询） |",
        f"| 初筛来源 | CF 双塔 `TwoTowerTFIDF` Top-{report['top_k']} |",
        f"| 基座模型 | `{report['base_model']}`（PyTRIO 远端推理） |",
        f"| L0 旋转配置 | `prior={report['l0_config']['prior']}`, `max_permutations={report['l0_config']['max_permutations']}`, `adaptive_shifts={report['l0_config']['adaptive_shifts']}`, `canonical_order=True` |",
        f"| 远端请求统计 | `sample_async={report['backend_stats']['sample_calls']}`, `compute_logprobs_async={report['backend_stats']['fallback_logprob_calls']}` |",
        "",
        "## 核心指标对比（@10 与全量 MRR）",
        "",
        "| 实验组 | NDCG@10 | MRR@10 | MAP@10 | Recall@10 | Precision@10 | F1@10 | HitRate@10 | MRR (Full) |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name, info in groups.items():
        m = info["metrics"]
        lines.append(
            f"| {name} | {m['ndcg@10']:.4f} | {m['mrr@10']:.4f} | {m['map@10']:.4f} | "
            f"{m['recall@10']:.4f} | {m['precision@10']:.4f} | {m['f1@10']:.4f} | "
            f"{m['hit_rate@10']:.4f} | {m['mrr']:.4f} |"
        )

    lines.extend(["", "## 多截断位置明细", ""])
    for k in cutoffs:
        lines.extend([
            f"### @{k}",
            "",
            f"| 实验组 | NDCG@{k} | MRR@{k} | MAP@{k} | Recall@{k} | Precision@{k} | F1@{k} | HitRate@{k} |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ])
        for name, info in groups.items():
            m = info["metrics"]
            lines.append(
                f"| {name} | {m[f'ndcg@{k}']:.4f} | {m[f'mrr@{k}']:.4f} | {m[f'map@{k}']:.4f} | "
                f"{m[f'recall@{k}']:.4f} | {m[f'precision@{k}']:.4f} | {m[f'f1@{k}']:.4f} | "
                f"{m[f'hit_rate@{k}']:.4f} |"
            )
        lines.append("")

    (output_dir / "summary.md").write_text("\n".join(lines), encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="PyTRIO Qwen3.5-4B AnyJev 无训练重排基线评测")
    parser.add_argument("--data", type=Path, default=Path("data/part1"))
    parser.add_argument("--split", choices=("valid", "test"), default="test")
    parser.add_argument("--llms", type=Path, default=Path("data/llms.jsonl"))
    parser.add_argument("--cf-scores", type=Path, default=Path("results/cf_twotower/part1_test_scores.jsonl"))
    parser.add_argument("--base-model", default="Qwen/Qwen3.5-4B")
    parser.add_argument("--top-k", type=int, default=26)
    parser.add_argument("--max-samples", type=int, default=50)
    parser.add_argument("--levels", nargs="+", choices=("raw", "L0"), default=["raw", "L0"])
    parser.add_argument("--prior", choices=("none", "content_free", "batch"), default="content_free")
    parser.add_argument("--max-permutations", type=int, default=6)
    parser.add_argument("--adaptive-shifts", type=int, default=1)
    parser.add_argument("--max-concurrency", type=int, default=16)
    parser.add_argument("--max-desc-chars", type=int, default=160)
    parser.add_argument("--output-dir", type=Path, default=Path("results/anyjev_part1_test"))
    args = parser.parse_args()
    if not 2 <= args.top_k <= 26:
        parser.error("AnyJev 字母读出要求 2 <= top-k <= 26")
    return args


def main() -> None:
    args = parse_args()
    agents, records = load_prepared(args.data, args.split)
    if args.max_samples > 0:
        records = records[:args.max_samples]
    aid_to_llm = {agent["id"]: agent["llm"] for agent in agents}
    llm_profiles = load_llm_profiles(args.llms)
    cf_rows = read_jsonl(args.cf_scores)
    cf_rankings = {row["query_id"]: row["ranking"] for row in cf_rows}

    cutoffs = tuple(k for k in (1, 5, 10, 20, 26) if k <= args.top_k)
    cf_metric_rows = [
        compute_metrics(cf_rankings[record["id"]], set(record["positives"]), cutoffs=cutoffs)
        for record in records
    ]
    groups: dict[str, dict] = {
        f"CF TwoTower (Top-{args.top_k} 原序)": {
            "num_queries": len(records),
            "top_k": args.top_k,
            "metrics": aggregate_metrics(cf_metric_rows),
        }
    }

    sampling_client = trio.ServiceClient().create_sampling_client(base_model=args.base_model)
    backend = PyTRIOBackend(
        sampling_client,
        model_name=args.base_model,
        max_concurrency=args.max_concurrency,
        topk_probe=20,
    )

    for level in args.levels:
        if level == "raw":
            decider = Decider(backend, level="raw", prior="none")
            label = f"AnyJev raw ({args.base_model}, Top-{args.top_k})"
        else:
            decider = Decider(
                backend,
                level="L0",
                prior=args.prior,
                cf_probes=("N/A",),
                max_permutations=args.max_permutations,
                adaptive_shifts=bool(args.adaptive_shifts),
                canonical_order=True,
            )
            label = f"AnyJev L0 ({args.base_model}, Top-{args.top_k})"
        raw_path = args.output_dir / "raw" / f"{level.lower()}_top{args.top_k}_n{len(records)}.jsonl"
        groups[label] = evaluate_level(
            level=level,
            decider=decider,
            records=records,
            cf_rankings=cf_rankings,
            aid_to_llm=aid_to_llm,
            llm_profiles=llm_profiles,
            top_k=args.top_k,
            max_desc_chars=args.max_desc_chars,
            raw_path=raw_path,
            cutoffs=cutoffs,
        )

    report = {
        "dataset": f"{args.data.as_posix()}/{args.split}.jsonl",
        "num_queries": len(records),
        "top_k": args.top_k,
        "cutoffs": list(cutoffs),
        "base_model": args.base_model,
        "l0_config": {
            "prior": args.prior,
            "max_permutations": args.max_permutations,
            "adaptive_shifts": bool(args.adaptive_shifts),
            "canonical_order": True,
        },
        "backend_stats": {
            "sample_calls": backend.sample_calls,
            "fallback_logprob_calls": backend.fallback_logprob_calls,
        },
        "groups": groups,
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "metrics.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    write_summary(args.output_dir, report)
    print(json.dumps({k: v["metrics"]["ndcg@10"] for k, v in groups.items()}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
