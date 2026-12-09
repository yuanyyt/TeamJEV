from __future__ import annotations

import math


DEFAULT_CUTOFFS = (1, 5, 10, 20)


def compute_metrics(
    ranked: list[str],
    positives: set[str],
    cutoffs: tuple[int, ...] = DEFAULT_CUTOFFS,
) -> dict[str, float]:
    if not ranked or not positives:
        raise ValueError("候选排序或正例集合不能为空")
    max_k = max(cutoffs)
    if len(ranked) < max_k:
        raise ValueError(f"候选数量 {len(ranked)} 小于最大截断长度 {max_k}")

    result: dict[str, float] = {}
    for k in cutoffs:
        hits = [int(agent_id in positives) for agent_id in ranked[:k]]
        hit_count = sum(hits)
        precision = hit_count / k
        recall = hit_count / len(positives)
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        dcg = sum(hit / math.log2(index + 2) for index, hit in enumerate(hits))
        idcg = sum(1.0 / math.log2(index + 2) for index in range(min(k, len(positives))))
        first = next((index + 1 for index, hit in enumerate(hits) if hit), None)
        running_hits = 0
        ap_sum = 0.0
        for index, hit in enumerate(hits):
            if hit:
                running_hits += 1
                ap_sum += running_hits / (index + 1)
        avg_precision = ap_sum / min(k, len(positives))
        result[f"precision@{k}"] = precision
        result[f"recall@{k}"] = recall
        result[f"f1@{k}"] = f1
        result[f"ndcg@{k}"] = dcg / idcg
        result[f"mrr@{k}"] = 1.0 / first if first else 0.0
        result[f"map@{k}"] = avg_precision
        result[f"hit_rate@{k}"] = 1.0 if hit_count > 0 else 0.0

    full_first = next((index + 1 for index, agent_id in enumerate(ranked) if agent_id in positives), None)
    result["mrr"] = 1.0 / full_first if full_first else 0.0
    return result


def aggregate_metrics(rows: list[dict[str, float]]) -> dict[str, float]:
    if not rows:
        raise ValueError("指标记录列表不能为空")
    names = list(rows[0].keys())
    return {name: sum(row[name] for row in rows) / len(rows) for name in names}
