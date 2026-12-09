from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import pickle
import random
import time

import numpy as np
from scipy import sparse as sp
from sklearn.preprocessing import normalize
import torch

from retrieval.metrics import aggregate_metrics, compute_metrics
from retrieval.train_cf_twotower import (
    PARTS,
    PART_TO_IDX,
    POS_TOPK_BY_PART,
    TwoTowerTFIDF,
    _format_llm_text,
    _write_json,
    encode_agents_batched,
    load_cf_bundle,
)


def stable_seed_from_qid(qid: str, rng_seed: int) -> int:
    digest = hashlib.blake2b(str(qid).encode("utf-8"), digest_size=8).digest()
    q_seed = int.from_bytes(digest, byteorder="little", signed=False)
    return (q_seed ^ (int(rng_seed) * 16777619)) & 0xFFFFFFFF


def rebuild_sparse_matrices(bundle: dict, vocab: dict, vectorizers: dict, max_tools_per_agent: int = 8) -> dict:
    q_ids = vocab["q_ids"]
    a_ids = vocab["a_ids"]
    llm_vocab = vocab["llm_vocab"]
    tool_id_vocab = vocab["tool_id_vocab"]
    all_questions = bundle["all_questions"]
    all_agents = bundle["all_agents"]
    tools_map = bundle["tools"]
    llms_map = bundle["llms"]

    q_vec = vectorizers["q_vec"]
    model_vec = vectorizers["model_vec"]
    tool_vec = vectorizers["tool_vec"]

    all_q_texts = [all_questions[qid]["input"] for qid in q_ids]
    Q_csr = normalize(q_vec.transform(all_q_texts), norm="l2", axis=1).astype(np.float32)

    model_texts = []
    llm_ids_raw = []
    tool_lists = []
    for aid in a_ids:
        aobj = all_agents[aid]
        llm_name = (aobj.get("M") or {}).get("name") or ""
        model_texts.append(_format_llm_text(llm_name, llms_map))
        llm_ids_raw.append(llm_name)
        tool_lists.append((aobj.get("T") or {}).get("tools") or [])

    A_model_csr = normalize(model_vec.transform(model_texts), norm="l2", axis=1).astype(np.float32)

    tool_names = sorted(tools_map.keys())
    tool_name_to_col = {name: idx for idx, name in enumerate(tool_names)}
    tool_texts = [f"{name} {tools_map[name].get('description', '')}".strip() for name in tool_names]
    tool_tfidf = tool_vec.transform(tool_texts).astype(np.float32)

    rows: list[int] = []
    cols: list[int] = []
    vals: list[float] = []
    for agent_row, t_list in enumerate(tool_lists):
        valid_cols = [tool_name_to_col[t] for t in t_list if t in tool_name_to_col]
        if not valid_cols:
            continue
        weight = 1.0 / len(valid_cols)
        for col in valid_cols:
            rows.append(agent_row)
            cols.append(col)
            vals.append(weight)

    agent_tool_agg = sp.csr_matrix(
        (np.asarray(vals, dtype=np.float32), (rows, cols)),
        shape=(len(a_ids), len(tool_names)),
        dtype=np.float32,
    )
    A_tool_csr = normalize(agent_tool_agg @ tool_tfidf, norm="l2", axis=1).astype(np.float32)
    A_csr = sp.hstack([A_model_csr, A_tool_csr], format="csr", dtype=np.float32)

    llm_to_idx = {name: idx for idx, name in enumerate(llm_vocab)}
    agent_llm_idx = np.asarray([llm_to_idx.get(name, 0) for name in llm_ids_raw], dtype=np.int64)

    tool_to_id = {name: idx for idx, name in enumerate(tool_id_vocab)}
    max_t = min(max((len(lst) for lst in tool_lists), default=1), max_tools_per_agent)
    max_t = max(max_t, 1)
    agent_tool_idx_padded = np.zeros((len(a_ids), max_t), dtype=np.int64)
    agent_tool_mask = np.zeros((len(a_ids), max_t), dtype=np.float32)
    for i, lst in enumerate(tool_lists):
        for j, name in enumerate(lst[:max_t]):
            agent_tool_idx_padded[i, j] = tool_to_id.get(name, 0)
            agent_tool_mask[i, j] = 1.0

    return {
        "q_ids": q_ids,
        "a_ids": a_ids,
        "qid2idx": {qid: idx for idx, qid in enumerate(q_ids)},
        "aid2idx": {aid: idx for idx, aid in enumerate(a_ids)},
        "Q_csr": Q_csr,
        "A_csr": A_csr,
        "agent_llm_idx": agent_llm_idx,
        "agent_tool_idx_padded": agent_tool_idx_padded,
        "agent_tool_mask": agent_tool_mask,
    }


@torch.no_grad()
def encode_queries_with_part(
    encoder: TwoTowerTFIDF,
    Q_csr: sp.csr_matrix,
    q_indices: list[int],
    device: torch.device,
    part_idx_value: int | None = None,
    batch_size: int = 2048,
) -> np.ndarray:
    encoder.eval()
    outputs = []
    for start in range(0, len(q_indices), batch_size):
        batch_idx = q_indices[start:start + batch_size]
        qv = torch.from_numpy(Q_csr[batch_idx].toarray()).to(device)
        if part_idx_value is None:
            qe = encoder.encode_q(qv, q_idx=None, part_idx=None)
        else:
            p_t = torch.full((len(batch_idx),), part_idx_value, dtype=torch.long, device=device)
            qe = encoder.encode_q(qv, q_idx=None, part_idx=p_t)
        outputs.append(qe.cpu().numpy())
    return np.vstack(outputs).astype(np.float32)


def evaluate_global_sampled(
    query_embs: np.ndarray,
    all_agent_embs: np.ndarray,
    a_ids: list[str],
    aid2idx: dict[str, int],
    all_rankings: dict[str, list[str]],
    eval_qids: list[str],
    pos_topk: int,
    cand_size: int,
    rng_seed: int = 123,
) -> dict[str, float]:
    num_agents = len(a_ids)
    metric_rows: list[dict[str, float]] = []
    for row_idx, qid in enumerate(eval_qids):
        gt_list = [aid for aid in all_rankings[qid][:pos_topk] if aid in aid2idx]
        if not gt_list:
            continue
        rel_set = set(gt_list)
        rnd = random.Random(stable_seed_from_qid(qid, rng_seed))
        need_neg = max(0, cand_size - len(gt_list))
        neg_set: set[str] = set()
        while len(neg_set) < need_neg:
            pick = a_ids[rnd.randrange(num_agents)]
            if pick not in rel_set:
                neg_set.add(pick)
        cand_ids = gt_list + list(neg_set)
        cand_indices = [aid2idx[aid] for aid in cand_ids]
        scores = query_embs[row_idx] @ all_agent_embs[cand_indices].T
        order = np.argsort(-scores, kind="mergesort")
        ranked = [cand_ids[i] for i in order]
        metric_rows.append(compute_metrics(ranked, rel_set, cutoffs=(10,)))
    return aggregate_metrics(metric_rows)


def evaluate_paper2_table9(
    query_embs: np.ndarray,
    part1_agent_embs: np.ndarray,
    part1_aids: list[str],
    all_rankings: dict[str, list[str]],
    qids: list[str],
    ks: tuple[int, ...] = (5, 10, 15, 20, 50),
) -> dict[int, dict[str, float]]:
    scores_matrix = query_embs @ part1_agent_embs.T
    agg: dict[int, dict[str, float]] = {
        k: {"P": 0.0, "R": 0.0, "Hit": 0.0, "All": 0.0, "MRR": 0.0, "MAP": 0.0, "nDCG_graded": 0.0, "nDCG_binary": 0.0}
        for k in ks
    }
    max_k = max(ks)
    count = 0
    for row_idx, qid in enumerate(qids):
        gt_ordered = all_rankings[qid][:POS_TOPK_BY_PART["PartI"]]
        if not gt_ordered:
            continue
        rel_set = set(gt_ordered)
        rel_gain = {aid: 1.0 / math.log2(rank + 1) for rank, aid in enumerate(gt_ordered, start=1)}
        ideal_gains = sorted(rel_gain.values(), reverse=True)

        row_scores = scores_matrix[row_idx]
        order = np.argsort(-row_scores, kind="mergesort")[:max_k]
        ranked = [part1_aids[i] for i in order]

        for k in ks:
            top = ranked[:k]
            hits = [1 if aid in rel_set else 0 for aid in top]
            hit_count = sum(hits)
            agg[k]["P"] += hit_count / k
            agg[k]["R"] += hit_count / len(rel_set)
            agg[k]["Hit"] += 1.0 if hit_count > 0 else 0.0
            agg[k]["All"] += 1.0 if hit_count == len(rel_set) else 0.0

            first = next((i + 1 for i, h in enumerate(hits) if h), None)
            agg[k]["MRR"] += 1.0 / first if first else 0.0

            running = 0
            ap = 0.0
            for i, h in enumerate(hits):
                if h:
                    running += 1
                    ap += running / (i + 1)
            agg[k]["MAP"] += ap / min(k, len(rel_set))

            dcg_bin = sum(h / math.log2(i + 2) for i, h in enumerate(hits))
            idcg_bin = sum(1.0 / math.log2(i + 2) for i in range(min(k, len(rel_set))))
            agg[k]["nDCG_binary"] += dcg_bin / idcg_bin

            dcg_g = sum(rel_gain.get(aid, 0.0) / math.log2(i + 2) for i, aid in enumerate(top))
            idcg_g = sum(ideal_gains[i] / math.log2(i + 2) for i in range(min(k, len(ideal_gains))))
            agg[k]["nDCG_graded"] += dcg_g / idcg_g
        count += 1

    for k in ks:
        for name in agg[k]:
            agg[k][name] /= count
    return agg


def write_report(path: Path, report: dict) -> None:
    p1_1000_auto = report["paper1_global_pool_1000_auto_gate"]
    p1_1000_oracle = report["paper1_global_pool_1000_true_part"]
    p1_100_auto = report["paper1_global_pool_100_auto_gate"]
    t9_all_auto = report["paper2_table9_all_23073_auto_gate"]
    t9_all_oracle = report["paper2_table9_all_23073_true_part"]
    t9_test_oracle = report["paper2_table9_test_2308_true_part"]

    lines = [
        "# 本地 CF 双塔模型按论文评测口径复测报告",
        "",
        f"检查点：`{report['checkpoint']}`（设备：`{report['device']}`，耗时：`{report['elapsed_seconds']:.2f}s`）",
        "",
        "## 一、论文一（AgentSelect Table 2）评测口径对比",
        "",
        "口径：从合并后的全量 79,154 个候选 agent 中采样负例，固定候选池 `cand_size=1000`（官方脚本默认另有 `cand_size=100`），计算 `@10` 指标。",
        "",
        "### `cand_size=1000`（论文一 Appendix F 主口径）",
        "",
        "| 数据部分 | 评测方式 | Precision@10 | Recall@10 | F1@10 | nDCG@10 | MRR@10 |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: |",
        f"| Part I (`valid+test`, 4615) | 本地模型 (`part_idx=None` 自动门控) | {p1_1000_auto['PartI']['precision@10']:.4f} | {p1_1000_auto['PartI']['recall@10']:.4f} | {p1_1000_auto['PartI']['f1@10']:.4f} | {p1_1000_auto['PartI']['ndcg@10']:.4f} | {p1_1000_auto['PartI']['mrr@10']:.4f} |",
        f"| Part I (`valid+test`, 4615) | 本地模型 (`part_idx=PartI` 真实路由) | {p1_1000_oracle['PartI']['precision@10']:.4f} | {p1_1000_oracle['PartI']['recall@10']:.4f} | {p1_1000_oracle['PartI']['f1@10']:.4f} | {p1_1000_oracle['PartI']['ndcg@10']:.4f} | {p1_1000_oracle['PartI']['mrr@10']:.4f} |",
        "| Part I | 论文一 Table 2 (`TwoTower TF-IDF`) | 0.4063 | 0.4149 | 0.4095 | 0.4422 | 0.6791 |",
        f"| Part II (`valid`, 15227) | 本地模型 (`part_idx=None` 自动门控) | {p1_1000_auto['PartII']['precision@10']:.4f} | {p1_1000_auto['PartII']['recall@10']:.4f} | {p1_1000_auto['PartII']['f1@10']:.4f} | {p1_1000_auto['PartII']['ndcg@10']:.4f} | {p1_1000_auto['PartII']['mrr@10']:.4f} |",
        f"| Part II (`valid`, 15227) | 本地模型 (`part_idx=PartII` 真实路由) | {p1_1000_oracle['PartII']['precision@10']:.4f} | {p1_1000_oracle['PartII']['recall@10']:.4f} | {p1_1000_oracle['PartII']['f1@10']:.4f} | {p1_1000_oracle['PartII']['ndcg@10']:.4f} | {p1_1000_oracle['PartII']['mrr@10']:.4f} |",
        "| Part II | 论文一 Table 2 (`TwoTower TF-IDF`) | 0.0989 | 0.9890 | 0.1798 | 0.9663 | 0.9588 |",
        f"| Part III (`valid`, 2304) | 本地模型 (`part_idx=None` 自动门控) | {p1_1000_auto['PartIII']['precision@10']:.4f} | {p1_1000_auto['PartIII']['recall@10']:.4f} | {p1_1000_auto['PartIII']['f1@10']:.4f} | {p1_1000_auto['PartIII']['ndcg@10']:.4f} | {p1_1000_auto['PartIII']['mrr@10']:.4f} |",
        f"| Part III (`valid`, 2304) | 本地模型 (`part_idx=PartIII` 真实路由) | {p1_1000_oracle['PartIII']['precision@10']:.4f} | {p1_1000_oracle['PartIII']['recall@10']:.4f} | {p1_1000_oracle['PartIII']['f1@10']:.4f} | {p1_1000_oracle['PartIII']['ndcg@10']:.4f} | {p1_1000_oracle['PartIII']['mrr@10']:.4f} |",
        "| Part III | 论文一 Table 2 (`TwoTower TF-IDF`) | 0.4268 | 0.8536 | 0.5691 | 0.8427 | 0.9005 |",
        "",
        "### `cand_size=100`（官方脚本默认采样参数对照，`part_idx=None`）",
        "",
        "| 数据部分 | Precision@10 | Recall@10 | F1@10 | nDCG@10 | MRR@10 |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
        f"| Part I (`valid+test`, 4615) | {p1_100_auto['PartI']['precision@10']:.4f} | {p1_100_auto['PartI']['recall@10']:.4f} | {p1_100_auto['PartI']['f1@10']:.4f} | {p1_100_auto['PartI']['ndcg@10']:.4f} | {p1_100_auto['PartI']['mrr@10']:.4f} |",
        f"| Part II (`valid`, 15227) | {p1_100_auto['PartII']['precision@10']:.4f} | {p1_100_auto['PartII']['recall@10']:.4f} | {p1_100_auto['PartII']['f1@10']:.4f} | {p1_100_auto['PartII']['ndcg@10']:.4f} | {p1_100_auto['PartII']['mrr@10']:.4f} |",
        f"| Part III (`valid`, 2304) | {p1_100_auto['PartIII']['precision@10']:.4f} | {p1_100_auto['PartIII']['recall@10']:.4f} | {p1_100_auto['PartIII']['f1@10']:.4f} | {p1_100_auto['PartIII']['ndcg@10']:.4f} | {p1_100_auto['PartIII']['mrr@10']:.4f} |",
        "",
        "## 二、论文二（AgentComposition Appendix J Table 9）评测口径对比",
        "",
        "口径：Part I 全量 23,073 条唯一查询，在 229 个 Part I 候选 LLM 上全量排序，按 `K = 5, 10, 15, 20, 50` 计算指标。",
        "",
        "### 全量 23,073 查询（本地模型 `part_idx=None` 自动门控）",
        "",
        "| K | P (%) | R (%) | Hit (%) | All (%) | MRR | MAP | nDCG (Graded) | nDCG (Binary) |",
        "| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for k in (5, 10, 15, 20, 50):
        m = t9_all_auto[str(k)]
        lines.append(
            f"| {k} | {m['P']*100:.2f} | {m['R']*100:.2f} | {m['Hit']*100:.2f} | {m['All']*100:.2f} | "
            f"{m['MRR']:.4f} | {m['MAP']:.4f} | {m['nDCG_graded']:.4f} | {m['nDCG_binary']:.4f} |"
        )

    lines.extend([
        "",
        "### 全量 23,073 查询（本地模型 `part_idx=PartI` 真实路由）",
        "",
        "| K | P (%) | R (%) | Hit (%) | All (%) | MRR | MAP | nDCG (Graded) | nDCG (Binary) |",
        "| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    for k in (5, 10, 15, 20, 50):
        m = t9_all_oracle[str(k)]
        lines.append(
            f"| {k} | {m['P']*100:.2f} | {m['R']*100:.2f} | {m['Hit']*100:.2f} | {m['All']*100:.2f} | "
            f"{m['MRR']:.4f} | {m['MAP']:.4f} | {m['nDCG_graded']:.4f} | {m['nDCG_binary']:.4f} |"
        )

    lines.extend([
        "",
        "### 仅未见测试集 2,308 查询（本地模型 `part_idx=PartI` 真实路由）",
        "",
        "| K | P (%) | R (%) | Hit (%) | All (%) | MRR | MAP | nDCG (Graded) | nDCG (Binary) |",
        "| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    for k in (5, 10, 15, 20, 50):
        m = t9_test_oracle[str(k)]
        lines.append(
            f"| {k} | {m['P']*100:.2f} | {m['R']*100:.2f} | {m['Hit']*100:.2f} | {m['All']*100:.2f} | "
            f"{m['MRR']:.4f} | {m['MAP']:.4f} | {m['nDCG_graded']:.4f} | {m['nDCG_binary']:.4f} |"
        )

    lines.extend([
        "",
        "### 论文二 Appendix J Table 9 原文数值参考",
        "",
        "| K | P (%) | R (%) | Hit (%) | All (%) | MRR | MAP | nDCG |",
        "| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        "| 5 | 69.43 | 35.43 | 94.75 | 0.00 | 0.8521 | 0.6387 | 0.6327 |",
        "| 10 | 56.21 | 57.07 | 97.95 | 3.61 | 0.8565 | 0.4877 | 0.6244 |",
        "| 15 | 45.30 | 68.81 | 98.99 | 13.15 | 0.8574 | 0.5519 | 0.6744 |",
        "| 20 | 37.57 | 76.01 | 99.45 | 23.00 | 0.8576 | 0.5816 | 0.7011 |",
        "| 50 | 18.29 | 92.34 | 99.91 | 64.63 | 0.8578 | 0.6250 | 0.7512 |",
        "",
    ])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="按论文评测口径重新评估已训练的 CF 双塔检查点")
    parser.add_argument("--data-root", type=Path, default=Path("data/cf_dataset"))
    parser.add_argument("--split-file", type=Path, default=Path("data/cf_dataset/splits/teamjev_no_leak_80_20.json"))
    parser.add_argument("--checkpoint", type=Path, default=Path("outputs/cf_twotower/best_model.pt"))
    parser.add_argument("--vectorizers", type=Path, default=Path("outputs/cf_twotower/vectorizers.pkl"))
    parser.add_argument("--output-dir", type=Path, default=Path("results/cf_twotower/paper_protocol"))
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()

    started = time.perf_counter()
    device = torch.device(args.device if args.device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu"))
    bundle = load_cf_bundle(args.data_root, args.split_file)
    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    with args.vectorizers.open("rb") as stream:
        vectorizers = pickle.load(stream)

    features = rebuild_sparse_matrices(bundle, ckpt["vocab"], vectorizers)
    dims = ckpt["dims"]
    encoder = TwoTowerTFIDF(
        d_q=dims["d_q"],
        d_a=dims["d_a"],
        num_tools=dims["num_tools"],
        num_llm_ids=dims["num_llm_ids"],
        agent_tool_idx_padded=torch.from_numpy(features["agent_tool_idx_padded"]).to(device),
        agent_tool_mask=torch.from_numpy(features["agent_tool_mask"]).to(device),
        agent_llm_idx=torch.from_numpy(features["agent_llm_idx"]).to(device),
        hid=dims["hid"],
        use_tool_id_emb=True,
        use_llm_id_emb=True,
        num_agents=dims["num_agents"],
        num_queries=dims["num_queries"],
        use_query_id_emb=False,
        use_agent_id_emb=False,
        num_parts=len(PARTS),
        use_part_emb=True,
        use_moe_q=True,
        use_part_aux_loss=True,
    ).to(device)
    encoder.load_state_dict({k: v.to(device) for k, v in ckpt["state_dict"].items()})
    encoder.eval()

    a_ids = features["a_ids"]
    aid2idx = features["aid2idx"]
    qid2idx = features["qid2idx"]
    all_agent_embs = encode_agents_batched(encoder, features["A_csr"], list(range(len(a_ids))), device)

    splits = bundle["splits"]
    eval_qids_by_part = {
        "PartI": splits["PartI"]["valid"] + splits["PartI"]["test"],
        "PartII": splits["PartII"]["valid"],
        "PartIII": splits["PartIII"]["valid"],
    }

    p1_1000_auto: dict[str, dict] = {}
    p1_1000_oracle: dict[str, dict] = {}
    p1_100_auto: dict[str, dict] = {}

    for part in PARTS:
        qids = eval_qids_by_part[part]
        q_indices = [qid2idx[qid] for qid in qids]
        q_embs_auto = encode_queries_with_part(encoder, features["Q_csr"], q_indices, device, part_idx_value=None)
        q_embs_oracle = encode_queries_with_part(encoder, features["Q_csr"], q_indices, device, part_idx_value=PART_TO_IDX[part])
        p1_1000_auto[part] = evaluate_global_sampled(
            q_embs_auto, all_agent_embs, a_ids, aid2idx, bundle["all_rankings"], qids, POS_TOPK_BY_PART[part], cand_size=1000
        )
        p1_1000_oracle[part] = evaluate_global_sampled(
            q_embs_oracle, all_agent_embs, a_ids, aid2idx, bundle["all_rankings"], qids, POS_TOPK_BY_PART[part], cand_size=1000
        )
        p1_100_auto[part] = evaluate_global_sampled(
            q_embs_auto, all_agent_embs, a_ids, aid2idx, bundle["all_rankings"], qids, POS_TOPK_BY_PART[part], cand_size=100
        )
        print(
            f"[Paper1 cand=1000] {part}: auto R@10={p1_1000_auto[part]['recall@10']:.4f} "
            f"nDCG@10={p1_1000_auto[part]['ndcg@10']:.4f} | "
            f"true_part R@10={p1_1000_oracle[part]['recall@10']:.4f} "
            f"nDCG@10={p1_1000_oracle[part]['ndcg@10']:.4f}",
            flush=True,
        )

    part1_aids = bundle["part_to_aids"]["PartI"]
    part1_agent_embs = all_agent_embs[[aid2idx[aid] for aid in part1_aids]]
    part1_all_qids = splits["PartI"]["train"] + splits["PartI"]["valid"] + splits["PartI"]["test"]
    part1_all_q_idx = [qid2idx[qid] for qid in part1_all_qids]
    q_embs_p1_all_auto = encode_queries_with_part(encoder, features["Q_csr"], part1_all_q_idx, device, part_idx_value=None)
    q_embs_p1_all_oracle = encode_queries_with_part(encoder, features["Q_csr"], part1_all_q_idx, device, part_idx_value=PART_TO_IDX["PartI"])

    t9_all_auto = evaluate_paper2_table9(q_embs_p1_all_auto, part1_agent_embs, part1_aids, bundle["all_rankings"], part1_all_qids)
    t9_all_oracle = evaluate_paper2_table9(q_embs_p1_all_oracle, part1_agent_embs, part1_aids, bundle["all_rankings"], part1_all_qids)

    part1_test_qids = splits["PartI"]["test"]
    part1_test_q_idx = [qid2idx[qid] for qid in part1_test_qids]
    q_embs_p1_test_oracle = encode_queries_with_part(encoder, features["Q_csr"], part1_test_q_idx, device, part_idx_value=PART_TO_IDX["PartI"])
    t9_test_oracle = evaluate_paper2_table9(q_embs_p1_test_oracle, part1_agent_embs, part1_aids, bundle["all_rankings"], part1_test_qids)

    elapsed = time.perf_counter() - started
    report = {
        "checkpoint": args.checkpoint.as_posix(),
        "device": str(device),
        "elapsed_seconds": elapsed,
        "paper1_global_pool_1000_auto_gate": p1_1000_auto,
        "paper1_global_pool_1000_true_part": p1_1000_oracle,
        "paper1_global_pool_100_auto_gate": p1_100_auto,
        "paper2_table9_all_23073_auto_gate": {str(k): v for k, v in t9_all_auto.items()},
        "paper2_table9_all_23073_true_part": {str(k): v for k, v in t9_all_oracle.items()},
        "paper2_table9_test_2308_true_part": {str(k): v for k, v in t9_test_oracle.items()},
    }
    _write_json(args.output_dir / "metrics.json", report)
    write_report(args.output_dir / "summary.md", report)
    print(f"完成论文口径评测，耗时 {elapsed:.2f} 秒，报告写入 {args.output_dir / 'summary.md'}", flush=True)


if __name__ == "__main__":
    main()
