from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import pickle
import random
import sys
import time

import numpy as np
from scipy import sparse as sp
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize
import torch
import torch.nn.functional as F

from retrieval.metrics import aggregate_metrics, compute_metrics

AGENT_SELECT_ROOT = Path(__file__).resolve().parent.parent / "third_party" / "AgentSelect"
if str(AGENT_SELECT_ROOT) not in sys.path:
    sys.path.insert(0, str(AGENT_SELECT_ROOT))

from agent_rec.models.two_tower import TwoTowerTFIDF


PARTS = ("PartI", "PartII", "PartIII")
PART_TO_IDX = {part: idx for idx, part in enumerate(PARTS)}
POS_TOPK_BY_PART = {"PartI": 10, "PartII": 1, "PartIII": 5}
UNK_LLM_TOKEN = "<UNK_LLM>"
UNK_TOOL_TOKEN = "<UNK_TOOL>"


def _load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _format_llm_text(llm_name: str, llms_map: dict[str, dict]) -> str:
    if not llm_name:
        return ""
    profile = llms_map.get(llm_name)
    if not profile:
        return llm_name
    strengths = ", ".join(profile.get("strengths") or [])
    description = profile.get("description") or ""
    return f"{llm_name} {description} {strengths}".strip()


def load_cf_bundle(data_root: Path, split_path: Path) -> dict:
    tools_map = _load_json(data_root / "Tools" / "merge.json")
    llms_map = _load_json(data_root / "LLMs" / "merge.json")
    split_data = _load_json(split_path)

    all_agents: dict[str, dict] = {}
    all_questions: dict[str, dict] = {}
    all_rankings: dict[str, list[str]] = {}
    qid_to_part: dict[str, str] = {}
    part_to_aids: dict[str, list[str]] = {}

    for part in PARTS:
        agents = _load_json(data_root / part / "agents" / "merge.json")
        questions = _load_json(data_root / part / "questions" / "merge.json")
        rankings = _load_json(data_root / part / "rankings" / "merge.json")["rankings"]
        part_to_aids[part] = sorted(agents.keys())
        for aid, aobj in agents.items():
            all_agents[aid] = aobj
        for qid, qobj in questions.items():
            all_questions[qid] = qobj
            qid_to_part[qid] = part
        for qid, ranked in rankings.items():
            all_rankings[qid] = ranked

    return {
        "tools": tools_map,
        "llms": llms_map,
        "all_agents": all_agents,
        "all_questions": all_questions,
        "all_rankings": all_rankings,
        "qid_to_part": qid_to_part,
        "part_to_aids": part_to_aids,
        "splits": split_data["splits"],
    }


def build_sparse_features(
    bundle: dict,
    train_qids: list[str],
    max_features: int = 5000,
    max_tools_per_agent: int = 8,
) -> dict:
    all_questions = bundle["all_questions"]
    all_agents = bundle["all_agents"]
    tools_map = bundle["tools"]
    llms_map = bundle["llms"]

    q_ids = sorted(all_questions.keys())
    a_ids = sorted(all_agents.keys())
    tool_names = sorted(tools_map.keys())
    qid2idx = {qid: idx for idx, qid in enumerate(q_ids)}
    aid2idx = {aid: idx for idx, aid in enumerate(a_ids)}
    tool_name_to_col = {name: idx for idx, name in enumerate(tool_names)}

    train_q_texts = [all_questions[qid]["input"] for qid in train_qids]
    all_q_texts = [all_questions[qid]["input"] for qid in q_ids]

    q_vec = TfidfVectorizer(max_features=max_features, dtype=np.float32)
    q_vec.fit(train_q_texts)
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

    model_vec = TfidfVectorizer(max_features=max_features, dtype=np.float32)
    A_model_csr = normalize(model_vec.fit_transform(model_texts), norm="l2", axis=1).astype(np.float32)

    tool_texts = [f"{name} {tools_map[name].get('description', '')}".strip() for name in tool_names]
    tool_vec = TfidfVectorizer(max_features=max_features, dtype=np.float32)
    tool_tfidf = tool_vec.fit_transform(tool_texts).astype(np.float32)

    # 通过稀疏均值聚合矩阵一次性计算 agent 的工具内容向量，避免展开稠密大矩阵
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

    # 离散 LLM ID 与 Tool ID 索引表
    llm_vocab = [UNK_LLM_TOKEN] + sorted({name for name in llm_ids_raw if name})
    llm_to_idx = {name: idx for idx, name in enumerate(llm_vocab)}
    agent_llm_idx = np.asarray([llm_to_idx.get(name, 0) for name in llm_ids_raw], dtype=np.int64)

    tool_id_vocab = [UNK_TOOL_TOKEN] + tool_names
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
        "qid2idx": qid2idx,
        "aid2idx": aid2idx,
        "Q_csr": Q_csr,
        "A_csr": A_csr,
        "llm_vocab": llm_vocab,
        "tool_id_vocab": tool_id_vocab,
        "agent_llm_idx": agent_llm_idx,
        "agent_tool_idx_padded": agent_tool_idx_padded,
        "agent_tool_mask": agent_tool_mask,
        "vectorizers": {"q_vec": q_vec, "model_vec": model_vec, "tool_vec": tool_vec},
    }


def build_training_pairs(
    bundle: dict,
    features: dict,
    train_qids_by_part: dict[str, list[str]],
) -> np.ndarray:
    all_rankings = bundle["all_rankings"]
    qid2idx = features["qid2idx"]
    aid2idx = features["aid2idx"]
    pairs: list[tuple[int, int, int]] = []
    for part in PARTS:
        topk = POS_TOPK_BY_PART[part]
        part_idx = PART_TO_IDX[part]
        for qid in train_qids_by_part[part]:
            ranked = all_rankings.get(qid, [])
            q_i = qid2idx[qid]
            for aid in ranked[:topk]:
                a_i = aid2idx.get(aid)
                if a_i is not None:
                    pairs.append((q_i, a_i, part_idx))
    if not pairs:
        raise ValueError("训练正例对为空")
    return np.asarray(pairs, dtype=np.int64)


def info_nce_loss(qe: torch.Tensor, ae: torch.Tensor, temperature: float = 0.07) -> torch.Tensor:
    logits = (qe @ ae.t()) / temperature
    labels = torch.arange(qe.size(0), device=qe.device)
    return F.cross_entropy(logits, labels)


@torch.no_grad()
def encode_queries_batched(
    encoder: TwoTowerTFIDF,
    Q_csr: sp.csr_matrix,
    q_indices: list[int],
    device: torch.device,
    batch_size: int = 2048,
) -> np.ndarray:
    encoder.eval()
    outputs = []
    for start in range(0, len(q_indices), batch_size):
        batch_idx = q_indices[start:start + batch_size]
        qv = torch.from_numpy(Q_csr[batch_idx].toarray()).to(device)
        qe = encoder.encode_q(qv, q_idx=None, part_idx=None)
        outputs.append(qe.cpu().numpy())
    return np.vstack(outputs).astype(np.float32)


@torch.no_grad()
def encode_agents_batched(
    encoder: TwoTowerTFIDF,
    A_csr: sp.csr_matrix,
    a_indices: list[int],
    device: torch.device,
    batch_size: int = 2048,
) -> np.ndarray:
    encoder.eval()
    outputs = []
    for start in range(0, len(a_indices), batch_size):
        batch_idx = a_indices[start:start + batch_size]
        av = torch.from_numpy(A_csr[batch_idx].toarray()).to(device)
        idx_t = torch.tensor(batch_idx, dtype=torch.long, device=device)
        ae = encoder.encode_a(av, idx_t)
        outputs.append(ae.cpu().numpy())
    return np.vstack(outputs).astype(np.float32)


@torch.no_grad()
def evaluate_part1_full(
    encoder: TwoTowerTFIDF,
    bundle: dict,
    features: dict,
    eval_qids: list[str],
    device: torch.device,
    cutoffs: tuple[int, ...] = (1, 5, 10, 20, 50),
    save_raw_path: Path | None = None,
) -> dict[str, float]:
    qid2idx = features["qid2idx"]
    aid2idx = features["aid2idx"]
    part1_aids = bundle["part_to_aids"]["PartI"]
    part1_a_indices = [aid2idx[aid] for aid in part1_aids]
    q_indices = [qid2idx[qid] for qid in eval_qids]

    agent_embs = encode_agents_batched(encoder, features["A_csr"], part1_a_indices, device)
    query_embs = encode_queries_batched(encoder, features["Q_csr"], q_indices, device)
    scores_matrix = query_embs @ agent_embs.T

    metric_rows: list[dict[str, float]] = []
    raw_lines: list[str] = []
    all_rankings = bundle["all_rankings"]
    for row_idx, qid in enumerate(eval_qids):
        row_scores = scores_matrix[row_idx]
        order = np.argsort(-row_scores, kind="mergesort")
        ranked = [part1_aids[i] for i in order]
        positives = set(all_rankings[qid][:POS_TOPK_BY_PART["PartI"]])
        metric_rows.append(compute_metrics(ranked, positives, cutoffs=cutoffs))
        if save_raw_path is not None:
            score_map = {part1_aids[i]: float(row_scores[i]) for i in range(len(part1_aids))}
            raw_lines.append(json.dumps({"query_id": qid, "ranking": ranked, "scores": score_map}, ensure_ascii=False))

    if save_raw_path is not None:
        save_raw_path.parent.mkdir(parents=True, exist_ok=True)
        save_raw_path.write_text("\n".join(raw_lines) + "\n", encoding="utf-8")

    return aggregate_metrics(metric_rows)


@torch.no_grad()
def evaluate_part_sampled(
    encoder: TwoTowerTFIDF,
    bundle: dict,
    features: dict,
    part: str,
    eval_qids: list[str],
    device: torch.device,
    cand_size: int = 1000,
    seed: int = 123,
    cutoffs: tuple[int, ...] = (5, 10, 20, 50),
) -> dict[str, float]:
    qid2idx = features["qid2idx"]
    aid2idx = features["aid2idx"]
    part_aids = bundle["part_to_aids"][part]
    part_a_indices = [aid2idx[aid] for aid in part_aids]
    aid_to_local = {aid: i for i, aid in enumerate(part_aids)}
    q_indices = [qid2idx[qid] for qid in eval_qids]

    agent_embs = encode_agents_batched(encoder, features["A_csr"], part_a_indices, device)
    query_embs = encode_queries_batched(encoder, features["Q_csr"], q_indices, device)

    all_rankings = bundle["all_rankings"]
    topk_pos = POS_TOPK_BY_PART[part]
    metric_rows: list[dict[str, float]] = []

    for row_idx, qid in enumerate(eval_qids):
        gt_list = [aid for aid in all_rankings[qid][:topk_pos] if aid in aid_to_local]
        if not gt_list:
            continue
        rel_set = set(gt_list)
        if len(part_aids) <= cand_size:
            cand_ids = part_aids
        else:
            rng = random.Random((hash(qid) ^ (seed * 16777619)) & 0xFFFFFFFF)
            need_neg = cand_size - len(gt_list)
            neg_set: set[str] = set()
            while len(neg_set) < need_neg:
                pick = rng.choice(part_aids)
                if pick not in rel_set:
                    neg_set.add(pick)
            cand_ids = gt_list + sorted(neg_set)

        cand_local = [aid_to_local[aid] for aid in cand_ids]
        row_scores = query_embs[row_idx] @ agent_embs[cand_local].T
        order = np.argsort(-row_scores, kind="mergesort")
        ranked = [cand_ids[i] for i in order]
        metric_rows.append(compute_metrics(ranked, rel_set, cutoffs=cutoffs))

    return aggregate_metrics(metric_rows)


def train_and_evaluate(args: argparse.Namespace) -> dict:
    started_all = time.perf_counter()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    device = torch.device(args.device if args.device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu"))
    print(f"使用设备: {device}", flush=True)

    bundle = load_cf_bundle(args.data_root, args.split_file)
    splits = bundle["splits"]
    train_qids_by_part = {part: splits[part]["train"] for part in PARTS}
    all_train_qids = [qid for part in PARTS for qid in train_qids_by_part[part]]

    t0 = time.perf_counter()
    features = build_sparse_features(bundle, all_train_qids, max_features=args.max_features)
    feat_seconds = time.perf_counter() - t0
    print(
        f"稀疏特征构建完成 ({feat_seconds:.2f}s): "
        f"Q={features['Q_csr'].shape} (nnz={features['Q_csr'].nnz}), "
        f"A={features['A_csr'].shape} (nnz={features['A_csr'].nnz})",
        flush=True,
    )

    pairs_np = build_training_pairs(bundle, features, train_qids_by_part)
    num_pairs = pairs_np.shape[0]
    num_batches = math.ceil(num_pairs / args.batch_size)
    print(f"三阶段联合训练正例对: {num_pairs}, 每 Epoch 批次数: {num_batches}", flush=True)

    encoder = TwoTowerTFIDF(
        d_q=int(features["Q_csr"].shape[1]),
        d_a=int(features["A_csr"].shape[1]),
        num_tools=len(features["tool_id_vocab"]),
        num_llm_ids=len(features["llm_vocab"]),
        agent_tool_idx_padded=torch.from_numpy(features["agent_tool_idx_padded"]).to(device),
        agent_tool_mask=torch.from_numpy(features["agent_tool_mask"]).to(device),
        agent_llm_idx=torch.from_numpy(features["agent_llm_idx"]).to(device),
        hid=args.hid,
        use_tool_id_emb=True,
        use_llm_id_emb=True,
        num_agents=len(features["a_ids"]),
        num_queries=len(features["q_ids"]),
        use_query_id_emb=False,
        use_agent_id_emb=False,
        num_parts=len(PARTS),
        use_part_emb=True,
        use_moe_q=True,
        use_part_aux_loss=True,
    ).to(device)

    optimizer = torch.optim.Adam(encoder.parameters(), lr=args.lr)
    Q_csr = features["Q_csr"]
    A_csr = features["A_csr"]

    best_ndcg = -1.0
    best_epoch = 0
    best_state: dict | None = None
    history: list[dict] = []

    train_started = time.perf_counter()
    for epoch in range(1, args.epochs + 1):
        ep_start = time.perf_counter()
        perm = np.random.permutation(num_pairs)
        encoder.train()
        total_loss = 0.0
        total_nce = 0.0
        total_aux = 0.0

        for b in range(num_batches):
            sl = perm[b * args.batch_size : (b + 1) * args.batch_size]
            batch = pairs_np[sl]
            q_idx = batch[:, 0]
            a_idx = batch[:, 1]
            p_idx = batch[:, 2]

            q_vec = torch.from_numpy(Q_csr[q_idx].toarray()).to(device, non_blocking=True)
            a_vec = torch.from_numpy(A_csr[a_idx].toarray()).to(device, non_blocking=True)
            a_idx_t = torch.from_numpy(a_idx).to(device, non_blocking=True)
            p_idx_t = torch.from_numpy(p_idx).to(device, non_blocking=True)

            qe = encoder.encode_q(q_vec, q_idx=None, part_idx=p_idx_t)
            ae = encoder.encode_a(a_vec, a_idx_t)
            nce = info_nce_loss(qe, ae, temperature=args.temperature)

            aux = torch.tensor(0.0, device=device)
            base = encoder.q_proj(q_vec)
            if encoder.part_cls is not None:
                aux = aux + F.cross_entropy(encoder.part_cls(base), p_idx_t)
            if encoder.use_moe_q:
                aux = aux + F.cross_entropy(encoder.q_gate(base), p_idx_t)
            loss = nce + args.part_aux_weight * aux

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss += float(loss.item())
            total_nce += float(nce.item())
            total_aux += float(aux.item())

        ep_time = time.perf_counter() - ep_start
        val_part1 = evaluate_part1_full(
            encoder, bundle, features, splits["PartI"]["valid"], device, cutoffs=(1, 5, 10, 20, 50)
        )
        avg_loss = total_loss / num_batches
        avg_nce = total_nce / num_batches
        avg_aux = total_aux / num_batches
        print(
            f"Epoch {epoch:02d}/{args.epochs} ({ep_time:.2f}s) | "
            f"loss={avg_loss:.4f} (nce={avg_nce:.4f}, aux={avg_aux:.4f}) | "
            f"PartI valid NDCG@10={val_part1['ndcg@10']:.4f} R@10={val_part1['recall@10']:.4f} "
            f"R@20={val_part1['recall@20']:.4f} R@50={val_part1['recall@50']:.4f} "
            f"Hit@10={val_part1['hit_rate@10']:.4f}",
            flush=True,
        )
        history.append({
            "epoch": epoch,
            "seconds": ep_time,
            "loss": avg_loss,
            "nce_loss": avg_nce,
            "aux_loss": avg_aux,
            "part1_valid_ndcg@10": val_part1["ndcg@10"],
            "part1_valid_recall@10": val_part1["recall@10"],
            "part1_valid_recall@50": val_part1["recall@50"],
        })
        if val_part1["ndcg@10"] > best_ndcg:
            best_ndcg = val_part1["ndcg@10"]
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in encoder.state_dict().items()}

    train_seconds = time.perf_counter() - train_started
    if best_state is None:
        raise RuntimeError("未产生有效模型检查点")
    encoder.load_state_dict({k: v.to(device) for k, v in best_state.items()})

    args.output_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = args.output_dir / "best_model.pt"
    torch.save(
        {
            "state_dict": best_state,
            "best_epoch": best_epoch,
            "dims": {
                "d_q": int(Q_csr.shape[1]),
                "d_a": int(A_csr.shape[1]),
                "hid": args.hid,
                "num_tools": len(features["tool_id_vocab"]),
                "num_llm_ids": len(features["llm_vocab"]),
                "num_agents": len(features["a_ids"]),
                "num_queries": len(features["q_ids"]),
            },
            "args": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
            "vocab": {
                "q_ids": features["q_ids"],
                "a_ids": features["a_ids"],
                "llm_vocab": features["llm_vocab"],
                "tool_id_vocab": features["tool_id_vocab"],
            },
        },
        ckpt_path,
    )
    with (args.output_dir / "vectorizers.pkl").open("wb") as stream:
        pickle.dump(features["vectorizers"], stream)

    # 最终多维度评测
    part1_test_qids = splits["PartI"]["test"]
    part1_test_full = evaluate_part1_full(
        encoder,
        bundle,
        features,
        part1_test_qids,
        device,
        cutoffs=(1, 5, 10, 20, 50),
        save_raw_path=args.results_dir / "part1_test_scores.jsonl",
    )
    part2_valid_sampled = evaluate_part_sampled(
        encoder, bundle, features, "PartII", splits["PartII"]["valid"], device, cand_size=1000
    )
    part3_valid_sampled = evaluate_part_sampled(
        encoder, bundle, features, "PartIII", splits["PartIII"]["valid"], device, cand_size=1000
    )

    total_seconds = time.perf_counter() - started_all
    report = {
        "device": str(device),
        "best_epoch": best_epoch,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "lr": args.lr,
        "hid": args.hid,
        "max_features": args.max_features,
        "temperature": args.temperature,
        "num_train_pairs": int(num_pairs),
        "feature_build_seconds": feat_seconds,
        "train_seconds": train_seconds,
        "total_seconds": total_seconds,
        "checkpoint": ckpt_path.as_posix(),
        "part1_test_full_229": part1_test_full,
        "part2_valid_sampled_1000": part2_valid_sampled,
        "part3_valid_sampled_1000": part3_valid_sampled,
        "history": history,
    }
    _write_json(args.results_dir / "metrics.json", report)
    _write_markdown_report(args.results_dir / "summary.md", report)
    return report


def _write_markdown_report(path: Path, report: dict) -> None:
    p1 = report["part1_test_full_229"]
    p2 = report["part2_valid_sampled_1000"]
    p3 = report["part3_valid_sampled_1000"]
    lines = [
        "# CF 双塔检索器（TwoTowerTFIDF）三阶段联合训练评测报告",
        "",
        "## 训练配置与耗时",
        "",
        "| 配置项 | 参数值 |",
        "| --- | --- |",
        f"| 设备 | `{report['device']}` |",
        f"| 模型架构 | `TwoTowerTFIDF` (`hid={report['hid']}`, `use_llm_id_emb=True`, `use_tool_id_emb=True`, `use_moe_q=True`) |",
        f"| 特征维度 | TF-IDF `max_features={report['max_features']}`（CSR 稀疏按批转稠密） |",
        f"| 训练超参 | `epochs={report['epochs']}`, `batch_size={report['batch_size']}`, `lr={report['lr']}`, `temperature={report['temperature']}` |",
        f"| 联合训练正例对数 | {report['num_train_pairs']}（Part I + Part II + Part III） |",
        f"| 最优 Epoch | {report['best_epoch']} |",
        f"| 特征构建耗时 | {report['feature_build_seconds']:.2f} 秒 |",
        f"| 训练耗时 | {report['train_seconds']:.2f} 秒 |",
        f"| 总耗时（含评测） | {report['total_seconds']:.2f} 秒 |",
        f"| 检查点路径 | `{report['checkpoint']}` |",
        "",
        "## Part I 测试集全量 229 候选评测（`data/part1/test.jsonl`，2308 条查询，无泄露）",
        "",
        "| 截断 K | NDCG@K | MRR@K | MAP@K | Recall@K | Precision@K | F1@K | HitRate@K |",
        "| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for k in (1, 5, 10, 20, 50):
        lines.append(
            f"| @{k} | {p1[f'ndcg@{k}']:.4f} | {p1[f'mrr@{k}']:.4f} | {p1[f'map@{k}']:.4f} | "
            f"{p1[f'recall@{k}']:.4f} | {p1[f'precision@{k}']:.4f} | {p1[f'f1@{k}']:.4f} | "
            f"{p1[f'hit_rate@{k}']:.4f} |"
        )
    lines.extend([
        "",
        f"Part I 全量 `MRR (Full)`: **{p1['mrr']:.4f}**",
        "",
        "## 三阶段核心指标汇总（@10）",
        "",
        "| 数据部分 | 评估协议 | NDCG@10 | MRR@10 | MAP@10 | Recall@10 | Precision@10 | F1@10 | HitRate@10 | Recall@50 | HitRate@50 |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        (
            f"| Part I (`test`, 2308) | 全量 229 候选 | {p1['ndcg@10']:.4f} | {p1['mrr@10']:.4f} | "
            f"{p1['map@10']:.4f} | {p1['recall@10']:.4f} | {p1['precision@10']:.4f} | "
            f"{p1['f1@10']:.4f} | {p1['hit_rate@10']:.4f} | {p1['recall@50']:.4f} | {p1['hit_rate@50']:.4f} |"
        ),
        (
            f"| Part II (`valid`, 15227) | 1000 候选采样 | {p2['ndcg@10']:.4f} | {p2['mrr@10']:.4f} | "
            f"{p2['map@10']:.4f} | {p2['recall@10']:.4f} | {p2['precision@10']:.4f} | "
            f"{p2['f1@10']:.4f} | {p2['hit_rate@10']:.4f} | {p2['recall@50']:.4f} | {p2['hit_rate@50']:.4f} |"
        ),
        (
            f"| Part III (`valid`, 2304) | 1000 候选采样 | {p3['ndcg@10']:.4f} | {p3['mrr@10']:.4f} | "
            f"{p3['map@10']:.4f} | {p3['recall@10']:.4f} | {p3['precision@10']:.4f} | "
            f"{p3['f1@10']:.4f} | {p3['hit_rate@10']:.4f} | {p3['recall@50']:.4f} | {p3['hit_rate@50']:.4f} |"
        ),
        "",
        "## 产物文件",
        "",
        "- `outputs/cf_twotower/best_model.pt`：最优验证集权重",
        "- `outputs/cf_twotower/vectorizers.pkl`：TF-IDF 向量化器",
        "- `results/cf_twotower/part1_test_scores.jsonl`：Part I 测试集 2308 条查询的全量 229 候选分数与排序",
        "- `results/cf_twotower/metrics.json`：完整训练历史与三阶段评测指标 JSON",
        "",
    ])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="TwoTowerTFIDF 三阶段联合训练与评测")
    parser.add_argument("--data-root", type=Path, default=Path("data/cf_dataset"))
    parser.add_argument("--split-file", type=Path, default=Path("data/cf_dataset/splits/teamjev_no_leak_80_20.json"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/cf_twotower"))
    parser.add_argument("--results-dir", type=Path, default=Path("results/cf_twotower"))
    parser.add_argument("--device", default="auto")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--hid", type=int, default=256)
    parser.add_argument("--max-features", type=int, default=5000)
    parser.add_argument("--temperature", type=float, default=0.07)
    parser.add_argument("--part-aux-weight", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    report = train_and_evaluate(args)
    print(json.dumps({
        "best_epoch": report["best_epoch"],
        "train_seconds": round(report["train_seconds"], 2),
        "part1_test_ndcg@10": round(report["part1_test_full_229"]["ndcg@10"], 4),
        "part1_test_recall@10": round(report["part1_test_full_229"]["recall@10"], 4),
        "part1_test_recall@50": round(report["part1_test_full_229"]["recall@50"], 4),
        "part2_valid_recall@10": round(report["part2_valid_sampled_1000"]["recall@10"], 4),
        "part3_valid_recall@10": round(report["part3_valid_sampled_1000"]["recall@10"], 4),
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
