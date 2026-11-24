from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import pytrio as trio

from data import Encoder, load_prepared
from inference import score
from prepare_data import POSITIVE_COUNTS


def metrics(ranked: list[str], positives: set[str], k: int = 10) -> dict[str, float]:
    if len(ranked) < k or not positives:
        raise ValueError("候选数量或正例数量不足")
    hits = [int(agent_id in positives) for agent_id in ranked[:k]]
    precision = sum(hits) / k
    recall = sum(hits) / len(positives)
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    dcg = sum(hit / math.log2(index + 2) for index, hit in enumerate(hits))
    idcg = sum(1 / math.log2(index + 2) for index in range(min(k, len(positives))))
    first = next((index + 1 for index, hit in enumerate(hits) if hit), None)
    return {f"precision@{k}": precision, f"recall@{k}": recall, f"f1@{k}": f1,
            f"ndcg@{k}": dcg / idcg, f"mrr@{k}": 1 / first if first else 0.0}


def evaluate(args: argparse.Namespace) -> dict:
    directory = args.data or Path("data") / args.part
    agents, records = load_prepared(directory, args.split)
    if not records:
        raise ValueError("评估集为空")
    sampling_client = trio.ServiceClient().create_sampling_client(
        base_model=args.base_model, model_path=args.weights)
    encoder = Encoder(sampling_client.get_tokenizer(), args.description_tokens)
    output = []
    for record in records:
        result = score(sampling_client, encoder, record["query"], agents,
                       max_input_tokens=args.max_input_tokens)
        ranked = sorted(result["scores"], key=lambda agent_id: (-result["scores"][agent_id], agent_id))
        values = metrics(ranked, set(record["positives"]), POSITIVE_COUNTS[args.part])
        output.append({"query_id": record["id"], "ranking": ranked,
                       "scores": result["scores"], "metrics": values,
                       "expected_score": result["expected_score"],
                       "candidate_coverage": result["candidate_coverage"],
                       "latency_seconds": result["latency_seconds"],
                       "input_tokens": result["input_tokens"],
                       "truncated_descriptions": result["truncated_descriptions"]})
    names = output[0]["metrics"]
    aggregate = {name: sum(row["metrics"][name] for row in output) / len(output) for name in names}
    aggregate["mean_latency_seconds"] = sum(row["latency_seconds"] for row in output) / len(output)
    aggregate["total_latency_seconds"] = sum(row["latency_seconds"] for row in output)
    report = {"part": args.part, "split": args.split,
              "base_model": args.base_model, "weights": args.weights,
              "description_tokens": args.description_tokens,
              "max_input_tokens": args.max_input_tokens, "aggregate": aggregate,
              "results": output}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return aggregate


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--part", choices=tuple(POSITIVE_COUNTS), default="part1")
    parser.add_argument("--data", type=Path)
    parser.add_argument("--split", choices=("valid", "test"), default="valid")
    parser.add_argument("--base-model", default="Qwen/Qwen3.5-4B")
    parser.add_argument("--weights")
    parser.add_argument("--description-tokens", type=int, default=80)
    parser.add_argument("--max-input-tokens", type=int, default=32768)
    parser.add_argument("--output", type=Path, default=Path("outputs/eval.json"))
    args = parser.parse_args()
    print(json.dumps(evaluate(args), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
