from __future__ import annotations

import argparse
import asyncio
import json
import math
import random
import time
from importlib.metadata import version
from pathlib import Path

import pytrio as trio
import swanlab
from transformers import AutoTokenizer

from data import Encoder, load_prepared


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Part I score 等级的 LoRA masked SFT")
    parser.add_argument("--data", type=Path, default=Path("data/part1"))
    parser.add_argument("--base-model", default="Qwen/Qwen3.5-4B")
    parser.add_argument("--lora-rank", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-samples", type=int, default=0)
    parser.add_argument("--max-input-tokens", type=int, default=32768)
    parser.add_argument("--description-tokens", type=int, default=80)
    parser.add_argument("--save-every", type=int, default=60)
    parser.add_argument("--weights-name", default="teamjev-part1-qwen3.5-4b")
    parser.add_argument("--swanlab-mode", choices=("online", "local", "offline", "disabled"), default="online")
    parser.add_argument("--swanlab-project", default="teamjev")
    parser.add_argument("--experiment-name", default="part1-score-sft")
    parser.add_argument("--output", type=Path, default=Path("outputs/train.json"))
    parser.add_argument("--validate-only", action="store_true")
    parser.add_argument("--tokenizer-path", type=Path, help="本地验证时使用的 tokenizer 目录")
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 1 or args.max_samples < 0 or args.save_every < 0:
        parser.error("epochs、batch-size 必须为正数；max-samples、save-every 不能为负数")
    if args.max_input_tokens < 1 or args.description_tokens < 1 or args.learning_rate <= 0:
        parser.error("输入长度、描述长度和学习率必须为正数")
    if args.validate_only and args.tokenizer_path is None:
        parser.error("--validate-only 需要 --tokenizer-path")
    return args


def load_records(args: argparse.Namespace) -> tuple[list[dict], list[dict]]:
    agents, records = load_prepared(args.data, "sft")
    if args.max_samples:
        records = records[:args.max_samples]
    if not agents or not records:
        raise ValueError("SFT 数据或候选目录为空")
    return agents, records


def build_batch(encoder: Encoder, agents: list[dict], records: list[dict],
                max_input_tokens: int) -> tuple[list[trio.Datum], int]:
    datums = []
    for record in records:
        datum = encoder.datum(record["query"], agents, record["positives"][0])
        if len(datum.model_input) > max_input_tokens:
            raise ValueError(f"query {record['id']} 超过输入长度限制")
        supervised = sum(datum.loss_fn_inputs["weights"].data)
        if supervised != 1:
            raise ValueError(f"query {record['id']} 的监督位置数量无效")
        datums.append(datum)
    return datums, len(datums)


def validate(args: argparse.Namespace, agents: list[dict], records: list[dict]) -> None:
    tokenizer = AutoTokenizer.from_pretrained(str(args.tokenizer_path), local_files_only=True)
    encoder = Encoder(tokenizer, args.description_tokens)
    largest = 0
    for start in range(0, len(records), args.batch_size):
        datums, _ = build_batch(encoder, agents, records[start:start + args.batch_size],
                                args.max_input_tokens)
        largest = max(largest, *(len(datum.model_input) for datum in datums))
    print(json.dumps({"records": len(records), "agents": len(agents),
                      "max_input_tokens": largest, "supervised_tokens": len(records)},
                     ensure_ascii=False))


async def save_weights(client: trio.TrainingClient, name: str, step: int) -> str:
    future = await client.save_weights_for_sampler_async(name=f"{name}-step-{step}")
    path = (await future).path
    print(f"保存权重 {path}", flush=True)
    return path


async def train(args: argparse.Namespace, agents: list[dict], records: list[dict]) -> None:
    service = trio.ServiceClient()
    client = await service.create_lora_training_client_async(
        base_model=args.base_model, rank=args.lora_rank, seed=args.seed)
    encoder = Encoder(client.get_tokenizer(), args.description_tokens)
    optimizer = trio.AdamParams(learning_rate=args.learning_rate)
    run = swanlab.init(
        mode=args.swanlab_mode, project=args.swanlab_project,
        experiment_name=args.experiment_name,
        config={"algorithm": "score-masked-sft", "dataset": "AgentSelect Part I",
                "dataset_size": len(records), "agent_count": len(agents),
                "base_model": args.base_model, "pytrio_version": version("pytrio"),
                "lora_rank": args.lora_rank, "epochs": args.epochs,
                "batch_size": args.batch_size, "learning_rate": args.learning_rate,
                "seed": args.seed, "description_tokens": args.description_tokens},
    )
    step = 0
    total_steps = args.epochs * math.ceil(len(records) / args.batch_size)
    saved: list[dict] = []
    pending: list[asyncio.Task] = []

    async def collect() -> None:
        await asyncio.gather(*pending)
        pending.clear()

    try:
        for epoch in range(args.epochs):
            shuffled = records.copy()
            random.Random(args.seed + epoch).shuffle(shuffled)
            for start in range(0, len(shuffled), args.batch_size):
                batch = shuffled[start:start + args.batch_size]
                datums, supervised = build_batch(encoder, agents, batch, args.max_input_tokens)
                fwdbwd = await client.forward_backward_async(datums, "cross_entropy")
                update = await client.optim_step_async(optimizer)
                step += 1

                async def log_step(future, optim_future, count: int, epoch_number: int,
                                   step_number: int) -> None:
                    result = await future
                    await optim_future
                    trainer = {key: float(value) for key, value in result.metrics.items()}
                    loss = trainer["loss_sum"] / count
                    swanlab.log({"loss": loss, "epoch": epoch_number,
                                 "supervised_tokens": count,
                                 **{f"trainer/{key}": value for key, value in trainer.items()}},
                                step=step_number)
                    print(f"Step {step_number}/{total_steps} | loss={loss:.4f} | supervised={count}",
                          flush=True)

                pending.append(asyncio.create_task(log_step(fwdbwd, update, supervised, epoch, step)))
                if args.save_every and step % args.save_every == 0:
                    await collect()
                    saved.append({"step": step, "path": await save_weights(client, args.weights_name, step)})

            await collect()
            if not saved or saved[-1]["step"] != step:
                saved.append({"step": step, "path": await save_weights(client, args.weights_name, step)})
    finally:
        await collect()
        run.finish()

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps({"base_model": args.base_model,
                                       "records": len(records), "steps": step,
                                       "weights": saved}, ensure_ascii=False, indent=2) + "\n",
                           encoding="utf-8")


def main() -> None:
    args = parse_args()
    agents, records = load_records(args)
    if args.validate_only:
        validate(args, agents, records)
        return
    started = time.perf_counter()
    asyncio.run(train(args, agents, records))
    print(f"训练耗时 {time.perf_counter() - started:.2f} 秒")


if __name__ == "__main__":
    main()
