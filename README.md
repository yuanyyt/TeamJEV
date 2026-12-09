# TeamJEV

使用 AgentSelect 新版数据集的 Part I，准备 SFT、RL、valid、test 四个 query 级划分，通过 PyTRIO 对候选目录评分，并提供无监督检索基线与 CF 双塔（`TwoTowerTFIDF`）初筛评测。

## 目录结构

```text
TeamJEV/
├── prepare_data.py             # AgentSelect Part I/II/III 数据准备
├── data.py                     # 单 token 符号编码与数据加载
├── train.py                    # PyTRIO LoRA masked SFT 训练
├── inference.py                # PyTRIO 推理打分
├── eval.py                     # PyTRIO 评估入口
├── retrieval/                  # 基线与 CF 双塔初筛模块
│   ├── metrics.py              # 常见推荐系统指标（P/R/F1/NDCG/MRR/MAP/HitRate）
│   ├── run_baselines.py        # 向量 / 随机 / BM25 / RRF 四组基线评测
│   ├── prepare_cf_data.py      # 转换为 AgentSelect/AgentComposition CF 训练格式与 8:2 划分
│   ├── train_cf_twotower.py    # 内存安全版 TwoTowerTFIDF 三阶段联合训练
│   └── eval_cf_paper_protocol.py # 按论文一 / 论文二评测口径复测检查点
├── results/                    # 评测报告与指标汇总
│   ├── part1_test/             # 四组基线评测结果与 summary.md
│   └── cf_twotower/            # CF 双塔评测结果与论文口径复测报告
├── data/                       # 数据集与预处理切分（已 gitignore）
├── outputs/                    # 训练权重与缓存输出（已 gitignore）
├── third_party/                # 参考官方仓库 AgentSelect / AgentComposition（已 gitignore）
└── test/                       # 单元测试
```

## 常用命令

### 1. PyTRIO JEV 训练与评估

```bash
uv sync
uv run python prepare_data.py
uv run python train.py --validate-only --tokenizer-path /path/to/Qwen3.5-4B --max-samples 128
uv run python train.py --epochs 2 --batch-size 16 --save-every 60 --swanlab-mode online
uv run python eval.py --split valid --weights trio://YOUR_WEIGHTS
```

已有数据时可传入 `--source`，参数接受 `Dataset_update.zip` 或相应的 `PartI`、`PartII`、`PartIII` 目录。使用 `--part part2` 或 `--part part3` 准备对应数据，默认分别写入 `data/part2/` 和 `data/part3/`。评估时 Part I 计算 `@10`，Part II 计算 `@1`，Part III 计算 `@5`，结果写入 `outputs/eval.json`。

### 2. 无监督检索基线与 RRF 融合

```bash
uv run --offline python -m retrieval.run_baselines first-pass
uv run --offline python -m retrieval.run_baselines rrf
```

### 3. CF 双塔初筛数据准备、三阶段联合训练与论文口径复测

```bash
uv run --offline python -m retrieval.prepare_cf_data
uv run --offline python -m retrieval.train_cf_twotower --epochs 15
uv run --offline python -m retrieval.eval_cf_paper_protocol
```

### 4. 单元测试

```bash
uv run --offline python -m unittest discover -s test -v
```
