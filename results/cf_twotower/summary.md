# CF 双塔检索器（TwoTowerTFIDF）三阶段联合训练评测报告

## 训练配置与耗时

| 配置项 | 参数值 |
| --- | --- |
| 设备 | `cuda` |
| 模型架构 | `TwoTowerTFIDF` (`hid=256`, `use_llm_id_emb=True`, `use_tool_id_emb=True`, `use_moe_q=True`) |
| 特征维度 | TF-IDF `max_features=5000`（CSR 稀疏按批转稠密） |
| 训练超参 | `epochs=15`, `batch_size=512`, `lr=0.0003`, `temperature=0.07` |
| 联合训练正例对数 | 288141（Part I + Part II + Part III） |
| 最优 Epoch | 12 |
| 特征构建耗时 | 10.66 秒 |
| 训练耗时 | 213.69 秒 |
| 总耗时（含评测） | 258.49 秒 |
| 检查点路径 | `outputs/cf_twotower/best_model.pt` |

## Part I 测试集全量 229 候选评测（`data/part1/test.jsonl`，2308 条查询，无泄露）

| 截断 K | NDCG@K | MRR@K | MAP@K | Recall@K | Precision@K | F1@K | HitRate@K |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| @1 | 0.2682 | 0.2682 | 0.2682 | 0.0294 | 0.2682 | 0.0525 | 0.2682 |
| @5 | 0.2680 | 0.3824 | 0.1980 | 0.1426 | 0.2645 | 0.1824 | 0.5949 |
| @10 | 0.2624 | 0.4040 | 0.1651 | 0.2598 | 0.2494 | 0.2524 | 0.7565 |
| @20 | 0.3541 | 0.4133 | 0.2197 | 0.4253 | 0.2074 | 0.2777 | 0.8886 |
| @50 | 0.4645 | 0.4166 | 0.2654 | 0.6775 | 0.1334 | 0.2225 | 0.9848 |

Part I 全量 `MRR (Full)`: **0.4168**

## 三阶段核心指标汇总（@10）

| 数据部分 | 评估协议 | NDCG@10 | MRR@10 | MAP@10 | Recall@10 | Precision@10 | F1@10 | HitRate@10 | Recall@50 | HitRate@50 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Part I (`test`, 2308) | 全量 229 候选 | 0.2624 | 0.4040 | 0.1651 | 0.2598 | 0.2494 | 0.2524 | 0.7565 | 0.6775 | 0.9848 |
| Part II (`valid`, 15227) | 1000 候选采样 | 0.8646 | 0.8386 | 0.8386 | 0.9442 | 0.0944 | 0.1717 | 0.9442 | 0.9733 | 0.9733 |
| Part III (`valid`, 2304) | 1000 候选采样 | 0.6696 | 0.7088 | 0.5959 | 0.7199 | 0.3532 | 0.4732 | 0.8815 | 0.8534 | 0.9427 |

## 产物文件

- `outputs/cf_twotower/best_model.pt`：最优验证集权重
- `outputs/cf_twotower/vectorizers.pkl`：TF-IDF 向量化器
- `results/cf_twotower/part1_test_scores.jsonl`：Part I 测试集 2308 条查询的全量 229 候选分数与排序
- `results/cf_twotower/metrics.json`：完整训练历史与三阶段评测指标 JSON
