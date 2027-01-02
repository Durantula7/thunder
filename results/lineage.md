# 数据血缘说明（B / M1–M3）

- 生成时间：2027-01-02T21:08:38+08:00
- 数据样本：某地区电网 10 kV 线路脱敏样本（2026）
- 版本：`202606-v2`

```text
原始 8 个 CSV（02_原始数据，只读）
  ├─ 哈希/字段/外键校验 ───────────────► results/data_check.json / data_check.md
  ├─ 落雷明细 + event_id
  │    ├─ 按日期 30 分区 Parquet ─────► artifacts/<version>/events/date=YYYY-MM-DD/part-*.parquet
  │    ├─ DuckDB 视图（data/warehouse/thunder.duckdb）─► SQL 重聚合对账
  │    ├─ C 侧四引擎 + 10×/50× 沙箱压测 ─► results/handoff_c_perf.json ─► results/bigdata_perf.md
  │    ├─ A 侧 06-15 微批与迟到水位线核验 ► results/handoff_a_microbatch.json ─► results/bigdata_perf.md
  │    └─ 15 min 次数场 / 最大绝对电流场 ─► data/processed/lightning_grid_15min.npz
  │         ├─ 三产品标签 .npy ───────► artifacts/<version>/labels/<product>/YYYY-MM-DD.npy
  │         └─ 因果特征（仅 t-1 及更早）─► Swin-V2 + 局部 MoE ─► 校准/阈值
  │                                        └─ 概率 .npy ─► artifacts/<version>/predictions/<product>/YYYY-MM-DD.npy
  └─ 其余 7 张 CSV ──► Parquet ────────► artifacts/<version>/tables/<name>.parquet
                                           └─ DuckDB 视图

气象 CSV（1,416,960 行，缺测 57.36%）
  └─ 720×5×65×71 张量 + 缺测掩膜 + 训练段填充/标准化 ─► data/processed/weather_fields.npz

发布：artifacts/<version>/manifest.json（schema=v1，逐产品逐日 frame_ids、阈值、校准、模型版本）
      → 由 C 校验并整版加载；B 不覆盖正在演示的版本。
```

## 可追溯信息

- 脱敏样本口径：某地区电网 10 kV 线路脱敏样本（2026）。
- 数据版本标识：`dataset_id = thunder-2km-202606-202606-v2`。
- 原始文件 SHA256 与大小：见 `results/m1_hash_manifest.json` 或 `results/data_quality.json` 的 `source_files`。
- 切分：`results/split.json`；标签与切分测试：`tests/test_b_pipeline.py`。
- 训练/评估配置、seed、模型权重哈希在发布 manifest 与 `results/model_card.md` 中记录。
- 证据边界：C 侧四引擎性能对比与 10×/50× 隔离沙箱压测（`results/handoff_c_perf.json`，放大数据压测后已清理、不入模）及 A 侧 2026-06-15 事件时间微批与水位线核验（`results/handoff_a_microbatch.json`，单机本地 CSV 仿真，未做生产级 Kafka/Flink 集群验证）均已接入 `results/bigdata_perf.md`。
