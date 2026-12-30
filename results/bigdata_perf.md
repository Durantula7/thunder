# 大数据 ETL、对账与性能报告（B / M2 汇总）

- 生成时间：2026-12-30T14:17:25+08:00
- 数据版本：`202606-v1`（工作仓版本 `202606-v0-data`）
- 数据范围：落雷明细 378,741 条（入格 372,914 条，域外 5,827 条保留）；30 个日期分区 + 7 张维表 Parquet。

## 1. 列式存储与查询层

| 项目 | 结果 |
|---|---|
| events 分区数 | 30 |
| events 总行数（Parquet） | 378,741 |
| DuckDB events 总行数 | 378741 |
| DuckDB 入格 / 域外 | 372914 / 5827 |
| event_id 唯一 | True |
| 逐帧逐格 count 一致 | True |
| 逐帧逐格 max_abs_ka 一致 | True（最大误差 0.0） |
| events 目录大小 | 18.87 MiB |
| tables 目录大小 | 6.60 MiB |

### 表清单

| 表 | 行数 |
|---|---:|
| `weather_1h_2km` | 1,416,960 |
| `grid_2km` | 4,615 |
| `faults` | 23 |
| `lines` | 10 |
| `towers` | 2,272 |
| `measures_library` | 18 |
| `regulations_index` | 8 |

DuckDB 视图库位于 `data/warehouse/thunder.duckdb`（schema `b_warehouse`）：`events`（hive 分区，含 date）、`events_query` / `events_current`（按时间/格点/电流）、`events_by_line`（线路走廊唯一格去重）、`events_by_cell`、`events_by_frame`，以及 7 张表对应视图。SQL 查询模板见 `pipeline/sql/duckdb_queries.sql`；工作库不属于 git 交付物。

### DuckDB 查询入口与 PDF 第 12 页示例核验

| 查询/核验 | 期望 | 实际 | 结果 |
|---|---|---|---|
| `all_11:45_12:45` | [3101, 815, 1615, 1486, 91.1] | [3101, 815, 1615, 1486, 91.1] | PASS |
| `FDR-05_11:45_12:45` | [13, 6, 1, 12, 10.6] | [13, 6, 1, 12, 10.6] | PASS |
| `all_12:45_13:00` | [2319, 571, 1045, 1274, 148.2] | [2319, 571, 1045, 1274, 148.2] | PASS |
| `all_jun15` | [12076, 1407, 5875, 6201, 164.9] | [12076, 1407, 5875, 6201, 164.9] | PASS |
| `view_cell` | 1855 | 1855 | PASS |
| `view_current_ge_50ka` | 非空/关系成立 | 5160 | PASS |
| `view_frame_1395` | [2319, 571, 148.2] | [2319, 571, 148.2] | PASS |
| `events_by_line_unique_events_equals_corridor_join` | 7666 | 7666 | PASS |

- 查询入口核验结论：**全部通过**；机器可读结果见 `results/duckdb_query_checks.json`。

## 2. CSV / Parquet / DuckDB 对账

- CSV 总行数：378,741；入格期望：372,914；格点场总和：372,914。
- DuckDB 聚合行数：106210；两次独立聚合结果一致：True。
- 结论：**全部通过**。

## 3. 四引擎性能与 10×/50× 放大压测（由 C 执行，B 汇总）

> **待接入**：按 PDF 分工，四引擎对比（pandas CSV / pandas Parquet / DuckDB Parquet / Polars Parquet，4 线程、3 次中位数）与 10×/50× 放大压测由 C 执行并交付 B 汇总。
> 当前仓库未收到 C 的 `results/handoff_c_perf.json`（或 `c_perf_benchmark.json`），故不填写任何耗时数字；C 将结果放入该文件后，B 重跑 `pipeline.m2.write_m2_reports` 即可自动并入本报告。

规模口径（供 C 压测核对）：10× 为 3,787,410 行，50× 为 18,937,050 行；放大数据仅用于压测，不参与建模。

## 4. 06-15 微批与迟到事件（由 A 执行，B 汇总）

> **待接入**：按 PDF 分工，A 负责 2026-06-15（566 个有事件分钟、96 个 15 min 窗口）的微批聚合与迟到事件水位线测试，并把结果交给 B 汇总。
> 当前未收到 A 的 `results/handoff_a_microbatch.json`（或 `a_microbatch_check.json`）；B 不预填或编造该实验结果。A 交付后重跑 `pipeline.m2.write_m2_reports` 即自动并入。

## 5. 质量门与血缘

| 质量门 | 状态 | 说明 |
|---|---|---|
| `G1_file_integrity` | pass | 8 个 CSV 本地哈希/行数/字段基线；无官方哈希，已注明本地校验范围。 |
| `G2_scale_range` | pass | 378,741 总条数；372,914 入格；缺测率 57.36%；30 个日期分区。 |
| `G3_reconciliation` | pass | CSV/Parquet/DuckDB 逐帧逐格 count 与 max_abs_ka 与格点场一致。 |
| `G4_split_discipline` | pass | PDF 暂定切分 1911/334/349；边界缓冲区 190 帧；test 未参与拟合/校准/选阈值。 |
| `G5_reproducibility` | pass | 版本化产物 manifest 校验通过；脚本、配置、随机种子、指标均可复现。 |

- 质量与血缘机器可读文件：`results/data_quality.json`（字段匹配 C `/api/audit/quality`）。
- 血缘说明：`results/lineage.md`。
