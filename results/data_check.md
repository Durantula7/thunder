# 数据校验记录（B / M1）

- 生成时间：2026-12-31T11:00:45+08:00
- 原始数据目录：`C:\school\lightening\能源信息系统设计综合实践\02_原始数据`
- 校验结论：**通过**（46/46 项通过）

> 说明：原始数据包仅提供 8 个 CSV，未附官方 `SHA256SUMS.txt`、`manifest.json`、脚本或 NPZ。下列哈希为 B 自建本地基线，不冒充官方哈希。

## 1. 校验命令

```powershell
python scripts/01_data_check.py
python scripts/01_data_check.py --force-hash   # 强制重算 8 个 CSV 的 SHA256
python scripts/01_data_check.py --no-figures   # 仅校验与报告，不重绘 EDA 图
```

- 环境变量 `THUNDER_RAW_DATA_DIR` 可覆盖原始 CSV 目录；默认自动探测仓库 `data/raw/` 或相邻课程目录 `能源信息系统设计综合实践/02_原始数据/`。
- 关键输出：`[M1] checks=46 passed=46 failed=[]`；机器可读结果见 `results/data_check.json`。

## 2. 本地文件哈希与行数

| 文件 | 行数 | 大小 (bytes) | SHA256 |
|---|---:|---:|---|
| `lightning_points_202606.csv` | 378,741 | 37,866,030 | `ea22e9a145d85316b7d12692b74b370f084ec8649d41e92d73d7f0f73e9c4940` |
| `weather_1h_2km.csv` | 1,416,960 | 84,338,489 | `a06ed1fda35c85fe801618bbf37e2907d7c626f5756f918b21ce1aad4f5ddc54` |
| `grid_2km.csv` | 4,615 | 382,070 | `a39f50e2144284173a3958952766cb4f0d8260712223a98f86154f0d060c5d5d` |
| `faults.csv` | 23 | 3,801 | `27de9ca36be21d1cdc2507c5960e33fe6478690db89f3301dda3bf99a1d3671a` |
| `lines.csv` | 10 | 1,242 | `60687ed6a4d5d9b7fd5bb47bd8eccc45ada58e1ea3f7ecb41f46cc913c2daa82` |
| `towers.csv` | 2,272 | 295,308 | `18921bd2ba6f5687bc841555d6038ce67e273a52af15f07ae3d6d010fd8ddf69` |
| `measures_library.csv` | 18 | 3,026 | `92cbc334d4935b73e52b586afa2a7813000b0a61f5fcf8add02744fc5bb266a1` |
| `regulations_index.csv` | 8 | 1,292 | `4ba81b526b368fe8e7e8a2db607805ff0637587c3ed69899fcd9e1eeca00c2d9` |

## 3. 校验明细

| 检查项 | 结果 | 说明 |
|---|---|---|
| `rows:lightning_points_202606.csv` | PASS | 378741 (期望 378741) |
| `rows:weather_1h_2km.csv` | PASS | 1416960 (期望 1416960) |
| `rows:grid_2km.csv` | PASS | 4615 (期望 4615) |
| `rows:faults.csv` | PASS | 23 (期望 23) |
| `rows:lines.csv` | PASS | 10 (期望 10) |
| `rows:towers.csv` | PASS | 2272 (期望 2272) |
| `rows:measures_library.csv` | PASS | 18 (期望 18) |
| `rows:regulations_index.csv` | PASS | 8 (期望 8) |
| `schema:lightning_points_202606.csv` | PASS | 11 列：time,lon,lat,x_m,y_m,current_ka,stroke_type,row,col,cell_id,in_grid |
| `schema:weather_1h_2km.csv` | PASS | 9 列：time,row,col,cell_id,precip,temp,rh,press,ws |
| `schema:grid_2km.csv` | PASS | 11 列：cell_id,row,col,x_min,x_max,y_min,y_max,cx_m,cy_m,lon,lat |
| `schema:faults.csv` | PASS | 12 列：fault_id,line_id,fault_time,voltage_kv,fault_type,cause_l1,cause_l2,fault_segment,measure_category,outage_duration_min,affected_users,source |
| `schema:lines.csv` | PASS | 13 列：line_id,line_name,voltage_kv,unit,district,tower_count,network_length_km,historical_fault_count,status,center_x_m,center_y_m,center_lon,center_lat |
| `schema:towers.csv` | PASS | 16 列：tower_id,tower_name,line_id,line_name,sequence,path_m,lon,lat,x_m,y_m,voltage_kv,status,grid_row,grid_col,cell_id,in_grid |
| `schema:measures_library.csv` | PASS | 7 列：measure_id,category,measure_text,applicable_voltage,source_type,citation,priority |
| `schema:regulations_index.csv` | PASS | 7 列：reg_id,title,code,issuer,year,relevant_content,citation |
| `grid:shape` | PASS | 4615 行 |
| `grid:cell_id` | PASS | cell_id = row*71+col，row 0..64，col 0..70 |
| `lines:count` | PASS | 10 条 |
| `towers:count_unique` | PASS | 2272 基 |
| `towers:cell_id_and_in_grid` | PASS | 全部在格内且 cell_id 公式一致 |
| `towers:per_line_match` | PASS | `{"FDR-01": 244, "FDR-02": 323, "FDR-03": 455, "FDR-04": 296, "FDR-05": 295, "FDR-06": 268, "FDR-07": 65, "FDR-08": 39, "FDR-09": 58, "FDR-10": 229}` |
| `towers:unique_cells` | PASS | `{"unique_cells": 41, "max_per_cell": 162}` |
| `towers:line_fk` | PASS | [] |
| `faults:count_fk` | PASS | 23 条 |
| `faults:history_match` | PASS | `{"FDR-01": 2, "FDR-02": 2, "FDR-03": 2, "FDR-04": 3, "FDR-05": 2, "FDR-06": 2, "FDR-07": 3, "FDR-08": 2, "FDR-09": 3, "FDR-10": 2}` |
| `measures:count` | PASS | 18 |
| `regulations:count` | PASS | 8 |
| `lightning:total` | PASS | 378741 |
| `lightning:in_grid` | PASS | 372914 |
| `lightning:in_grid_rate` | PASS | 0.984615 |
| `lightning:cell_id_formula` | PASS | 全部行 cell_id 公式一致 |
| `lightning:current_finite` | PASS | 无 NaN/Inf |
| `lightning:in_grid_flag` | PASS | in_grid 仅取 0/1 且无空值 |
| `lightning:time_parseable` | PASS | 全部 time 可解析为时间戳（毫秒精度） |
| `lightning:time_range` | PASS | 2026-06-01 00:01:38.491000 ~ 2026-06-30 23:59:47.706000 |
| `lightning:jun15_in_grid` | PASS | 12076 |
| `weather:rows` | PASS | 1416960 |
| `weather:missing_fraction` | PASS | 0.573564 |
| `weather:observed_cells` | PASS | 1968 |
| `weather:time_range` | PASS | 整点范围 00..23 |
| `desensitization:anonymous_ids` | PASS | 线路/杆塔/故障编号均为匿名规则（FDR-xx / Fxx-Txxxx / FT-xxxx），单位与区域为占位名 |
| `desensitization:time_range` | PASS | 落雷/气象均在虚拟 2026-06；故障历史 2025-12-01 08:46:49 ~ 2026-06-28 15:48:54（<= 2026-06-30） |
| `desensitization:no_site_columns` | PASS | 落雷明细 11 列，无站点/真实位置/地址列（数据字典口径） |
| `grid_field:shape_and_total` | PASS | `{"shape": [2880, 65, 71], "total": 372914, "max_abs_max": 315.6000061035156}` |
| `split:pdf_provisional` | PASS | `{"train": 1911, "val": 334, "test": 349, "purged": 190, "used": 2594}` |

## 4. 问题记录

- **数据包缺失官方校验物**：课程包 `打包说明.txt` 明确“原始数据仅提供 CSV 文件；不包含脚本、npz、json”，任务书提到的官方 `SHA256SUMS.txt`、`manifest.json`、`scripts/load_data.py`、`scripts/aggregate_lightning.py` 与 `lightning_grid_15min.npz` 均未随包提供；本流水线以本地哈希基线 + 从 CSV 重建格点场 + M2 DuckDB 重算对账替代，并在报告与 `data_quality.json` 中注明“无官方哈希，不冒充官方”。
- **未提供官方切分文件**：按 PDF 第 12 页暂定边界 2006/2435 且 t+96 不跨界，实际 1,911 / 334 / 349 帧、跨边界 190 帧为缓冲区；详见 `results/split.json` 与 `data_audit.md` 第 8 节。
- **数据源限制（非校验失败）**：气象缺测 57.36%；杆塔 2,272 基仅落在 41 个 2 km 格点；故障仅 23 条。
- **校验失败项**：无（46/46 项通过）。

## 5. 运行环境

- Python 3.13.3，Windows-11-10.0.26300-SP0
- pandas 3.0.3，numpy 2.4.6，torch 2.12.1+cpu

## 6. 关键结论

- 落雷明细 378,741 条，入格 372,914 条（98.4615%）；15 min 格点场 2,880×65×71，总次数 372,914。
- 2026-06-15 入格落雷 12,076 条，覆盖 566 个有事件分钟。
- 气象仅 1,968 个格点有观测，缺测率 57.36%；`temp` 与 `ws` 各缺 20,160 行（折合 28 格×720 小时），采用训练段填充值 + 缺测标识。
- 杆塔 2,272 基仅落在 41 个网格中，单格最多 162 基；线路风险只能表述为走廊级排序，不能外推为单塔定位。
- 23 条故障中 3 条类型为“巡视无异常”；`lines.historical_fault_count` 合计 23，与故障表逐线一致，官方系数直接使用台账列。
- 脱敏策略检查通过：匿名编号规则（FDR-xx / Fxx-Txxxx / FT-xxxx）、占位单位/区域名、虚拟 2026-06 时间范围、落雷表无站点/真实位置列。
- PDF 暂定切分（边界 2006/2435，训练与验证要求 t+96 不跨界）实际为 **1,911 / 334 / 349** 帧；详见 `results/split.json`。
