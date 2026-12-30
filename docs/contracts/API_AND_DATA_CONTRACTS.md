# 跨模块数据与路由契约手册（初始 0.1 底座遗留，C 按 PDF 1.1.0 替换）

> **更新说明**：本文件描述的是初始 0.1 Mock 底座契约（旧分工 A=M1+M4、B=M2+M5、C=M3+M6，旧 `/api/frames/{idx}`、`/api/realtime/stream`、`/api/agent/chat` 与 `data/predictions/*.npz`）。现行分工与交接契约以《雷电风险预测与智能研判_三人开发指南》PDF 为准：B 发布路径为 `artifacts/<version>/{events,tables,predictions,labels,models,manifest.json}`（见 `pipeline/README.md`、`results/B_HANDOFF.md`）；C 按 PDF 接口 1.1.0 提供 `server/main.py` 与 30 个操作；A 提供 `/api/replay`、`/api/replay/status` 路由并挂载一次。以下旧内容仅作回归参考，不再作为最终验收依据。

本文档定义 A（M1+M4）、B（M2+M5）、C（M3+M6）之间交接的**最小文件契约、HTTP REST / SSE 接口契约与 M6 工具契约**。  
只要满足本契约，各模块内部可自由选择任何编程语言特性、算法模型、存储实现或前端框架。

---

## 一、`data/` 目录与最小跨模块文件契约

所有大体积原始数据与中间产物均放在 `data/` 下（已被 `.gitignore` 忽略，本地生成或离线拷贝）：

| 目录 / 文件路径 | 生产方 | 消费方 | 最小契约约定 |
|---|---|---|---|
| `data/raw/*.csv`（或 `.env` 的 `THUNDER_RAW_DATA_DIR`） | 原始数据包 | M1 / M2 / M3 / M4 / M5 / M6 | 8 个 UTF-8 with BOM 只读 CSV，字段见《数据字典.md》 |
| `data/processed/lightning_grid_15min.npz` | M1（A） | M2 对账 / M3 / M4 / M5 / M6 | 至少包含：`counts` `(2880, 65, 71)` `int32`（总和 `372914`）、`max_abs_ka` `(2880, 65, 71)` `float32`、`frame_times` `(2880,)` 字符串 |
| `data/warehouse/` | M2（B） | M3 / M5 对账 / M6 实况查询 | 落雷按日期分区 Parquet（`lightning_points/dt=YYYY-MM-DD/*.parquet`）+ 维度表 Parquet；若使用 DuckDB，建议视图库路径 `data/warehouse/thunder.duckdb` |
| `data/predictions/{product}.npz`<br>(`product ∈ {1h_x_24, 3h_x_8, 1h_3h}`) | M3（C） | M4 / M5 / M6 | 至少包含：`probs` `(2784, H, 65, 71)` float16/float32（范围 `[0, 1]`，未平滑原始概率）、`frame_indices` `(2784,)` `int32`、`head_names` `(H,)` 字符串、`thresholds` `(H,)` `float32` |
| `data/predictions/metadata.json` | M3（C） | M4 / M5 / M6 | 描述模型版本、`is_placeholder`、数据切分说明、各产品线阈值与校准方式 |

---

## 二、统一 HTTP REST & SSE 接口契约（网关默认 `:8000`）

全部 Pydantic 模型定义位于 [schemas.py](../../src/thunder/schemas.py)，实时交互文档可在启动服务后访问 `/docs` 查看。

### 2.1 统一中文错误响应（4xx / 5xx）

所有业务参数校验失败、越界、资源不存在或内部错误均返回统一结构，不向客户端暴露原始堆栈：

```json
{
  "ok": false,
  "code": "VALIDATION_ERROR",
  "message": "起报帧 frame_idx=9999 超出可预报范围（0..2783）。",
  "detail": null
}
```

### 2.2 `GET /api/health` — 底座与模块状态

```json
{
  "ok": true,
  "provider_mode": "mock",
  "data_ready": false,
  "is_mock": true,
  "stream_mode": "mock",
  "llm_configured": false,
  "sample_statement": "某地区电网 10 kV 线路脱敏样本（2026）"
}
```

### 2.3 `GET /api/meta` — 全局口径、产品线与台账元信息

返回 `grid`（65×71、2 km、`south_to_north`、`west_to_east`、`row * 71 + col`）、`time_range`、`demo_days`、`products[]`（三条产品线与各自 `head_names`）、`lines[]`（10 条匿名馈线）与 `towers[]`。

### 2.4 `GET /api/frames/{frame_idx}` — 按帧查询

- **查询参数**：
  - `product`：`"1h_x_24" | "3h_x_8" | "1h_3h"`（默认 `"1h_3h"`）
  - `head`：整数头索引（默认 `1`，对应 `1h_3h` 的 `0_3h`）
- **响应核心字段**：
  - `frame_idx`、`frame_time`、`product`、`head_idx`、`head_name`、`threshold`、`is_mock`
  - `prob_grid`：`65 × 71` 二维浮点数组（**未平滑原始概率，`prob_grid[0]` 对应最南行 `row=0`**）
  - `strokes[]`：当前 15 min 帧落雷点 `{event_id, time, row, col, cell_id, current_ka, polarity}`
  - `line_risks[]`：按风险分降序排列的线路风险 `{line_id, line_name, risk_score, risk_level, exposed_towers, tower_count, tower_prob_mean}`
  - `kpi`：`{max_grid_prob, hotspot_cells, red_lines, orange_lines, exposed_towers_total, stroke_count, stroke_active_cells}`
  - `verification`：`{available, threshold, tp, fp, fn, tn, pod, far, csi, hss, note}`
  - `caveats[]`：口径与非生产用途提示

### 2.5 `GET /api/realtime/stream` — SSE 历史回放与实时流（B 负责）

- **响应类型**：`text/event-stream`
- **查询参数**：`mode=auto|local|kafka`、`day=2026-06-15`、`speed=1`、`start=0`、`loop=false`、`product=1h_3h`、`head=1`、`max_frames`（可选调试参数）
- **事件格式**：
  - 逐帧推送事件 `event: frame`，`data` 为 `RealtimeFrameEvent` JSON：
    ```json
    {
      "event_time": "2026-06-15 12:45:00",
      "replay_ts": "2026-12-29 17:30:01",
      "frame_idx": 1395,
      "progress_pct": 54.17,
      "mode_label": "历史回放（本地SSE）",
      "stream_mode": "local",
      "control_mode": "client_controlled",
      "is_mock": false,
      "done": false,
      "frame": { "...同 FrameResponse 结构..." }
    }
    ```
  - 有限回放结束事件 `event: complete`：
    ```json
    {"ok": true, "done": true, "message": "历史回放已结束"}
    ```
- **语义约定**：`event_time` 必须保留原始历史事件时间，严禁改写为当前系统时间；若 B 接入 Kafka+Flink 被动推流，可将 `control_mode` 置为 `"passive_stream"` 通知前端禁用倍速/起点控件。

### 2.6 `POST /api/agent/chat` — 雷电智能体对话接口（C 负责）

- **请求体**：
  ```json
  {
    "query": "结合实况落雷与格点概率，研判 FDR-05 在 2026-06-15 12:45 的雷电风险",
    "planner": "auto",
    "max_iterations": 6
  }
  ```
- **响应体**：
  ```json
  {
    "ok": true,
    "answer": "自然语言研判结论（末尾含口径与非生产声明）",
    "status": "answered",
    "iterations": 3,
    "planner_used": "openai",
    "is_mock": false,
    "trace": [
      {"iteration": 1, "tool": "query_lightning", "arguments": {}, "ok": true, "summary": "...", "latency_ms": 12.3}
    ],
    "referenced_lines": ["FDR-05"],
    "referenced_time": "2026-06-15 12:45:00",
    "report_markdown": null,
    "caveats": []
  }
  ```
  其中 `referenced_lines` 与 `referenced_time` 可供前端大屏实现一键高亮线路与跳转起报帧联动。

---

## 三、M6 工具统一返回契约（任务书 §7.2）

M6 7 个受控工具（`query_lightning`、`query_grid_probability`、`assess_line_risk`、`rank_risk_lines`、`search_measures`、`get_data_capabilities`、`build_report`）统一遵循 `thunder.schemas.ToolResult`：

- 成功：`{"ok": true, "tool": "...", "query": {...}, "data": {...}, "sources": [...], "caveats": [...], "summary": "..."}`
- 异常（捕获 `thunder.exceptions.ToolInputError`）：`{"ok": false, "tool": "...", "error": "明确中文错误提示"}`
