-- DuckDB 查询入口示例（数据库：data/warehouse/thunder.duckdb；schema：b_warehouse）
-- 用法：con = duckdb.connect(..., read_only=True); con.execute("USE b_warehouse")
-- 说明：所有统计只计 in_grid=1；区间为 [start, end) 左闭右开；电流单位为 kA；线路走廊按 towers 唯一 cell_id 去重。

-- 1) 按时间与全域统计
SELECT COUNT(*) AS total_strokes,
       COUNT(DISTINCT cell_id) AS active_cells,
       SUM(CASE WHEN current_ka > 0 THEN 1 ELSE 0 END) AS positive,
       SUM(CASE WHEN current_ka < 0 THEN 1 ELSE 0 END) AS negative,
       MAX(ABS(current_ka)) AS max_abs_ka
FROM events
WHERE in_grid = 1
  AND time >= '2026-06-15 11:45:00' AND time < '2026-06-15 12:45:00';

-- 2) 按线路走廊（唯一格）统计
SELECT COUNT(*) AS total_strokes,
       COUNT(DISTINCT cell_id) AS active_cells,
       MAX(ABS(current_ka)) AS max_abs_ka
FROM events_by_line
WHERE line_id = 'FDR-05'
  AND time >= '2026-06-15 11:45:00' AND time < '2026-06-15 12:45:00';

-- 3) 按格点聚合
SELECT * FROM events_by_cell WHERE cell_id = 2032;

-- 4) 按电流强度筛选（注意：in_grid=1）
SELECT event_id, time, cell_id, current_ka, abs_current_ka
FROM events_current
WHERE in_grid = 1 AND abs_current_ka >= 50.0
ORDER BY time, event_id
LIMIT 100;

-- 5) 按 15 min 帧聚合
SELECT * FROM events_by_frame WHERE frame_idx = 1395;
