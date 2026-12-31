# A 的历史回放与微批校验

按仓库根目录 README 与三人分工，A 实现 /api/replay 和 /api/replay/status。C 以 FastAPI router 形式挂载，状态从 app.state.release_version 读取。单机预览入口和部署命令见 dashboard/README.md。

## 事件语义

GET /api/replay?date=2026-06-15&start=51&speed=1&loop=0&product=near&head=1

- start 是日内 0 至 95，frame_id 为全月编号，事件时间使用虚拟当地时间。replay_ts 为带时区的真实推送时间。默认每 800 ms 推进一帧，除以倍速。
- frame 的 id 从 1 递增。after_id 优先于 Last-Event-ID，恢复时使用相同起始帧。loop=1 时跨循环不重置序号。有限流使用 end 结束，前端关闭 EventSource。低速时有 heartbeat。版本变化使用 stream_error。
- 浏览器在断流时停帧，显示等待。暂停、换页或换日期关闭连接。页面接帧后只替换同一帧相关的读数，不生成模拟事件。
- 运行 `python realtime/microbatch.py` 从真实数据生成 results/handoff_a_microbatch.json，供 pipeline.m2.write_m2_reports 读取。事件按分钟成批进入 15 分钟窗口，水位线为最大已见事件时间减 15 分钟。对已关闭窗口丢弃迟到事件，按行号去重，有限输入结束时关闭尾窗。
- 本地 SSE 与微批实验没有验证 Kafka 或 Flink。需要单独在可用的流处理环境部署后验证窗口、背压和 checkpoint。
