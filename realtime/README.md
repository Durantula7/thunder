# `realtime/` 实时回放与流式链路目录（B 同学领地）

本目录归 **B 同学（M5）** 自主设计与维护，任务书核心交付路径参考：

- `realtime/replay_producer.py`：历史事件时间回放 Producer（有 Kafka/Flink 环境时）
- `realtime/flink_sql/`：Flink SQL 15 min 滚动窗口与水位线配置（有环境时）
- `realtime/replay_gateway.py`：本地 SSE 回放网关或 Kafka 消费装配网关

## 对接统一网关的两种方式

1. **方式一（插件注入，推荐）**：实现 `backend.providers.RealtimeProvider` 协议，并调用 `backend.registry.register_realtime_provider(your_provider)`，即可无缝接管 `GET /api/realtime/stream`；
2. **方式二（直接接管路由）**：直接修改 `backend/routes_realtime.py` 内部逻辑，保持 [API_AND_DATA_CONTRACTS.md](../docs/contracts/API_AND_DATA_CONTRACTS.md) 中定义的 SSE `event: frame` / `event: complete` 载荷格式即可与前端大屏无痛联调。
