"""跨模块统一 Pydantic v2 接口契约模型（仅约束输入输出格式，不约束内部实现）。"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from thunder.config import GRID_COLS, GRID_ROWS, GRID_SIZE_KM, SAMPLE_STATEMENT


class ErrorResponse(BaseModel):
    ok: Literal[False] = False
    code: str
    message: str
    detail: Any = None


class HealthResponse(BaseModel):
    ok: Literal[True] = True
    provider_mode: str = Field(description="当前 Provider 模式（mock / custom）")
    data_ready: bool = Field(description="真实数据产物是否就绪")
    is_mock: bool = Field(description="当前帧查询是否运行在内存 Mock 占位模式")
    stream_mode: str = Field(description="当前实时流模式（mock / local / kafka_flink）")
    llm_configured: bool = Field(description="是否已配置外部 OpenAI 兼容 LLM 环境变量")
    sample_statement: str = SAMPLE_STATEMENT


class GridSpec(BaseModel):
    rows: int = GRID_ROWS
    cols: int = GRID_COLS
    cell_size_km: float = GRID_SIZE_KM
    row_direction: str = "south_to_north"
    col_direction: str = "west_to_east"
    cell_id_formula: str = "row * 71 + col"


class ProductSpec(BaseModel):
    product_id: str
    display_name: str
    head_count: int
    head_names: list[str]


class LineMeta(BaseModel):
    line_id: str
    line_name: str
    voltage_kv: float = 10.0
    tower_count: int
    historical_fault_count: int
    status: str = "在运"


class TowerMeta(BaseModel):
    tower_id: str
    line_id: str
    grid_row: int
    grid_col: int
    cell_id: int
    path_m: float = 0.0


class MetaResponse(BaseModel):
    ok: Literal[True] = True
    is_mock: bool = True
    sample_statement: str = SAMPLE_STATEMENT
    grid: GridSpec = Field(default_factory=GridSpec)
    time_range: dict[str, str | int]
    demo_days: list[str]
    products: list[ProductSpec]
    lines: list[LineMeta]
    towers: list[TowerMeta] = Field(default_factory=list, description="可选返回全量或精简杆塔坐标")


class StrokePoint(BaseModel):
    event_id: str
    time: str
    row: int
    col: int
    cell_id: int
    current_ka: float
    polarity: Literal["positive", "negative"]


class LineRiskItem(BaseModel):
    line_id: str
    line_name: str
    risk_score: float
    risk_level: Literal["红", "橙", "黄", "蓝"]
    exposed_towers: int
    tower_count: int
    tower_prob_mean: float


class FrameKPI(BaseModel):
    max_grid_prob: float
    hotspot_cells: int
    red_lines: int
    orange_lines: int
    exposed_towers_total: int
    stroke_count: int
    stroke_active_cells: int


class FrameVerification(BaseModel):
    available: bool = True
    threshold: float
    tp: int = 0
    fp: int = 0
    fn: int = 0
    tn: int = 0
    pod: float = 0.0
    far: float = 0.0
    csi: float = 0.0
    hss: float = 0.0
    note: str = ""


class FrameResponse(BaseModel):
    ok: Literal[True] = True
    is_mock: bool = True
    frame_idx: int
    frame_time: str
    product: str
    head_idx: int
    head_name: str
    threshold: float
    prob_grid: list[list[float]] = Field(description="65×71 原始未平滑概率矩阵，row=0 为最南行")
    strokes: list[StrokePoint] = Field(default_factory=list)
    line_risks: list[LineRiskItem] = Field(default_factory=list)
    kpi: FrameKPI
    verification: FrameVerification
    caveats: list[str] = Field(default_factory=list)


class RealtimeFrameEvent(BaseModel):
    event_time: str = Field(description="历史事件时间（严禁改写为当前系统时间）")
    replay_ts: str = Field(description="实际回放推送时间戳")
    frame_idx: int
    progress_pct: float
    mode_label: str = Field(description="如：历史回放（占位模拟）/ 历史回放（本地SSE）/ Kafka+Flink 流式回放")
    stream_mode: str
    control_mode: Literal["client_controlled", "passive_stream"] = "client_controlled"
    is_mock: bool = True
    done: bool = False
    frame: FrameResponse


class AgentTraceStep(BaseModel):
    iteration: int
    tool: str
    arguments: dict[str, Any] = Field(default_factory=dict)
    ok: bool = True
    summary: str = ""
    latency_ms: float = 0.0


class AgentChatRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    query: str = Field(..., min_length=1, max_length=2000, description="用户自然语言问句")
    planner: Literal["auto", "openai", "rule", "mock"] = "auto"
    max_iterations: int = Field(default=6, ge=1, le=12)


class AgentChatResponse(BaseModel):
    ok: Literal[True] = True
    answer: str
    status: Literal["answered", "need_clarification", "refused", "max_iterations"] = "answered"
    iterations: int = 0
    planner_used: str = "mock"
    is_mock: bool = True
    trace: list[AgentTraceStep] = Field(default_factory=list)
    referenced_lines: list[str] = Field(default_factory=list)
    referenced_time: str | None = None
    report_markdown: str | None = None
    caveats: list[str] = Field(default_factory=list)


class ToolResult(BaseModel):
    """M6 7 个受控工具统一返回契约（任务书 §7.2）。"""

    ok: bool = True
    tool: str
    query: dict[str, Any] = Field(default_factory=dict)
    data: Any = None
    sources: list[str] = Field(default_factory=list)
    caveats: list[str] = Field(default_factory=list)
    summary: str = ""
    error: str | None = None
