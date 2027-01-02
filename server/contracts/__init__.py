"""1.1.0 wire models. Keep the public shape in sync with dashboard/src/api.d.ts."""

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, model_validator

ProductName = Literal["near", "h1x24", "h3x8"]
Level = Literal["red", "orange", "yellow", "blue"]
SessionId = Annotated[
    str,
    StringConstraints(min_length=1, max_length=128, pattern=r"^[a-zA-Z0-9_-][a-zA-Z0-9._:-]*$"),
]


class Model(BaseModel):
    model_config = ConfigDict(allow_inf_nan=False)


class Input(Model):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)


class EmptyInput(Input):
    pass


class Context(Input):
    time: str | None = Field(None, min_length=1, max_length=64)
    line_id: str | None = Field(None, min_length=1, max_length=64)
    product: ProductName | None = None
    head: int | None = Field(None, ge=0, le=23, strict=True)

    @model_validator(mode="after")
    def bound(self):
        if (
            self.head is not None
            and self.product
            and self.head >= {"near": 2, "h1x24": 24, "h3x8": 8}[self.product]
        ):
            raise ValueError("预报头越界")
        return self


class SuggestionChip(Model):
    label: str
    message: str
    attach_context: bool = False


class ChatInput(Input):
    session_id: SessionId
    message: str = Field(min_length=1, max_length=4000)
    context: Context | None = None
    board_hint: Context | None = None
    client_message_id: SessionId | None = None


class ReportRequest(Input):
    time: str = Field(min_length=1, max_length=64)
    product: ProductName
    head: int = Field(ge=0, le=23, strict=True)
    top_n: int = Field(ge=1, le=10, strict=True)

    @model_validator(mode="after")
    def bound(self):
        Context(product=self.product, head=self.head)
        return self


class Envelope(Model):
    version: str
    request_id: str


class Distribution(Model):
    red: int
    orange: int
    yellow: int
    blue: int


class Location(Envelope):
    frame_time: str
    frame_id: int
    product: ProductName
    head: int
    model_version: str


class Selection(Model):
    frame_time: str
    frame_id: int
    product: ProductName
    head: int
    model_version: str
    line_id: str | None


class RegulationRef(Model):
    reg_id: str
    title: str
    code: str


class ApiError(Model):
    error: str
    code: str
    request_id: str
    details: list[str] | None = None
    retryable: bool | None = None
    current_version: str | None = None


class Product(Model):
    product: ProductName
    date: str
    frame_ids: list[int]
    model_version: str
    calibration: str
    thresholds: list[float]


class Tower(Model):
    tower_id: str
    cell_id: int
    x: float
    y: float
    path_m: float


class Line(Model):
    line_id: str
    tower_count: int
    towers: list[Tower]
    voltage_kv: float | None = None
    historical_fault_count: int | None = None
    network_length_km: float | None = None
    status: str | None = None


class Meta(Envelope):
    shape: tuple[Literal[65], Literal[71]]
    products: list[Product]
    lines: list[Line]
    planner: Literal["rule", "llm", "unavailable"]
    replay_available: bool
    contract_version: str | None = None
    features: list[str] | None = None
    timezone: str | None = None
    observation_start: str | None = None
    observation_end: str | None = None


class Event(Model):
    event_id: str
    time: str
    current_ka: float
    cell_id: int
    x: float
    y: float
    stroke_type: str | None = None
    polarity: Literal["positive", "negative", "zero"] | None = None


class FrameSummary(Model):
    frame_time: str
    total_strokes: int
    positive: int
    negative: int
    max_abs_ka: float | None
    positive_max_abs_ka: float | None
    negative_max_abs_ka: float | None
    zero: int | None = None
    active_cells: int | None = None


class CellSummary(Model):
    cell_id: int
    count: int
    positive: int
    negative: int
    max_abs_ka: float | None = None
    positive_max_abs_ka: float | None = None
    negative_max_abs_ka: float | None = None


class Observations(Envelope):
    start: str
    end: str
    line_id: str | None
    total_strokes: int
    positive: int
    negative: int
    max_abs_ka: float | None
    positive_max_abs_ka: float | None
    negative_max_abs_ka: float | None
    zero: int
    active_cells: int
    frames: list[FrameSummary]
    cells: list[CellSummary]
    points: list[Event]


class Verification(Model):
    tp: int
    fp: int
    fn: int
    pod: float | None
    far: float | None
    csi: float | None
    tn: int | None = None
    hss: float | None = None
    precision: float | None = None
    label_source: str | None = None


class Forecast(Location):
    requested_time: str
    valid_start: str
    valid_end: str
    prob: list[float] = Field(min_length=4615, max_length=4615)
    threshold: float
    verification: Verification | None
    hot_cells: int | None = None
    prob_max: float | None = None
    prob_mean: float | None = None
    verification_reason: str | None = None
    calibration: str | None = None


class Risk(Model):
    line_id: str
    risk_score: float
    risk_level: Level
    exposed_towers: int
    tower_count: int
    tower_prob_mean: float
    exposed_tower_ids: list[str] | None = None
    voltage_factor: float | None = None
    history_factor: float | None = None


class Lines(Location):
    rank: list[Risk]
    level_distribution: Distribution


class Chat(Envelope):
    answer: str
    plan: list[str]
    steps: list[str]
    sources: list[str]
    trace_id: str
    report_id: str | None
    planner: Literal["rule", "llm"]
    selection: Selection | None
    status: Literal["answered", "need_input", "refused", "max_iterations", "tool_error"] | None = None
    session_id: str | None = None
    iterations: int | None = None
    suggestions: list[SuggestionChip] | None = None
    agents_invoked: list[str] | None = None
    memories_used: list[str] | None = None


class Evidence(Model):
    id: str
    tool: str
    source: str
    query_summary: str | None = None
    version: str | None = None
    model_version: str | None = None
    trace_id: str | None = None
    call_id: str | None = None
    result_summary: str | None = None
    reg_ids: list[str] | None = None
    regulations: list[RegulationRef] | None = None


class Report(Location):
    markdown: str
    evidence: list[Evidence]
    report_id: str | None = None
    created_at: str | None = None
    trace_id: str | None = None


class FileRecord(Model):
    path: str
    sha256: str
    size_bytes: int


class HealthItem(Model):
    name: str
    status: Literal["ready", "missing", "degraded", "disabled"]
    detail: str


class Health(Envelope):
    contract_version: str
    status: Literal["ready", "degraded", "unavailable"]
    components: list[HealthItem]
    features: list[str]


class Availability(Envelope):
    date: str
    observation_frames: list[int]
    products: list[Product]
    verified_frames: list[int]
    missing_frames: list[int]


class Capabilities(Envelope):
    registered_products: list[ProductName]
    supported: list[str]
    unsupported: list[str]
    max_observation_hours: int
    observation_start: str
    observation_end: str
    planner: Literal["rule", "llm", "unavailable"]


class EventPage(Envelope):
    items: list[Event]
    total: int
    next_offset: int | None


class EventDetail(Envelope):
    event: Event
    line_ids: list[str]


class WeatherRow(Model):
    time: str
    cell_id: int
    precip: float | None
    temp: float | None
    rh: float | None
    press: float | None
    ws: float | None
    missing_fields: list[str]


class Weather(Envelope):
    items: list[WeatherRow]
    total: int
    next_offset: int | None


class FrameKpi(Model):
    total_strokes: int
    active_cells: int
    prob_max: float | None
    hot_cells: int | None
    red_lines: int | None
    orange_lines: int | None
    exposed_towers: int | None


class Snapshot(Envelope):
    frame_time: str
    frame_id: int
    product: ProductName
    head: int
    kpi: FrameKpi
    observations: Observations
    forecast: Forecast | None
    lines: Lines | None
    warnings: list[str]


class HotCell(Model):
    cell_id: int
    probability: float


class GridStats(Location):
    cell_count: int
    prob_mean: float | None
    prob_max: float | None
    threshold: float
    cells_ge_threshold: int
    cells_ge_expose: int
    top_cells: list[HotCell]


class LeadEntry(Model):
    head: int
    valid_start: str
    valid_end: str
    prob_mean: float | None
    prob_max: float | None
    threshold: float


class Leads(Envelope):
    product: ProductName
    frame_id: int
    frame_time: str
    model_version: str
    items: list[LeadEntry]


class VerificationResult(Location):
    mode: Literal["official", "trial"]
    threshold: float
    official_threshold: float
    alarm_count: int
    verification: Verification | None
    reason: str | None


class ExposedTower(Model):
    tower_id: str
    cell_id: int
    probability: float
    exposed: bool


class LineDetail(Location):
    risk: Risk
    voltage_factor: float
    history_factor: float
    exposure_threshold: float
    corridor_cells: list[int]
    towers: list[ExposedTower]


class LinePoint(Model):
    frame_id: int
    frame_time: str
    valid_start: str
    valid_end: str
    model_version: str | None
    risk: Risk | None
    reason: str | None


class LineTrend(Envelope):
    line_id: str
    product: ProductName
    head: int
    items: list[LinePoint]


class FaultRow(Model):
    fault_id: str
    fault_time: str
    fault_type: str
    measure_category: str | None
    outage_duration_min: float | None
    affected_users: int | None


class Faults(Envelope):
    line_id: str
    items: list[FaultRow]


class Session(Envelope):
    session_id: str
    created_at: str


class SessionSummary(Model):
    session_id: str
    title: str
    preview_text: str
    turn_count: int
    report_count: int
    latest_report_id: str | None = None
    pinned: bool
    context_version: str
    created_at: str
    updated_at: str


class SessionPage(Envelope):
    items: list[SessionSummary]
    total: int
    next_offset: int | None


class SessionUpdate(Input):
    title: str | None = Field(None, min_length=1, max_length=80)
    pinned: bool | None = None

    @model_validator(mode="after")
    def require_any(self):
        if self.title is None and self.pinned is None:
            raise ValueError("请至少提供 title 或 pinned 之一。")
        return self


class DeletedSession(Envelope):
    session_id: str
    deleted: bool


class TraceStep(Model):
    iteration: int
    agent: str
    tool: Literal[
        "query_lightning",
        "query_grid_probability",
        "assess_line_risk",
        "rank_risk_lines",
        "search_measures",
        "get_data_capabilities",
        "build_report",
        "inspect_system_capabilities",
        "lookup_line_profile",
        "query_line_fault_history",
        "lookup_measures_and_regulations",
        "query_lightning_activity",
        "query_corridor_weather",
        "query_grid_forecast",
        "assess_lines_risk",
        "rank_all_lines",
        "query_risk_trajectory",
        "diagnose_forecast_verification",
        "compile_warning_report",
        "consult_peer_specialist",
    ]
    query_summary: str
    ok: bool
    summary: str
    elapsed_ms: float
    sources: list[str]
    error: str | None


class Turn(Model):
    message_id: str
    message: str
    created_at: str
    response: Chat
    trace_steps: list[TraceStep] | None = None


class History(Envelope):
    session_id: str
    items: list[Turn]
    total: int
    next_offset: int | None


class MemoryItem(Model):
    memory_id: str
    kind: Literal["watchlist", "preference", "domain_note"]
    topic_key: str
    content: str
    line_ids: list[str]
    importance: int
    updated_at: str


class EpisodeItem(Model):
    episode_id: str
    session_id: str
    turn_start: int
    turn_end: int
    data_version: str
    time_anchor: str | None
    line_ids: list[str]
    summary_text: str
    created_at: str


class MemoryCenter(Envelope):
    items: list[MemoryItem]
    episodes: list[EpisodeItem]


class DeletedMemory(Envelope):
    memory_id: str
    deleted: bool


class Trace(Envelope):
    trace_id: str
    status: str
    steps: list[TraceStep]
    evidence: list[Evidence]
    iterations: int | None = None
    model_calls: int | None = None
    elapsed_ms: float | None = None


class Measure(Model):
    measure_id: str
    category: str
    measure_text: str
    applicable_voltage: str
    citation: str
    priority: int
    reg_ids: list[str]
    source_type: str | None = None


class Measures(Envelope):
    items: list[Measure]


class Regulation(Envelope):
    reg_id: str
    title: str
    code: str
    issuer: str
    year: int | None
    relevant_content: str
    citation: str


class ReportRef(Model):
    version: str
    report_id: str
    created_at: str
    frame_time: str
    frame_id: int
    product: ProductName
    head: int
    model_version: str


class ReportPage(Envelope):
    items: list[ReportRef]
    total: int
    next_offset: int | None


class QualityGate(Model):
    gate: Literal["G1", "G2", "G3", "G4", "G5"]
    status: Literal["pass", "fail", "unverified"]
    detail: str


class Quality(Envelope):
    dataset_id: str
    gates: list[QualityGate]
    total_strokes: int
    in_grid: int
    missing_weather_fraction: float
    source_files: list[FileRecord]
    limitations: list[str]


class ScoreRow(Model):
    product: ProductName
    head: int
    model_version: str
    split: Literal["train", "val", "test"]
    threshold: float
    domain: str
    samples: int
    tp: int
    fp: int
    fn: int
    tn: int
    csi: float | None
    pod: float | None
    far: float | None
    hss: float | None
    precision: float | None
    pr_auc: float | None
    brier: float | None
    ece: float | None
    calibration: str


class Metrics(Envelope):
    split_id: str
    items: list[ScoreRow]


class ExperimentRow(Model):
    run_id: str
    product: ProductName
    seed: int
    variant: str
    changed_variable: str
    split_id: str
    params: int
    train_seconds: float
    inference_ms: float
    metrics: list[ScoreRow]


class Experiments(Envelope):
    items: list[ExperimentRow]
    limitations: list[str]


class SensitivityRow(Model):
    aggregation: str
    exposure_threshold: float
    history_enabled: bool
    severity_multiplier: float
    red: int
    orange: int
    exposed_towers: int
    diagnostic_hit_rate: float | None


class Sensitivity(Location):
    items: list[SensitivityRow]


class CreatedReport(Report):
    report_id: str
    created_at: str
    trace_id: str
