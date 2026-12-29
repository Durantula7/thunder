"""轻量内存 Mock 占位 Provider（零 CSV 读取，仅用于第一天路由联调与契约测试）。"""

from __future__ import annotations

import asyncio
import math
import os
import re
from collections.abc import AsyncIterator
from datetime import datetime

from thunder.config import (
    DEFAULT_EXPOSE_THRESHOLD,
    DEMO_DAYS,
    FRAMES_PER_DAY,
    GRID_COLS,
    GRID_ROWS,
    NON_PRODUCTION_NOTICE,
    PRODUCTS,
    SAMPLE_STATEMENT,
    TIME_END,
    TIME_ORIGIN,
    TOTAL_FRAMES,
    USABLE_24H_FRAMES,
)
from thunder.grid_utils import (
    cell_id_from_rc,
    day_to_frame_range,
    frame_idx_to_time,
    validate_prediction_frame_idx,
    validate_product_head,
)
from thunder.risk_rules import compute_binary_metrics, compute_line_risk_metrics
from thunder.schemas import (
    AgentChatRequest,
    AgentChatResponse,
    AgentTraceStep,
    FrameKPI,
    FrameResponse,
    FrameVerification,
    GridSpec,
    LineMeta,
    LineRiskItem,
    MetaResponse,
    ProductSpec,
    RealtimeFrameEvent,
    StrokePoint,
    TowerMeta,
)

_MOCK_CAVEAT = "当前返回的是底座内存 Mock 占位数据（未读取真实 CSV 或正式模型），仅用于接口与大屏联调。"

# 仅使用与数据字典同编号规则的 10 条脱敏匿名馈线元信息占位
_MOCK_LINES: tuple[tuple[str, str, int, int, int, int], ...] = (
    ("FDR-01", "示范馈线01", 20, 2, 16, 18),
    ("FDR-02", "示范馈线02", 20, 2, 22, 24),
    ("FDR-03", "示范馈线03", 20, 2, 28, 30),
    ("FDR-04", "示范馈线04", 20, 3, 32, 35),
    ("FDR-05", "示范馈线05", 20, 2, 36, 40),
    ("FDR-06", "示范馈线06", 20, 2, 42, 44),
    ("FDR-07", "示范馈线07", 12, 3, 46, 48),
    ("FDR-08", "示范馈线08", 12, 2, 50, 52),
    ("FDR-09", "示范馈线09", 12, 3, 25, 50),
    ("FDR-10", "示范馈线10", 20, 2, 40, 24),
)


def _build_mock_lines_and_towers() -> tuple[list[LineMeta], list[TowerMeta]]:
    lines: list[LineMeta] = []
    towers: list[TowerMeta] = []
    for idx, (line_id, line_name, count, faults, r0, c0) in enumerate(_MOCK_LINES, start=1):
        lines.append(
            LineMeta(
                line_id=line_id,
                line_name=line_name,
                voltage_kv=10.0,
                tower_count=count,
                historical_fault_count=faults,
                status="在运",
            )
        )
        for t in range(count):
            row = min(GRID_ROWS - 1, max(0, r0 + (t // 3) - 3))
            col = min(GRID_COLS - 1, max(0, c0 + (t % 5) - 2))
            towers.append(
                TowerMeta(
                    tower_id=f"F{idx:02d}-T{t + 1:04d}",
                    line_id=line_id,
                    grid_row=row,
                    grid_col=col,
                    cell_id=cell_id_from_rc(row, col),
                    path_m=float(t * 200),
                )
            )
    return lines, towers


class MockFrameProvider:
    """确定性内存 Mock 帧数据提供者（移动模拟雷暴中心，便于验证前端渲染与翻行方向）。"""

    is_mock: bool = True
    data_ready: bool = False

    def __init__(self) -> None:
        self._lines, self._towers = _build_mock_lines_and_towers()
        self._towers_by_line: dict[str, list[TowerMeta]] = {}
        for tower in self._towers:
            self._towers_by_line.setdefault(tower.line_id, []).append(tower)

    def get_meta(self) -> MetaResponse:
        products = [
            ProductSpec(
                product_id=pid,
                display_name=str(spec["display_name"]),
                head_count=int(spec["head_count"]),  # type: ignore[arg-type]
                head_names=list(spec["head_names"]),  # type: ignore[arg-type]
            )
            for pid, spec in PRODUCTS.items()
        ]
        return MetaResponse(
            is_mock=True,
            sample_statement=SAMPLE_STATEMENT,
            grid=GridSpec(),
            time_range={
                "start": TIME_ORIGIN.strftime("%Y-%m-%d %H:%M:%S"),
                "end": TIME_END.strftime("%Y-%m-%d %H:%M:%S"),
                "total_frames": TOTAL_FRAMES,
                "usable_24h_frames": USABLE_24H_FRAMES,
                "frame_minutes": 15,
            },
            demo_days=list(DEMO_DAYS),
            products=products,
            lines=self._lines,
            towers=self._towers,
        )

    def get_frame(self, frame_idx: int, product: str, head_idx: int) -> FrameResponse:
        validate_prediction_frame_idx(frame_idx)
        head_name = validate_product_head(product, head_idx)
        frame_time = frame_idx_to_time(frame_idx)
        threshold = 0.30

        # 确定性移动模拟雷暴核，验证 65×71 矩阵维度与动态刷新
        phase = (frame_idx % FRAMES_PER_DAY) / float(FRAMES_PER_DAY)
        center_r = 18.0 + 30.0 * math.sin(phase * math.pi)
        center_c = 15.0 + 42.0 * phase
        head_decay = max(0.35, 1.0 - head_idx * 0.03)

        prob_grid: list[list[float]] = []
        max_prob = 0.0
        hotspot_cells = 0
        for r in range(GRID_ROWS):
            row_vals: list[float] = []
            dr2 = (r - center_r) ** 2
            for c in range(GRID_COLS):
                dist2 = dr2 + (c - center_c) ** 2
                p = round(min(0.95, 0.85 * head_decay * math.exp(-dist2 / 110.0)), 4)
                if p > max_prob:
                    max_prob = p
                if p >= threshold:
                    hotspot_cells += 1
                row_vals.append(p)
            prob_grid.append(row_vals)

        # 使用公共官方公式计算线路风险，确保 Mock 与真实接口口径一致
        line_risks: list[LineRiskItem] = []
        red_lines = 0
        orange_lines = 0
        exposed_total = 0
        for line in self._lines:
            towers = self._towers_by_line.get(line.line_id, [])
            tower_probs = [prob_grid[t.grid_row][t.grid_col] for t in towers]
            metrics = compute_line_risk_metrics(
                tower_probs,
                voltage_kv=line.voltage_kv,
                historical_fault_count=line.historical_fault_count,
                expose_threshold=DEFAULT_EXPOSE_THRESHOLD,
            )
            level = str(metrics["risk_level"])
            if level == "红":
                red_lines += 1
            elif level == "橙":
                orange_lines += 1
            exposed = int(metrics["exposed_towers"])
            exposed_total += exposed
            line_risks.append(
                LineRiskItem(
                    line_id=line.line_id,
                    line_name=line.line_name,
                    risk_score=float(metrics["risk_score"]),
                    risk_level=level,  # type: ignore[arg-type]
                    exposed_towers=exposed,
                    tower_count=int(metrics["tower_count"]),
                    tower_prob_mean=float(metrics["tower_prob_mean"]),
                )
            )
        line_risks.sort(key=lambda item: item.risk_score, reverse=True)

        # 构造少量确定性模拟正/负闪实况点
        strokes: list[StrokePoint] = []
        stroke_cells: set[int] = set()
        for k in range(8):
            sr = min(GRID_ROWS - 1, max(0, int(round(center_r + ((k % 3) - 1) * 3))))
            sc = min(GRID_COLS - 1, max(0, int(round(center_c + ((k % 4) - 1.5) * 3))))
            cid = cell_id_from_rc(sr, sc)
            stroke_cells.add(cid)
            current_ka = round((18.0 + k * 6.5) * (1.0 if k % 3 == 0 else -1.0), 2)
            strokes.append(
                StrokePoint(
                    event_id=f"mock-{frame_idx}-{k:02d}",
                    time=frame_time,
                    row=sr,
                    col=sc,
                    cell_id=cid,
                    current_ka=current_ka,
                    polarity="positive" if current_ka >= 0 else "negative",
                )
            )

        # 模拟校验统计（调用公共混淆矩阵公式）
        tp = max(1, hotspot_cells // 3)
        fp = max(0, hotspot_cells - tp)
        fn = max(0, len(stroke_cells) // 2)
        tn = max(0, GRID_ROWS * GRID_COLS - tp - fp - fn)
        ver = compute_binary_metrics(tp, fp, fn, tn)

        return FrameResponse(
            is_mock=True,
            frame_idx=frame_idx,
            frame_time=frame_time,
            product=product,
            head_idx=head_idx,
            head_name=head_name,
            threshold=threshold,
            prob_grid=prob_grid,
            strokes=strokes,
            line_risks=line_risks,
            kpi=FrameKPI(
                max_grid_prob=round(max_prob, 4),
                hotspot_cells=hotspot_cells,
                red_lines=red_lines,
                orange_lines=orange_lines,
                exposed_towers_total=exposed_total,
                stroke_count=len(strokes),
                stroke_active_cells=len(stroke_cells),
            ),
            verification=FrameVerification(
                available=True,
                threshold=threshold,
                tp=int(ver["tp"]),
                fp=int(ver["fp"]),
                fn=int(ver["fn"]),
                tn=int(ver["tn"]),
                pod=float(ver["pod"]),
                far=float(ver["far"]),
                csi=float(ver["csi"]),
                hss=float(ver["hss"]),
                note="底座 Mock 占位校验指标，待接入真实数据与预测模型。",
            ),
            caveats=[_MOCK_CAVEAT, NON_PRODUCTION_NOTICE],
        )


class MockRealtimeProvider:
    """内存 Mock SSE 历史回放流提供者（保留历史 event_time，附独立 replay_ts）。"""

    stream_mode: str = "mock"

    def __init__(self, frame_provider: MockFrameProvider) -> None:
        self._frame_provider = frame_provider

    async def stream_frames(
        self,
        *,
        mode: str,
        day: str,
        speed: float,
        start: int,
        loop: bool,
        product: str,
        head_idx: int,
        max_frames: int | None = None,
    ) -> AsyncIterator[RealtimeFrameEvent]:
        day_start, day_end = day_to_frame_range(day)
        usable_end = min(day_end, USABLE_24H_FRAMES)
        total_day_frames = max(1, usable_end - day_start)
        offset = start % total_day_frames
        sent = 0
        interval_sec = max(0.005, min(2.0, 0.8 / speed))

        while True:
            for rel_idx in range(offset, total_day_frames):
                frame_idx = day_start + rel_idx
                frame = self._frame_provider.get_frame(frame_idx, product, head_idx)
                sent += 1
                is_last = (not loop and rel_idx == total_day_frames - 1) or (
                    max_frames is not None and sent >= max_frames
                )
                progress_pct = round(((rel_idx + 1) / total_day_frames) * 100.0, 2)
                yield RealtimeFrameEvent(
                    event_time=frame.frame_time,
                    replay_ts=datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                    frame_idx=frame_idx,
                    progress_pct=progress_pct,
                    mode_label=f"历史回放（底座Mock占位/{mode}）",
                    stream_mode=self.stream_mode,
                    control_mode="client_controlled",
                    is_mock=True,
                    done=is_last,
                    frame=frame,
                )
                if is_last:
                    return
                await asyncio.sleep(interval_sec)
            offset = 0
            if not loop:
                return


class MockAgentProvider:
    """底座 Mock 智能体占位实现（验证接口格式、追问/拒答状态字段与大屏联动契约）。"""

    _OUT_OF_SCOPE_KEYWORDS = ("带电作业", "跳闸概率", "24小时", "24 小时", "塔级", "单塔")
    _LINE_PATTERN = re.compile(r"FDR-(?:0[1-9]|10)", re.IGNORECASE)
    _TIME_PATTERN = re.compile(r"2026-06-\d{2}(?:\s+\d{2}:\d{2}(?::\d{2})?)?")

    def is_llm_configured(self) -> bool:
        return bool(os.getenv("LIGHTNING_AGENT_API_KEY") or os.getenv("OPENAI_API_KEY"))

    def chat(self, req: AgentChatRequest) -> AgentChatResponse:
        query = req.query.strip()
        lines = sorted({m.upper() for m in self._LINE_PATTERN.findall(query)})
        time_match = self._TIME_PATTERN.search(query)
        ref_time = time_match.group(0) if time_match else None

        if any(kw in query for kw in self._OUT_OF_SCOPE_KEYWORDS):
            return AgentChatResponse(
                answer=(
                    "【底座占位拒答】您咨询的内容（如带电作业风险、24 小时巡检排班、跳闸概率或单塔定位）"
                    "超出当前 2 km 网格短期研判能力范围。建议改问具体起报时刻下某条 10 kV 线路的短期走廊风险或重点线路排行。"
                ),
                status="refused",
                iterations=1,
                planner_used="mock",
                is_mock=True,
                trace=[
                    AgentTraceStep(
                        iteration=1,
                        tool="get_data_capabilities",
                        arguments={},
                        ok=True,
                        summary="占位检查：确认请求超出已注册短期研判边界。",
                        latency_ms=0.5,
                    )
                ],
                referenced_lines=lines,
                referenced_time=ref_time,
                caveats=[_MOCK_CAVEAT, NON_PRODUCTION_NOTICE],
            )

        if lines and not ref_time and "措施" not in query:
            return AgentChatResponse(
                answer=(
                    f"【底座占位追问】检测到您关注线路 {', '.join(lines)}，但未提供起报时刻。"
                    "请补充具体虚拟时间（例如 2026-06-15 12:45）以便开展研判。"
                ),
                status="need_clarification",
                iterations=0,
                planner_used="mock",
                is_mock=True,
                trace=[],
                referenced_lines=lines,
                referenced_time=None,
                caveats=[_MOCK_CAVEAT],
            )

        return AgentChatResponse(
            answer=(
                f"【底座 Mock 占位答复】已收到问句：“{query}”。当前路由契约与前后端联调链路畅通，"
                "待 C 完成 M6 真实工具与智能体编排并注册 AgentProvider 后将返回真实研判结果。"
            ),
            status="answered",
            iterations=1,
            planner_used="mock",
            is_mock=True,
            trace=[
                AgentTraceStep(
                    iteration=1,
                    tool="mock_stub",
                    arguments={"query": query},
                    ok=True,
                    summary="底座占位路由响应正常。",
                    latency_ms=0.4,
                )
            ],
            referenced_lines=lines or ["FDR-05"],
            referenced_time=ref_time or "2026-06-15 12:45:00",
            caveats=[_MOCK_CAVEAT, NON_PRODUCTION_NOTICE],
        )
