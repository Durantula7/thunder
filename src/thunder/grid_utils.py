"""纯 Python 时空网格与 15 min 帧换算工具（零外部依赖、零文件 I/O）。"""

from __future__ import annotations

from datetime import datetime, timedelta

from thunder.config import (
    FRAME_SECONDS,
    FRAMES_PER_DAY,
    GRID_CELLS,
    GRID_COLS,
    GRID_ROWS,
    PRODUCTS,
    TIME_ORIGIN,
    TOTAL_FRAMES,
    USABLE_24H_FRAMES,
)
from thunder.exceptions import ValidationInputError

_TIME_FORMATS = (
    "%Y-%m-%d %H:%M:%S",
    "%Y-%m-%d %H:%M",
    "%Y-%m-%dT%H:%M:%S",
    "%Y-%m-%dT%H:%M",
)


def cell_id_from_rc(row: int, col: int) -> int:
    """将 (row, col) 换算为统一网格编号 cell_id = row * 71 + col。"""
    if not (0 <= row < GRID_ROWS):
        raise ValidationInputError(f"行号 row={row} 越界，合法范围为 0..{GRID_ROWS - 1}。")
    if not (0 <= col < GRID_COLS):
        raise ValidationInputError(f"列号 col={col} 越界，合法范围为 0..{GRID_COLS - 1}。")
    return row * GRID_COLS + col


def rc_from_cell_id(cell_id: int) -> tuple[int, int]:
    """将 cell_id 反向解码为 (row, col)。"""
    if not (0 <= cell_id < GRID_CELLS):
        raise ValidationInputError(f"格点编号 cell_id={cell_id} 越界，合法范围为 0..{GRID_CELLS - 1}。")
    return divmod(cell_id, GRID_COLS)


def parse_virtual_time(ts: str | datetime) -> datetime:
    """解析虚拟时间字符串或 datetime（忽略毫秒与时区偏移，按 Asia/Shanghai 虚拟时间口径处理）。"""
    if isinstance(ts, datetime):
        return ts.replace(tzinfo=None)

    text = str(ts).strip()
    if not text:
        raise ValidationInputError("时间参数不能为空，请提供 2026-06-01 至 2026-06-30 范围内的虚拟时间。")

    # 兼容带毫秒或 Z/+08:00 后缀的 ISO 字符串
    clean = text.split(".")[0].replace("Z", "").split("+")[0].strip()
    for fmt in _TIME_FORMATS:
        try:
            return datetime.strptime(clean, fmt)
        except ValueError:
            continue

    raise ValidationInputError(
        f"无法解析时间 '{ts}'，请使用 'YYYY-MM-DD HH:MM' 或 'YYYY-MM-DD HH:MM:SS' 格式。"
    )


def time_to_frame_idx(
    ts: str | datetime,
    *,
    max_frames: int = TOTAL_FRAMES,
) -> tuple[int, str]:
    """将虚拟时间向下对齐到不晚于它的 15 min 帧，返回 (frame_idx, frame_time_str)。"""
    dt = parse_virtual_time(ts)
    delta_seconds = (dt - TIME_ORIGIN).total_seconds()
    max_exclusive = TIME_ORIGIN + timedelta(seconds=max_frames * FRAME_SECONDS)
    if delta_seconds < 0 or dt >= max_exclusive:
        last_valid = frame_idx_to_time(max_frames - 1)
        raise ValidationInputError(
            f"时间 '{dt.strftime('%Y-%m-%d %H:%M:%S')}' 超出可用范围"
            f"（{TIME_ORIGIN.strftime('%Y-%m-%d %H:%M:%S')} ~ {last_valid}）。"
        )
    frame_idx = int(delta_seconds // FRAME_SECONDS)
    return frame_idx, frame_idx_to_time(frame_idx)


def frame_idx_to_time(frame_idx: int) -> str:
    """将帧索引转换为标准虚拟时间字符串 'YYYY-MM-DD HH:MM:SS'。"""
    if not (0 <= frame_idx < TOTAL_FRAMES):
        raise ValidationInputError(f"帧索引 frame_idx={frame_idx} 越界，合法范围为 0..{TOTAL_FRAMES - 1}。")
    dt = TIME_ORIGIN + timedelta(seconds=frame_idx * FRAME_SECONDS)
    return dt.strftime("%Y-%m-%d %H:%M:%S")


def validate_prediction_frame_idx(frame_idx: int) -> None:
    """校验预测起报帧索引是否在完整 24 h 标签覆盖范围内（0..2783）。"""
    if not (0 <= frame_idx < USABLE_24H_FRAMES):
        raise ValidationInputError(
            f"起报帧 frame_idx={frame_idx} 超出可预报范围（0..{USABLE_24H_FRAMES - 1}）。"
        )


def day_to_frame_range(day: str) -> tuple[int, int]:
    """将 '2026-06-DD' 转为当日 96 帧的左闭右开范围 (start_idx, end_idx)。"""
    try:
        dt = datetime.strptime(day.strip(), "%Y-%m-%d")
    except ValueError as exc:
        raise ValidationInputError(f"日期 '{day}' 格式非法，请使用 'YYYY-MM-DD'。") from exc

    day_offset = (dt - TIME_ORIGIN).days
    if not (0 <= day_offset < 30):
        raise ValidationInputError(f"日期 '{day}' 超出数据范围（2026-06-01 ~ 2026-06-30）。")

    start = day_offset * FRAMES_PER_DAY
    return start, start + FRAMES_PER_DAY


def validate_product_head(product: str, head_idx: int) -> str:
    """校验产品线名称与输出头索引，返回对应的标准头名称。"""
    spec = PRODUCTS.get(product)
    if spec is None:
        valid = ", ".join(PRODUCTS.keys())
        raise ValidationInputError(f"未知产品线 '{product}'，仅支持：{valid}。")
    head_names: tuple[str, ...] = spec["head_names"]  # type: ignore[assignment]
    if not (0 <= head_idx < len(head_names)):
        raise ValidationInputError(
            f"产品线 '{product}' 的 head 索引 {head_idx} 越界，合法范围为 0..{len(head_names) - 1}。"
        )
    return head_names[head_idx]


# The 1.1.0 product codes are intentionally separate from the legacy aliases.
HEAD_COUNTS = {"near": 2, "h1x24": 24, "h3x8": 8}


def parse_event_time(value: str | datetime) -> datetime:
    """Parse a virtual local timestamp without silently dropping milliseconds."""
    from zoneinfo import ZoneInfo

    from thunder.exceptions import ThunderError

    try:
        if isinstance(value, datetime):
            parsed = value
        else:
            text = value.strip()
            if len(text) < 16 or text[10] not in ("T", " "):
                raise ValueError
            parsed = datetime.fromisoformat(text.removesuffix("Z") + ("+00:00" if text.endswith("Z") else ""))
        if parsed.tzinfo is not None:
            parsed = parsed.astimezone(ZoneInfo("Asia/Shanghai")).replace(tzinfo=None)
        return parsed
    except (ValueError, TypeError, AttributeError, OverflowError) as exc:
        raise ThunderError(
            "时间非法，请提供完整日期和时刻，例如 2026-06-15T12:45:00。",
            code="INVALID_INPUT",
            status_code=422,
        ) from exc


def check_head(product: str, head: int) -> None:
    from thunder.exceptions import ThunderError

    if product not in HEAD_COUNTS:
        raise ThunderError("产品仅支持 near、h1x24、h3x8。", code="INVALID_INPUT", status_code=422)
    if type(head) is not int or not 0 <= head < HEAD_COUNTS[product]:
        raise ThunderError(
            f"{product} 的预报头须为 0 至 {HEAD_COUNTS[product] - 1}。", code="INVALID_INPUT", status_code=422
        )


def forecast_window(time: str | datetime, product: str, head: int) -> dict:
    """Derive the validity interval from the issue frame, never from wall time."""
    from thunder.config import TIME_MAX_EXCLUSIVE
    from thunder.exceptions import ThunderError

    check_head(product, head)
    requested = parse_event_time(time)
    if not TIME_ORIGIN <= requested < TIME_MAX_EXCLUSIVE:
        raise ThunderError("起报时刻须在 2026 年 6 月内。", code="INVALID_INPUT", status_code=422)
    frame_id = (requested - TIME_ORIGIN) // timedelta(seconds=FRAME_SECONDS)
    frame = TIME_ORIGIN + timedelta(seconds=frame_id * FRAME_SECONDS)
    width = (1, 3)[head] if product == "near" else 1 if product == "h1x24" else 3
    start = frame if product == "near" else frame + timedelta(hours=width * head)
    return {
        "requested_time": requested.isoformat(
            timespec="milliseconds" if requested.microsecond else "seconds"
        ),
        "frame_id": frame_id,
        "frame_time": frame.isoformat(),
        "product": product,
        "head": head,
        "valid_start": start.isoformat(),
        "valid_end": (start + timedelta(hours=width)).isoformat(),
    }
