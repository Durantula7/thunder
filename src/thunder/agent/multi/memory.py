"""Enterprise 4-tier session/persistent memory management, relative time algebra, and Fact-Memory Firewall."""

from __future__ import annotations

import copy
import re
import unicodedata
from collections.abc import Sequence
from datetime import datetime, timedelta
from typing import Any

from pydantic import ValidationError

from thunder.application.evidence import NOTICE
from thunder.config import FRAME_MINUTES, TIME_MAX_EXCLUSIVE, TIME_ORIGIN
from thunder.exceptions import ThunderError
from thunder.grid_utils import forecast_window, parse_event_time

from .state import (
    AnchorState,
    DialogueDigest,
    EntityBlackboard,
    FactLedger,
    LongTermMemoryOp,
    OrchestrationPlan,
    RecalledMemoryBundle,
    SessionMemoryV2,
    TurnDigest,
)

VALID_LINES: frozenset[str] = frozenset(f"FDR-{i:02d}" for i in range(1, 11))
_LINE_RE = re.compile(r"FDR[-_－]?(\d{1,2})(?![0-9A-Z])", re.IGNORECASE)
_ISO_ANCHOR_RE = re.compile(r"2026-06-\d{2}T\d{2}:\d{2}:\d{2}(?:\.\d+)?")

# Privacy & secret scrubber (never strips product/head notation such as near/1 or h1x24/0)
_SECRET_RE = re.compile(
    r"(?i)(?:"
    r"\bsk-[a-z0-9_-]{3,}"
    r"|\b(?:api[_-]?key|apikey|secret[_-]?key|access[_-]?token|auth[_-]?token|password|passwd|pwd|secret|key)\s*[:=]\s*[^\s,，。;；\"'<>]+"
    r"|\bbearer\s+[a-z0-9._\-]{6,}"
    r"|(?<![a-z0-9])[a-z]:[\\/][^\s,，。;；\"'<>]+"
    r"|(?:(?<=\s)|^)/(?:Users|home|etc|var|tmp|opt|root)/[^\s,，。;；\"'<>]+"
    r")"
)

# Fact-Memory Firewall: rejects transient computed metrics from entering L4 memory_long_term
_TRANSIENT_CONTENT_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(
        r"(?:风险分|原分|展示分|综合分|逐塔(?:概率)?均值|概率均值|概率峰值|格点概率|命中率|虚警率|临界成功指数|POD|FAR|CSI)"
        r"\s*(?:[:=为是达约]|高达|达到)?\s*\d",
        re.IGNORECASE,
    ),
    re.compile(
        r"(?:落雷|闪击|雷击次数|正闪|负闪|活跃格|热点格|暴露杆?塔)\s*(?:[:=为是达约共]|次数|总数)?\s*\d"
    ),
    re.compile(r"\d[\d,]*\s*次(?:落雷|闪击|正闪|负闪)"),
    re.compile(r"(?:电流|幅值|峰值)\s*(?:[:=为是达约])?\s*[+-]?\d+(?:\.\d+)?\s*kA", re.IGNORECASE),
    re.compile(r"(?:风险|概率|均值|峰值|得分).{0,8}\b0\.\d{3,}\b"),
    re.compile(r"(?:降水|气温|温度|相对湿度|湿度|气压|风速)\s*(?:[:=为是达约]|均值|峰值)+\s*-?\d"),
    re.compile(r"(?:当前|目前|本次|本帧|刚才).{0,8}(?:风险等级|预警等级|[红橙黄蓝]色(?:预警|风险|等级))"),
    re.compile(r"排第\s*\d+\s*名"),
)
_TRANSIENT_TOPIC_RE = re.compile(
    r"(?i)(?:^|[:._-])(?:risk_score|score|stroke_count|strokes|prob_mean|probability|ranking)(?:$|[:._-])"
)

_CN_DIGITS = "零一二三四五六七八九"
_NUM_TOKEN = r"(?:\d+(?:\.\d+)?|[零一二两三四五六七八九十]+)"

_EXPLICIT_DATETIME_RE = re.compile(
    r"(?:(?P<y>\d{4})\s*[-年/]\s*)?(?P<m>\d{1,2})\s*[-月/]\s*(?P<d>\d{1,2})\s*[日号]?"
    r"(?:[T\s,，]*(?P<pm>上午|下午|晚上|中午|凌晨)?\s*(?P<h>\d{1,2})\s*[:点时]\s*(?P<i>\d{1,2}|半)?\s*分?"
    r"(?:\s*:\s*(?P<s>\d{1,2}))?)?",
    re.IGNORECASE,
)
_CLOCK_ONLY_RE = re.compile(
    r"(?<![0-9.\-/年月日号同这那某小])(?P<pm>上午|下午|晚上|中午|凌晨)?\s*(?P<h>\d{1,2})\s*(?:(?P<sep>:)|[点时])\s*"
    r"(?:(?P<i>\d{1,2}|半)\s*分?(?:\s*:\s*(?P<s>\d{1,2}))?)?",
    re.IGNORECASE,
)


def extract_line_ids(text: str) -> list[str]:
    """Extract normalized unique valid line IDs (FDR-01..FDR-10) preserving mention order."""
    if not text:
        return []
    found: list[str] = []
    for match in _LINE_RE.finditer(text):
        num = int(match.group(1))
        if 1 <= num <= 10:
            code = f"FDR-{num:02d}"
            if code not in found:
                found.append(code)
    return found


def scrub_user_message(text: str) -> str:
    """Scrub API keys, passwords, tokens, and local filesystem paths from user/memory text."""
    if not text:
        return ""
    return _SECRET_RE.sub("[已隐藏]", str(text))


def _parse_cn_number(token: str) -> float:
    token = token.strip()
    if token[0].isdigit():
        return float(token)
    s = token.replace("两", "二")
    if s == "半":
        return 0.5
    left, sep, right = s.partition("十")
    if not sep and len(left) == 1 and left in _CN_DIGITS:
        return float(_CN_DIGITS.index(left))
    if sep and len(left) <= 1 and len(right) <= 1:
        tens = _CN_DIGITS.index(left) if left else 1
        ones = _CN_DIGITS.index(right) if right else 0
        return float(tens * 10 + ones)
    raise ValueError(f"无法解析数量: {token}")


def _normalize_clock_words(text: str) -> str:
    normalized = unicodedata.normalize("NFKC", text)
    normalized = normalized.replace("半小时", "0.5小时").replace("半个小时", "0.5小时")
    return re.sub(
        r"(?<![同这那某每逐上下前后])[零一二两三四五六七八九十]{1,3}"
        r"(?=\s*(?:月|日|号|点|时(?![刻间候段长期序代])|分(?![析布类段数钟配])))",
        lambda m: str(int(_parse_cn_number(m.group(0)))),
        normalized,
    )


def _in_sample_point(dt: datetime) -> bool:
    return TIME_ORIGIN <= dt < TIME_MAX_EXCLUSIVE


def _in_sample_window(start: datetime, end: datetime) -> bool:
    return TIME_ORIGIN <= start < end <= TIME_MAX_EXCLUSIVE and (end - start) <= timedelta(hours=24)


def resolve_relative_time(text: str, anchor: str | None = None) -> dict[str, Any]:
    """Resolve explicit or relative virtual timestamps strictly within [2026-06-01, 2026-07-01).

    NEVER reads datetime.now() or host OS wall clock.
    """
    result: dict[str, Any] = {
        "time_anchor": None,
        "obs_window": None,
        "out_of_bounds": False,
        "needs_anchor": False,
        "error": None,
    }
    if not text or not text.strip():
        result["needs_anchor"] = anchor is None
        return result

    anchor_dt: datetime | None = None
    if anchor:
        try:
            parsed_anchor = parse_event_time(anchor)
            if _in_sample_point(parsed_anchor):
                anchor_dt = parsed_anchor
            else:
                result["out_of_bounds"] = True
                result["error"] = "基准时间超出 2026 年 6 月样本范围 [2026-06-01, 2026-07-01)。"
                return result
        except ThunderError:
            anchor_dt = None

    clean = _normalize_clock_words(text)

    # 1. Check explicit ISO or Chinese date/datetime mentions first
    explicit_dts: list[datetime] = []
    for m in _EXPLICIT_DATETIME_RE.finditer(clean):
        year = int(m.group("y") or 2026)
        month = int(m.group("m"))
        day = int(m.group("d"))
        has_clock = m.group("h") is not None
        hour = int(m.group("h") or 0)
        pm = m.group("pm")
        if pm in ("下午", "晚上") and hour < 12:
            hour += 12
        elif pm == "中午" and hour < 11:
            hour += 12
        minute_raw = m.group("i")
        minute = 30 if minute_raw == "半" else int(minute_raw or 0)
        second = int(m.group("s") or 0)
        if not has_clock and anchor_dt is not None:
            hour, minute, second = anchor_dt.hour, anchor_dt.minute, anchor_dt.second
        try:
            dt = datetime(year, month, day, hour, minute, second)
        except ValueError:
            result["out_of_bounds"] = True
            result["error"] = "日期或时刻格式不合法。"
            return result
        explicit_dts.append(dt)

    if len(explicit_dts) >= 2:
        start_dt, end_dt = explicit_dts[0], explicit_dts[1]
        if not _in_sample_window(start_dt, end_dt):
            result["out_of_bounds"] = True
            result["error"] = "时间区间超出 2026 年 6 月样本范围 [2026-06-01, 2026-07-01) 或跨度超过 24 小时。"
            return result
        result["obs_window"] = [start_dt.isoformat(), end_dt.isoformat()]
        if _in_sample_point(end_dt):
            result["time_anchor"] = end_dt.isoformat()
        elif _in_sample_point(start_dt):
            result["time_anchor"] = start_dt.isoformat()
        return result

    if len(explicit_dts) == 1:
        base_dt = explicit_dts[0]
        if not _in_sample_point(base_dt):
            result["out_of_bounds"] = True
            result["error"] = "时间超出 2026 年 6 月样本范围 [2026-06-01, 2026-07-01)。"
            return result
        anchor_dt = base_dt

    # 2. Check day-level relative shifts ("昨天", "前一天", "明天", "后一天", "次日", "前天", "后天")
    day_delta = 0
    if re.search(r"前天", clean):
        day_delta = -2
    elif re.search(r"昨天|昨日|前一天|上一天", clean):
        day_delta = -1
    elif re.search(r"后天", clean):
        day_delta = 2
    elif re.search(r"明天|明日|后一天|下一天|次日", clean):
        day_delta = 1

    # 3. Check hour/minute/frame relative shifts & backward observation spans
    obs_back_match = re.search(
        rf"(?:过去|近|最近|前|上|回看|起报前)\s*({_NUM_TOKEN})\s*(?:个?\s*小时|h\b)",
        clean,
        re.IGNORECASE,
    )
    shift_fwd_h = re.search(
        rf"(?:往后推?|向后推?|延后|推迟|再过|后推)\s*({_NUM_TOKEN})\s*(?:个?\s*小时|h\b)"
        rf"|({_NUM_TOKEN})\s*(?:个?\s*小时|h\b)\s*(?:后|之后|以后)",
        clean,
        re.IGNORECASE,
    )
    shift_bwd_h = re.search(
        rf"(?:往前推?|向前推?|提前|前推)\s*({_NUM_TOKEN})\s*(?:个?\s*小时|h\b)"
        rf"|({_NUM_TOKEN})\s*(?:个?\s*小时|h\b)\s*(?:前|之前|以前)",
        clean,
        re.IGNORECASE,
    )
    shift_fwd_m = re.search(
        rf"(?:往后推?|向后推?|延后|推迟|再过)\s*({_NUM_TOKEN})\s*分钟"
        rf"|({_NUM_TOKEN})\s*分钟\s*(?:后|之后|以后)",
        clean,
    )
    shift_bwd_m = re.search(
        rf"(?:往前推?|向前推?|提前)\s*({_NUM_TOKEN})\s*分钟"
        rf"|({_NUM_TOKEN})\s*分钟\s*(?:前|之前|以前)",
        clean,
    )
    next_frame = bool(re.search(r"下一帧|后一帧", clean))
    prev_frame = bool(re.search(r"上一帧|前一帧", clean))
    deictic_now = bool(re.search(r"现在|当前|目前|今天|今日|刚才|此时|同一时刻", clean))

    # Clock-only expression inheriting anchor's date (e.g. "下午2点半", "14:15")
    clock_matches: list[tuple[int, int, int]] = []
    if not explicit_dts:
        for cm in _CLOCK_ONLY_RE.finditer(clean):
            end_pos = cm.end()
            raw_tok = cm.group(0)
            if cm.group("sep") == ":" and cm.group("i") is None:
                continue
            if "时" in raw_tok and clean[end_pos:].startswith(("刻", "间", "候", "段", "长", "期", "序", "代")):
                continue
            h = int(cm.group("h"))
            pm = cm.group("pm")
            if pm in ("下午", "晚上") and h < 12:
                h += 12
            elif pm == "中午" and h < 11:
                h += 12
            i_raw = cm.group("i")
            minute = 30 if i_raw == "半" else int(i_raw or 0)
            sec = int(cm.group("s") or 0)
            if 0 <= h <= 23 and 0 <= minute <= 59 and 0 <= sec <= 59:
                clock_matches.append((h, minute, sec))

    has_relative_expr = any(
        (
            day_delta != 0,
            obs_back_match is not None,
            shift_fwd_h is not None,
            shift_bwd_h is not None,
            shift_fwd_m is not None,
            shift_bwd_m is not None,
            next_frame,
            prev_frame,
            deictic_now,
            bool(clock_matches),
        )
    )

    if anchor_dt is None:
        if has_relative_expr:
            result["needs_anchor"] = True
            result["error"] = "缺少基准时刻，请提供 2026 年 6 月内的具体日期与时刻（例如 2026-06-15 12:45）。"
        return result

    target_dt = anchor_dt + timedelta(days=day_delta)

    if len(clock_matches) >= 2:
        s_h, s_m, s_s = clock_matches[0]
        e_h, e_m, e_s = clock_matches[1]
        s_dt = target_dt.replace(hour=s_h, minute=s_m, second=s_s, microsecond=0)
        e_dt = target_dt.replace(hour=e_h, minute=e_m, second=e_s, microsecond=0)
        if not _in_sample_window(s_dt, e_dt):
            result["out_of_bounds"] = True
            result["error"] = "时间区间超出 2026 年 6 月样本范围 [2026-06-01, 2026-07-01)。"
            return result
        result["obs_window"] = [s_dt.isoformat(), e_dt.isoformat()]
        result["time_anchor"] = e_dt.isoformat() if _in_sample_point(e_dt) else s_dt.isoformat()
        return result

    if len(clock_matches) == 1:
        c_h, c_m, c_s = clock_matches[0]
        target_dt = target_dt.replace(hour=c_h, minute=c_m, second=c_s, microsecond=0)

    if shift_fwd_h:
        hours = _parse_cn_number(shift_fwd_h.group(1) or shift_fwd_h.group(2))
        target_dt = target_dt + timedelta(hours=hours)
    elif shift_bwd_h:
        hours = _parse_cn_number(shift_bwd_h.group(1) or shift_bwd_h.group(2))
        target_dt = target_dt - timedelta(hours=hours)
    elif shift_fwd_m:
        mins = _parse_cn_number(shift_fwd_m.group(1) or shift_fwd_m.group(2))
        target_dt = target_dt + timedelta(minutes=mins)
    elif shift_bwd_m:
        mins = _parse_cn_number(shift_bwd_m.group(1) or shift_bwd_m.group(2))
        target_dt = target_dt - timedelta(minutes=mins)
    elif next_frame:
        target_dt = target_dt + timedelta(minutes=FRAME_MINUTES)
    elif prev_frame:
        target_dt = target_dt - timedelta(minutes=FRAME_MINUTES)

    if obs_back_match and not shift_bwd_h:
        span_hours = _parse_cn_number(obs_back_match.group(1))
        end_dt = target_dt
        if "起报前" in clean:
            end_dt = end_dt.replace(minute=(end_dt.minute // 15) * 15, second=0, microsecond=0)
        start_dt = end_dt - timedelta(hours=span_hours)
        if not _in_sample_window(start_dt, end_dt):
            result["out_of_bounds"] = True
            result["error"] = "推算的实况窗口超出 2026 年 6 月样本范围 [2026-06-01, 2026-07-01) 或跨度超过 24 小时。"
            return result
        result["obs_window"] = [start_dt.isoformat(), end_dt.isoformat()]
        if _in_sample_point(target_dt):
            result["time_anchor"] = target_dt.isoformat()
        return result

    if not _in_sample_point(target_dt):
        result["out_of_bounds"] = True
        result["error"] = "推算时间超出 2026 年 6 月样本范围 [2026-06-01, 2026-07-01)。"
        return result

    result["time_anchor"] = target_dt.isoformat()
    return result


def validate_memory_ops(raw_ops: Sequence[LongTermMemoryOp | dict]) -> list[dict[str, Any]]:
    """Fact-Memory Firewall & privacy scrubber for L4 long-term memory candidates."""
    if not raw_ops:
        return []

    deduped: dict[tuple[str, str], dict[str, Any]] = {}
    for raw in raw_ops:
        try:
            op = raw if isinstance(raw, LongTermMemoryOp) else LongTermMemoryOp.model_validate(raw)
        except ValidationError:
            continue

        topic_key = scrub_user_message(op.topic_key).strip()[:120]
        raw_content = op.content.strip()
        if not topic_key or not raw_content:
            continue

        # Block transient computed metrics (risk scores, stroke counts, probabilities, weather readings)
        if _TRANSIENT_TOPIC_RE.search(topic_key):
            continue
        if any(pattern.search(raw_content) for pattern in _TRANSIENT_CONTENT_PATTERNS):
            continue

        cleaned_content = scrub_user_message(raw_content).strip()[:500]
        if not cleaned_content or cleaned_content == "[已隐藏]":
            continue

        normalized_lines: list[str] = []
        for lid in op.line_ids:
            for code in extract_line_ids(str(lid)):
                if code not in normalized_lines:
                    normalized_lines.append(code)
        if not normalized_lines:
            normalized_lines = extract_line_ids(cleaned_content)

        deduped[(op.kind, topic_key)] = {
            "kind": op.kind,
            "topic_key": topic_key,
            "content": cleaned_content,
            "line_ids": normalized_lines,
            "importance": max(1, min(5, int(op.importance))),
        }

    return list(deduped.values())


def load_session_memory(state: dict | SessionMemoryV2 | None, version: str) -> SessionMemoryV2:
    """Load or upgrade v1/v2 session state, clearing version-pinned blackboard on version change."""
    if isinstance(state, SessionMemoryV2):
        mem = state.model_copy(deep=True)
        if mem.context_version and mem.context_version != version:
            if isinstance(mem.anchors.pending_negotiation, dict):
                if mem.anchors.pending_negotiation.get("version") not in (None, version):
                    mem.anchors.pending_negotiation = None
            mem.blackboard = EntityBlackboard(version=version)
        else:
            mem.blackboard.version = version
        mem.context_version = version
        return mem

    raw = copy.deepcopy(state) if isinstance(state, dict) else {}
    if raw.get("schema_version") == 2:
        try:
            mem = SessionMemoryV2.model_validate(raw)
        except ValidationError:
            mem = SessionMemoryV2(context_version=version, blackboard=EntityBlackboard(version=version))
        if mem.context_version and mem.context_version != version:
            if isinstance(mem.anchors.pending_negotiation, dict):
                if mem.anchors.pending_negotiation.get("version") not in (None, version):
                    mem.anchors.pending_negotiation = None
            mem.blackboard = EntityBlackboard(version=version)
        elif mem.blackboard.version and mem.blackboard.version != version:
            mem.blackboard = EntityBlackboard(version=version)
        else:
            mem.blackboard.version = version
        mem.context_version = version
        return mem

    # Upgrade legacy v1 session state seamlessly
    confirmed = dict(raw.get("confirmed") or {})
    prev_version = raw.get("context_version") or version
    same_version = prev_version == version

    time_anchor = confirmed.get("time") if isinstance(confirmed.get("time"), str) else None
    prod = confirmed.get("product") if confirmed.get("product") in ("near", "h1x24", "h3x8") else None
    head = confirmed.get("head") if type(confirmed.get("head")) is int else None
    frame_id: int | None = None
    if time_anchor and prod and head is not None:
        try:
            frame_id = forecast_window(time_anchor, prod, head)["frame_id"]
        except ThunderError:
            frame_id = None

    obs_win: list[str] | None = None
    if isinstance(confirmed.get("start"), str) and isinstance(confirmed.get("end"), str):
        obs_win = [confirmed["start"], confirmed["end"]]

    pending = raw.get("pending") if (same_version and isinstance(raw.get("pending"), dict)) else None
    anchors = AnchorState(
        time_anchor=time_anchor,
        frame_id=frame_id,
        product=prod,
        head=head,
        default_window=bool(confirmed.get("default_window", False)),
        last_obs_window=obs_win,
        pending_negotiation=pending,
    )

    bb = EntityBlackboard(version=version)
    if same_version:
        if isinstance(confirmed.get("line_id"), str) and confirmed["line_id"] in VALID_LINES:
            bb.focus_lines.append(confirmed["line_id"])
        last_focus = raw.get("last_focus")
        if isinstance(last_focus, dict) and last_focus.get("version") == version:
            if type(last_focus.get("frame_id")) is int:
                bb.frame_id = last_focus["frame_id"]
            lf_line = last_focus.get("line_id")
            if isinstance(lf_line, str) and lf_line in VALID_LINES and lf_line not in bb.focus_lines:
                bb.focus_lines.insert(0, lf_line)

    return SessionMemoryV2(
        schema_version=2,
        context_version=version,
        confirmed=confirmed,
        anchors=anchors,
        blackboard=bb,
        dialogue_digest=DialogueDigest(),
    )


def _update_blackboard(
    prev: EntityBlackboard,
    *,
    version: str,
    ledger: FactLedger | None,
    plan: OrchestrationPlan | None,
) -> EntityBlackboard:
    bb = prev.model_copy(deep=True)
    if bb.version != version:
        bb = EntityBlackboard(version=version)
    else:
        bb.version = version

    if ledger is None or ledger.version != version:
        return bb

    # Detect frame switch across verified forecast entries so stale frame rankings never mix
    new_frame_id: int | None = None
    for entry in ledger.entries:
        fid = entry.data.get("frame_id")
        if type(fid) is int:
            new_frame_id = fid
            break
    if new_frame_id is None and isinstance(ledger.draft_report, dict):
        fid = ledger.draft_report.get("frame_id")
        if type(fid) is int:
            new_frame_id = fid

    if new_frame_id is not None and bb.frame_id is not None and new_frame_id != bb.frame_id:
        bb.top_ranked_lines = []
        bb.bottom_ranked_line = None
        bb.lines_by_level = {"red": [], "orange": [], "yellow": [], "blue": []}
        bb.line_levels = {}
        bb.hot_cells = []
    if new_frame_id is not None:
        bb.frame_id = new_frame_id

    # Update focus lines
    mentioned: list[str] = []
    if plan is not None:
        for lid in plan.line_ids:
            if lid in VALID_LINES and lid not in mentioned:
                mentioned.append(lid)
    for entry in ledger.entries:
        if entry.tool != "rank_all_lines":
            for key in ("line_id",):
                val = entry.query.get(key)
                if isinstance(val, str) and val in VALID_LINES and val not in mentioned:
                    mentioned.append(val)
            lids = entry.query.get("line_ids")
            if isinstance(lids, list):
                for val in lids:
                    if isinstance(val, str) and val in VALID_LINES and val not in mentioned:
                        mentioned.append(val)
    if mentioned:
        merged_focus = list(mentioned)
        for old_lid in bb.focus_lines:
            if old_lid not in merged_focus:
                merged_focus.append(old_lid)
        bb.focus_lines = merged_focus[:10]

    # Extract ranking & level groupings from rank_all_lines or full rank arrays
    for entry in ledger.entries:
        rank_rows = entry.data.get("rank")
        if isinstance(rank_rows, list) and rank_rows:
            ranked_ids = [r["line_id"] for r in rank_rows if isinstance(r, dict) and isinstance(r.get("line_id"), str)]
            if ranked_ids:
                bb.top_ranked_lines = ranked_ids[:3]
                if len(ranked_ids) >= 10:
                    bb.bottom_ranked_line = ranked_ids[-1]
            grouped: dict[str, list[str]] = {"red": [], "orange": [], "yellow": [], "blue": []}
            for r in rank_rows:
                if isinstance(r, dict):
                    lid = r.get("line_id")
                    lvl = r.get("risk_level")
                    if isinstance(lid, str) and lvl in grouped and lid not in grouped[lvl]:
                        grouped[lvl].append(lid)
            if any(grouped.values()):
                bb.lines_by_level = grouped

        # Extract hot cells from grid forecast or lightning observations
        cells: list[int] = []
        for cell_key in ("top_cells", "hotspots", "cells"):
            raw_cells = entry.data.get(cell_key)
            if isinstance(raw_cells, list):
                for item in raw_cells:
                    if isinstance(item, dict) and type(item.get("cell_id")) is int:
                        cid = item["cell_id"]
                        if cid not in cells:
                            cells.append(cid)
        if cells:
            bb.hot_cells = cells[:10]

    # Merge line_levels from FactLedger
    if ledger.line_levels:
        bb.line_levels.update(ledger.line_levels)
        for lid, lvl in ledger.line_levels.items():
            for bucket_lvl, bucket in bb.lines_by_level.items():
                if bucket_lvl == lvl:
                    if lid not in bucket:
                        bucket.append(lid)
                elif lid in bucket:
                    bucket.remove(lid)

    if isinstance(ledger.draft_report, dict) and isinstance(ledger.draft_report.get("report_id"), str):
        bb.last_report_id = ledger.draft_report["report_id"]

    return bb


def _concise_takeaway(answer_text: str, ledger: FactLedger | None) -> str:
    cleaned = scrub_user_message(answer_text or "").replace(NOTICE, "").strip()
    cleaned = re.sub(r"\s+", " ", cleaned)
    if cleaned:
        return cleaned[:180]
    if ledger and ledger.entries:
        return "；".join(e.summary for e in ledger.entries[:2])[:180]
    return ""


def _build_scope_tag(plan: OrchestrationPlan | None, anchors: AnchorState) -> str:
    parts: list[str] = []
    t_anchor = (plan.time_anchor if plan and plan.time_anchor else None) or anchors.time_anchor
    if t_anchor:
        parts.append(f"time={t_anchor}")
    if plan and plan.obs_window and len(plan.obs_window) == 2:
        parts.append(f"obs={plan.obs_window[0]}..{plan.obs_window[1]}")
    if plan and plan.line_ids:
        parts.append("lines=" + ",".join(plan.line_ids))
    return " | ".join(parts)[:160]


def update_memory_from_turn(
    memory: SessionMemoryV2 | dict | None,
    *,
    version: str,
    turn_no: int | None = None,
    user_message: str,
    plan: OrchestrationPlan | None = None,
    ledger: FactLedger | None = None,
    answer_text: str = "",
    status: str = "answered",
    raw_memory_ops: Sequence[LongTermMemoryOp | dict] | None = None,
    window_size: int = 6,
) -> dict[str, Any]:
    """Update L1 anchors, L2 version-pinned blackboard, L3 6-turn sliding window & episodes, and L4 memory_ops."""
    mem = load_session_memory(memory, version)
    clean_user = scrub_user_message(user_message).strip()

    # 1. Update L1 AnchorState & legacy confirmed compatibility map
    if plan is not None:
        if plan.route == "negotiate_window" and plan.window_proposal:
            mem.anchors.pending_negotiation = {
                "kind": "negotiate_window",
                "version": version,
                "proposal": plan.window_proposal,
                "time_anchor": plan.time_anchor,
                "line_ids": list(plan.line_ids),
            }
        elif plan.route == "clarify" and plan.clarify_question:
            mem.anchors.pending_negotiation = {
                "kind": "clarify",
                "version": version,
                "question": plan.clarify_question,
                "time_anchor": plan.time_anchor,
                "line_ids": list(plan.line_ids),
            }
        elif status == "answered":
            mem.anchors.pending_negotiation = None

        if status == "answered" or plan.route == "dispatch":
            if plan.time_anchor:
                mem.anchors.time_anchor = plan.time_anchor
                mem.anchors.product = plan.product
                mem.anchors.head = plan.head
                mem.anchors.default_window = plan.default_window_applied
                try:
                    mem.anchors.frame_id = forecast_window(plan.time_anchor, plan.product, plan.head)["frame_id"]
                except ThunderError:
                    pass
                mem.confirmed.update(
                    time=plan.time_anchor,
                    product=plan.product,
                    head=plan.head,
                    default_window=plan.default_window_applied,
                )
            if plan.obs_window and len(plan.obs_window) == 2:
                mem.anchors.last_obs_window = list(plan.obs_window)
                mem.confirmed.update(start=plan.obs_window[0], end=plan.obs_window[1])
            if plan.line_ids:
                mem.confirmed["line_id"] = plan.line_ids[0]
                mem.confirmed["line_ids"] = list(plan.line_ids)

    # 2. Deterministically extract L2 EntityBlackboard from verified FactLedger
    if status == "answered":
        mem.blackboard = _update_blackboard(mem.blackboard, version=version, ledger=ledger, plan=plan)

    # 3. Update L1/L3 6-turn sliding window, rolling summary, and evicted episodic records
    recent = list(mem.dialogue_digest.recent_turns)
    if turn_no is not None:
        current_turn = int(turn_no)
    elif recent:
        current_turn = recent[-1].turn + 1
    else:
        current_turn = 1

    scope_str = _build_scope_tag(plan, mem.anchors)
    takeaway_str = _concise_takeaway(answer_text, ledger)
    recent.append(
        TurnDigest(
            turn=current_turn,
            user=clean_user[:200],
            intent=plan.intent_label if plan else status,
            scope=scope_str,
            takeaway=takeaway_str,
        )
    )

    episodes: list[dict[str, Any]] = []
    cap = max(1, int(window_size))
    if len(recent) > cap:
        evicted = recent[:-cap]
        recent = recent[-cap:]

        evicted_lines: list[str] = []
        evicted_anchor: str | None = None
        snippets: list[str] = []
        for item in evicted:
            for lid in extract_line_ids(f"{item.scope} {item.user} {item.takeaway}"):
                if lid not in evicted_lines:
                    evicted_lines.append(lid)
            if evicted_anchor is None:
                m_iso = _ISO_ANCHOR_RE.search(item.scope) or _ISO_ANCHOR_RE.search(item.user)
                if m_iso:
                    evicted_anchor = m_iso.group(0)
            seg = f"[第{item.turn}轮] 问：{item.user}"
            if item.takeaway:
                seg += f" -> 结论：{item.takeaway}"
            snippets.append(seg)

        episode_summary = scrub_user_message("；".join(snippets)).strip()[:600]
        if episode_summary:
            prior = mem.dialogue_digest.rolling_summary.strip()
            combined = f"{prior}；{episode_summary}" if prior else episode_summary
            mem.dialogue_digest.rolling_summary = combined[-800:]
            episodes.append(
                {
                    "turn_start": evicted[0].turn,
                    "turn_end": evicted[-1].turn,
                    "data_version": version,
                    "time_anchor": evicted_anchor,
                    "line_ids": evicted_lines,
                    "summary_text": episode_summary,
                }
            )

    mem.dialogue_digest.recent_turns = recent

    # 4. Validate L4 long-term memory operations through Fact-Memory Firewall
    validated_ops = validate_memory_ops(raw_memory_ops or [])

    return {
        "memory": mem,
        "state": mem.model_dump(),
        "episodes": episodes,
        "memory_ops": validated_ops,
    }


prepare_turn_memory_updates = update_memory_from_turn


def format_recalled_memories(
    recalled: dict[str, Any] | RecalledMemoryBundle | None,
    *,
    max_chars: int = 1100,
) -> str:
    """Format recalled L4 preferences/watchlists/notes and L3 historical episodes within ≤600 token budget."""
    if not recalled:
        return ""
    bundle = recalled if isinstance(recalled, RecalledMemoryBundle) else RecalledMemoryBundle.model_validate(recalled)
    if not bundle.long_term and not bundle.episodes:
        return ""

    blocks: list[str] = []
    used_chars = 0

    if bundle.long_term:
        ltm_lines = ["【持久化操作员记忆（L4）】"]
        for item in bundle.long_term:
            line = f"- [{item.get('kind', 'note')}] {item.get('content', '')}"
            if used_chars + len(line) > max_chars:
                break
            ltm_lines.append(line)
            used_chars += len(line)
        if len(ltm_lines) > 1:
            blocks.append("\n".join(ltm_lines))

    if bundle.episodes and used_chars < max_chars:
        ep_lines = ["【历史研判情景摘要（L3，仅供脉络对比，实时事实必须以本轮工具为准）】"]
        for ep in bundle.episodes:
            ver = ep.get("data_version", "")
            rec = ep.get("created_at", "")
            tag = (
                f'<historical_episode data_version="{ver}" recorded_at="{rec}">'
                f"{ep.get('summary_text', '')}</historical_episode>"
            )
            if used_chars + len(tag) > max_chars:
                break
            ep_lines.append(tag)
            used_chars += len(tag)
        if len(ep_lines) > 1:
            blocks.append("\n".join(ep_lines))

    return "\n\n".join(blocks)
