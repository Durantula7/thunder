"""Resolve time, scope and continuation before exposing any tools to a planner."""

from __future__ import annotations

import copy
import re
import unicodedata
from datetime import datetime, timedelta

from thunder.config import TIME_MAX_EXCLUSIVE, TIME_ORIGIN
from thunder.exceptions import ThunderError, ToolInputError
from thunder.grid_utils import forecast_window, parse_event_time

from .state import Mode, Resolution, Task

# The course data is a closed simulation. A time of day has no machine date.
_CLOCK = re.compile(
    r"(?:(?:(?P<y>\d{4})[-年/])?(?P<m>\d{1,2})[-月/](?P<d>\d{1,2})[日号]?[T ]?)?"
    r"(?P<pm>上午|下午|晚上|中午)?(?P<h>\d{1,2})[:点时](?P<i>\d{1,2}|半)?分?"
    r"(?::(?P<s>\d{2})(?:\.(?P<ms>\d{1,3}))?)?(?P<zone>Z|[+-]\d\d:\d\d)?",
    re.IGNORECASE,
)
_LINE = re.compile(r"FDR[-_－]?(\d+)(?![0-9A-Z])", re.IGNORECASE)
_LEVEL = {"红": "red", "橙": "orange", "黄": "yellow", "蓝": "blue"}
_COUNT = r"(?:\d+(?:\.\d+)?|[零一二两三四五六七八九十]+)"
_TIME_UNIT = r"(?:个?小时|h(?![a-z]))"
_FUTURE = r"(?:未来|接下来|预报|改查|换成|改为|改成|窗口|预测|^)(?:的)?"
_RISK = r"研判|评估|风险|危险|等级|暴露|哪个颜色|预警|分数|单线|assess"
_LIVE = r"实况|过去|发生|统计.*落雷|落雷次数|落雷情况|回看|雷电流|正闪|负闪|前(?:一|\d+)小时"
_BOUNDS = (
    r"带电|跳闸.{0,8}(?:概率|可能性|几率|风险|机率)|(?:会不会|能否|是否|预测|会|可能).{0,15}跳闸|"
    r"(?:(?:哪[些一]?|某|单|这)[个基]?(?:杆塔|塔)|(?:杆塔|塔)(?:号|级)|(?:塔|杆塔)[-\d#号]+|第\d+基|twr-?).*"
    r"(?:击中|雷击|命中|定位|落雷|遭雷|风险|概率|被劈)|(?:落雷|雷击|命中|击中|定位).*哪.*塔|"
    r"(?:巡检|巡视|作业|施工|检修).*(?:安排|何时|什么时候|时间|排班|时段|安全|几点|计划|建议时间)|"
    r"(?:安排|计划|何时|何时能|什么时候|哪些时段|适合|能否|可以|排班|几点).*(?:巡检|巡视|作业|施工|检修)|"
    r"(?:未来|接下来)?(?:24|二十四)(?:个?小时|h).*(?:逐时|每小时|逐小时|按小时|巡检|排班)|"
    r"(?:逐小时|每小时|逐时|按小时).*(?<!第)(?:24|二十四)(?:个?小时|h)"
)
_DECLINE = r"不同意|不行|不要|不改|不查|拒绝|不用|算了|取消|停止|否|no"
_NO_REPORT = r"(?:不(?:要|用|必|想|需要)?|别|取消|停止|拒绝|禁止|能否|能不能|怎么|如何|历史|之前|上次|曾经).{0,18}报告"


def _num(s: str) -> float:
    if s[0].isdigit():
        return float(s)
    digits = "零一二三四五六七八九"
    s = s.replace("两", "二")
    a, sep, b = s.partition("十")
    if not sep and len(a) == 1:
        return digits.index(a)
    if sep and len(a) <= 1 and len(b) <= 1 and "十" not in b:
        return (digits.index(a) if a else 1) * 10 + (digits.index(b) if b else 0)
    raise ToolInputError("请用数字明确数量或时长。")


def _iso(t: datetime) -> str:
    return t.isoformat(timespec="milliseconds" if t.microsecond else "seconds")


def _clock_words(text: str) -> str:
    """Normalize numeral tokens only in clock/date positions, not in measure searches."""
    text = text.replace("三点五小时", "3.5小时")
    return re.sub(
        r"[零一二两三四五六七八九十]{1,3}(?=月|日|号|点|时|分)",
        lambda m: str(int(_num(m[0]))),
        text,
    )


def _times(text: str, anchor: str | None) -> list[str]:
    times = []
    for m in _CLOCK.finditer(text):
        if "时" in m.group() and text[m.end() :].startswith("间"):
            continue
        if m["m"]:
            date = datetime(int(m["y"] or 2026), int(m["m"]), int(m["d"]))
        elif times or anchor:
            date = parse_event_time(times[-1] if times else anchor)
        else:
            raise ToolInputError(
                "请补充 2026 年 6 月的具体日期和时刻，例如 6 月 15 日 12:45。"
            )
        hour = int(m["h"])
        if m["pm"] in ("下午", "晚上", "中午") and hour < 12:
            hour += 12
        minute = 30 if m["i"] == "半" else int(m["i"] or 0)
        t = datetime(
            date.year,
            date.month,
            date.day,
            hour,
            minute,
            int(m["s"] or 0),
            int((m["ms"] or "0").ljust(3, "0")) * 1000,
        )
        if m["zone"]:
            t = parse_event_time(_iso(t) + m["zone"].upper())
        if not TIME_ORIGIN <= t <= TIME_MAX_EXCLUSIVE:
            raise ToolInputError("时间超出样本范围，请选择 2026 年 6 月。")
        times.append(_iso(t))
    return times


def _window(text: str) -> tuple[str, int] | str | None:
    """Return a product/head, 'proposal' or an unsupported duration marker."""
    if re.search(r"(?<!\d)(?:3|三)(?:个半小时|小时半|\.5(?:小时|h)|点五小时)", text):
        return "proposal"
    explicit = re.search(
        r"(?P<p>near|h1x24|h3x8)(?:[/,，]?(?:head[=:]?|头号?)?)(?P<h>-?\d+)", text
    )
    if explicit:
        return explicit["p"], int(explicit["h"])
    segment = re.search(rf"第({_COUNT})个?(?:3|三)小时(?:段|窗)?", text)
    if segment:
        return "h3x8", int(_num(segment[1])) - 1
    hourly = re.search(rf"第({_COUNT}){_TIME_UNIT}", text)
    if hourly:
        return "h1x24", int(_num(hourly[1])) - 1
    if re.search(r"near|h1x24|h3x8", text):
        return "head"
    future = re.search(rf"{_FUTURE}({_COUNT}){_TIME_UNIT}(半)?", text)
    minutes = re.search(rf"{_FUTURE}({_COUNT})分钟", text)
    if re.search(rf"{_FUTURE}(?:{_COUNT}个)?半小时", text):
        return "unsupported"
    if minutes:
        duration = _num(minutes[1]) / 60
    elif future:
        duration = _num(future[1]) + (0.5 if future[2] else 0)
    else:
        return None
    if duration in (1, 3):
        return "near", int(duration == 3)
    return "proposal" if duration == 3.5 else "unsupported"


def _intent(text: str, line: str | None) -> Mode:
    def has(rx):
        return bool(re.search(rx, text))

    if has(
        r"(?:生成|出一|编制|撰写|制作|给我一份|写一|做一|起草).*(?:报告|简报)"
    ) and not has(_NO_REPORT):
        return "report"
    if has(r"措施|建议|依据在哪|规程|出处|防雷|避雷|接地|m0\d\d"):
        return "measures"
    if has(
        r"能力|边界|支持|哪些产品|能[干查做看]什么|能查哪些|数据范围|数据覆盖|可用|有哪些产品"
    ):
        return "capabilities"
    if has(
        r"排行|排名|名次|排第|第几名|对比.*线路|其他线|其它线|哪[些条几].*线|重点值守|重点关注|高风险线|风险最高|前[一二三四五六七八九十\d]+条"
    ):
        return "rank"
    if has(_LIVE) and (
        has(r"结合|联合|综合|研判|评估|未来|预测") or has(_RISK) and line
    ):
        return "joint"
    if has(_LIVE) or has(r"落雷") and not has(r"概率|热点|预测|未来|风险"):
        return "obs"
    if has(r"格点|网格|单格|热点|概率|cell|grid|格号|第\d+格"):
        return "grid"
    if has(_RISK) or line and has(r"呢|如何|怎样|换"):
        return "risk"
    return "unknown"


def _measure_query(text: str) -> str | None:
    m = re.search(
        r"[“「\"']([^”」\"']+)[”」\"']|(?:关键词|关键字)[:为]?([^，,。？！?]+)", text
    )
    if m:
        return m[1] or m[2]
    m = re.search(
        r"m\d{3}|避雷器|接地|绝缘|防雷装置|通道治理|运维管理|应急联动|监测|网架结构|防雷改造|运维巡视",
        text,
    )
    return m[0] if m else None


def _obs_window(t: Task, text: str, times: list[str], anchor: str | None) -> None:
    span = re.search(rf"(?:过去|近|最近|前|上|回看)({_COUNT}){_TIME_UNIT}", text)
    if span:
        t.hours, t.relative = _num(span[1]), True
    t.before_frame |= bool(re.search(r"起报前|起报时刻前", text))
    if len(times) == 2:
        t.start, t.end = times
    elif times or anchor:
        dt = parse_event_time(times[0] if times else anchor)
        if t.before_frame:
            dt = dt.replace(minute=dt.minute // 15 * 15, second=0, microsecond=0)
            t.relative = True
        if not 0 < t.hours <= 24:
            raise ToolInputError("实况单次查询跨度须大于 0 且不超过 24 小时。")
        if t.relative:
            t.start, t.end = _iso(dt - timedelta(hours=t.hours)), _iso(dt)
        else:
            t.start, t.end = _iso(dt), _iso(dt + timedelta(hours=t.hours))


def resolve(
    message: str,
    context: dict | None,
    state: dict,
    version: str,
    *,
    proposed: Mode | None = None,
) -> Resolution:
    session = copy.deepcopy(state)
    c = session.setdefault("confirmed", {}) or {}
    session["confirmed"] = c
    if session.get("context_version", version) != version:
        session.update(pending=None, last_focus=None, recent=[])
    session["context_version"] = version
    pending = session.get("pending") or {}
    if pending.get("version") != version:
        pending = {}
    session["pending"] = None
    session.setdefault("last_focus", None)
    ui = {k: v for k, v in (context or {}).items() if v is not None}
    text = unicodedata.normalize("NFKC", message).lower()
    text = re.sub(r"(?<=\d)\s+(?=\d)", " ", text)
    text = re.sub(r"(?<!\d)\s+|\s+(?!\d)", "", text)
    text = re.sub(r"(?<![:\d])(\d{1,2}:\d\d)-(?=\d{1,2}:\d\d)", r"\1至", text)
    t = Task()
    result = Resolution(t, session)

    def stop(note: str, status="need_input", kind: str | None = None) -> Resolution:
        if kind:
            session["pending"] = {
                "kind": kind,
                "version": version,
                "task": t.snapshot(),
                "prompt": note,
            }
        result.status, result.note = status, note
        return result

    try:
        text = _clock_words(text)
        if re.search(_BOUNDS, text):
            t.intent = "refuse"
            return result
        if pending and (
            re.fullmatch(rf"(?:{_DECLINE})(?:了|吧)?[。?!,]*", text)
            or re.match(r"^(?:不同意|不用|不改查|取消|算了|不要)", text)
            and not re.search(r"改问|另外|换个", text)
        ):
            return stop("已取消这次查询，未采用替代时段。", "answered")
        if "报告" in text and (
            re.search(_NO_REPORT, text)
            or re.search(r"查看|回看|之前|上次|过去那份|历史", text)
        ):
            return stop("如需回看，请从本会话的报告目录查看已保存原文。未新建报告。")
        ids = list(dict.fromkeys(_LINE.findall(text)))
        if len(ids) > 1:
            return stop("请先确认要研判哪一条线路，跨线路比较可以查询全榜。")
        if (
            ids
            and (len(ids[0]) > 2 or not 1 <= int(ids[0]) <= 10)
            or "fdr" in text
            and not ids
        ):
            return stop("线路编号无效，样本线路范围为 FDR-01 至 FDR-10。", "tool_error")
        line = f"FDR-{int(ids[0]):02d}" if ids else None
        intent = _intent(text, line)
        if "报告" in text and intent == "unknown" and not pending:
            return stop(
                "请从本会话的报告目录查看已保存原文。新建报告请明确说“生成预警报告”并指定起报。"
            )
        yes = bool(
            re.match(
                r"^(?:同意|好[的啊]?|是的?|对|可以|确认|行|改查|就查|按你说的|yes)"
                r"(?=$|[!。,.]|结合|改查|查|请|用|按|就|[0-9])",
                text,
            )
        )
        # A changed task cancels a pending alternative. A bare parameter completes it.
        continuing = bool(
            pending
            and (
                yes
                or intent in ("unknown", pending["task"]["intent"])
                or intent == "joint"
                and pending["task"]["intent"] == "risk"
            )
        )
        if continuing:
            t = result.task = Task(**pending["task"])
        elif intent == "unknown" and proposed:
            t.intent = proposed
        else:
            t.intent = intent

        def inherit(k: str):
            if continuing and getattr(t, k) is not None:
                return getattr(t, k)
            if k in ui:
                t.sources[k] = "page"
                return ui[k]
            return c.get(k)

        t.line_id = line or inherit("line_id")
        if line:
            t.sources["line_id"] = "text"
        if re.search(r"全域|全网|所有线路|全部线路", text) and not line:
            t.line_id, t.sources["line_id"] = None, "all"
        t.scope_line |= bool(re.search(r"这条线|走廊|该线|这条呢", text))
        if (
            intent == "joint"
            or continuing
            and "结合" in text
            and re.search(_LIVE, text)
        ):
            t.intent = "joint"
        if t.intent in ("capabilities", "refuse"):
            return result
        if t.intent == "measures":
            t.keywords = _measure_query(text) or t.keywords
            m = re.search(r"([红橙黄蓝])(?:色|警|级|色?等级|色?风险)", text)
            if m:
                t.level = _LEVEL[m[1]]
            t.refresh_level |= bool(
                re.search(r"(?:这[个一]?|该|当前|刚才的|本次)(?:风险)?等级", text)
            )
        elif t.intent == "rank":
            if not (
                line
                or t.scope_line
                or re.search(r"其他线|其它线|名次|排第|第几名", text)
            ):
                t.line_id = None
        elif t.intent == "grid":
            m = re.search(
                r"(?:格点|网格|单格|格号|cell(?:_id)?)[=:为#]?(-?\d+)|第(-?\d+)格", text
            )
            if m:
                t.cell_id = int(m[1] or m[2])
        elif t.intent == "obs":
            t.compare |= bool(line and re.search(r"全域|全网|对比|比较", text))

        forecast_anchor = inherit("time")
        day = re.search(
            r"(?<![a-z\d])(?:(\d{4})[-年/])?(\d{1,2})[-月/](\d{1,2})[日号]?", text
        )
        anchor = forecast_anchor or (c.get("end") if t.intent == "obs" else None)
        if day and not _CLOCK.search(text):
            date = datetime(int(day[1] or 2026), int(day[2]), int(day[3]))
            if not TIME_ORIGIN <= date < TIME_MAX_EXCLUSIVE:
                raise ToolInputError("日期超出 2026 年 6 月范围。")
            t.day_hint = date.isoformat()
            if t.clock_hint:
                times = _times(t.clock_hint, t.day_hint)
            else:
                times, forecast_anchor = [], None
                ui.pop("time", None)
                t.time = None
        elif _CLOCK.search(text) and not (day or anchor or t.day_hint):
            t.clock_hint = _CLOCK.search(text)[0]
            times = []
        else:
            times = _times(text, t.day_hint or anchor)
        window = _window(text)
        if len(times) > 2 or len(times) > 1 and t.intent != "obs":
            return stop("请明确一个起报时刻，或只给出一个实况起止区间。")
        if t.intent == "unknown":
            if line or "这条线" in text:
                t.intent = "risk"
            elif (
                times
                or window
                or re.search(r"为什么|依据|如何算|怎么算|解释|怎么得", text)
            ):
                t.intent = c.get("intent", "unknown")
                if t.intent not in {"risk", "grid", "rank", "obs", "joint"}:
                    t.intent = "unknown"
        t.explanation = bool(re.search(r"为什么|依据|如何算|解释|怎么算|怎么得", text))
        if t.intent == "unknown":
            return result  # A model may propose a read-only intent. No tool permissions yet.
        n = re.search(rf"(?:前|top)({_COUNT})(?:个|名|条|处|$)", text)
        if n:
            t.top_n = int(_num(n[1]))
        if t.intent == "obs":
            _obs_window(
                t, text, times, forecast_anchor if "起报" in text else ui.get("time")
            )
            if not t.start and not re.search(_LIVE, text):
                t.start, t.end = c.get("start"), c.get("end")
        if t.requires_forecast:
            t.time = times[0] if times else forecast_anchor
            if times:
                t.sources["time"] = "text"
            if window == "head":
                return stop(
                    "请明确预报头，例如 near/1、h1x24/0 或 h3x8/1。", kind="window"
                )
            if window == "unsupported" or (
                continuing and pending["kind"] == "window" and not window
            ):
                return stop(
                    "没有对应的累计预测窗口。可改查未来 1、3 小时或某个指定分段，请确认。",
                    kind="window",
                )
            if window == "proposal" or (
                continuing and pending["kind"] == "proposal" and not (yes or window)
            ):
                return stop(
                    "没有未来 3.5 小时的预测产品。是否同意改查未来 3 小时（near/1）？",
                    kind="proposal",
                )
            if continuing and pending["kind"] == "proposal" and yes:
                window = window or ("near", 1)
            if isinstance(window, tuple):
                t.product, t.head = window
                t.default_window = False
                t.sources["product"] = t.sources["head"] = "text"
            else:
                t.product, t.head = inherit("product"), inherit("head")
                if t.product is None and t.head is None:
                    t.product, t.head, t.default_window = "near", 1, True
                if (
                    t.product is None
                    or t.head is None
                    or (("head" in ui) != ("product" in ui) and not continuing)
                ):
                    return stop("请同时确认产品和预报头，例如 near/1。", kind="missing")
            if t.time:
                forecast_window(t.time, t.product, t.head)
            if t.refresh_level:
                focus = session.get("last_focus") or {}
                if (
                    not t.time
                    or not t.line_id
                    or any(
                        focus.get(k) != v
                        for k, v in {
                            "version": version,
                            "line_id": t.line_id,
                            **{
                                k: v
                                for k, v in forecast_window(**t.forecast).items()
                                if k in ("frame_id", "product", "head")
                            },
                        }.items()
                    )
                ):
                    return stop(
                        "没有与当前条件相符的等级依据，请先查询指定时刻的单线风险。"
                    )
        missing = []
        if not t.line_id and (t.intent in ("risk", "joint") or t.scope_line):
            missing.append("线路编号")
        if t.requires_forecast and not t.time:
            missing.append("起报时刻（日期与时间）")
        if t.intent == "obs" and not t.start:
            missing.append("实况截止时刻" if t.relative else "实况开始时刻")
        if missing:
            return stop("请补充" + "和".join(missing) + "。", kind="missing")
        return result
    except ThunderError as exc:
        return stop(exc.message, "tool_error")
    except (ValueError, OverflowError):
        return stop(
            "时间或数量不合法，请核对 2026 年 6 月内的日期、时刻与查询数量。",
            "tool_error",
        )
