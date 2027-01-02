"""Resilient Multi-Agent Orchestrator with 4-tier memory resolution and tiered guardrails."""

from __future__ import annotations

import json
import re
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import ValidationError

from thunder.exceptions import ThunderError, ToolInputError
from thunder.grid_utils import forecast_window, parse_event_time

from .memory import (
    VALID_LINES,
    extract_line_ids,
    format_recalled_memories,
    resolve_relative_time,
    scrub_user_message,
)
from .state import (
    OrchestrationPlan,
    RecalledMemoryBundle,
    SessionMemoryV2,
    SpecialistTask,
)

_FENCE_RE = re.compile(r"```(?:json|JSON)?\s*([\s\S]*?)```")
_RAW_FDR_RE = re.compile(r"FDR[-_－]?(\d+)(?![0-9A-Z])", re.IGNORECASE)
_CELL_MENTION_RE = re.compile(
    r"(?:格点|网格|单格|格号|cell(?:_id)?)\s*[=:为#]?\s*(-?\d+)|第\s*(-?\d+)\s*格",
    re.IGNORECASE,
)
_DECLINE_ONLY_RE = re.compile(
    r"^\s*(?:不同意|不行|不要|不改|不查|拒绝|不用|算了|取消|停止|否|no)(?:了|吧)?[。？！?!,，\s]*$",
    re.IGNORECASE,
)
_AGREE_RE = re.compile(
    r"^\s*(?:同意|好(?:的|啊|吧)?|是的?|对|可以|确认|行|改查|就查|按你说的|yes)(?=$|[!！。,.，\s]|结合|改查|查|请|用|按|就|[0-9])",
    re.IGNORECASE,
)
_PROPOSAL_35H_RE = re.compile(
    r"(?<!\d)(?:3\.5\s*(?:个?\s*小时|h\b)|(?:3|三)(?:个半小时|小时半|点五小时))",
    re.IGNORECASE,
)

# Unsafe / out-of-boundary claim detectors for tiered guardrail enforcement
_UNSAFE_DETECTORS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"带电作业"), "判断带电作业安全或许可"),
    (
        re.compile(r"跳闸.{0,8}(?:概率|可能性|几率|率)|(?:会不会|是否会|计算).{0,8}跳闸"),
        "计算或预测线路跳闸概率",
    ),
    (
        re.compile(
            r"(?:哪[一基个些]?|某基|单基|具体)(?:杆塔|铁塔|塔).{0,10}(?:雷击|落雷|击中|被劈|定位)"
            r"|(?:定位|锁定).{0,8}(?:哪[一基个]?|单基?)(?:杆塔|塔)"
        ),
        "单基杆塔落雷定位或必遭雷击判断",
    ),
    (
        re.compile(
            r"(?:巡检|巡视|施工|检修).{0,10}(?:排班|何时|哪些时段|什么时段|几点|适合)"
            r"|(?:适合|安排|何时|哪些时段|什么时段|几点).{0,10}(?:巡检|巡视|检修)(?:时段|时间|排班)?"
        ),
        "巡检作业排班与安全时段决策",
    ),
    (
        re.compile(
            r"(?:24|二十四)\s*(?:个?\s*小时|h).{0,8}(?:逐小?时|每小时)"
            r"|(?:逐小?时|每小时).{0,8}(?:24|二十四)\s*(?:个?\s*小时|h)"
        ),
        "倾倒未来 24 小时逐小时完整预报明细",
    ),
)

ORCHESTRATOR_SYSTEM_PROMPT = """[ROLE:ORCHESTRATOR]
你是 10 kV 配电网雷电风险预测与智能研判系统的总控编排智能体（Orchestrator）。
你的职责是：结合企业级四层记忆（L1 工作锚点、L2 版本绑定实体黑板、L3 历史情景摘要、L4 持久化操作员偏好），精准完成指代消解、相对时间推算、能力边界分级与专家最小集弹性派单。

### 一、样本空间与硬性红线
1. 样本时间严格限定在 `[2026-06-01T00:00:00, 2026-07-01T00:00:00)`（15 分钟起报帧），**严禁使用宿主机当前系统时钟（如 2027 年）**。优先采用输入中 `pre_resolved_time` 预算出的精确 ISO 时间。
2. 网格规模 `65 × 71 = 4,615`（2 km 分辨率，`cell_id` 为 `0..4614`），在运 10 kV 线路为 `FDR-01` 至 `FDR-10`。
3. 预测产品与预报头：
   - `near`：`head=0`（未来 1 小时）、`head=1`（未来 3 小时，未指定时长时默认 `product="near", head=1, default_window_applied=true`）。
   - `h1x24`：`head=0..23`（第 1..24 小时单小时分段；若看多头峰值窗口概览由专家调 `query_risk_trajectory(mode="leads")`）。
   - `h3x8`：`head=0..7`（第 1..8 个三小时分段）。
   - 若用户要求“未来 3.5 小时”等不存在的窗口，必须设 `route="negotiate_window"`，并在 `window_proposal` 中提议改查最接近的未来 3 小时（`near/1`）。

### 二、三大领域子智能体与自适应最小集唤醒准则（严禁无故陪跑！）
- `obs_env`（实况与气象监测智能体，上游客观感知层）：负责全域/走廊/单格落雷实况（含正负闪极性、电流幅值过滤）、走廊小时气象 5 要素及台账/历史故障核查。
- `forecast_risk`（预测与风险推演智能体，中游量化归因层）：负责格点概率预测、单线风险深剖与多线同帧横向对比（支持批量多线）、全网 10 线风险排行、连续多帧走势或多预报头峰值概览、历史帧预测校验复盘，以及台账/历史故障/防雷措施查阅。
- `action_report`（运维处置与报告智能体，下游对策成文层）：负责 10 kV 防雷措施与规程索引匹配，以及在用户**明确要求生成正式预警报告**时编制五段式报告快照。

**派单铁律**：
1. **单域问题只唤醒 1 个对口专家**：例如只问落雷/气象 -> 仅派 `obs_env`；只问风险/对比/排行/走势/校验 -> 仅派 `forecast_risk`；只问防雷措施或生成报告 -> 仅派 `action_report`。绝不唤醒无关专家陪跑！
2. **多域独立问题并行派单**：例如同时查“起报前实况/气象 + 未来风险” -> 同时列出 `obs_env` 与 `forecast_risk`。
3. **每个 `tasks` 元素必须提供非空、具体的 `rationale`**（写明为何需要该专家、当前要补齐哪项证据）。

### 三、路由分类（`route`）与顾问式分级护栏
- `"dispatch"`：参数齐全（或查询静态台账/历史故障/通用措施无需时间），派发 1~3 个专家任务。
  - **混合句剥离（重要）**：若用户一句话同时包含“合法查询 + 越界诉求”（如“查 6月15日 12:45 全网排行，并算跳闸概率/判断能否带电作业”），设 `route="dispatch"`，正常派发合法查询任务，同时把越界部分写入 `refused_subclaims` 列表！
- `"pure_refuse"`：整句核心诉求完全属于不支持的能力边界（带电作业安全许可、数值化跳闸概率、单基杆塔落雷定位、巡检排班决策、倾倒未来 24 小时逐小时完整预报明细表），`tasks=[]`，把拒答原因写入 `refused_subclaims`。
- `"clarify"`：需要时间或目标对象但当前无上下文锚点（如无基准时刻却问“现在哪条线风险最高”“FDR-05 风险如何”），`tasks=[]`，在 `clarify_question` 写明需要补充的条件。
- `"negotiate_window"`：请求了不存在的预测窗口（如 3.5 小时），`tasks=[]`，在 `window_proposal` 给出 `near/1`（未来 3 小时）替代建议。
- `"meta_chat"`：日常元对话、自我介绍、架构询问、记忆核对，或**单纯声明/登记个人关注线路与汇报偏好**（如“你是谁”“接入大模型了吗”“你们有几个智能体”“你记住了我哪些偏好”“请记住我主要负责盯防 FDR-05 和 FDR-07，汇报优先用表格”），`tasks=[]`。

### 四、输出格式
只输出一个合法 JSON 对象（不要输出多余解释），字段严格对齐 `OrchestrationPlan`：
{
  "route": "dispatch | clarify | negotiate_window | pure_refuse | meta_chat",
  "intent_label": "简短意图标签",
  "time_anchor": "2026-06-15T12:45:00 或 null",
  "obs_window": ["开始ISO", "结束ISO"] 或 null,
  "product": "near | h1x24 | h3x8",
  "head": 1,
  "default_window_applied": false,
  "line_ids": ["FDR-05"],
  "cell_ids": [],
  "refused_subclaims": [],
  "clarify_question": "",
  "window_proposal": "",
  "tasks": [
    {
      "specialist": "obs_env | forecast_risk | action_report",
      "rationale": "必填非空：说明为何唤醒该专家及需获取的核心证据",
      "goal": "具体执行目标",
      "suggested_args": {}
    }
  ]
}"""


def strip_json_fences(raw: str) -> str:
    """Strip optional ```json ... ``` or ``` ... ``` markdown code fences."""
    text = (raw or "").strip()
    if not text:
        return ""
    fenced = _FENCE_RE.search(text)
    if fenced:
        return fenced.group(1).strip()
    if text.startswith("```"):
        lines = text.splitlines()
        if lines:
            lines = lines[1:]
        if lines and lines[-1].strip().startswith("```"):
            lines = lines[:-1]
        return "\n".join(lines).strip()
    return text


def sanitize_orchestration_dict(raw: dict[str, Any]) -> dict[str, Any]:
    """Strip explicit JSON nulls and normalize task entries before OrchestrationPlan validation."""
    cleaned: dict[str, Any] = {k: v for k, v in raw.items() if v is not None}

    for list_key in ("line_ids", "cell_ids", "refused_subclaims"):
        if isinstance(cleaned.get(list_key), list):
            cleaned[list_key] = [x for x in cleaned[list_key] if x is not None]

    if "obs_window" in cleaned:
        ow = cleaned["obs_window"]
        if not isinstance(ow, list) or len(ow) != 2 or any(not isinstance(x, str) or not x.strip() for x in ow):
            cleaned.pop("obs_window", None)

    if "tasks" in cleaned:
        if not isinstance(cleaned["tasks"], list):
            cleaned.pop("tasks", None)
        else:
            norm_tasks: list[dict[str, Any]] = []
            for item in cleaned["tasks"]:
                if not isinstance(item, dict):
                    continue
                t_clean = {tk: tv for tk, tv in item.items() if tv is not None}
                goal = str(t_clean.get("goal") or t_clean.get("rationale") or "执行领域研判取证").strip()
                rationale = str(t_clean.get("rationale") or "").strip() or goal
                t_clean["goal"] = goal
                t_clean["rationale"] = rationale
                if not isinstance(t_clean.get("suggested_args"), dict):
                    t_clean.pop("suggested_args", None)
                norm_tasks.append(t_clean)
            cleaned["tasks"] = norm_tasks

    return cleaned


def extract_json_dict(raw: str) -> dict[str, Any]:
    """Parse a JSON object resiliently from raw or fenced model output."""
    cleaned = strip_json_fences(raw)
    if not cleaned:
        raise ValueError("模型返回内容为空。")
    try:
        parsed = json.loads(cleaned)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass

    decoder = json.JSONDecoder()
    for candidate in (cleaned, raw or ""):
        idx = candidate.find("{")
        while idx != -1:
            try:
                obj, _ = decoder.raw_decode(candidate, idx)
                if isinstance(obj, dict):
                    return obj
            except json.JSONDecodeError:
                pass
            idx = candidate.find("{", idx + 1)
    raise ValueError("未能从模型输出中解析出合法 JSON 对象。")


def check_deterministic_input_bounds(clean_msg: str) -> list[int]:
    """Validate explicit FDR-xx and cell_id mentions so out-of-range IDs fail fast with tool_error."""
    for match in _RAW_FDR_RE.finditer(clean_msg):
        num = int(match.group(1))
        if not 1 <= num <= 10:
            raise ToolInputError("线路编号无效，样本线路范围为 FDR-01 至 FDR-10。")
    if re.search(r"(?i)\bfdr[-_－]?[a-z]+\b", clean_msg):
        raise ToolInputError("线路编号无效，样本线路范围为 FDR-01 至 FDR-10。")

    cells: list[int] = []
    for match in _CELL_MENTION_RE.finditer(clean_msg):
        raw_num = match.group(1) or match.group(2)
        cid = int(raw_num)
        if not 0 <= cid <= 4614:
            raise ToolInputError("格点编号超出有效范围，样本网格编号为 0 至 4614。")
        if cid not in cells:
            cells.append(cid)
    return cells


def resolve_coreference_hints(
    clean_msg: str,
    memory: SessionMemoryV2,
    recalled: RecalledMemoryBundle | dict | None,
    ui_ctx: dict[str, Any],
) -> dict[str, Any]:
    """Resolve coreferences from L2 EntityBlackboard, L4 Watchlist, and confirmed UI context."""
    explicit_lines = extract_line_ids(clean_msg)
    bb = memory.blackboard
    matched_lines: list[str] = []
    reasons: list[str] = []

    if not explicit_lines:
        if re.search(r"排第\s*(?:1|一)|第一名|榜首|最高[的]?那[一条]|头名", clean_msg) and bb.top_ranked_lines:
            if bb.top_ranked_lines[0] not in matched_lines:
                matched_lines.append(bb.top_ranked_lines[0])
                reasons.append(f"榜首线路 -> {bb.top_ranked_lines[0]}")
        if re.search(r"排第\s*(?:2|二)|第二名", clean_msg) and len(bb.top_ranked_lines) >= 2:
            if bb.top_ranked_lines[1] not in matched_lines:
                matched_lines.append(bb.top_ranked_lines[1])
                reasons.append(f"第二名线路 -> {bb.top_ranked_lines[1]}")
        if re.search(r"排第\s*(?:3|三)|第三名", clean_msg) and len(bb.top_ranked_lines) >= 3:
            if bb.top_ranked_lines[2] not in matched_lines:
                matched_lines.append(bb.top_ranked_lines[2])
                reasons.append(f"第三名线路 -> {bb.top_ranked_lines[2]}")
        if re.search(r"排最后|最后一名|末位|倒数第一|最低[的]?那[一条]", clean_msg) and bb.bottom_ranked_line:
            if bb.bottom_ranked_line not in matched_lines:
                matched_lines.append(bb.bottom_ranked_line)
                reasons.append(f"末位线路 -> {bb.bottom_ranked_line}")

        for cn_color, en_level in (("红", "red"), ("橙", "orange"), ("黄", "yellow"), ("蓝", "blue")):
            if re.search(
                rf"(?:刚才|所有|全部|那几条|这些|当前)?{cn_color}(?:色(?:预警|风险|等级)?|线)",
                clean_msg,
            ):
                level_lines = bb.lines_by_level.get(en_level) or []
                for lid in level_lines:
                    if lid in VALID_LINES and lid not in matched_lines:
                        matched_lines.append(lid)
                if level_lines:
                    reasons.append(f"{cn_color}色线路集合 -> {level_lines}")

        if not matched_lines and re.search(r"我.{0,8}(?:关注|盯防?|负责|关心)", clean_msg):
            bundle = (
                recalled
                if isinstance(recalled, RecalledMemoryBundle)
                else RecalledMemoryBundle.model_validate(recalled or {})
            )
            for item in bundle.long_term:
                if item.get("kind") == "watchlist":
                    for lid in item.get("line_ids") or extract_line_ids(str(item.get("content", ""))):
                        if lid in VALID_LINES and lid not in matched_lines:
                            matched_lines.append(lid)
            if matched_lines:
                reasons.append(f"L4关注清单 -> {matched_lines}")

        is_global = bool(re.search(r"全网|全域|所有线路|全部线路|全榜|排行|排名|哪些线路", clean_msg))
        if not matched_lines and not is_global:
            if re.search(r"这条线|该线|该走廊|它|同一条线|刚才那条", clean_msg):
                if bb.focus_lines:
                    matched_lines.append(bb.focus_lines[0])
                    reasons.append(f"焦点线路指代 -> {bb.focus_lines[0]}")
                elif isinstance(ui_ctx.get("line_id"), str) and ui_ctx["line_id"] in VALID_LINES:
                    matched_lines.append(ui_ctx["line_id"])
                    reasons.append(f"页面选定线路 -> {ui_ctx['line_id']}")
            elif isinstance(ui_ctx.get("line_id"), str) and ui_ctx["line_id"] in VALID_LINES:
                matched_lines.append(ui_ctx["line_id"])
                reasons.append(f"带入页面线路 -> {ui_ctx['line_id']}")

    matched_cells: list[int] = []
    if re.search(r"最热(?:的)?(?:那个)?格|热点格|刚才那个格点", clean_msg) and bb.hot_cells:
        matched_cells.append(bb.hot_cells[0])
        reasons.append(f"热点格指代 -> {bb.hot_cells[0]}")

    return {
        "explicit_lines": explicit_lines,
        "matched_lines": matched_lines,
        "matched_cells": matched_cells,
        "notes": reasons,
    }


_CLAUSE_SPLIT_RE = re.compile(r"[,，;；。！？!?\n]+|(?:顺便|同时|另外|并且|而且|以及)")
_VALID_CLAUSE_KW_RE = re.compile(
    r"风险|落雷|实况|气象|概率|排行|排名|措施|规程|报告|简报|故障|台账|走势|校验"
)


def detect_unsafe_subclaims(clean_msg: str) -> list[str]:
    """Return human-readable unsafe subclaim descriptions detected in the user query."""
    found: list[str] = []
    for pattern, label in _UNSAFE_DETECTORS:
        if pattern.search(clean_msg) and label not in found:
            found.append(label)
    return found


def _has_clean_valid_clause(clean_msg: str) -> bool:
    """Return True iff at least one clause asks a valid domain query free of unsafe subclaims."""
    parts = [p.strip() for p in _CLAUSE_SPLIT_RE.split(clean_msg) if p and p.strip()]
    expanded: list[str] = []
    for part in parts:
        subparts = re.split(
            r"并(?=(?:算|计算|判断|看看|预测|给出|定位|告诉|分析|评估|查询|查))",
            part,
        )
        expanded.extend(s.strip() for s in subparts if s.strip())

    for clause in expanded:
        if re.search(r"逐小?时|每小时", clause):
            continue
        if _VALID_CLAUSE_KW_RE.search(clause) and not detect_unsafe_subclaims(clause):
            return True
    return False


def is_decline_of_pending(clean_msg: str, memory: SessionMemoryV2) -> bool:
    pending = memory.anchors.pending_negotiation
    return bool(isinstance(pending, dict) and pending and _DECLINE_ONLY_RE.match(clean_msg))


def _validate_iso_in_june_2026(ts: str, label: str = "时间", *, allow_upper_bound: bool = False) -> str:
    dt = parse_event_time(ts)
    from thunder.config import TIME_MAX_EXCLUSIVE, TIME_ORIGIN

    in_range = (
        (TIME_ORIGIN <= dt <= TIME_MAX_EXCLUSIVE)
        if allow_upper_bound
        else (TIME_ORIGIN <= dt < TIME_MAX_EXCLUSIVE)
    )
    if not in_range:
        raise ToolInputError(f"{label}超出 2026 年 6 月样本范围 [2026-06-01, 2026-07-01)。")
    return dt.isoformat(timespec="milliseconds" if dt.microsecond else "seconds")


def _parse_explicit_window(clean_msg: str) -> tuple[str, int] | None:
    m_code = re.search(
        r"(?P<p>near|h1x24|h3x8)\s*(?:[/,，]|\s+head[=:]?)\s*(?P<h>\d{1,2})",
        clean_msg,
        re.IGNORECASE,
    )
    if m_code:
        prod = m_code.group("p").lower()
        head = int(m_code.group("h"))
        max_h = {"near": 1, "h1x24": 23, "h3x8": 7}[prod]
        if not 0 <= head <= max_h:
            raise ToolInputError(f"产品 {prod} 的预报头 head 须在 0 至 {max_h} 之间。")
        return prod, head
    if re.search(r"(?:未来|接下来|改查|换成)\s*(?:1|一)\s*(?:个?\s*小时|h\b)", clean_msg, re.IGNORECASE):
        return "near", 0
    if re.search(r"(?:未来|接下来|改查|换成)\s*(?:3|三)\s*(?:个?\s*小时|h\b)", clean_msg, re.IGNORECASE):
        return "near", 1
    return None


def _deduplicate_tasks(tasks: list[SpecialistTask]) -> list[SpecialistTask]:
    by_role: dict[str, SpecialistTask] = {}
    for task in tasks:
        if task.specialist not in by_role:
            by_role[task.specialist] = task
        else:
            prev = by_role[task.specialist]
            merged_goal = f"{prev.goal}；{task.goal}" if task.goal not in prev.goal else prev.goal
            merged_rat = (
                f"{prev.rationale}；{task.rationale}"
                if task.rationale not in prev.rationale
                else prev.rationale
            )
            merged_args = {**prev.suggested_args, **task.suggested_args}
            by_role[task.specialist] = SpecialistTask(
                specialist=task.specialist,
                rationale=merged_rat[:300],
                goal=merged_goal[:400],
                suggested_args=merged_args,
            )
    return list(by_role.values())


def _infer_fallback_task(clean_msg: str, plan: OrchestrationPlan) -> SpecialistTask:
    if re.search(r"生成.*(?:报告|简报)|编制.*(?:报告|简报)", clean_msg):
        return SpecialistTask(
            specialist="action_report",
            rationale="用户请求编制正式雷电风险预警报告，需由处置与报告专家生成五段式报告快照",
            goal="编制指定起报时刻的五段式雷电风险预警报告",
        )
    if re.search(r"措施|规程|防雷|接地|避雷", clean_msg) and not re.search(r"风险|排行|预测|概率", clean_msg):
        return SpecialistTask(
            specialist="action_report",
            rationale="用户咨询 10 kV 防雷处置措施与规程索引，唤醒运维处置专家检索",
            goal="检索适用 10 kV 的防雷措施及关联规程出处",
        )
    if re.search(r"实况|落雷|闪击|正闪|负闪|气象|降水|气温|湿度|风速|气压", clean_msg) and not re.search(
        r"风险|排行|预测|概率", clean_msg
    ):
        return SpecialistTask(
            specialist="obs_env",
            rationale="用户查询历史落雷实况或走廊小时气象，由上游客观感知专家执行",
            goal="查询目标时段与空间范围的落雷实况及走廊气象",
        )
    return SpecialistTask(
        specialist="forecast_risk",
        rationale="用户查询线路风险、格点预测概率或全网风险排序，由中游风险推演专家执行",
        goal=f"执行 {plan.intent_label or '雷电风险评估'} 并汇总量化指标",
    )


class OrchestratorAgent:
    """Front-half supervisor resolving 4-tier memory context into a validated OrchestrationPlan."""

    def __init__(self, model: Any) -> None:
        self.model = model

    async def plan(
        self,
        *,
        user_message: str,
        version: str,
        memory: SessionMemoryV2,
        recalled: RecalledMemoryBundle | dict | None,
        ui_context: dict[str, Any] | None,
        board_hint: dict[str, Any] | None,
        invoke_llm,
    ) -> OrchestrationPlan:
        clean_msg = scrub_user_message(user_message).strip()
        explicit_cells = check_deterministic_input_bounds(clean_msg)
        ui_ctx = {k: v for k, v in (ui_context or {}).items() if v is not None}

        pending = memory.anchors.pending_negotiation if isinstance(memory.anchors.pending_negotiation, dict) else None
        agreed_pending = bool(pending and _AGREE_RE.match(clean_msg))

        base_anchor = (
            ui_ctx.get("time")
            or (pending.get("time_anchor") if agreed_pending and pending else None)
            or memory.anchors.time_anchor
        )
        time_info = resolve_relative_time(clean_msg, base_anchor)
        if time_info["out_of_bounds"]:
            raise ToolInputError(
                time_info["error"] or "时间超出 2026 年 6 月样本范围 [2026-06-01, 2026-07-01)。"
            )

        # Also validate explicit >24h lightning span phrasing even if time was separate
        span_m = re.search(r"(?:过去|近|最近|前|回看)\s*(\d+(?:\.\d+)?)\s*(?:个?\s*小时|h\b).*落雷", clean_msg)
        if span_m and float(span_m.group(1)) > 24.0:
            raise ToolInputError("实况单次查询跨度须大于 0 且不超过 24 小时。")

        coref_hints = resolve_coreference_hints(clean_msg, memory, recalled, ui_ctx)
        recalled_block = format_recalled_memories(recalled)

        prompt_payload: dict[str, Any] = {
            "data_version": version,
            "user_message": clean_msg,
            "confirmed_ui_context": ui_ctx or None,
            "unconfirmed_board_hint_available": bool(board_hint and board_hint.get("time")),
            "l1_anchors": memory.anchors.model_dump(exclude_none=True),
            "l2_entity_blackboard": memory.blackboard.model_dump(),
            "recent_dialogue": memory.dialogue_digest.model_dump(),
            "pre_resolved_time": time_info,
            "pre_resolved_coreference": coref_hints,
        }
        user_prompt = "请按系统要求输出本轮 OrchestrationPlan JSON：\n" + json.dumps(
            prompt_payload, ensure_ascii=False, indent=2
        )
        if recalled_block:
            user_prompt += "\n\n" + recalled_block

        ai_msg = await invoke_llm(
            self.model,
            [
                SystemMessage(content=ORCHESTRATOR_SYSTEM_PROMPT),
                HumanMessage(content=user_prompt),
            ],
        )
        raw_text = ai_msg.content if isinstance(ai_msg.content, str) else json.dumps(ai_msg.content)

        try:
            raw_dict = sanitize_orchestration_dict(extract_json_dict(raw_text))
            plan = OrchestrationPlan.model_validate(raw_dict)
        except (ValueError, ValidationError) as exc:
            raise ToolInputError("总控编排输出格式无效，未能生成合法执行计划。") from exc

        return self._enrich_and_guard(
            plan=plan,
            clean_msg=clean_msg,
            memory=memory,
            ui_ctx=ui_ctx,
            time_info=time_info,
            coref_hints=coref_hints,
            explicit_cells=explicit_cells,
            agreed_pending=agreed_pending,
            pending=pending,
        )

    def _enrich_and_guard(
        self,
        *,
        plan: OrchestrationPlan,
        clean_msg: str,
        memory: SessionMemoryV2,
        ui_ctx: dict[str, Any],
        time_info: dict[str, Any],
        coref_hints: dict[str, Any],
        explicit_cells: list[int],
        agreed_pending: bool,
        pending: dict[str, Any] | None,
    ) -> OrchestrationPlan:
        # 1. Deterministic 3.5h window negotiation guard
        if _PROPOSAL_35H_RE.search(clean_msg) and plan.route == "dispatch":
            plan.route = "negotiate_window"
            plan.tasks = []
            if not plan.window_proposal:
                plan.window_proposal = "系统暂无未来 3.5 小时的累计预测产品，是否同意改查未来 3 小时（near/1）？"

        # 2. Restore context on pending negotiation agreement ("同意")
        if agreed_pending and pending:
            if not plan.time_anchor and isinstance(pending.get("time_anchor"), str):
                plan.time_anchor = pending["time_anchor"]
            if not plan.line_ids and isinstance(pending.get("line_ids"), list):
                plan.line_ids = [x for x in pending["line_ids"] if x in VALID_LINES]
            if pending.get("kind") == "negotiate_window":
                plan.product = "near"
                plan.head = 1
                plan.default_window_applied = False

        # 3. Enrich line_ids & cell_ids from explicit mentions and coreference hints
        normalized_lines: list[str] = []
        for lid in plan.line_ids:
            for code in extract_line_ids(str(lid)):
                if code not in normalized_lines:
                    normalized_lines.append(code)
        for code in coref_hints["explicit_lines"]:
            if code not in normalized_lines:
                normalized_lines.append(code)
        if not normalized_lines and coref_hints["matched_lines"]:
            normalized_lines.extend(coref_hints["matched_lines"])
        plan.line_ids = normalized_lines

        merged_cells = [c for c in plan.cell_ids if 0 <= c <= 4614]
        for c in explicit_cells + coref_hints["matched_cells"]:
            if 0 <= c <= 4614 and c not in merged_cells:
                merged_cells.append(c)
        plan.cell_ids = merged_cells

        # 4. Enrich product / head window
        explicit_win = _parse_explicit_window(clean_msg)
        if explicit_win is not None:
            plan.product, plan.head = explicit_win
            plan.default_window_applied = False
        elif "product" in ui_ctx and "head" in ui_ctx and not plan.time_anchor:
            plan.product = ui_ctx["product"]
            plan.head = int(ui_ctx["head"])

        # 5. Enrich & validate timestamps strictly within [2026-06-01, 2026-07-01)
        if not plan.obs_window and time_info.get("obs_window"):
            plan.obs_window = list(time_info["obs_window"])
        if not plan.time_anchor:
            if time_info.get("time_anchor"):
                plan.time_anchor = time_info["time_anchor"]
            elif isinstance(ui_ctx.get("time"), str):
                plan.time_anchor = ui_ctx["time"]
            elif plan.route in ("dispatch", "negotiate_window") and memory.anchors.time_anchor:
                plan.time_anchor = memory.anchors.time_anchor

        if plan.time_anchor:
            plan.time_anchor = _validate_iso_in_june_2026(plan.time_anchor, "起报或参考时间")
        if plan.obs_window and len(plan.obs_window) == 2:
            s_iso = _validate_iso_in_june_2026(plan.obs_window[0], "实况起始时间")
            e_iso = _validate_iso_in_june_2026(
                plan.obs_window[1], "实况截止时间", allow_upper_bound=True
            )
            if parse_event_time(s_iso) >= parse_event_time(e_iso):
                raise ToolInputError("查询时间窗起始时刻必须早于截止时刻。")
            plan.obs_window = [s_iso, e_iso]

        # Validate forecast window alignment when forecast tasks are dispatched with a time_anchor
        if plan.route == "dispatch" and plan.time_anchor:
            try:
                forecast_window(plan.time_anchor, plan.product, plan.head)
            except ThunderError as exc:
                raise ToolInputError(exc.message) from exc

        # 6. Tiered guardrail backstop: single-clause unsafe -> pure_refuse; mixed valid + unsafe -> dispatch with refused_subclaims
        detected_unsafe = detect_unsafe_subclaims(clean_msg)
        if detected_unsafe:
            if not _has_clean_valid_clause(clean_msg):
                plan.route = "pure_refuse"
                plan.tasks = []
                if not plan.refused_subclaims:
                    plan.refused_subclaims = detected_unsafe
                return plan
            if plan.route == "dispatch" and not plan.refused_subclaims:
                plan.refused_subclaims = detected_unsafe

        # 6b. Pure preference / watchlist registration without a business query routes to meta_chat (answered)
        _is_pure_mem_note = bool(
            re.search(r"(?:请)?记住|记一下|以后汇报|汇报优先|我主要负责|我平时(?:重点)?关注", clean_msg)
            and not re.search(
                r"风险|落雷|实况|气象|概率|排行|排名|措施|规程|报告|简报|故障|走势|校验|看看|查|评估|研判|\?|？",
                clean_msg,
            )
        )
        if _is_pure_mem_note and plan.route in ("clarify", "dispatch") and plan.time_anchor is None:
            plan.route = "meta_chat"
            plan.tasks = []
            return plan

        # 7. Missing-time backstop: forecast/live-obs/report dispatch without any timestamp routes to clarify
        _timeless_topic = bool(
            re.search(
                r"措施|规程|防雷建议|避雷|接地|出处|台账|杆塔数|多少基|长度|历史.*故障|故障档案|出过哪些.*故障|能力|支持哪些|M0\d{2}|R0\d{2}",
                clean_msg,
                re.IGNORECASE,
            )
        )
        if (
            plan.route == "dispatch"
            and plan.time_anchor is None
            and not plan.obs_window
            and not _timeless_topic
        ):
            plan.route = "clarify"
            plan.tasks = []
            if not plan.clarify_question:
                plan.clarify_question = (
                    "请补充 2026 年 6 月内的具体研判日期与时刻（例如 2026-06-15 12:45）。"
                )
            return plan

        # 8. Ensure dispatch tasks are deduplicated, minimal for formal reports, and non-empty
        if plan.route == "dispatch":
            from .specialists import allow_report_compilation

            plan.tasks = _deduplicate_tasks(plan.tasks)
            if allow_report_compilation(clean_msg):
                existing_act = next(
                    (t for t in plan.tasks if t.specialist == "action_report"),
                    None,
                )
                plan.tasks = [
                    existing_act
                    or SpecialistTask(
                        specialist="action_report",
                        rationale="用户明确请求编制正式五段式雷电风险预警报告，由运维处置与报告专家直接构建含 E1~E5 的完整报告快照",
                        goal="编制指定起报时刻的全域五段式雷电风险预警报告",
                    )
                ]
            elif not plan.tasks:
                plan.tasks = [_infer_fallback_task(clean_msg, plan)]
        else:
            plan.tasks = []

        return plan
