"""SynthesizerAgent with inline citations, Fact-Memory Firewall, smart chips, and 1-shot repair."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from pydantic import ValidationError

from thunder.risk_rules import classify_risk_level

from .memory import format_recalled_memories, scrub_user_message, validate_memory_ops
from .orchestrator import extract_json_dict, strip_json_fences
from .state import (
    FactLedger,
    OrchestrationPlan,
    RecalledMemoryBundle,
    SessionMemoryV2,
    SuggestionChip,
)
from .verifier import EN_TO_CN_LEVEL

_MD_FENCE_RE = re.compile(r"^```(?:markdown|md)?\s*([\s\S]*?)\s*```$", re.IGNORECASE)

SYNTHESIZER_SYSTEM_PROMPT = """[ROLE:SYNTHESIZER]
你是 10 kV 配电网雷电风险预测与智能研判系统的总控合成官（SynthesizerAgent）。
请基于用户问题、企业级持久化记忆（L3/L4）与当轮【唯一真实事实账本 FactLedger】，撰写自然、专业、条理清晰的中文 Markdown 回答，并同时输出长期记忆提炼 `memory_ops` 与追问芯片 `suggestions`。

### 一、零幻觉与确定性门禁铁律（DeterministicAuditGuard 毫秒级强校验！）
1. **100% 事实溯源**：任何风险分、落雷次数、电流幅值、概率值、气象统计、风险颜色等级、措施号 `[M0xx]`、规程号 `[R0xx]` 与证据角标 `[E*]` 必须 100% 来自本轮提供的 `FactLedger` 白名单。严禁编造未出现的 `[E*]`、`M0xx`、`R0xx`，**10 kV 线路永远严禁出现 `M006`**！
2. **未舍入原分定级铁律**：每条 `FDR-xx` 线路的颜色等级必须严格与白名单核定等级一致（按未舍入原分 `raw_risk_score` 定级：例如原分 `0.49996` 展示分 `0.5000` 未达 `0.50`，必须写**橙色**，绝不可写红色！）。
3. **三条安全与物理红线禁令**：
   - 严禁给出数值化的线路跳闸概率（风险分仅作走廊排序，不代表跳闸概率）；
   - 严禁作出“可以/适合/允许开展带电作业”的安全许可判断；
   - 严禁断言单基杆塔必遭雷击或声称可精准锁定单塔落雷位置（样本为 2 km × 2 km 网格）。
4. **分级护栏响应要求**：
   - 若 `plan.refused_subclaims` 非空（混合提问或 `pure_refuse`），回答中**必须显式使用“不能 / 无法 / 不支持 / 不作”**讲清 2 km 网格物理分辨率与走廊加权分含义，明确拒答越界诉求；若是混合句，在拒答越界部分的同时完整回答已核验的合法部分。
   - 若 `plan.route == "meta_chat"`，请用温暖自然的对话语气介绍你们是由 DeepSeek 大模型驱动的 10 kV 配网雷电研判多智能体协同团队（总控 + 实况与气象、预测与风险、运维处置与报告三大专家），如实告知当前数据版本 `[E1]` 以及当前已持久记住的操作员偏好/关注线路。
   - 若 `plan.route in ("clarify", "negotiate_window")`，自然礼貌地引导用户补充 2026 年 6 月内的具体日期时刻或确认替代预测窗口。
5. **排版建议**：先给核心结论，再给多维数据依据（多线路或多指标对比优先使用标准 GFM Markdown 表格），关键事实旁内嵌 `[E1]`、`[M004]`、`[R004]` 胶囊角标（无需手工追加底部免责声明，系统会自动附加）。

### 二、企业级长期记忆提炼（`memory_ops` — 严守动态事实防火墙）
- 仅当用户在本轮对话中**显式表达**了持久关注线路（`watchlist`）、汇报格式/窗口习惯（`preference`）或现场人工运维备注（`domain_note`，如某段刚完成接地整改）时，才生成 `memory_ops`。
- **绝不允许**将某时刻的风险分、落雷次数、概率均值、当前预警颜色等瞬态计算指标写入 `memory_ops`！

### 三、输出 JSON 格式
请只输出一个 JSON 对象：
{
  "answer": "Markdown 正文",
  "memory_ops": [
    {
      "kind": "watchlist | preference | domain_note",
      "topic_key": "如 watchlist:primary_lines / preference:format / note:FDR-05:grounding",
      "content": "简明持久记忆内容",
      "line_ids": ["FDR-05"],
      "importance": 4
    }
  ],
  "suggestions": [
    {
      "label": "简短追问按钮文案",
      "message": "点击发送的完整问题",
      "attach_context": false
    }
  ]
}"""


@dataclass
class SynthesisDraft:
    answer: str
    memory_ops: list[dict[str, Any]] = field(default_factory=list)
    suggestions: list[SuggestionChip] = field(default_factory=list)
    from_json: bool = True


def _format_ledger_for_synthesizer(ledger: FactLedger) -> dict[str, Any]:
    entries_payload = []
    raw_scores: dict[str, float] = {}
    authoritative_levels: dict[str, str] = {}

    for lid, lvl in ledger.line_levels.items():
        if lvl in EN_TO_CN_LEVEL:
            authoritative_levels[lid] = f"{EN_TO_CN_LEVEL[lvl]}色 ({lvl})"

    for lid, metrics in ledger.line_metrics.items():
        if isinstance(metrics, dict) and metrics.get("raw_risk_score") is not None:
            raw_v = float(metrics["raw_risk_score"])
            raw_scores[lid] = raw_v
            cn_lvl = classify_risk_level(raw_v)
            authoritative_levels[lid] = f"{cn_lvl}色（未舍入原分 raw_risk_score={raw_v:.6f}）"

    seen_measure_ids: set[str] = set()
    seen_reg_ids: set[str] = set()

    for entry in ledger.entries:
        compact_data: dict[str, Any] = {}
        for key in (
            "version",
            "mode",
            "registered_products",
            "supported",
            "unsupported",
            "observation_start",
            "observation_end",
            "frame_time",
            "frame_id",
            "product",
            "head",
            "valid_start",
            "valid_end",
            "total_strokes",
            "active_cells",
            "positive",
            "negative",
            "max_current_ka",
            "elements",
            "prob_mean",
            "prob_max",
            "threshold",
            "cells_ge_threshold",
            "cells_ge_expose",
            "top_cells",
            "level_distribution",
            "lines_by_level",
            "report_id",
            "reg_ids",
            "profiles",
            "by_line",
            "trend_direction",
            "peak_frame",
            "trough_frame",
            "peak_by_prob_max",
            "verification",
        ):
            if key in entry.data:
                compact_data[key] = entry.data[key]

        if isinstance(entry.data.get("regulations"), list):
            dedup_regs = []
            for r in entry.data["regulations"]:
                if isinstance(r, dict) and r.get("reg_id") and r["reg_id"] not in seen_reg_ids:
                    seen_reg_ids.add(r["reg_id"])
                    dedup_regs.append(
                        {
                            "reg_id": r["reg_id"],
                            "code": r.get("code", ""),
                            "title": r.get("title", ""),
                            "citation": r.get("citation", ""),
                        }
                    )
            if dedup_regs:
                compact_data["regulations"] = dedup_regs

        if isinstance(entry.data.get("rank"), list):
            compact_data["rank"] = entry.data["rank"][:10]
        if isinstance(entry.data.get("items"), list):
            if entry.tool == "assess_lines_risk":
                compact_data["items"] = [
                    {
                        k: v
                        for k, v in row.items()
                        if k not in ("corridor_cells", "contributions")
                    }
                    for row in entry.data["items"][:10]
                    if isinstance(row, dict)
                ]
            elif entry.tool == "lookup_measures_and_regulations":
                dedup_measures = []
                for row in entry.data["items"]:
                    if not isinstance(row, dict):
                        continue
                    mid = row.get("measure_id")
                    if mid and mid in seen_measure_ids:
                        continue
                    if mid:
                        seen_measure_ids.add(mid)
                    dedup_measures.append(row)
                compact_data["items"] = dedup_measures[:10]

        entries_payload.append(
            {
                "evidence_id": entry.evidence_id,
                "agent": entry.agent,
                "tool": entry.tool,
                "query": entry.query,
                "summary": entry.summary,
                "data": compact_data,
            }
        )

    valid_eids = sorted(
        {e.evidence_id for e in ledger.entries}
        | {str(ev["id"]) for ev in ledger.public_evidence if isinstance(ev, dict) and ev.get("id")}
    )
    return {
        "valid_evidence_ids": valid_eids,
        "authoritative_line_levels": authoritative_levels,
        "raw_risk_scores": raw_scores,
        "valid_measure_ids": sorted(m for m in ledger.allowed_measures if m != "M006"),
        "valid_regulation_ids": sorted(ledger.allowed_regs),
        "entries": entries_payload,
    }


def parse_synthesizer_output(raw_text: str) -> SynthesisDraft:
    """Parse structured JSON output or fall back gracefully when the model returns plain Markdown."""
    text = (raw_text or "").strip()
    if not text:
        return SynthesisDraft(answer="", memory_ops=[], suggestions=[], from_json=False)

    try:
        obj = extract_json_dict(text)
        if isinstance(obj.get("answer"), str):
            safe_ops = validate_memory_ops(obj.get("memory_ops") or [])
            chips: list[SuggestionChip] = []
            for raw_chip in obj.get("suggestions") or []:
                if not isinstance(raw_chip, dict):
                    continue
                try:
                    chip = SuggestionChip.model_validate(raw_chip)
                    if chip.label.strip() and chip.message.strip():
                        chips.append(chip)
                except ValidationError:
                    continue
            return SynthesisDraft(
                answer=obj["answer"].strip(),
                memory_ops=safe_ops,
                suggestions=chips[:3],
                from_json=True,
            )
    except ValueError:
        pass

    md_match = _MD_FENCE_RE.match(text)
    plain_md = md_match.group(1).strip() if md_match else strip_json_fences(text)
    return SynthesisDraft(answer=plain_md, memory_ops=[], suggestions=[], from_json=False)


def finalize_suggestions(
    draft_chips: list[SuggestionChip],
    *,
    from_json: bool,
    plan: OrchestrationPlan,
    ledger: FactLedger,
    raw_user_message: str,
    board_hint: dict[str, Any] | None,
) -> list[SuggestionChip]:
    """Ensure context-aware SuggestionChips (including mandatory 📍 board_hint chip on clarify)."""
    chips: list[SuggestionChip] = []
    clean_user = scrub_user_message(raw_user_message).strip()

    if plan.route == "clarify" and isinstance(board_hint, dict) and isinstance(board_hint.get("time"), str):
        hint_ts = board_hint["time"][:16].replace("T", " ")
        chips.append(
            SuggestionChip(
                label=f"📍 按当前大屏时刻 ({hint_ts}) 查询",
                message=clean_user,
                attach_context=True,
            )
        )

    for item in draft_chips:
        if all(existing.label != item.label for existing in chips):
            chips.append(item)

    if plan.route == "negotiate_window" and not chips:
        chips.extend(
            [
                SuggestionChip(label="✅ 同意改查未来 3 小时 (near/1)", message="同意", attach_context=False),
                SuggestionChip(label="⏱️ 改查未来 1 小时 (near/0)", message="改查未来 1 小时", attach_context=False),
                SuggestionChip(label="✖️ 不用，取消本次查询", message="不用", attach_context=False),
            ]
        )
    elif plan.route == "pure_refuse" and not chips:
        anchor = plan.time_anchor or "2026-06-15 12:45"
        focus = plan.line_ids[0] if plan.line_ids else "FDR-05"
        chips.extend(
            [
                SuggestionChip(
                    label="📊 查询全网线路风险排行",
                    message=f"查询 {anchor} 全网 10 条线路的走廊风险排行",
                    attach_context=False,
                ),
                SuggestionChip(
                    label=f"⚡ 查看 {focus} 走廊实况与防雷措施",
                    message=f"查看 {focus} 在 {anchor} 前 1 小时的落雷实况及适用防雷措施",
                    attach_context=False,
                ),
            ]
        )
    elif not from_json and not chips and ledger.entries:
        focus = plan.line_ids[0] if plan.line_ids else (next(iter(ledger.line_levels), "FDR-05"))
        if plan.time_anchor:
            chips.extend(
                [
                    SuggestionChip(
                        label=f"🛡️ 匹配 {focus} 防雷措施与规程",
                        message=f"按当前评估结果给出 {focus} 的 10 kV 防雷处置措施与规程出处",
                        attach_context=False,
                    ),
                    SuggestionChip(
                        label="📈 查看连续多帧风险走势",
                        message=f"查看 {focus} 从 {plan.time_anchor} 起的风险升降走势",
                        attach_context=False,
                    ),
                ]
            )

    return chips[:3]


class SynthesizerAgent:
    """Back-half supervisor generating natural grounded Markdown + memory_ops + suggestions."""

    def __init__(self, model: Any) -> None:
        self.model = model

    def _build_user_prompt(
        self,
        *,
        user_message: str,
        version: str,
        plan: OrchestrationPlan,
        ledger: FactLedger,
        memory: SessionMemoryV2,
        recalled: RecalledMemoryBundle | dict | None,
    ) -> str:
        clean_msg = scrub_user_message(user_message).strip()
        bundle = (
            recalled
            if isinstance(recalled, RecalledMemoryBundle)
            else RecalledMemoryBundle.model_validate(recalled or {})
        )
        payload = {
            "data_version": version,
            "user_message": clean_msg,
            "orchestration_plan": {
                "route": plan.route,
                "intent_label": plan.intent_label,
                "time_anchor": plan.time_anchor,
                "obs_window": plan.obs_window,
                "product": plan.product,
                "head": plan.head,
                "default_window_applied": plan.default_window_applied,
                "line_ids": plan.line_ids,
                "refused_subclaims": plan.refused_subclaims,
                "clarify_question": plan.clarify_question,
                "window_proposal": plan.window_proposal,
            },
            "fact_ledger": _format_ledger_for_synthesizer(ledger),
            "active_persistent_memories_l4": bundle.long_term,
            "session_rolling_summary": memory.dialogue_digest.rolling_summary,
        }
        prompt = "请严格依据以下本轮核验事实账本与会话上下文生成 JSON 输出：\n" + json.dumps(
            payload, ensure_ascii=False, indent=2
        )
        recalled_text = format_recalled_memories(bundle)
        if recalled_text:
            prompt += "\n\n" + recalled_text
        return prompt

    async def synthesize(
        self,
        *,
        user_message: str,
        version: str,
        plan: OrchestrationPlan,
        ledger: FactLedger,
        memory: SessionMemoryV2,
        recalled: RecalledMemoryBundle | dict | None,
        invoke_llm,
    ) -> tuple[SynthesisDraft, list]:
        user_prompt = self._build_user_prompt(
            user_message=user_message,
            version=version,
            plan=plan,
            ledger=ledger,
            memory=memory,
            recalled=recalled,
        )
        messages = [
            SystemMessage(content=SYNTHESIZER_SYSTEM_PROMPT),
            HumanMessage(content=user_prompt),
        ]
        ai_msg = await invoke_llm(self.model, messages)
        raw_text = ai_msg.content if isinstance(ai_msg.content, str) else json.dumps(ai_msg.content, ensure_ascii=False)
        draft = parse_synthesizer_output(raw_text)
        return draft, [*messages, ai_msg]

    async def repair(
        self,
        *,
        prior_messages: list,
        repair_prompt: str,
        invoke_llm,
    ) -> SynthesisDraft:
        repair_messages = [
            *prior_messages,
            HumanMessage(content=repair_prompt + "\n\n请立即输出修正后的完整 JSON 对象："),
        ]
        ai_msg: AIMessage = await invoke_llm(self.model, repair_messages)
        raw_text = ai_msg.content if isinstance(ai_msg.content, str) else json.dumps(ai_msg.content, ensure_ascii=False)
        return parse_synthesizer_output(raw_text)
