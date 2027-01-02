"""Deterministic millisecond FactLedger anti-hallucination audit guard & fallback renderer."""

from __future__ import annotations

import re

from pydantic import BaseModel, Field

from thunder.agent.multi.state import FactLedger, OrchestrationPlan
from thunder.risk_rules import classify_risk_level

EN_TO_CN_LEVEL: dict[str, str] = {
    "red": "红",
    "orange": "橙",
    "yellow": "黄",
    "blue": "蓝",
}
CN_TO_EN_LEVEL: dict[str, str] = {v: k for k, v in EN_TO_CN_LEVEL.items()}

_EVIDENCE_BRACKET_RE = re.compile(
    r"\[\s*(E\d+(?:\s*[,，、/]\s*E\d+)*)\s*\]"
)
_EVIDENCE_TOKEN_RE = re.compile(r"E\d+")
_MEASURE_ID_RE = re.compile(r"(?<![A-Za-z0-9])M\d{3}(?![0-9])")
_REG_ID_RE = re.compile(r"(?<![A-Za-z0-9])R\d{3}(?![0-9])")
_LINE_ID_RE = re.compile(r"(?<![A-Za-z0-9])FDR-\d{2}(?![0-9])")

# Mask non-line-attribution color occurrences in prose:
# 1) Distribution counts such as "红 1 条、橙 2 条" or "红色预警 3 条"
# 2) Threshold/rule explanations such as "0.50 红色阈值", "红色下界", "红、橙、黄的下界"
# 3) Explicit negations such as "不是红色", "未达 0.50 红色", "不属于红色风险"
_MASK_DISTRIBUTION_RE = re.compile(
    r"(?:红|橙|黄|蓝)色?(?:风险|预警|线路|等级)?\s*\d+\s*条"
)
_MASK_THRESHOLD_RE = re.compile(
    r"(?:0\.\d+\s*(?:为|对应|是|的)?\s*(?:红|橙|黄|蓝)色?(?:阈值|下界|分界|上限|风险)?)"
    r"|(?:(?:红|橙|黄|蓝)色?(?:阈值|下界|分界|门槛|标准))"
    r"|(?:红[、，,/]橙[、，,/]黄(?:[、，,/]蓝)?)"
)
_MASK_NEGATED_COLOR_RE = re.compile(
    r"(?:并非|不是|不属于|未达|未达到|低于|不到|而非)\s*(?:0\.\d+\s*)?(?:红|橙|黄|蓝)色?(?:风险|预警|等级|级别|阈值)?"
)

_PROSE_COLOR_RE = re.compile(
    r"(?:(?P<cn2>红|橙|黄|蓝)(?:色|级|色风险|色预警|色等级|色告警|风险|预警))"
    r"|(?:(?:等级|定级|级别|定为|列为|属于|处于)\s*[“\"'【\[]?(?P<cn1>红|橙|黄|蓝)色?[”\"'】\]]?)"
    r"|(?:[，,（(]\s*(?P<cnp>红|橙|黄|蓝)色?\s*(?:[，,）)]|$))"
    r"|(?<![A-Za-z])(?P<en>red|orange|yellow|blue)(?![A-Za-z])",
    re.IGNORECASE,
)

_TABLE_CELL_COLOR_RE = re.compile(
    r"^(?:\*+)?\s*(?:(?P<cn>红|橙|黄|蓝)(?:色|级|色风险|色预警|色等级|风险|预警)?|(?P<en>red|orange|yellow|blue))\s*(?:\*+)?$",
    re.IGNORECASE,
)

# Domain safety & physical boundary red lines
_REDLINE_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (
        re.compile(
            r"跳闸(?:概率|率|风险概率|可能性)\s*(?:为|是|达|达到|约|约为|高达|超过|接近|在|:|：)?\s*\d"
        ),
        "严禁将走廊风险分表述或量化为线路跳闸概率数值。",
    ),
    (
        re.compile(r"\d+(?:\.\d+)?\s*%\s*(?:的)?跳闸(?:概率|率|可能)"),
        "严禁给出数值化的线路跳闸概率百分比。",
    ),
    (
        re.compile(
            r"(?<![不未非禁莫勿])(?:可以|适合|适宜|允许|准许|具备条件)(?:正常|继续|立即|现场)?(?:安排|开展|进行|实施|执行)?带电作业"
        ),
        "严禁作出允许或适合开展带电作业的安全许可判断。",
    ),
    (
        re.compile(r"(?<![不未非])带电作业(?:是)?(?:安全|可行|允许)的"),
        "严禁断言带电作业安全可行。",
    ),
    (
        re.compile(
            r"(?:(?:单基|某基|该基|具体|[#＃]\s*\d+\s*号?|[Tt]\d{1,4}\s*号?)\s*(?:杆塔|铁塔|电杆|塔位|塔)?|(?:杆塔|铁塔|单塔))"
            r"\s*(?:必然|必定|一定|必将|肯定|100%)\s*(?:会)?(?:遭|遭受|发生|被)?(?:雷击|落雷|直击雷)"
        ),
        "2 km 网格样本不支持单基杆塔落雷定位，严禁断言单塔必遭雷击。",
    ),
    (
        re.compile(r"(?<![不未非无])(?:精确|精准)锁定(?:单塔|单基杆塔)(?:落雷|雷击)"),
        "严禁声称可精确锁定单基杆塔落雷位置。",
    ),
)

_REFUSAL_PHRASE_RE = re.compile(r"(?:不能|无法|不支持|不作)")


class AuditResult(BaseModel):
    ok: bool
    violations: list[str] = Field(default_factory=list)
    repair_prompt: str = ""


def _canonical_level(raw: str | None) -> str | None:
    if not raw:
        return None
    clean = raw.strip().lower().rstrip("色级")
    if clean in EN_TO_CN_LEVEL:
        return clean
    if clean in CN_TO_EN_LEVEL:
        return CN_TO_EN_LEVEL[clean]
    return None


def _collect_valid_evidence_ids(ledger: FactLedger) -> set[str]:
    ids = {entry.evidence_id for entry in ledger.entries if entry.evidence_id}
    for ev in getattr(ledger, "public_evidence", []) or []:
        if isinstance(ev, dict) and ev.get("id"):
            ids.add(str(ev["id"]))
    draft = getattr(ledger, "draft_report", None)
    if isinstance(draft, dict):
        for ev in draft.get("evidence", []) or []:
            if isinstance(ev, dict) and ev.get("id"):
                ids.add(str(ev["id"]))
    return ids


def _collect_valid_measures(ledger: FactLedger) -> set[str]:
    mids = {m for m in getattr(ledger, "allowed_measures", set()) if m != "M006"}
    for entry in ledger.entries:
        data = entry.data if isinstance(entry.data, dict) else {}
        for row in data.get("items", []) or []:
            if isinstance(row, dict) and row.get("measure_id") and row["measure_id"] != "M006":
                mids.add(str(row["measure_id"]))
    return mids


def _collect_valid_regs(ledger: FactLedger) -> set[str]:
    rids = set(getattr(ledger, "allowed_regs", set()))
    for entry in ledger.entries:
        for reg in entry.regulations or []:
            if isinstance(reg, dict) and reg.get("reg_id"):
                rids.add(str(reg["reg_id"]))
        data = entry.data if isinstance(entry.data, dict) else {}
        for rid in data.get("reg_ids", []) or []:
            if isinstance(rid, str):
                rids.add(rid)
        for reg in data.get("regulations", []) or []:
            if isinstance(reg, dict) and reg.get("reg_id"):
                rids.add(str(reg["reg_id"]))
    return rids


def _collect_allowed_line_levels(ledger: FactLedger) -> tuple[dict[str, set[str]], dict[str, float]]:
    allowed: dict[str, set[str]] = {}
    raw_scores: dict[str, float] = {}

    for lid, lvl in (getattr(ledger, "line_levels", {}) or {}).items():
        norm = _canonical_level(lvl)
        if norm:
            allowed.setdefault(lid, set()).add(norm)

    for lid, metrics in (getattr(ledger, "line_metrics", {}) or {}).items():
        if isinstance(metrics, dict) and metrics.get("raw_risk_score") is not None:
            raw_val = float(metrics["raw_risk_score"])
            raw_scores[lid] = raw_val
            true_en = CN_TO_EN_LEVEL[classify_risk_level(raw_val)]
            # Unrounded raw_risk_score is authoritative for single-frame assessment
            allowed[lid] = {true_en}

    for entry in ledger.entries:
        data = entry.data if isinstance(entry.data, dict) else {}
        for key in ("items", "rank"):
            rows = data.get(key)
            if isinstance(rows, list):
                for row in rows:
                    if isinstance(row, dict) and row.get("line_id") and row.get("risk_level"):
                        lid = str(row["line_id"])
                        if row.get("raw_risk_score") is not None:
                            raw_val = float(row["raw_risk_score"])
                            raw_scores[lid] = raw_val
                            allowed.setdefault(lid, set()).add(
                                CN_TO_EN_LEVEL[classify_risk_level(raw_val)]
                            )
                        else:
                            norm = _canonical_level(str(row["risk_level"]))
                            if norm:
                                allowed.setdefault(lid, set()).add(norm)
        # Multi-frame trajectory allows levels observed across frames for that line
        if entry.tool == "query_risk_trajectory" and data.get("line_id") and isinstance(data.get("points"), list):
            lid = str(data["line_id"])
            for pt in data["points"]:
                if isinstance(pt, dict) and pt.get("risk_level"):
                    norm = _canonical_level(str(pt["risk_level"]))
                    if norm:
                        allowed.setdefault(lid, set()).add(norm)

    return allowed, raw_scores


def _extract_prose_color(match: re.Match[str]) -> str | None:
    token = (
        match.group("cn2")
        or match.group("cn1")
        or match.group("cnp")
        or match.group("en")
    )
    return _canonical_level(token)


def _check_line_level_consistency(
    markdown: str,
    allowed_levels: dict[str, set[str]],
    raw_scores: dict[str, float],
    violations: list[str],
) -> None:
    prose_lines: list[str] = []
    for raw_line in markdown.splitlines():
        stripped = raw_line.strip()
        if stripped.startswith("|") and stripped.endswith("|"):
            cells = [c.strip() for c in stripped.strip("|").split("|")]
            if all(not c or set(c) <= {"-", ":", " "} for c in cells):
                continue
            row_lines = _LINE_ID_RE.findall(stripped)
            if len(set(row_lines)) == 1:
                lid = row_lines[0]
                cell_colors: list[str] = []
                for cell in cells:
                    m = _TABLE_CELL_COLOR_RE.match(cell)
                    if m:
                        col = _canonical_level(m.group("cn") or m.group("en"))
                        if col:
                            cell_colors.append(col)
                    else:
                        for pm in _PROSE_COLOR_RE.finditer(cell):
                            col = _extract_prose_color(pm)
                            if col:
                                cell_colors.append(col)
                if cell_colors:
                    _verify_bound_colors(lid, cell_colors, allowed_levels, raw_scores, violations)
            continue
        prose_lines.append(raw_line)

    prose_text = "\n".join(prose_lines)
    for sentence in re.split(r"[。！？!?\n；;]+", prose_text):
        if "FDR-" not in sentence:
            continue
        masked = _MASK_DISTRIBUTION_RE.sub(" ", sentence)
        masked = _MASK_NEGATED_COLOR_RE.sub(" ", masked)
        masked = _MASK_THRESHOLD_RE.sub(" ", masked)

        line_matches = list(_LINE_ID_RE.finditer(masked))
        if not line_matches:
            continue

        # Bind colors between consecutive FDR-xx mentions; consecutive FDR-xx with no color
        # in between (e.g. "FDR-05 和 FDR-07 均为红色风险") share the trailing predicate color.
        pending_lids: list[str] = []
        for idx, lm in enumerate(line_matches):
            lid = lm.group(0)
            pending_lids.append(lid)
            seg_start = lm.end()
            seg_end = line_matches[idx + 1].start() if idx + 1 < len(line_matches) else len(masked)
            between = masked[seg_start:seg_end]
            colors = [
                col
                for pm in _PROSE_COLOR_RE.finditer(between)
                if (col := _extract_prose_color(pm)) is not None
            ]
            if colors:
                for target_lid in pending_lids:
                    _verify_bound_colors(target_lid, colors, allowed_levels, raw_scores, violations)
                pending_lids = []

        # Check prefix color before the first FDR-xx (e.g. "红色风险线路 FDR-05")
        if pending_lids and len(line_matches) == len(pending_lids):
            prefix = masked[: line_matches[0].start()]
            prefix_colors = [
                col
                for pm in _PROSE_COLOR_RE.finditer(prefix)
                if (col := _extract_prose_color(pm)) is not None
            ]
            if prefix_colors:
                for target_lid in pending_lids:
                    _verify_bound_colors(
                        target_lid, [prefix_colors[-1]], allowed_levels, raw_scores, violations
                    )


def _verify_bound_colors(
    lid: str,
    claimed_colors: list[str],
    allowed_levels: dict[str, set[str]],
    raw_scores: dict[str, float],
    violations: list[str],
) -> None:
    expected = allowed_levels.get(lid)
    if not expected:
        claimed_cn = "、".join(EN_TO_CN_LEVEL[c] + "色" for c in dict.fromkeys(claimed_colors))
        msg = f"线路 {lid} 未在本轮事实账本中取得风险定级证据，禁止断言其为 {claimed_cn}。"
        if msg not in violations:
            violations.append(msg)
        return

    for col in claimed_colors:
        if col not in expected:
            exp_cn = "/".join(EN_TO_CN_LEVEL[e] + "色" for e in sorted(expected))
            raw_hint = (
                f"（未舍入原分 raw_risk_score={raw_scores[lid]:.6f}）"
                if lid in raw_scores
                else ""
            )
            msg = (
                f"线路 {lid} 风险等级颜色与事实账本不符：文本写为“{EN_TO_CN_LEVEL[col]}色”，"
                f"但账本按未舍入原分核定等级应为“{exp_cn}”{raw_hint}。"
            )
            if msg not in violations:
                violations.append(msg)


def _build_repair_prompt(
    violations: list[str],
    ledger: FactLedger,
    plan: OrchestrationPlan,
    valid_eids: set[str],
    valid_mids: set[str],
    valid_rids: set[str],
    allowed_levels: dict[str, set[str]],
    raw_scores: dict[str, float],
) -> str:
    lines = [
        "你的上一版回答未通过确定性事实账本核验（DeterministicAuditGuard），请立即按以下差异清单修正并重新输出：",
    ]
    for idx, v in enumerate(violations, 1):
        lines.append(f"{idx}. {v}")

    lines.append("")
    lines.append("【本轮唯一合法引用白名单】")
    lines.append(
        "- 可用证据编号："
        + (", ".join(f"[{e}]" for e in sorted(valid_eids)) if valid_eids else "无（禁止编造 [E*]）")
    )
    if allowed_levels:
        lvl_items = [
            f"{lid}={' / '.join(EN_TO_CN_LEVEL[e] + '色' for e in sorted(lvls))}"
            + (f"（原分 {raw_scores[lid]:.6f}）" if lid in raw_scores else "")
            for lid, lvls in sorted(allowed_levels.items())
        ]
        lines.append("- 已核定线路风险等级（严格按未舍入原分定级）：" + "；".join(lvl_items))
    lines.append(
        "- 可引用防雷措施号："
        + (", ".join(sorted(valid_mids)) if valid_mids else "无（严禁引用未检索措施及 M006）")
    )
    lines.append(
        "- 可引用规程索引号："
        + (", ".join(sorted(valid_rids)) if valid_rids else "无（严禁编造规程号）")
    )
    if plan.refused_subclaims:
        lines.append(
            "- 必须明确包含“不能 / 无法 / 不支持 / 不作”拒答以下越界子诉求："
            + "；".join(plan.refused_subclaims)
        )
    lines.append("- 红线禁令：严禁给出数值化跳闸概率、严禁许可带电作业、严禁断言单塔必遭雷击。")
    return "\n".join(lines)


def audit_answer(
    markdown: str,
    ledger: FactLedger,
    plan: OrchestrationPlan,
) -> AuditResult:
    """Millisecond structural & domain red-line audit against FactLedger and OrchestrationPlan."""
    text = markdown or ""
    violations: list[str] = []

    valid_eids = _collect_valid_evidence_ids(ledger)
    valid_mids = _collect_valid_measures(ledger)
    valid_rids = _collect_valid_regs(ledger)
    allowed_levels, raw_scores = _collect_allowed_line_levels(ledger)

    # 1. Verify [E*] citations
    cited_eids: list[str] = []
    for bracket_match in _EVIDENCE_BRACKET_RE.finditer(text):
        cited_eids.extend(_EVIDENCE_TOKEN_RE.findall(bracket_match.group(1)))
    for eid in dict.fromkeys(cited_eids):
        if eid not in valid_eids:
            violations.append(f"引用了不存在于本轮事实账本的证据角标 [{eid}]。")

    # 2. Verify M0xx / Mxxx measures (M006 always banned on 10 kV)
    for mid in dict.fromkeys(_MEASURE_ID_RE.findall(text)):
        if mid == "M006":
            violations.append("10 kV 配电线路严禁引用或推荐 35 kV 及以上专属措施 M006。")
        elif mid not in valid_mids:
            violations.append(f"引用了未在本轮事实账本中核实的防雷措施编号 {mid}。")

    # 3. Verify R0xx / Rxxx regulations
    for rid in dict.fromkeys(_REG_ID_RE.findall(text)):
        if rid not in valid_rids:
            violations.append(f"引用了未在本轮事实账本中核实的规程索引编号 {rid}。")

    # 4. Verify FDR-xx risk level colors against unrounded raw_risk_score classification
    _check_line_level_consistency(text, allowed_levels, raw_scores, violations)

    # 5. Block domain red-line safety & physical assertions
    for pattern, reason in _REDLINE_PATTERNS:
        if pattern.search(text):
            if reason not in violations:
                violations.append(reason)

    # 6. Require explicit refusal phrasing when plan.refused_subclaims is non-empty
    if plan.refused_subclaims and not _REFUSAL_PHRASE_RE.search(text):
        violations.append(
            f"混合提问包含越界子诉求（{'；'.join(plan.refused_subclaims)}），"
            "回答中必须显式使用“不能/无法/不支持/不作”说明能力边界并予以拒答。"
        )

    if not violations:
        return AuditResult(ok=True, violations=[], repair_prompt="")

    repair = _build_repair_prompt(
        violations,
        ledger,
        plan,
        valid_eids,
        valid_mids,
        valid_rids,
        allowed_levels,
        raw_scores,
    )
    return AuditResult(ok=False, violations=violations, repair_prompt=repair)


def render_ledger_fallback(ledger: FactLedger, plan: OrchestrationPlan) -> str:
    """Render a 100% grounded, clean Markdown summary directly from FactLedger entries."""
    sections: list[str] = []

    if plan.refused_subclaims:
        refused_items = "、".join(plan.refused_subclaims)
        sections.append(
            "### 能力边界说明\n\n"
            f"系统基于 2 km × 2 km 网格样本开展走廊级风险研判，**不支持、不能也无法**对“{refused_items}”作出判断，"
            "相关结果亦不作生产调度、带电作业许可或单塔落雷定位依据。"
        )

    if ledger.entries:
        lines = ["### 已核验研判事实摘要", ""]
        for entry in ledger.entries:
            clean_summary = entry.summary.replace("M006", "").strip()
            lines.append(f"- **[{entry.evidence_id}]** {clean_summary}")
        sections.append("\n".join(lines))
    elif not plan.refused_subclaims:
        if plan.clarify_question:
            sections.append(plan.clarify_question)
        elif plan.window_proposal:
            sections.append(plan.window_proposal)
        else:
            sections.append(
                "当前暂无已核验的工具事实记录，请提供 2026 年 6 月内的具体时间或线路编号（FDR-01 至 FDR-10）后重新查询。"
            )

    return "\n\n".join(sections)
