"""Versioned local recommendation policy, independent of cited regulations."""

import unicodedata

from thunder.domain import checked_int, valid
from thunder.exceptions import ResourceNotFoundError

RULE_VERSION = "202606-1"
PRIORITIES = {
    "red": ("应急联动", "运维巡视", "防雷装置", "接地", "绝缘"),
    "orange": ("运维巡视", "防雷装置", "接地", "绝缘", "监测"),
    "yellow": ("防雷改造", "运维管理", "通道治理", "监测"),
    "blue": ("评估", "运维管理", "网架结构"),
}

# Exact citation and index identities. A changed edition must be reviewed before it can be linked.
_CITATIONS = {
    "M001": "Q/GDW 10813-2023《10kV架空绝缘线路防雷技术规范》",
    "M004": "Q/GDW 10813-2023",
    "M005": "Q/GDW 10813-2023",
    "M009": "Q/GDW 10813-2023",
    "M002": "DL/T 620《交流电气装置的过电压保护和绝缘配合》",
    "M003": "DL/T 620《交流电气装置的过电压保护和绝缘配合》",
}


def _links(item, regulations):
    if item["source_type"] != "规程" or _CITATIONS.get(item["measure_id"]) != item["citation"]:
        return []
    if item["measure_id"] in {"M002", "M003"}:
        number, code, title = "R003", "DL/T 620-1997", "交流电气装置的过电压保护和绝缘配合"
    else:
        number, code, title = "R004", "Q/GDW 10813-2023", "10kV架空绝缘线路防雷技术规范"
    row = regulations[number]
    if (row["code"], row["title"]) != (code, title) or row["year"] != int(code[-4:]):
        return []
    return [number] if sum(r["title"] == title for r in regulations.values()) == 1 else []


def _key(text):
    return "".join(unicodedata.normalize("NFKC", text).casefold().split())


def search(atlas, query="", line_id=None, risk_level=None, top_k=5):
    checked_int("top_k", top_k, 1, 18)
    valid(risk_level is None or risk_level in PRIORITIES, "等级应为 red、orange、yellow 或 blue。")
    order = PRIORITIES.get(risk_level)
    voltage = atlas.line(line_id)["voltage_kv"] if line_id is not None else 10
    keyword = _key(query)
    rows = []
    for m in atlas.measures.values():
        if f"{voltage:g}kv" not in _key(m["applicable_voltage"]).split("/"):
            continue
        if order and m["category"] not in order:
            continue
        if any(keyword in _key(m[k]) for k in ("measure_id", "measure_text", "category", "citation")):
            rows.append(dict(**m, reg_ids=_links(m, atlas.regulations)))
    rows.sort(key=lambda m: (m["priority"], order.index(m["category"]) if order else 0, m["measure_id"]))
    return {"items": rows[:top_k]}


def regulation(atlas, reg_id):
    if reg_id not in atlas.regulations:
        raise ResourceNotFoundError("未找到该规程索引。")
    return atlas.regulations[reg_id].copy()
