"""Run 'python -m pytest -q tests/server/test_domain_reconciliation.py -ra'.

The fixture always runs. Set THUNDER_RECONCILE_RELEASE to an absolute B release path
to require the real-data test (missing or synthetic input then fails, never skips).
No service, model, test data or existing conversation database is mutated.
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path

import duckdb
import numpy as np
import pytest
from fastapi.testclient import TestClient

from server.main import create_app
from tests.server.fixtures import make_release

NAMES = {"red": "红", "orange": "橙", "yellow": "黄", "blue": "蓝"}


def _read_source(root, day):
    # No imports from thunder. Derive the local row from the global frame ID.
    date = f"2026-06-{day}"
    frame_id = (day - 1) * 96 + 51
    manifest = json.loads((root / "manifest.json").read_text("utf-8"))
    (entry,) = [e for e in manifest["products"] if e["date"] == date and e["product"] == "near"]
    row = entry["frame_ids"].index(frame_id)
    values = (
        np.load(root / "predictions" / "near" / f"{date}.npy", allow_pickle=False)[row, 1]
        .reshape(-1)
        .tolist()
    )
    with duckdb.connect() as db:
        towers = db.execute(
            """SELECT t.line_id,t.cell_id,t.tower_id,l.voltage_kv,l.historical_fault_count
            FROM read_parquet(?) t JOIN read_parquet(?) l USING (line_id) ORDER BY t.line_id,t.path_m,t.tower_id""",
            [str(root / "tables" / "towers.parquet"), str(root / "tables" / "lines.parquet")],
        ).fetchall()
        events = db.execute(
            """SELECT event_id,cell_id,CAST("time" AS TIMESTAMP),current_ka
            FROM read_parquet(?) WHERE in_grid=1 AND CAST("time" AS TIMESTAMP)>=?::TIMESTAMP
            AND CAST("time" AS TIMESTAMP)<?::TIMESTAMP ORDER BY CAST("time" AS TIMESTAMP),
            CAST(split_part(event_id,':',2) AS BIGINT)""",
            [str(root / "events" / f"date={date}" / "part-*.parquet"), date + " 11:45", date + " 13:00"],
        ).fetchall()
    ranking = []
    for line in sorted({t[0] for t in towers}):
        subset = [t for t in towers if t[0] == line]
        probabilities = [values[t[1]] for t in subset]
        voltage, history = subset[0][3:]
        mean = math.fsum(probabilities) / len(probabilities)
        score = mean * (float(voltage) / 10) * (1 + 0.04 * min(5, history))
        level = "red" if score >= 0.5 else "orange" if score >= 0.35 else "yellow" if score >= 0.2 else "blue"
        ranking.append(
            {
                "line": line,
                "level": level,
                "raw": score,
                "mean": mean,
                "towers": [(t[2], t[1], p, p >= 0.35) for t, p in zip(subset, probabilities, strict=True)],
            }
        )
    assert len(ranking) == 10
    ranking.sort(key=lambda item: (-item["raw"], item["line"]))
    before = [r for r in events if (r[2].hour, r[2].minute) < (12, 45)]
    return entry, values, ranking, before, len(events) - len(before)


def _check_day(http, root, day):
    entry, values, ranking, events, count = _read_source(root, day)
    date = entry["date"]
    headers = {"X-Session-Id": f"independent-{day}"}
    key = {"time": date + "T12:52:00", "product": "near", "head": 1}
    origin = {
        "frame_time": date + "T12:45:00",
        "frame_id": (day - 1) * 96 + 51,
        "product": "near",
        "head": 1,
        "model_version": entry["model_version"],
    }

    def fetch(name, data=None, body=None):
        response = http.request(
            "GET" if body is None else "POST",
            "/api/" + name,
            params={"expected_version": root.name, **(data or {})},
            headers=headers,
            json=body,
        )
        assert response.status_code == 200, response.text[:500]
        result = response.json()
        assert result["version"] == root.name
        return result

    def check_origin(obj):
        assert {k: obj[k] for k in origin} == origin

    # Use the same frame and KPI fields that the browser consumes.
    frame = fetch("frame", key)
    forecast = frame["forecast"]
    check_origin(forecast)
    assert forecast["valid_start"] == origin["frame_time"] and forecast["valid_end"] == date + "T15:45:00"
    assert forecast["prob"] == values
    threshold = entry["thresholds"][1]
    assert frame["kpi"]["hot_cells"] == sum(v >= threshold for v in values)
    assert frame["kpi"]["total_strokes"] == count
    board = frame["lines"]
    check_origin(board)
    lines = fetch("lines", key)
    check_origin(lines)
    assert board["rank"] == lines["rank"]
    assert len(lines["rank"]) == 10
    assert (
        lines["level_distribution"]
        == board["level_distribution"]
        == {level: sum(r["level"] == level for r in ranking) for level in NAMES}
    )
    report = fetch("reports", body={**key, "top_n": 10})
    check_origin(report)
    assert [e["id"] for e in report["evidence"]] == [f"E{i}" for i in range(1, 6)]
    markdown = report["markdown"]
    assert f"落雷 {len(events):,} 次" in markdown
    assert f"达到模型阈值 {threshold:g} 的有 {sum(v >= threshold for v in values)} 格" in markdown
    assert f"起报 {origin['frame_time']}" in markdown and f"{date}T15:45:00" in markdown
    for pos, (actual, expected) in enumerate(zip(lines["rank"], ranking, strict=True), 1):
        line = expected["line"]
        towers = expected["towers"]
        total = len(towers)
        exposed = sum(t[3] for t in towers)
        rounded = round(expected["raw"], 4)
        color = NAMES[expected["level"]]
        assert actual["line_id"] == line and actual["risk_level"] == expected["level"]
        assert actual["risk_score"] == rounded and actual["tower_prob_mean"] == pytest.approx(
            expected["mean"]
        )
        assert (actual["exposed_towers"], actual["tower_count"]) == (exposed, total)
        detail = fetch(f"lines/{line}", key)
        check_origin(detail)
        assert detail["risk"] == actual
        assert [
            (t["tower_id"], t["cell_id"], t["probability"], t["exposed"]) for t in detail["towers"]
        ] == towers
        assert f"| {pos} | {line} | {rounded:.4f} | {color} | {exposed} / {total} |" in markdown
        message = (
            "结合起报前一小时实况研判这条线，并解释走廊格点依据。"
            if line == "FDR-05"
            else "这条线风险怎么样？"
        )
        chat = fetch(
            "chat",
            body={
                "message": message,
                "session_id": headers["X-Session-Id"],
                "context": {**key, "line_id": line},
            },
        )
        assert chat["status"] == "answered", chat["answer"]
        check_origin(chat["selection"])
        assert chat["selection"]["line_id"] == line
        assert f"{line} 风险分 {rounded:.4f}，{color}色，暴露 {exposed}/{total} 基" in chat["answer"]
        if line == "FDR-05":
            cells = {t[1] for t in towers}
            prior = [r for r in events if r[1] in cells]
            active = len({r[1] for r in prior})
            assert f"落雷 {len(prior):,} 次，活跃 {active} 格" in chat["answer"]
            assert date + "T11:45:00" in chat["answer"]
            assert f"峰值 {max(values[c] for c in cells):.4%}" in chat["answer"]
            observed = fetch(
                "observations/events",
                {"start": date + "T11:45:00", "end": date + "T12:45:00", "line_id": line, "limit": 500},
            )
            ids = [r["event_id"] for r in observed["items"]]
            while observed["next_offset"] is not None:
                observed = fetch(
                    "observations/events",
                    {
                        "start": date + "T11:45:00",
                        "end": date + "T12:45:00",
                        "line_id": line,
                        "limit": 500,
                        "offset": observed["next_offset"],
                    },
                )
                ids.extend(r["event_id"] for r in observed["items"])
            assert ids == [r[0] for r in prior]


@pytest.mark.parametrize("source", ["fixture", "release"])
def test_reconcile_from_source(source, tmp_path, monkeypatch):
    if source == "fixture":
        folder = make_release(tmp_path / "artifacts")
    else:
        explicit = os.getenv("THUNDER_RECONCILE_RELEASE")
        folder = Path(explicit or os.getenv("LIGHTNING_RELEASE", "202606-v1"))
        if folder.parent == Path("."):
            folder = Path(os.getenv("THUNDER_ARTIFACTS_DIR", "artifacts")) / folder
        if not explicit and not (folder / "manifest.json").is_file():
            pytest.skip("未装载 B 正式发布包")
        assert (folder / "manifest.json").is_file(), "正式发布目录缺少 manifest.json"
        if not explicit and json.loads((folder / "manifest.json").read_text("utf8")).get("synthetic"):
            pytest.skip("合成包不得当作正式预测联调")
    for key, value in {
        "LIGHTNING_RELEASE": folder.resolve(),
        "THUNDER_ARTIFACTS_DIR": folder.resolve().parent,
        "THUNDER_RESULTS_DIR": tmp_path / "output",
        "AGENT_DB_PATH": tmp_path / "isolated.sqlite3",
        "PLANNER": "rule",
        "ALLOW_CSV_FALLBACK": "false",
        "THUNDER_ALLOW_FIXTURE": int(source == "fixture"),
    }.items():
        monkeypatch.setenv(key, str(value))
    with TestClient(create_app()) as client:
        assert client.app.state.queries.mode == source, client.get("/api/health").json()
        for day in (15, 28):
            _check_day(client, folder, day)
