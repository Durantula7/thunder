"""Cross-check released numbers independently, using synthetic arrays unless real data is present."""

from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing

import numpy as np
import pytest

from tests.server.fixtures import make_release
from thunder.application.queries import Queries
from thunder.exceptions import ThunderError
from thunder.grid_utils import forecast_window
from thunder.risk_rules import compute_line_risk_metrics, verification_metrics

KEY = {"time": "2026-06-15T12:52:00", "product": "near", "head": 1}
HOUR = {"start": "2026-06-15T11:45:00", "end": "2026-06-15T12:45:00"}


@pytest.fixture
def folder(tmp_path, monkeypatch):
    root = make_release(tmp_path)
    for key, value in {
        "THUNDER_ALLOW_FIXTURE": "1",
        "THUNDER_ARTIFACTS_DIR": tmp_path,
        "THUNDER_RESULTS_DIR": tmp_path / "results",
        "LIGHTNING_RELEASE": root,
        "ALLOW_CSV_FALLBACK": "false",
    }.items():
        monkeypatch.setenv(key, str(value))
    return root


@pytest.fixture
def q(folder):
    with closing(Queries.load()) as queries:
        assert queries.mode == "fixture", queries.call("getHealth")
        yield queries


def test_time_and_original_score():
    assert forecast_window("2026-06-15T04:52:00Z", "near", 1) == {
        "frame_id": 1395,
        "frame_time": "2026-06-15T12:45:00",
        "requested_time": "2026-06-15T12:52:00",
        "product": "near",
        "head": 1,
        "valid_start": "2026-06-15T12:45:00",
        "valid_end": "2026-06-15T15:45:00",
    }
    assert forecast_window(KEY["time"], "h1x24", 23)["valid_start"] == "2026-06-16T11:45:00"
    assert forecast_window(KEY["time"], "h3x8", 7)["valid_end"] == "2026-06-16T12:45:00"
    for score, level in (
        (0.19996, "蓝"),
        (0.2, "黄"),
        (0.34996, "黄"),
        (0.35, "橙"),
        (0.49996, "橙"),
        (0.5, "红"),
    ):
        metrics = compute_line_risk_metrics(np.array([score] * 2))
        assert metrics["raw_risk_score"] == score
        assert metrics["risk_score"] == round(score, 4)
        assert metrics["risk_level"] == level
    assert compute_line_risk_metrics([1], historical_fault_count=5)["risk_score"] == 1.2
    assert verification_metrics(0, 0, 0, 4615)["csi"] is None


def test_issued_scope_and_projection(q):
    frame = q.call("getFrame", **KEY, request_id="test", points=0)
    assert frame["frame_id"] == 1395
    assert frame["observations"]["points"] == [] and frame["kpi"]["total_strokes"] == 1
    for name in ("observations", "forecast", "lines"):
        assert frame[name]["version"] == q.version and frame[name]["request_id"] == "test"
    forecast = frame["forecast"]
    assert len(forecast["prob"]) == 4615 and forecast["threshold"] == 0.101
    assert frame["kpi"]["hot_cells"] == sum(v >= 0.101 for v in forecast["prob"])
    trial = q.call("verifyForecast", **KEY, threshold=0)
    assert trial["mode"] == "trial" and trial["alarm_count"] == 4615 and trial["official_threshold"] == 0.101
    assert q.call("verifyForecast", **KEY)["mode"] == "official"
    assert q.call("getFrame", **KEY, request_id="test") == frame
    empty = q.call("getGridStats", **KEY, line_id="FDR-05", cell_id=0)
    assert empty["cell_count"] == 0 and empty["prob_max"] is None and not empty["top_cells"]
    stats = q.call("getGridStats", **KEY, top_n=100, threshold=0)
    assert stats["cells_ge_threshold"] == 4615
    assert [x["cell_id"] for x in stats["top_cells"]] == sorted(
        range(4615), key=lambda c: (-forecast["prob"][c], c)
    )[:100]
    assert q.call("getGridStats", **KEY, line_id="FDR-05")["cell_count"] == 6
    for product, n in [("near", 2), ("h1x24", 24), ("h3x8", 8)]:
        rows = q.call("getLeads", time=KEY["time"], product=product)["items"]
        assert [r["head"] for r in rows] == list(range(n))


def test_weighted_lines_and_sensitivity(q):
    filtered = q.call("getLines", **KEY, line_id="FDR-05")
    assert len(filtered["rank"]) == sum(filtered["level_distribution"].values()) == 1
    assert filtered["rank"][0]["tower_count"] == 295 and filtered["rank"][0]["history_factor"] == 1.08
    scenarios = q.call("getSensitivity", **KEY)["items"]
    assert len(scenarios) == 7
    baseline = scenarios[0]
    assert baseline["diagnostic_hit_rate"] == pytest.approx(1 / (baseline["red"] + baseline["orange"]))
    assert scenarios[1]["exposed_towers"] == baseline["exposed_towers"]
    assert scenarios[2]["exposed_towers"] > baseline["exposed_towers"] > scenarios[3]["exposed_towers"]


def test_published_float32_is_promoted_before_comparing(folder):
    file = folder / "predictions" / "near" / "2026-06-15.npy"
    data = np.load(file)
    data[51, 1, :, :] = np.float32(0.35)
    data[51, 1, 0, 0] = np.float32(0.049916)
    data[51, 1, 0, 1] = np.nextafter(np.float32(0.049916), np.float32(1))
    # Two rounded ties and one exact tie. Order must use the original score, then line ID.
    data[51, 1, 30, 6:12] = 0.49996
    data[51, 1, 30, 12:18] = 0.49997
    data[51, 1, 30, 18:24] = 0.49997
    np.save(file, data)
    with closing(Queries.load()) as q:
        r = q.call("getGridStats", **KEY, threshold=0.049916)
        assert r["cells_ge_threshold"] == 4614
        r = q.call("getLines", **KEY)["rank"]
        assert [x["line_id"] for x in r[:3]] == ["FDR-02", "FDR-03", "FDR-01"]
        assert all(x["risk_score"] == 0.5 and x["risk_level"] == "orange" for x in r[:3])
        assert next(x for x in r if x["line_id"] == "FDR-05")["exposed_towers"] == 0


def test_time_filters_exact_and_stable(q):
    start = "2026-06-15T12:00:00.010"
    end = "2026-06-15T12:00:00.011"
    args = {"start": start, "end": end}
    period = q.call("getObservations", **args, points=1, line_id="FDR-05")
    assert (period["total_strokes"], period["positive"], period["negative"], period["zero"]) == (9, 6, 2, 1)
    ids = [r["event_id"] for r in period["points"]]
    assert [int(k.split(":")[-1]) for k in ids] == list(range(170, 179))
    detail = q.call("getEvent", event_id=ids[0])
    assert detail["line_ids"] == ["FDR-05"] and detail["event"]["time"] == start
    result = q.call("getObservations", **args, min_abs_ka=2, max_abs_ka=2)
    assert result["total_strokes"] == 2
    assert q.call("getObservations", **args, polarity="negative")["total_strokes"] == 2
    empty = q.call("getObservations", start=end, end="2026-06-15T12:44:59.999")
    assert len(empty["frames"]) == 3 and empty["max_abs_ka"] is None and empty["total_strokes"] == 0
    assert (
        len(q.call("getObservations", start="2026-06-30T23:45:00", end="2026-07-01T00:00:00")["frames"]) == 1
    )
    with ThreadPoolExecutor(4) as pool:
        pages = list(pool.map(lambda i: q.call("listEvents", **args, offset=i, limit=2), range(0, 9, 2)))
    assert [row["event_id"] for page in pages for row in page["items"]] == ids
    assert pages[-1]["next_offset"] is None
    assert q.call("getObservations", **HOUR)["total_strokes"] == 10
    for extra in ({"points": 1}, {"max_abs_ka": -1}, {"cell_id": 4615}, {"min_abs_ka": float("inf")}):
        with pytest.raises(ThunderError) as e:
            q.call("getObservations", **HOUR, **extra)
        assert e.value.status_code == 422


def test_weather_faults_measures(q):
    weather = q.call("getWeather", start="2026-06-15T11:00", end="2026-06-15T13:00", cell_id=2160)
    a, b = weather["items"]
    assert len(a["missing_fields"]) == 5 and a["temp"] is None
    assert b["missing_fields"] == ["temp", "ws"] and b["precip"] == 0
    a, b = q.call("getLineFaults", line_id="FDR-05")["items"]
    assert a["affected_users"] is None and a["outage_duration_min"] == 23.4
    assert b["fault_time"].startswith("2025") and b["affected_users"] == 0
    measures = q.call("findMeasures", line_id="FDR-05", top_k=18)["items"]
    assert len(measures) == 17 and all(r["measure_id"] != "M006" for r in measures)
    assert measures[0]["reg_ids"] == ["R004"]
    assert q.call("findMeasures", query=" ｍ ００４ ")["items"] == measures[:1]
    assert not q.call("findMeasures", query="未命中")["items"]
    assert q.call("getRegulation", reg_id="R004")["code"] == "Q/GDW 10813-2023"
    with pytest.raises(ThunderError):
        q.call("getRegulation", reg_id="R000")


@pytest.mark.skipif(not os.getenv("THUNDER_RAW_DATA_DIR"), reason="课程原始 CSV 未指定")
def test_course_csv_integration(monkeypatch, tmp_path):
    monkeypatch.setenv("THUNDER_ARTIFACTS_DIR", str(tmp_path / "artifacts"))
    monkeypatch.setenv("THUNDER_RESULTS_DIR", str(tmp_path / "results"))
    monkeypatch.setenv("LIGHTNING_RELEASE", "not-published")
    monkeypatch.setenv("ALLOW_CSV_FALLBACK", "true")
    with closing(Queries.load()) as q:
        assert q.mode == "csv" and q.version.startswith("csv-")
        base = q.call("getObservations", **HOUR)
        line = q.call("getObservations", **HOUR, line_id="FDR-05")
        assert (base["total_strokes"], base["active_cells"]) == (3101, 815)
        assert (
            line["total_strokes"],
            line["active_cells"],
            line["positive"],
            line["negative"],
            line["max_abs_ka"],
        ) == (13, 6, 1, 12, 10.6)
        wrong = q.call("getObservations", start="2026-06-15T11:52", end=KEY["time"], line_id="FDR-05")
        assert wrong["total_strokes"] == 13 and wrong["active_cells"] == 5
        ids = []
        for i in range(0, 12, 2):
            part = q.call("listEvents", **HOUR, line_id="FDR-05", polarity="negative", offset=i, limit=2)
            ids.extend(r["event_id"] for r in part["items"])
        assert len(set(ids)) == 12 and part["next_offset"] is None
        frame = q.call("getFrame", **KEY)
        assert frame["kpi"]["total_strokes"] == 2319 and frame["forecast"] is None and frame["lines"] is None
        assert q.call("getMeta")["products"] == []
        assert q.call("findMeasures", risk_level="yellow")["items"][-1]["measure_id"] == "M012"
        with pytest.raises(ThunderError) as e:
            q.call("getForecast", **KEY)
        assert e.value.status_code == 503
