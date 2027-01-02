"""Unit and reconciliation tests for scripts/04_line_risk.py dual M4 reports."""

from __future__ import annotations

import importlib
import json
from contextlib import closing
from pathlib import Path

import pytest

from tests.server.fixtures import make_release
from thunder.application.queries import Queries

script = importlib.import_module("scripts.04_line_risk")

FORBIDDEN_OVERCLAIMS = (
    "将遭雷击",
    "必遭雷击",
    "遭到雷击",
    "单塔落雷定位",
    "单塔定位",
    "跳闸概率为",
    "必将跳闸",
    "将会跳闸",
    "可安排带电作业",
    "M006",
)

LEVEL_NAMES = {"red": "红", "orange": "橙", "yellow": "黄", "blue": "蓝"}


def _setup_env(monkeypatch: pytest.MonkeyPatch, release_dir: Path, results_dir: Path, *, allow_fixture: bool) -> None:
    for key, value in {
        "LIGHTNING_RELEASE": release_dir,
        "THUNDER_ARTIFACTS_DIR": release_dir.parent,
        "THUNDER_RESULTS_DIR": results_dir,
        "THUNDER_ALLOW_FIXTURE": "1" if allow_fixture else "0",
        "ALLOW_CSV_FALLBACK": "false",
    }.items():
        monkeypatch.setenv(key, str(value))


def _assert_compliance_and_boundaries(text: str) -> None:
    assert "某地区电网 10 kV 线路脱敏样本（2026）" in text
    assert "线路走廊风险排序较高，建议优先巡检 / 值守" in text
    # Three mandatory business boundaries + exposed_towers scale-only notice:
    assert "2 km" in text and "无法定位单基杆塔雷击位置" in text
    assert "不等于线路跳闸概率" in text
    assert "静态台账经验加权" in text
    assert "仅用于巡检人力" in text
    for bad in FORBIDDEN_OVERCLAIMS:
        assert bad not in text, f"Forbidden phrase {bad!r} found in generated M4 report"


def test_m4_line_risk_script(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    release_dir = make_release(tmp_path / "artifacts", version="test-m4-v1")
    results_dir = tmp_path / "results"
    results_dir.mkdir(parents=True)
    formal_sens = results_dir / "line_risk_sensitivity.md"
    formal_brief = results_dir / "line_risk_brief.md"
    formal_sens.write_text("existing-formal-sensitivity", encoding="utf-8")
    formal_brief.write_text("existing-formal-brief", encoding="utf-8")

    _setup_env(monkeypatch, release_dir, results_dir, allow_fixture=True)

    # Without --smoke, synthetic fixture must never overwrite formal results/ files.
    assert script.main(["--time", "2026-06-15T12:52:00", "--product", "near", "--head", "1"]) == 1
    assert formal_sens.read_text(encoding="utf-8") == "existing-formal-sensitivity"
    assert formal_brief.read_text(encoding="utf-8") == "existing-formal-brief"

    # With --smoke, both files are atomically generated inside one isolated smoke/<uuid>/ dir.
    assert (
        script.main(["--time", "2026-06-15T12:52:00", "--product", "near", "--head", "1", "--smoke"]) == 0
    )
    assert formal_sens.read_text(encoding="utf-8") == "existing-formal-sensitivity"
    assert formal_brief.read_text(encoding="utf-8") == "existing-formal-brief"

    smoke_dirs = list((results_dir / "runtime" / "smoke").iterdir())
    assert len(smoke_dirs) == 1
    smoke_dir = smoke_dirs[0]
    sens_path = smoke_dir / "line_risk_sensitivity.md"
    brief_path = smoke_dir / "line_risk_brief.md"
    assert sens_path.is_file() and brief_path.is_file()
    assert not list(smoke_dir.glob(".*.tmp"))

    sens_md = sens_path.read_text(encoding="utf-8")
    brief_md = brief_path.read_text(encoding="utf-8")

    for doc in (sens_md, brief_md):
        assert "合成测试数据" in doc
        assert "教学演示帧（train 段）" in doc
        assert "独立测试段（test 段）" in doc
        _assert_compliance_and_boundaries(doc)

    # Cross-check generated numbers directly against Queries snapshot.
    with closing(Queries.load()) as q:
        primary = {"time": "2026-06-15T12:52:00", "product": "near", "head": 1}
        forecast = q.call("getForecast", **primary)
        lines = q.call("getLines", **primary)
        sens = q.call("getSensitivity", **primary)
        obs_all = q.call("getObservations", start="2026-06-15T11:45:00", end="2026-06-15T12:45:00")
        obs_fdr05 = q.call(
            "getObservations", start="2026-06-15T11:45:00", end="2026-06-15T12:45:00", line_id="FDR-05"
        )
        detail_top1 = q.call(
            "getLineDetail",
            time=forecast["frame_time"],
            product="near",
            head=1,
            line_id=lines["rank"][0]["line_id"],
        )
        cmp_lines = q.call("getLines", time="2026-06-28T12:45:00", product="near", head=1)
        red_measures = q.call("findMeasures", risk_level="red", top_k=5)["items"]

    assert forecast["frame_time"] in sens_md and forecast["frame_time"] in brief_md
    assert str(forecast["frame_id"]) in sens_md and str(forecast["frame_id"]) in brief_md
    assert forecast["model_version"] in sens_md and forecast["model_version"] in brief_md

    # Full 10-line baseline ranking matches Queries in sensitivity report.
    for idx, row in enumerate(lines["rank"], 1):
        expected_prefix = (
            f"| {idx} | {row['line_id']} | {row['risk_score']:.4f} | {LEVEL_NAMES[row['risk_level']]} | "
            f"{row['exposed_towers']} / {row['tower_count']} | {row['tower_prob_mean']:.6f} |"
        )
        assert expected_prefix in sens_md

    # 7 sensitivity scenarios match Queries.
    for item in sens["items"]:
        rate_str = "不可计算" if item["diagnostic_hit_rate"] is None else f"{item['diagnostic_hit_rate']:.2%}"
        assert f"| {item['red']} | {item['orange']} | {item['red'] + item['orange']} | {item['exposed_towers']} | {rate_str} |" in sens_md

    # Brief situation summary, pre-1h observations, corridor detail, measures & test-split comparison match Queries.
    total_exposed = sum(r["exposed_towers"] for r in lines["rank"])
    total_towers = sum(r["tower_count"] for r in lines["rank"])
    assert f"`{total_exposed} / {total_towers}` 基" in brief_md
    assert f"`{obs_all['total_strokes']:,}` 次" in brief_md
    assert f"`FDR-05` {obs_fdr05['total_strokes']:,} 次 / {obs_fdr05['active_cells']} 格" in brief_md

    top_cell = sorted(
        detail_top1["contributions"],
        key=lambda c: (-c["contribution"], -c["probability"], c["cell_id"]),
    )[0]
    assert f"格 {top_cell['cell_id']}" in brief_md
    assert f"p={top_cell['probability']:.4f}" in brief_md

    assert all(m["measure_id"] != "M006" for m in red_measures)
    assert f"`{red_measures[0]['measure_id']}`" in brief_md
    assert "Q/GDW 10813-2023" in brief_md

    cmp_dist = cmp_lines["level_distribution"]
    cmp_dist_str = "、".join(f"{LEVEL_NAMES[k]} {cmp_dist[k]} 条" for k in LEVEL_NAMES)
    assert cmp_dist_str in brief_md
    assert cmp_dist_str in sens_md


def test_m4_compare_flags_and_missing_test_split_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    release_dir = make_release(tmp_path / "artifacts", version="test-m4-compare")
    results_dir = tmp_path / "results"
    _setup_env(monkeypatch, release_dir, results_dir, allow_fixture=True)

    # 1) --no-compare explicitly disables test-split comparison query.
    assert (
        script.main(
            [
                "--time",
                "2026-06-15T12:45:00",
                "--product",
                "near",
                "--head",
                "1",
                "--no-compare",
                "--smoke",
            ]
        )
        == 0
    )
    smoke_dirs = sorted((results_dir / "runtime" / "smoke").iterdir(), key=lambda p: p.stat().st_mtime)
    brief_no_cmp = (smoke_dirs[-1] / "line_risk_brief.md").read_text(encoding="utf-8")
    assert "--no-compare" in brief_no_cmp
    assert "2026-06-28T12:45:00" not in brief_no_cmp

    # 2) Custom --compare-time on another test-split frame works cleanly.
    assert (
        script.main(
            [
                "--time",
                "2026-06-15T12:45:00",
                "--product",
                "near",
                "--head",
                "1",
                "--compare-time",
                "2026-06-28T15:00:00",
                "--smoke",
            ]
        )
        == 0
    )
    brief_custom_cmp = (
        max((results_dir / "runtime" / "smoke").iterdir(), key=lambda p: p.stat().st_mtime)
        / "line_risk_brief.md"
    ).read_text(encoding="utf-8")
    assert "2026-06-28T15:00:00" in brief_custom_cmp
    assert "2652" in brief_custom_cmp
    assert "独立测试段（test 段）" in brief_custom_cmp

    # 3) Graceful fallback when dataset does NOT include 2026-06-28 predictions.
    manifest_path = release_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["products"] = [p for p in manifest["products"] if p["date"] != "2026-06-28"]
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    for sub in ("predictions", "labels"):
        for prod in ("near", "h1x24", "h3x8"):
            (release_dir / sub / prod / "2026-06-28.npy").unlink()

    assert (
        script.main(
            [
                "--time",
                "2026-06-15T12:45:00",
                "--product",
                "near",
                "--head",
                "1",
                "--smoke",
            ]
        )
        == 0
    )
    latest_smoke = max((results_dir / "runtime" / "smoke").iterdir(), key=lambda p: p.stat().st_mtime)
    sens_missing_cmp = (latest_smoke / "line_risk_sensitivity.md").read_text(encoding="utf-8")
    brief_missing_cmp = (latest_smoke / "line_risk_brief.md").read_text(encoding="utf-8")
    assert "未包含对照帧 2026-06-28T12:45:00" in sens_missing_cmp
    assert "未包含对照帧 2026-06-28T12:45:00" in brief_missing_cmp
    _assert_compliance_and_boundaries(sens_missing_cmp)
    _assert_compliance_and_boundaries(brief_missing_cmp)


def test_m4_formal_vs_smoke_isolation_and_invalid_input_safety(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    release_dir = make_release(tmp_path / "artifacts", version="release-sim-v1")
    results_dir = tmp_path / "results"
    _setup_env(monkeypatch, release_dir, results_dir, allow_fixture=True)

    real_load = Queries.load

    def load_as_formal_release() -> Queries:
        loaded = real_load()
        loaded.mode = "release"
        return loaded

    monkeypatch.setattr(Queries, "load", load_as_formal_release)

    # Formal run writes both files atomically under results_dir.
    assert script.main(["--time", "2026-06-15T12:45:00", "--product", "near", "--head", "1"]) == 0
    sens_path = results_dir / "line_risk_sensitivity.md"
    brief_path = results_dir / "line_risk_brief.md"
    assert sens_path.is_file() and brief_path.is_file()
    assert not list(results_dir.glob(".*.tmp"))

    formal_sens_text = sens_path.read_text(encoding="utf-8")
    formal_brief_text = brief_path.read_text(encoding="utf-8")
    assert "正式发布的校准后、未平滑概率" in formal_sens_text
    assert "正式发布包校准后、未平滑 2 km 格点概率" in formal_brief_text
    _assert_compliance_and_boundaries(formal_sens_text)
    _assert_compliance_and_boundaries(formal_brief_text)

    # --smoke run even on a release never overwrites formal results/ files.
    assert (
        script.main(
            ["--time", "2026-06-28T12:45:00", "--product", "near", "--head", "0", "--smoke"]
        )
        == 0
    )
    assert sens_path.read_text(encoding="utf-8") == formal_sens_text
    assert brief_path.read_text(encoding="utf-8") == formal_brief_text
    (smoke_dir,) = list((results_dir / "runtime" / "smoke").iterdir())
    assert (smoke_dir / "line_risk_sensitivity.md").is_file()
    assert (smoke_dir / "line_risk_brief.md").is_file()

    # Invalid input fails cleanly without leaving temp files or mutating existing formal reports.
    assert script.main(["--time", "not-a-timestamp", "--product", "near", "--head", "1"]) == 1
    assert sens_path.read_text(encoding="utf-8") == formal_sens_text
    assert brief_path.read_text(encoding="utf-8") == formal_brief_text
    assert not list(results_dir.glob(".*.tmp"))


def test_m4_real_202606_v2_release_reconciliation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo_root = Path(__file__).resolve().parents[2]
    v2_dir = repo_root / "artifacts" / "202606-v2"
    if not (v2_dir / "manifest.json").is_file():
        pytest.skip("未装载本地 artifacts/202606-v2 正式发布包")

    out_dir = tmp_path / "results_v2"
    _setup_env(monkeypatch, v2_dir, out_dir, allow_fixture=False)
    assert script.main(["--time", "2026-06-15T12:45:00", "--product", "near", "--head", "1"]) == 0

    sens_text = (out_dir / "line_risk_sensitivity.md").read_text(encoding="utf-8")
    brief_text = (out_dir / "line_risk_brief.md").read_text(encoding="utf-8")
    for doc in (sens_text, brief_text):
        assert "202606-v2" in doc
        assert "near-baseline-seed42-swin_m" in doc
        assert "教学演示帧（train 段）" in doc
        assert "独立测试段（test 段）" in doc
        _assert_compliance_and_boundaries(doc)

    assert "红 3 条、橙 0 条、黄 6 条、蓝 1 条" in brief_text
    assert "`322 / 2272` 基" in brief_text
    assert "`3,101` 次" in brief_text
    assert "红 1 条、橙 1 条、黄 6 条、蓝 2 条" in brief_text
    assert "DL/T 620-1997" in brief_text and "Q/GDW 10813-2023" in brief_text

