"""Release acceptance, degraded components and exact historical audit binding."""

from __future__ import annotations

import gc
import importlib
import json
import shutil
import weakref
from contextlib import closing
from pathlib import Path
from types import SimpleNamespace

import duckdb
import numpy as np
import pytest

from server import contracts
from server.release import main as release_cli
from tests.server.fixtures import make_release
from thunder.application.queries import Queries
from thunder.data import read_json, write_atomic
from thunder.data.audit import bind_audit, load_audit
from thunder.data.release import Paths, ReleaseSnapshot, candidate
from thunder.exceptions import ThunderError

KEY = {"time": "2026-06-15T12:52:00", "product": "near", "head": 1}


@pytest.fixture
def folder(tmp_path, monkeypatch):
    path = make_release(tmp_path / "artifacts")
    for key, value in {
        "LIGHTNING_RELEASE": path,
        "THUNDER_ARTIFACTS_DIR": path.parent,
        "THUNDER_RESULTS_DIR": tmp_path / "results",
        "THUNDER_ALLOW_FIXTURE": "1",
        "ALLOW_CSV_FALLBACK": "false",
    }.items():
        monkeypatch.setenv(key, str(value))
    return path


def test_activation_and_pinned_snapshot(folder):
    make_release(folder.parent, "test-v2")
    with closing(Queries.load()) as first:
        first.mark_active()
        assert release_cli(["activate", "--version", "../test-v1"]) == 1
        assert release_cli(["activate", "--version", "test-v2"]) == 0
        assert release_cli(["status"]) == 1
        with closing(first.poll()) as second:
            second.mark_active()
            assert first.call("getFrame", **KEY)["lines"]["version"] == "test-v1"
            assert second.call("getFrame", **KEY)["lines"]["version"] == "test-v2"
            assert second.poll() is None
            assert release_cli(["status"]) == 0
        with closing(Queries.load()) as after_restart:
            assert after_restart.version == "test-v2"
            assert release_cli(["activate", "--version", "test-v1"]) == 0
            with closing(after_restart.poll()) as old:
                assert old.version == "test-v1"


def test_retired_snapshot_closes_when_last_request_finishes(folder):
    make_release(folder.parent, "test-v2")
    first = Queries.load()
    first.mark_active()
    pinned = first
    retired = weakref.ref(first)
    arrays, store = first.snapshot.arrays, first.snapshot.store
    assert release_cli(["activate", "--version", "test-v2"]) == 0
    with closing(first.poll()) as current:
        current.mark_active()
        del first
        assert pinned.call("getFrame", **KEY)["version"] == "test-v1"
        del pinned
        gc.collect()
        assert retired() is None and not arrays.days and not arrays.rows
        with pytest.raises(duckdb.Error):
            store.db.execute("SELECT 1")
        assert current.call("getFrame", **KEY)["version"] == "test-v2"
    current.close()  # Manual shutdown and the finalizer are idempotent.


def test_failed_hot_switch_does_not_replace_active(folder):
    target = make_release(folder.parent, "test-v2")
    with closing(Queries.load()) as q:
        q.mark_active()
        assert release_cli(["activate", "--version", "test-v2"]) == 0
        (target / "predictions" / "near" / "2026-06-15.npy").unlink()
        assert q.poll() is None and q.issue
        assert q.call("getFrame", **KEY)["version"] == "test-v1"
        assert release_cli(["activate", "--version", "test-v2"]) == 1
    item = folder / "manifest.json"
    write_atomic(item, {**read_json(item), "new": 1})
    with closing(Queries.load()) as q:
        assert q.mode == "unavailable"
        assert q.call("getHealth")["status"] == "unavailable"
        assert not q.call("getMeta")["products"]


def test_labels_availability_and_partial_observation(folder):
    (folder / "labels" / "near" / "2026-06-15.npy").unlink()
    with closing(Queries.load()) as q:
        assert q.mode == "fixture"
        assert q.call("getForecast", **KEY)["verification"] is None
        assert q.call("verifyForecast", **KEY)["reason"]
        availability = q.call("getAvailability", date="2026-06-15", product="near", head=1)
        assert not availability["verified_frames"] and len(availability["observation_frames"]) == 96
        assert q.call("getFrame", **KEY)["lines"]["rank"]
        missing = dict(KEY, time="2026-06-30T23:45:00")
        assert q.call("getFrame", **missing)["forecast"] is None
        with pytest.raises(ThunderError) as e:
            q.call("getForecast", **missing)
        assert e.value.status_code == 503
        trend = q.call(
            "getLineTrend",
            start="2026-06-15T23:45:00",
            end="2026-06-16T00:15:00",
            product="near",
            head=1,
            line_id="FDR-05",
        )
        assert trend["items"][0]["risk"] and trend["items"][1]["risk"] is None
        assert trend["items"][1]["reason"]
        path = folder / "events" / "date=2026-06-15" / "part-000.parquet"
        path.touch()
        with pytest.raises(ThunderError) as e:
            q.call("getFrame", **KEY)
        assert e.value.status_code == 503
        assert all(r["diagnostic_hit_rate"] is None for r in q.call("getSensitivity", **KEY)["items"])


def test_operational_commands_never_promote_fixture(folder, monkeypatch):
    path = Paths.environment()
    script = importlib.import_module("scripts.04_line_risk")
    cmds = ["--time", KEY["time"]]
    assert release_cli(["check", "--require-predictions"]) == 1
    assert script.main(cmds) == 1
    assert script.main([*cmds, "--smoke"]) == 0
    assert not (path.runtime.parent / "line_risk_sensitivity.md").exists()
    (output,) = list((path.runtime / "smoke").glob("*/line_risk_sensitivity.md"))
    assert "合成测试数据" in output.read_text("utf8")
    monkeypatch.delenv("THUNDER_ALLOW_FIXTURE")
    assert release_cli(["check"]) == 1


def test_preflight_reports_partial_labels_and_missing_package(folder, monkeypatch, capsys):
    (folder / "labels" / "near" / "2026-06-15.npy").unlink()
    check = ["check", "--require-predictions"]
    assert release_cli(check) == 1  # Synthetic forecasts are never production-ready.
    report = json.loads(capsys.readouterr().out)
    rows = {c["name"]: c for c in report["components"]}
    assert rows["predictions"]["status"] == "ready" and not report["predictions_ready"]
    assert rows["labels"]["status"] == "degraded" and not report["verification_ready"]
    assert "near/2026-06-15" in rows["labels"]["detail"]
    assert release_cli(["activate", "--version", folder.name]) == 1
    assert "标签缺失或非法" in capsys.readouterr().out
    monkeypatch.setenv("LIGHTNING_RELEASE", "missing-release")
    assert release_cli(check) == 1
    report = json.loads(capsys.readouterr().out)
    assert report["source"] == "unavailable" and not report["predictions_ready"]
    assert any("无可用发布清单" in c["detail"] for c in report["components"])


def test_bad_manifest_frames_thresholds_probabilities(folder):
    path = folder / "manifest.json"
    original = read_json(path)
    for invalid in [
        {"date": "2026-06-14"},
        {"frame_ids": [1395, 1395]},
        {"thresholds": [0.5]},
        {"thresholds": [0.5, float("nan")]},
        {"calibration": "per_head:platt"},
    ]:
        patched = {
            **original,
            "products": [{**original["products"][0], **invalid}, *original["products"][1:]],
        }
        path.write_text(json.dumps(patched), encoding="utf8")
        with pytest.raises(ThunderError):
            candidate(Paths.environment(), folder.name)
    for item in original["products"]:
        if item["product"] == "near":
            item["calibration"] = "per_head:platt,isotonic"
    write_atomic(path, original)
    with closing(Queries.load()) as q:
        assert q.call("getForecast", **KEY)["calibration"] == "isotonic"
        assert q.call("getForecast", **dict(KEY, head=0))["calibration"] == "platt"
    file = folder / "predictions" / "near" / "2026-06-15.npy"
    data = np.load(file)
    data[37, 0, 0, 0] = np.nan
    np.save(file, data)
    with closing(Queries.load()) as q:
        assert q.mode == "unavailable"
        assert any("越界" in c["detail"] for c in q.call("getHealth")["components"])


def test_actual_b_json_audit_projection_and_rejection(tmp_path, monkeypatch):
    # Reconstruct only the B manifest model index from the handoff. No prediction is manufactured.
    results = Path(__file__).resolve().parents[2] / "results"
    info = read_json(results / "publish_info.json")
    version = info["version"]
    meta = {
        p: {k: r[k] for k in ("run_id", "model_version", "thresholds", "calibration_methods")}
        for p, r in info["official_meta"].items()
    }
    manifest = {"model_versions": meta, "version": version}
    arrays = SimpleNamespace(
        models={
            p: (m["model_version"], tuple(m["calibration_methods"]), m["thresholds"]) for p, m in meta.items()
        },
        days={},
        rows={},
    )
    monkeypatch.setenv("THUNDER_RESULTS_DIR", str(tmp_path / "output"))
    monkeypatch.setenv("THUNDER_ARTIFACTS_DIR", str(tmp_path / "artifacts"))
    monkeypatch.setenv("LIGHTNING_RELEASE", version)
    paths = Paths.environment()
    write_atomic(paths.folder(version) / "manifest.json", manifest)
    source = tmp_path / "audit"
    source.mkdir()
    for file in ("data_quality.json", "metrics.json", "experiments.json", "split.json"):
        shutil.copyfile(results / file, source / file)
    fp = "test-manifest-id"
    snapshot = ReleaseSnapshot("release", version, fp, arrays=arrays)
    bind_audit(paths, snapshot, source)
    assert not load_audit(paths, manifest, arrays, fp + "stale")
    audit = load_audit(paths, manifest, arrays, fp)
    assert set(audit) == {"getMetrics", "getQuality", "listExperiments"}
    q = Queries(ReleaseSnapshot("release", version, fp, arrays=arrays, audit=audit), paths)
    quality = q.call("getQuality")
    contracts.Quality.model_validate(quality)
    assert [g["gate"] for g in quality["gates"]] == ["G1", "G2", "G3", "G4", "G5"]
    scores = [
        contracts.Metrics.model_validate(q.call("getMetrics", product=product, split=split))
        for product in ("near", "h1x24", "h3x8")
        for split in ("train", "val", "test")
    ]
    assert sum(len(s.items) for s in scores) == 102
    # Undefined ratios must be null; do not depend on a specific all-empty head (v1/v2 differ).
    root_metrics = read_json(results / "metrics.json")
    zero = next(
        (it for it in root_metrics["items"] if it["tp"] + it["fp"] == 0 and it["tp"] + it["fn"] > 0),
        None,
    )
    if zero is not None:
        (item,) = q.call("getMetrics", product=zero["product"], head=zero["head"], split=zero["split"])["items"]
        assert item["split"] == zero["split"] and item["far"] is None and item["precision"] is None
        assert item["pod"] == item["csi"] == 0
    assert len(q.call("getMetrics", product="near", split="train")["items"]) == 2
    experiments = q.call("listExperiments")
    contracts.Experiments.model_validate(experiments)
    assert len(experiments["items"]) == 16 and all(isinstance(r["params"], int) for r in experiments["items"])
    assert len(q.call("listExperiments", product="near")["items"]) == 12
    file = source / "experiments.json"
    trial = read_json(file)
    trial["items"][0]["metrics"][0]["model_version"] = "other-release"
    write_atomic(file, trial)
    assert set(load_audit(paths, manifest, arrays, fp)) == {"getQuality", "getMetrics"}
    with pytest.raises(ThunderError):
        bind_audit(paths, snapshot, source)
    file = source / "metrics.json"
    write_atomic(file, dict(read_json(file), version="old"))
    with pytest.raises(ThunderError):
        bind_audit(paths, snapshot, source)
    assert set(load_audit(paths, manifest, arrays, fp)) == {"getQuality"}
