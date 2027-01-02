"""Bind read-only result files to a release. No use of training-machine paths."""

from __future__ import annotations

import math
import re
from copy import deepcopy
from pathlib import Path

from thunder.config import RAW_CSV_FILES
from thunder.data import digest, read_json, require, write_atomic
from thunder.domain import valid
from thunder.exceptions import DataNotReadyError, ThunderError
from thunder.grid_utils import HEAD_COUNTS, check_head
from thunder.risk_rules import verification_metrics

PROJECT = Path(__file__).resolve().parents[3]
_FILES = ("data_quality.json", "metrics.json", "experiments.json", "split.json")
_GATES = (
    "G1_file_integrity",
    "G2_scale_range",
    "G3_reconciliation",
    "G4_split_discipline",
    "G5_reproducibility",
)
_SPLITS = {"train": [0, 1910], "val": [2006, 2339], "test": [2435, 2783]}
_SCORE_KEYS = (
    "product",
    "head",
    "model_version",
    "split",
    "threshold",
    "domain",
    "samples",
    "pr_auc",
    "brier",
    "ece",
    "calibration",
)
_RUN_KEYS = (
    "run_id",
    "product",
    "seed",
    "variant",
    "changed_variable",
    "split_id",
    "train_seconds",
    "inference_ms",
)
_ERRORS = (ValueError, OSError, TypeError, KeyError, IndexError, AttributeError, ThunderError)


def _quality(data, version):
    require(
        data["version"] == version
        and data["dataset_id"] == f"thunder-2km-202606-{version}"
        and data["total_strokes"] == 378741
        and data["in_grid"] == 372914
        and abs(data["missing_weather_fraction"] - (1 - 1968 / 4615)) < 1e-6,
        "质量报告与发布数据不符。",
    )
    require(
        len(data["source_files"]) == 8
        and {x["path"] for x in data["source_files"]} == set(RAW_CSV_FILES)
        and all(
            re.fullmatch("[0-9a-fA-F]{64}", r["sha256"]) and r["size_bytes"] > 0 for r in data["source_files"]
        ),
        "质量报告缺少有效源文件摘要。",
    )
    gates = {row["gate"]: row for row in data["gates"]}
    require(
        len(data["gates"]) == 5
        and set(gates) == set(_GATES)
        and all(r["status"] in ("pass", "fail", "unverified") for r in gates.values()),
        "质量门无效。",
    )
    return {
        **{
            k: data[k]
            for k in (
                "dataset_id",
                "total_strokes",
                "in_grid",
                "missing_weather_fraction",
                "source_files",
                "limitations",
            )
        },
        "gates": [
            {"gate": key[:2], "status": gates[key]["status"], "detail": gates[key]["detail"]}
            for key in _GATES
        ],
    }


def _score(row, product, model, methods, thresholds):
    h, split = row["head"], row["split"]
    check_head(product, h)
    counts = [row[x] for x in ("tp", "fp", "fn", "tn")]
    lo, hi = _SPLITS[split]
    require(
        row["product"] == product
        and row["model_version"] == model
        and row["domain"] == "all_4615"
        and row["threshold"] == thresholds[h]
        and 0 <= thresholds[h] <= 1
        and row["calibration"] == methods[h]
        and all(type(x) is int and x >= 0 for x in counts)
        and row["samples"] == sum(counts) == (hi - lo + 1) * 4615,
        "指标与模型、评测域、头、阈值或切分不匹配。",
    )
    require(
        all(row[k] is None or math.isfinite(row[k]) for k in ("pr_auc", "brier", "ece")), "指标包含非有限值。"
    )
    metrics = verification_metrics(*counts)
    require(all(v is None or row[k] == v for k, v in metrics.items()), "指标与混淆矩阵不一致。")
    return {**{k: row[k] for k in _SCORE_KEYS}, **metrics}


def _metrics(data, split, info, arrays):
    require(
        data["version"] == info["version"]
        and data["domain"] == "all_4615"
        and data["split_ranges"] == split["ranges"]
        and data["split_counts"] == split["counts"],
        "指标版本或切分不匹配。",
    )
    for key, (lo, hi) in _SPLITS.items():
        require(
            split[key] == list(range(lo, hi + 1))
            and split["ranges"][key] == [lo, hi]
            and split["counts"][key] == hi - lo + 1,
            "训练、验证或测试分段与本版不符。",
        )
    result, ids = {}, {}
    for p in HEAD_COUNTS:
        meta = data["official_models"][p]
        require(
            meta["run_id"] == info["model_versions"][p]["run_id"]
            and (meta["model_version"], tuple(meta["calibration_methods"]), meta["thresholds"])
            == arrays.models[p],
            "正式模型、校准方式或阈值不匹配。",
        )
    for row in data["items"]:
        p, s, h = row["product"], row["split"], row["head"]
        require(
            (p, s, h) not in result
            and row["split_id"]
            and ids.setdefault((p, s), row["split_id"]) == row["split_id"],
            "正式指标重复或 split_id 不唯一。",
        )
        result[p, s, h] = _score(row, p, *arrays.models[p])
    require(len(result) == 3 * sum(HEAD_COUNTS.values()), "正式逐头指标缺失。")
    return result, ids


def _experiments(data, info, scores):
    require(data.get("version", info["version"]) == info["version"], "实验版本不匹配。")
    runs, ids, official = [], set(), set()
    for run in data["items"]:
        run_id, p, params = run["run_id"], run["product"], run["params"]
        require(
            run_id not in ids
            and run["metrics"]
            and type(params["parameter_count"]) is int
            and params["parameter_count"] > 0
            and all(math.isfinite(run[k]) for k in ("train_seconds", "inference_ms")),
            "实验记录无效或重复。",
        )
        ids.add(run_id)
        model = run["metrics"][0]["model_version"]
        baseline = info["model_versions"][p]["run_id"] == run_id
        rows, keys = [], set()
        for item in run["metrics"]:
            score = _score(item, p, model, params["calibration_methods"], params["thresholds"])
            key = (p, item["split"], item["head"])
            require(
                item["run_id"] == run_id and key not in keys and item["split"] in ("val", "test"),
                "实验运行标识或切分无效。",
            )
            keys.add(key)
            if baseline:
                require(score == scores[key], "基准实验与正式指标不一致。")
                official.add(p)
            rows.append(score)
        require(len(rows) == 2 * HEAD_COUNTS[p], "实验缺少验证或测试逐头指标。")
        runs.append(dict(**{k: run[k] for k in _RUN_KEYS}, params=params["parameter_count"], metrics=rows))
    require(official == set(HEAD_COUNTS), "实验缺少同版的正式基准运行。")
    return {"items": runs, "limitations": data["limitations"]}


def _adapt(files, info, arrays, strict):
    result = {}
    if "data_quality.json" in files:
        try:
            result["getQuality"] = _quality(files["data_quality.json"], info["version"])
        except _ERRORS:
            if strict:
                raise
    if "metrics.json" in files and "split.json" in files:
        try:
            metrics = _metrics(files["metrics.json"], files["split.json"], info, arrays)
            result["getMetrics"] = metrics
            if "experiments.json" in files:
                result["listExperiments"] = _experiments(files["experiments.json"], info, metrics[0])
        except _ERRORS:
            if strict:
                raise
    return result


def _binding(paths, version):
    return paths.runtime / "audit" / f"{version}.json"


def bind_audit(paths, snapshot, source):
    require(snapshot.mode == "release", "审计绑定只接受正式预测版。")
    source = Path(source).resolve()
    info = read_json(paths.folder(snapshot.version) / "manifest.json")
    try:
        hashes = {k: digest(source / k) for k in _FILES}
        data = {k: read_json(source / k) for k in _FILES}
        _adapt(data, info, snapshot.arrays, True)
        require(all(digest(source / k) == hashes[k] for k in _FILES), "绑定期间结果文件发生变化。")
    except ThunderError:
        raise
    except _ERRORS as exc:
        raise DataNotReadyError("请提供同版质量、指标、实验和切分文件。") from exc
    record = {
        "version": snapshot.version,
        "fingerprint": snapshot.fingerprint,
        "source": str(source),
        "files": hashes,
    }
    if source.is_relative_to(PROJECT):
        record["relative_source"] = source.relative_to(PROJECT).as_posix()
    write_atomic(_binding(paths, snapshot.version), record)


def _read_verified(directory: Path, hashes: dict) -> dict:
    try:
        if not directory.is_dir():
            return {}
    except _ERRORS:
        return {}
    values = {}
    for name in _FILES:
        try:
            item = directory / name
            stamp = hashes[name]
            if item.is_file() and digest(item) == stamp:
                data = read_json(item)
                if digest(item) == stamp:
                    values[name] = data
        except _ERRORS:
            continue
    return values


def load_audit(paths, info, arrays, fp):
    try:
        record = read_json(_binding(paths, info["version"]))
        if record["fingerprint"] != fp or record["version"] != info["version"] or info.get("synthetic"):
            return {}
        hashes = record["files"]
        primary_dir = Path(record["source"])
        primary_values = _read_verified(primary_dir, hashes)
        if len(primary_values) == len(_FILES):
            return _adapt(primary_values, info, arrays, False)
        partial = _adapt(primary_values, info, arrays, False) if primary_values else {}
        if partial:
            return partial

        candidates: list[Path] = []
        rel = record.get("relative_source")
        if isinstance(rel, str) and rel:
            rel_dir = (PROJECT / rel).resolve()
            if rel_dir.is_relative_to(PROJECT):
                candidates.append(rel_dir)
        candidates.extend([paths.audit, paths.audit / "releases" / info["version"]])
        seen: set[Path] = set()
        for candidate_dir in candidates:
            try:
                resolved = candidate_dir.resolve()
            except _ERRORS:
                continue
            if resolved in seen:
                continue
            seen.add(resolved)
            values = _read_verified(resolved, hashes)
            if len(values) == len(_FILES):
                return _adapt(values, info, arrays, False)
        return {}
    except _ERRORS:
        return {}


def query_audit(audit, operation, product=None, head=None, split="test"):
    if product is not None:
        check_head(product, 0 if head is None else head)
    valid(split in _SPLITS, "切分须为 train、val 或 test。")
    if operation not in audit:
        raise DataNotReadyError("缺少可追溯到本版的审计文件，暂不可查询。")
    item = audit[operation]
    if operation == "getMetrics":
        scores, ids = item
        valid(product in HEAD_COUNTS, "请指定预测产品。")
        heads = range(HEAD_COUNTS[product]) if head is None else [head]
        return {"split_id": ids[product, split], "items": [scores[product, split, h].copy() for h in heads]}
    if operation == "listExperiments":
        return deepcopy(
            {
                "items": [r for r in item["items"] if product in (None, r["product"])],
                "limitations": item["limitations"],
            }
        )
    return deepcopy(item)
