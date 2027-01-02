"""Publish only fully validated, independent snapshots. Never merge raw and issued sources."""

from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from zipfile import BadZipFile

import duckdb

from thunder.config import RAW_CSV_FILES
from thunder.data import (
    digest,
    fingerprint,
    read_json,
    require,
    signature,
    write_atomic,
)
from thunder.data.arrays import ArrayIndex
from thunder.data.observations import ObservationStore
from thunder.exceptions import ThunderError

PROJECT = Path(__file__).resolve().parents[3]
_BAD_DATA = (
    TypeError,
    ValueError,
    AttributeError,
    OSError,
    EOFError,
    KeyError,
    IndexError,
    OverflowError,
    duckdb.Error,
    BadZipFile,
)


def _option(key, default=False):
    return os.getenv(key, str(default)).lower() in ("1", "true", "yes", "on")


@dataclass(frozen=True)
class Paths:
    root: Path
    version: str
    runtime: Path
    audit: Path
    raw: Path
    allow_csv: bool
    allow_fixture: bool

    @classmethod
    def environment(cls):
        root = Path(os.getenv("THUNDER_ARTIFACTS_DIR", "artifacts")).resolve()
        selected = Path(os.getenv("LIGHTNING_RELEASE", str(root / "202606-v2")))
        if "THUNDER_ARTIFACTS_DIR" not in os.environ and selected.parent != Path("."):
            root = selected.resolve().parent
        if selected.parent != Path(".") and selected.resolve().parent != root:
            raise ThunderError("发布路径不属于已配置的发布根。", code="INVALID_RELEASE", status_code=503)
        runtime = Path(os.getenv("THUNDER_RESULTS_DIR", "results")).resolve() / "runtime"
        return cls(
            root,
            selected.name,
            runtime,
            Path(os.getenv("THUNDER_AUDIT_DIR", PROJECT / "results")).resolve(),
            Path(os.getenv("THUNDER_RAW_DATA_DIR", "data/raw")).resolve(),
            _option("ALLOW_CSV_FALLBACK", True),
            _option("THUNDER_ALLOW_FIXTURE"),
        )

    def folder(self, version: str):
        require(
            isinstance(version, str) and re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9._-]{0,95}", version),
            "版本目录名称无效。",
        )
        folder = (self.root / version).resolve()
        require(folder.parent == self.root and folder.name == version, "禁止访问挂载目录以外的版本。")
        return folder


@dataclass(frozen=True)
class ReleaseSnapshot:
    mode: str
    version: str
    fingerprint: str
    store: ObservationStore | None = None
    arrays: ArrayIndex = field(default_factory=ArrayIndex)
    audit: dict[str, Any] = field(default_factory=dict)
    issues: tuple[str, ...] = ()

    def close(self):
        if self.store:
            self.store.close()
        if hasattr(self.arrays, "close"):
            self.arrays.close()
        else:
            self.arrays.days.clear()
            self.arrays.rows.clear()


def raw_snapshot(paths, issues):
    baseline = read_json(paths.audit / "data_quality.json")["source_files"]
    require(
        len(baseline) == 8 and {x["path"] for x in baseline} == set(RAW_CSV_FILES),
        "缺少八个源文件的校验基准。",
    )
    stamps = {}
    for row in baseline:
        path = paths.raw / row["path"]
        require(path.is_file(), f"{row['path']} 缺失。")
        stamps[path] = signature(path)
        require(
            stamps[path][0] == row["size_bytes"] and digest(path) == row["sha256"],
            f"{row['path']} 不存在或与实况校验基准不一致。",
        )
    stamp = fingerprint(sorted(baseline, key=lambda r: r["path"]))
    store = ObservationStore(paths.raw, paths.runtime, csv=True, fixture=False)
    if any(signature(path) != stamp for path, stamp in stamps.items()):
        store.close()
        require(False, "实况数据在加载时发生变化。")
    return ReleaseSnapshot("csv", "csv-" + stamp[:12], stamp, store, issues=tuple(issues))


def candidate(paths: Paths, version: str, expected=None, *, full=False):
    from thunder.data.audit import load_audit

    root = paths.folder(version)
    manifest = root / "manifest.json"
    require(manifest.is_file(), f"{version} 无可用发布清单。")
    try:
        info = read_json(manifest)
        fixture = info.get("synthetic") is True
        require(
            not fixture or (paths.allow_fixture and version not in ("202606-v1", "202606-v2")),
            "仅在显式测试环境接收合成包。",
        )
        require(
            info["schema"] == "v1"
            and info["version"] == version
            and info["shape"] == [65, 71]
            and info.get("timezone", "Asia/Shanghai") == "Asia/Shanghai",
            "发布版本、格式、时区或格网形状不符。",
        )
        files = [manifest]
        for folder in ("events", "tables", "predictions", "labels"):
            files.extend(
                sorted((root / folder).rglob("*.parquet" if folder in ("events", "tables") else "*.npy"))
            )
        require(all(p.resolve().is_relative_to(root) for p in files), "发布文件超出候选目录。")
        stamps = {p: signature(p) for p in files}
        fp = fingerprint({p.relative_to(root).as_posix(): digest(p) for p in files})
        require(expected is None or fp == expected, "发布指纹已变化，请核实版本。")
        known = paths.runtime / "versions" / f"{version}.json"
        require(not known.is_file() or read_json(known)["fingerprint"] == fp, "拒绝同一版号的不同发布内容。")
        arrays = ArrayIndex(root, info, fixture)
        try:
            require(not full or arrays.complete_labels, "标签缺失或非法，保留当前版本。")
            audit = load_audit(paths, info, arrays, fp)
            store = ObservationStore(root, paths.runtime, csv=False, fixture=fixture)
        except Exception:
            arrays.close()
            raise
        if any(signature(p) != stamps[p] for p in files):
            store.close()
            arrays.close()
            require(False, "候选发布在校验时发生变化。")
        return ReleaseSnapshot("fixture" if fixture else "release", version, fp, store, arrays, audit)
    except ThunderError:
        raise
    except _BAD_DATA as exc:
        raise ThunderError(
            "发布包读取失败，请核对清单、日数组及 Parquet 数据。", code="INVALID_RELEASE", status_code=503
        ) from exc


def initial_snapshot(paths):
    failures = []
    active = paths.runtime / "active_release.json"
    if active.is_file():
        try:
            record = read_json(active)
            if record["mode"] in ("release", "fixture"):
                return candidate(paths, record["version"], record["fingerprint"])
        except (KeyError, ValueError, OSError, TypeError, ThunderError):
            failures.append("无法恢复上次生效版本。")
    try:
        return candidate(paths, paths.version)
    except ThunderError as exc:
        failures.append(exc.message)
    if paths.allow_csv:
        try:
            return raw_snapshot(paths, failures)
        except ThunderError as exc:
            failures.append(exc.message)
        except _BAD_DATA:
            failures.append("实况文件、表结构或校验基准不可用。")
    return ReleaseSnapshot("unavailable", "unavailable", "", issues=tuple(failures))


def mark_active(paths, snapshot):
    if snapshot.mode == "unavailable":
        return
    record = {"version": snapshot.version, "fingerprint": snapshot.fingerprint, "mode": snapshot.mode}
    if snapshot.mode in ("release", "fixture"):
        path = paths.runtime / "versions" / f"{snapshot.version}.json"
        require(
            not path.exists() or read_json(path)["fingerprint"] == snapshot.fingerprint, "拒绝覆盖已有版号。"
        )
        write_atomic(path, record)
    write_atomic(paths.runtime / "active_release.json", record)
