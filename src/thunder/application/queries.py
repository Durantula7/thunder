"""Request-scoped read operations. The gateway pins a Queries reference across a turn."""

from __future__ import annotations

import logging
from copy import deepcopy
from datetime import date
from uuid import uuid4
from weakref import finalize

from thunder.config import TIME_MAX_EXCLUSIVE, TIME_ORIGIN
from thunder.data import read_json, require, signature
from thunder.data.release import (
    Paths,
    ReleaseSnapshot,
    candidate,
    initial_snapshot,
    mark_active,
)
from thunder.domain import lines, measures, observations, valid
from thunder.domain.forecast import Forecast, leads
from thunder.exceptions import DataNotReadyError, ThunderError
from thunder.grid_utils import check_head, day_to_frame_range, forecast_window

LOG = logging.getLogger(__name__)
DIRECTORY = ("getMeta", "getHealth", "getCapabilities", "getAvailability")
OBSERVED = (
    "getObservations",
    "listEvents",
    "getEvent",
    "getWeather",
    "getFrame",
    "getLineTrend",
    "getLineFaults",
    "findMeasures",
    "getRegulation",
)
ISSUED = (
    "getForecast",
    "getGridStats",
    "getLeads",
    "verifyForecast",
    "getLines",
    "getLineDetail",
    "getSensitivity",
)
AUDIT = ("getQuality", "getMetrics", "listExperiments")


class Queries:
    def __init__(self, snapshot: ReleaseSnapshot, paths: Paths):
        self.snapshot, self.paths = snapshot, paths
        # In-flight HTTP and agent requests pin this Queries instance after a hot switch.
        # Neither callback nor arguments may hold a reference to self.
        self._release = finalize(self, snapshot.close)
        self.mode, self.version, self.fingerprint = snapshot.mode, snapshot.version, snapshot.fingerprint
        self.issue = ""
        self._seen = None
        self._path = paths.runtime / "requested_release.json"
        if self._path.is_file():
            try:
                stamp = signature(self._path)
                if read_json(self._path)["fingerprint"] == self.fingerprint:
                    self._seen = stamp
            except (OSError, KeyError, TypeError, ValueError):
                pass  # poll reports malformed requests without blocking startup.
        self.features = list(DIRECTORY)
        if snapshot.store:
            self.features.extend(OBSERVED)
        if snapshot.arrays.days:
            self.features.extend(ISSUED)
        self.features.extend(snapshot.audit)

    @classmethod
    def load(cls):
        try:
            paths = Paths.environment()
        except ThunderError as exc:
            from pathlib import Path

            paths = Paths(Path("artifacts"), "", Path("results/runtime"), Path(), Path(), False, False)
            return cls(ReleaseSnapshot("unavailable", "unavailable", "", issues=(exc.message,)), paths)
        return cls(initial_snapshot(paths), paths)

    def mark_active(self):
        mark_active(self.paths, self.snapshot)

    def poll(self):
        """Poll from a background worker. Gateway owns the atomic publication lock."""
        try:
            stamp = signature(self._path)
        except FileNotFoundError:
            return None
        if self._seen == stamp:
            return None
        self._seen = stamp
        try:
            record = read_json(self._path)
            snapshot = candidate(
                self.paths,
                record["version"],
                record["fingerprint"],
                full=bool(self.snapshot.arrays.days and self.snapshot.arrays.complete_labels),
            )
            if signature(self._path) != stamp:
                snapshot.close()
                return None
            return Queries(snapshot, self.paths)
        except (ThunderError, OSError, KeyError, TypeError, ValueError) as exc:
            self.issue = exc.message if isinstance(exc, ThunderError) else "切换请求无效，原版继续服务。"
            LOG.warning("release_rejected: %s", self.issue)
            return None

    def close(self):
        self._release()

    def _directory(self, name, params):
        data = self.snapshot
        index = data.arrays
        products = [deepcopy(day.metadata) for day in index.days.values() if day.intact()]
        dates = {
            "observation_start": TIME_ORIGIN.isoformat(),
            "observation_end": TIME_MAX_EXCLUSIVE.isoformat(),
        }
        if name == "getMeta":
            return dict(
                shape=[65, 71],
                products=products,
                lines=deepcopy(list(data.store.atlas.lines.values())) if data.store else [],
                planner="unavailable",
                replay_available=bool(data.store),
                contract_version="1.1.0",
                features=self.features.copy(),
                timezone="Asia/Shanghai",
                **dates,
            )
        if name == "getCapabilities":
            return dict(
                registered_products=sorted({p["product"] for p in products}),
                supported=(["入格实况、小时气象、线路台账、措施索引"] if data.store else [])
                + (["已发布预报头、格点概率、线路风险与排行"] if products else []),
                unsupported=["24 小时逐小时预报问答", "巡检排班", "带电作业判断", "单塔定位", "跳闸概率"],
                max_observation_hours=24,
                planner="unavailable",
                **dates,
            )
        if name == "getAvailability":
            day = params["date"]
            product, head = params.get("product"), params.get("head")
            valid((product is None) == (head is None), "产品和预报头须成对指定。")
            if product is not None:
                check_head(product, head)
            try:
                frames = list(range(*day_to_frame_range(day)))
                day_value = date.fromisoformat(day)
            except (ValueError, ThunderError) as exc:
                raise ThunderError(
                    "日期应在 2026 年 6 月内。", code="INVALID_INPUT", status_code=422
                ) from exc
            products = [p for p in products if p["date"] == day and product in (None, p["product"])]
            issued = {i for p in products for i in p["frame_ids"]}
            verified = set()
            for p in products:
                entry = index.days[p["product"], day]
                if entry.intact(True):
                    verified.update(p["frame_ids"][i] for i in entry.valid_rows)
            available = frames if data.store and data.store.covered(day_value) else []
            return {
                "date": day,
                "observation_frames": available,
                "products": products,
                "verified_frames": sorted(verified),
                "missing_frames": sorted(set(frames) - issued),
            }
        components = []

        def component(key, ok, detail, missing="missing"):
            components.append({"name": key, "status": "ready" if ok else missing, "detail": detail})

        missing = data.store.missing_partitions if data.store else []
        source = {"fixture": "合成测试数据", "csv": "独立实况版", "release": "正式实况"}.get(
            data.mode, "实况不可用"
        )
        component(
            "observations",
            bool(data.store) and not missing,
            source if not missing else "缺少可信实况分区 " + "、".join(missing),
            "degraded" if missing else "missing",
        )
        good_predictions = bool(products) and len(products) == len(index.days)
        component(
            "predictions",
            good_predictions,
            "按产品与起报帧查询" if good_predictions else "部分或全部预测不可用",
            "degraded" if products else "missing",
        )
        missing_labels = [
            f"{product}/{day}"
            for (product, day), entry in index.days.items()
            if len(entry.valid_rows) != len(entry.metadata["frame_ids"]) or not entry.intact(True)
        ]
        labels = good_predictions and not missing_labels
        detail = "按起报帧核验" if labels else "无可核验预测"
        if missing_labels:
            detail = f"{len(missing_labels)} 个产品日的标签缺失或无效，部分或全部帧不可校验（{'、'.join(missing_labels[:3])}）"
        component(
            "labels",
            labels,
            detail,
            "degraded" if products else "missing",
        )
        for key in AUDIT:
            component(key, key in data.audit, "同版审计已绑定" if key in data.audit else "未绑定可信同版结果")
        for issue in (*data.issues, self.issue):
            if issue:
                component("release", False, issue, "degraded")
        status = (
            "ready"
            if all(c["status"] == "ready" for c in components)
            else "degraded"
            if data.store
            else "unavailable"
        )
        return {
            "status": status,
            "components": components,
            "features": self.features.copy(),
            "contract_version": "1.1.0",
        }

    def call(self, operation_id: str, **params) -> dict:
        request = {"version": self.version, "request_id": params.pop("request_id", None) or uuid4().hex}
        values = {k: v for k, v in params.items() if v is not None}
        if operation_id in DIRECTORY:
            result = self._directory(operation_id, values)
        elif operation_id in AUDIT:
            from thunder.data.audit import query_audit

            result = query_audit(self.snapshot.audit, operation_id, **values)
        else:
            if not self.snapshot.store:
                raise DataNotReadyError("未加载可信实况或正式版，请检查发布包和数据目录。")
            result = self._business(operation_id, values, request)
        return {**request, **result}

    def _business(self, op, args, request):
        store = self.snapshot.store
        atlas = store.atlas
        if op == "getObservations":
            return observations.observations(store, **args)
        if op == "listEvents":
            return observations.events(store, **args)
        if op == "getEvent":
            event = store.event(args["event_id"])
            return {"event": event.copy(), "line_ids": list(atlas.line_ids.get(event["cell_id"], []))}
        if op == "getWeather":
            return observations.weather(store, **args)
        if op == "getLineFaults":
            lid = atlas.line(args["line_id"])["line_id"]
            return {"line_id": lid, "items": deepcopy(atlas.faults.get(lid, []))}
        if op == "findMeasures":
            return measures.search(atlas, **args)
        if op == "getRegulation":
            return measures.regulation(atlas, **args)
        if op == "getLineTrend":
            return lines.trend(self.snapshot, **args)
        if op == "getLeads":
            return leads(self.snapshot, **args)
        if op == "getFrame":
            return self._frame(request, **args)
        require(op in ISSUED, "查询操作未注册。")
        time, product, head = (args.pop(k) for k in ("time", "product", "head"))
        check_head(product, head)
        atlas.scope(args.get("line_id"), args.get("cell_id"))
        issued = Forecast(self.snapshot, time, product, head)
        if op == "getForecast":
            return issued.as_dict()
        if op == "getGridStats":
            return issued.grid(atlas, **args)
        if op == "verifyForecast":
            return issued.verify(**args)
        if op == "getLines":
            return lines.ranking(issued, atlas, **args)
        if op == "getLineDetail":
            return lines.detail(issued, atlas, **args)
        return lines.sensitivity(issued, store)

    def _frame(self, request, time, product, head, points=0):
        window = forecast_window(time, product, head)
        t = TIME_ORIGIN + window["frame_id"] * observations.FRAME
        store = self.snapshot.store
        obs = observations.observations(store, t, t + observations.FRAME, points=points)
        kpi = {
            "total_strokes": obs["total_strokes"],
            "active_cells": obs["active_cells"],
            "prob_max": None,
            "hot_cells": None,
            "red_lines": None,
            "orange_lines": None,
            "exposed_towers": None,
        }
        warnings = []
        forecast = ranking = None
        try:
            issued = Forecast(self.snapshot, time, product, head)
            forecast = {**request, **issued.as_dict()}
            ranking = {**request, **lines.ranking(issued, store.atlas)}
            if forecast.get("verification_reason"):
                warnings.append(forecast["verification_reason"])
            levels = ranking["level_distribution"]
            kpi.update(
                prob_max=forecast["prob_max"],
                hot_cells=forecast["hot_cells"],
                red_lines=levels["red"],
                orange_lines=levels["orange"],
                exposed_towers=sum(r["exposed_towers"] for r in ranking["rank"]),
            )
        except DataNotReadyError as exc:
            warnings.append(exc.message)
        return {
            "frame_time": window["frame_time"],
            "frame_id": window["frame_id"],
            "product": product,
            "head": head,
            "observations": {**request, **obs},
            "forecast": forecast,
            "lines": ranking,
            "kpi": kpi,
            "warnings": warnings,
        }
