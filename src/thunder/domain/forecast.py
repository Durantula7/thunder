"""The issued values are immutable. A trial threshold is a query-local option."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from thunder.data.arrays import ProductDay
from thunder.domain import checked_int, checked_number
from thunder.grid_utils import HEAD_COUNTS, forecast_window
from thunder.risk_rules import verification_metrics


@dataclass(frozen=True)
class ForecastKey:
    version: str
    model_version: str
    frame_id: int
    product: str
    head: int


class Forecast:
    def __init__(self, snapshot, time, product, head):
        self.window = forecast_window(time, product, head)
        self.day: ProductDay
        self.day, self.row = snapshot.arrays.lookup(product, self.window["frame_id"])
        self.key = ForecastKey(
            snapshot.version, self.day.metadata["model_version"], self.window["frame_id"], product, head
        )
        self.identity = {
            "frame_id": self.key.frame_id,
            "frame_time": self.window["frame_time"],
            "product": product,
            "head": head,
            "model_version": self.key.model_version,
        }
        self.prob = self.day.predictions[self.row, head].reshape(-1).astype(np.float64)
        self.threshold = self.day.metadata["thresholds"][head]

    def verify(self, threshold=None):
        value = self.threshold if threshold is None else checked_number("threshold", threshold, 0, 1)
        alarms = self.prob >= value
        result = None
        if self.row in self.day.valid_rows and self.day.intact(True):
            labels = self.day.labels[self.row, self.key.head].reshape(-1).astype(bool)
            tp, fp, fn, tn = (
                int(np.count_nonzero(x))
                for x in (alarms & labels, alarms & ~labels, ~alarms & labels, ~alarms & ~labels)
            )
            result = dict(
                **verification_metrics(tp, fp, fn, tn),
                label_source=f"labels/{self.key.product}/{self.day.metadata['date']}.npy",
            )
        return dict(
            **self.identity,
            mode="official" if threshold is None else "trial",
            threshold=value,
            official_threshold=self.threshold,
            alarm_count=int(alarms.sum()),
            verification=result,
            reason="对应标签缺失或无效，暂不可校验。" if result is None else None,
        )

    def as_dict(self):
        check = self.verify()
        out = dict(
            **self.window,
            model_version=self.key.model_version,
            prob=self.prob.tolist(),
            prob_max=float(self.prob.max()),
            prob_mean=float(self.prob.mean()),
            threshold=self.threshold,
            hot_cells=check["alarm_count"],
            verification=check["verification"],
            calibration=self.day.methods[self.key.head],
        )
        if check["reason"]:
            out["verification_reason"] = check["reason"]
        return out

    def grid(self, atlas, line_id=None, cell_id=None, threshold=None, top_n=10):
        checked_int("top_n", top_n, 1, 100)
        value = self.threshold if threshold is None else checked_number("threshold", threshold, 0, 1)
        scope = atlas.scope(line_id, cell_id)
        cells = np.arange(4615) if scope is None else np.asarray(sorted(scope), dtype=int)
        values = self.prob[cells]
        top = np.argsort(-values, kind="stable")[:top_n]
        return dict(
            **self.identity,
            cell_count=len(cells),
            prob_mean=float(values.mean()) if len(values) else None,
            prob_max=float(values.max()) if len(values) else None,
            threshold=value,
            cells_ge_threshold=int((values >= value).sum()),
            cells_ge_expose=int((values >= 0.35).sum()),
            top_cells=[{"cell_id": int(cells[i]), "probability": float(values[i])} for i in top],
        )


def leads(snapshot, time, product, line_id=None, cell_id=None):
    items = []
    for head in range(HEAD_COUNTS.get(product, 1)):
        forecast = Forecast(snapshot, time, product, head)
        grid = forecast.grid(snapshot.store.atlas, line_id=line_id, cell_id=cell_id, top_n=1)
        items.append(
            {
                "head": head,
                "threshold": forecast.threshold,
                "prob_mean": grid["prob_mean"],
                "prob_max": grid["prob_max"],
                "valid_start": forecast.window["valid_start"],
                "valid_end": forecast.window["valid_end"],
            }
        )
    return {
        "frame_id": forecast.key.frame_id,
        "frame_time": forecast.window["frame_time"],
        "product": product,
        "model_version": forecast.key.model_version,
        "items": items,
    }
