"""Tower-weighted ranking and independent retrospective diagnostics."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass

from thunder.config import TIME_ORIGIN
from thunder.domain.forecast import Forecast
from thunder.domain.observations import FRAME, ObservationQuery, span
from thunder.exceptions import DataNotReadyError
from thunder.grid_utils import check_head, forecast_window
from thunder.risk_rules import compute_line_risk_metrics

LEVELS = {"红": "red", "橙": "orange", "黄": "yellow", "蓝": "blue"}


@dataclass(frozen=True)
class Scenario:
    top_k: int | None = None
    exposure: float = 0.35
    history: bool = True
    severity: float = 1.0


BASELINE = Scenario()
SCENARIOS = (
    BASELINE,
    Scenario(top_k=10),
    Scenario(exposure=0.2),
    Scenario(exposure=0.5),
    Scenario(history=False),
    Scenario(severity=0.8),
    Scenario(severity=1.2),
)


def _risk(forecast, line, scenario=BASELINE):
    probs = [float(forecast.prob[t["cell_id"]]) for t in line["towers"]]
    metrics = compute_line_risk_metrics(
        probs,
        voltage_kv=line["voltage_kv"],
        historical_fault_count=line["historical_fault_count"],
        top_k=scenario.top_k,
        expose_threshold=scenario.exposure,
        use_hist_coeff=scenario.history,
        severity_multiplier=scenario.severity,
    )
    exposed = [t["tower_id"] for t, p in zip(line["towers"], probs) if p >= scenario.exposure]
    return {
        "line_id": line["line_id"],
        "risk_score": metrics["risk_score"],
        "risk_level": LEVELS[metrics["risk_level"]],
        "tower_prob_mean": metrics["tower_prob_mean"],
        "tower_count": len(probs),
        "exposed_towers": len(exposed),
        "exposed_tower_ids": exposed,
        "voltage_factor": metrics["voltage_coeff"],
        "history_factor": metrics["hist_coeff"],
        "raw_risk_score": metrics["raw_risk_score"],
    }


def ranking(forecast, atlas, line_id=None, scenario=BASELINE):
    lines = atlas.lines.values() if line_id is None else [atlas.line(line_id)]
    rows = [_risk(forecast, line, scenario) for line in lines]
    rows.sort(key=lambda r: (-r["raw_risk_score"], r["line_id"]))
    counts = Counter(r["risk_level"] for r in rows)
    return dict(**forecast.identity, rank=rows, level_distribution={k: counts[k] for k in LEVELS.values()})


def detail(forecast, atlas, line_id):
    line = atlas.line(line_id)
    risk = _risk(forecast, line)
    towers = []
    for t in line["towers"]:
        p = float(forecast.prob[t["cell_id"]])
        towers.append(
            {"tower_id": t["tower_id"], "cell_id": t["cell_id"], "probability": p, "exposed": p >= 0.35}
        )
    weights = atlas.weights[line_id]
    contributions = [
        {
            "cell_id": c,
            "tower_count": weights[c],
            "probability": float(forecast.prob[c]),
            "contribution": float(forecast.prob[c]) * weights[c] / len(towers),
        }
        for c in sorted(weights)
    ]
    return dict(
        **forecast.identity,
        risk=risk,
        voltage_factor=risk["voltage_factor"],
        history_factor=risk["history_factor"],
        exposure_threshold=0.35,
        corridor_cells=sorted(weights),
        towers=towers,
        raw_risk_score=risk["raw_risk_score"],
        contributions=contributions,
    )


def trend(snapshot, line_id, start, end, product, head):
    line = snapshot.store.atlas.line(line_id)
    check_head(product, head)
    start, end = span(start, end)
    t = TIME_ORIGIN + FRAME * ((start - TIME_ORIGIN) // FRAME)
    items = []
    while t < end:
        window = forecast_window(t, product, head)
        item = {k: window[k] for k in ("frame_id", "frame_time", "valid_start", "valid_end")}
        try:
            forecast = Forecast(snapshot, t, product, head)
            items.append(
                dict(
                    **item, model_version=forecast.key.model_version, risk=_risk(forecast, line), reason=None
                )
            )
        except DataNotReadyError as exc:
            items.append(dict(**item, model_version=None, risk=None, reason=exc.message))
        t += FRAME
    return {"line_id": line_id, "product": product, "head": head, "items": items}


def sensitivity(forecast, store):
    try:
        query = ObservationQuery(*span(forecast.window["valid_start"], forecast.window["valid_end"]))
        cells = {r["cell_id"] for r in query.select(store)}
    except DataNotReadyError:
        cells = None
    items = []
    for cfg in SCENARIOS:
        result = ranking(forecast, store.atlas, scenario=cfg)
        alarm = [r["line_id"] for r in result["rank"] if r["risk_level"] in ("red", "orange")]
        hits = (
            None
            if not alarm or cells is None
            else sum(not cells.isdisjoint(store.atlas.weights[k]) for k in alarm) / len(alarm)
        )
        items.append(
            {
                "aggregation": "top_10" if cfg.top_k else "mean",
                "exposure_threshold": cfg.exposure,
                "history_enabled": cfg.history,
                "severity_multiplier": cfg.severity,
                "red": result["level_distribution"]["red"],
                "orange": result["level_distribution"]["orange"],
                "diagnostic_hit_rate": hits,
                "exposed_towers": sum(r["exposed_towers"] for r in result["rank"]),
            }
        )
    return dict(**forecast.identity, items=items)
