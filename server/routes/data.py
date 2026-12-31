"""Data operations. The route's public ID is also the internal read operation."""

import asyncio
from typing import Annotated

from fastapi import APIRouter, Query, Request

from server import contracts as c
from server.contracts import query as filters
from server.runtime import BoundQueries
from thunder.storage.sqlite import check_version

router = APIRouter(prefix="/api", tags=["数据查询"])


async def read(request: Request, params=None, **path):
    q = BoundQueries(request.app.state, request.state.queries, request.state.request_id)
    values = params.model_dump(exclude_none=True) if params else {}
    check_version(values.pop("expected_version", None), q.version)
    return await asyncio.to_thread(q.call, request.scope["route"].operation_id, **path, **values)


@router.get("/meta", operation_id="getMeta", response_model=c.Meta, response_model_exclude_unset=True)
async def get_meta(request: Request):
    return await read(request)


@router.get("/health", operation_id="getHealth", response_model=c.Health, response_model_exclude_unset=True)
async def get_health(request: Request):
    return await read(request)


@router.get(
    "/availability",
    operation_id="getAvailability",
    response_model=c.Availability,
    response_model_exclude_unset=True,
)
async def get_availability(request: Request, params: Annotated[filters.Availability, Query()]):
    return await read(request, params)


@router.get(
    "/capabilities",
    operation_id="getCapabilities",
    response_model=c.Capabilities,
    response_model_exclude_unset=True,
)
async def get_capabilities(request: Request, params: Annotated[filters.Version, Query()]):
    return await read(request, params)


@router.get(
    "/observations",
    operation_id="getObservations",
    response_model=c.Observations,
    response_model_exclude_unset=True,
)
async def get_observations(request: Request, params: Annotated[filters.Observations, Query()]):
    return await read(request, params)


@router.get(
    "/observations/events",
    operation_id="listEvents",
    response_model=c.EventPage,
    response_model_exclude_unset=True,
)
async def list_events(request: Request, params: Annotated[filters.Events, Query()]):
    return await read(request, params)


@router.get(
    "/observations/events/{event_id}",
    operation_id="getEvent",
    response_model=c.EventDetail,
    response_model_exclude_unset=True,
)
async def get_event(request: Request, event_id: str, params: Annotated[filters.Version, Query()]):
    return await read(request, params, event_id=event_id)


@router.get(
    "/weather", operation_id="getWeather", response_model=c.Weather, response_model_exclude_unset=True
)
async def get_weather(request: Request, params: Annotated[filters.Weather, Query()]):
    return await read(request, params)


@router.get("/frame", operation_id="getFrame", response_model=c.Snapshot, response_model_exclude_unset=True)
async def get_frame(request: Request, params: Annotated[filters.Frame, Query()]):
    return await read(request, params)


@router.get(
    "/forecast", operation_id="getForecast", response_model=c.Forecast, response_model_exclude_unset=True
)
async def get_forecast(request: Request, params: Annotated[filters.Forecast, Query()]):
    return await read(request, params)


@router.get(
    "/forecast/grid",
    operation_id="getGridStats",
    response_model=c.GridStats,
    response_model_exclude_unset=True,
)
async def get_grid_stats(request: Request, params: Annotated[filters.Grid, Query()]):
    return await read(request, params)


@router.get(
    "/forecast/leads", operation_id="getLeads", response_model=c.Leads, response_model_exclude_unset=True
)
async def get_leads(request: Request, params: Annotated[filters.Leads, Query()]):
    return await read(request, params)


@router.get(
    "/forecast/verification",
    operation_id="verifyForecast",
    response_model=c.VerificationResult,
    response_model_exclude_unset=True,
)
async def verify_forecast(request: Request, params: Annotated[filters.Verification, Query()]):
    return await read(request, params)


@router.get("/lines", operation_id="getLines", response_model=c.Lines, response_model_exclude_unset=True)
async def get_lines(request: Request, params: Annotated[filters.Lines, Query()]):
    return await read(request, params)


@router.get(
    "/lines/{line_id}",
    operation_id="getLineDetail",
    response_model=c.LineDetail,
    response_model_exclude_unset=True,
)
async def get_line_detail(request: Request, line_id: str, params: Annotated[filters.Forecast, Query()]):
    return await read(request, params, line_id=line_id)


@router.get(
    "/lines/{line_id}/trend",
    operation_id="getLineTrend",
    response_model=c.LineTrend,
    response_model_exclude_unset=True,
)
async def get_line_trend(request: Request, line_id: str, params: Annotated[filters.Trend, Query()]):
    return await read(request, params, line_id=line_id)


@router.get(
    "/lines/{line_id}/faults",
    operation_id="getLineFaults",
    response_model=c.Faults,
    response_model_exclude_unset=True,
)
async def get_line_faults(request: Request, line_id: str, params: Annotated[filters.Version, Query()]):
    return await read(request, params, line_id=line_id)


@router.get(
    "/lines/analysis/sensitivity",
    operation_id="getSensitivity",
    response_model=c.Sensitivity,
    response_model_exclude_unset=True,
)
async def get_sensitivity(request: Request, params: Annotated[filters.Forecast, Query()]):
    return await read(request, params)


@router.get(
    "/measures", operation_id="findMeasures", response_model=c.Measures, response_model_exclude_unset=True
)
async def find_measures(request: Request, params: Annotated[filters.Measures, Query()]):
    return await read(request, params)


@router.get(
    "/regulations/{reg_id}",
    operation_id="getRegulation",
    response_model=c.Regulation,
    response_model_exclude_unset=True,
)
async def get_regulation(request: Request, reg_id: str, params: Annotated[filters.Version, Query()]):
    return await read(request, params, reg_id=reg_id)


@router.get(
    "/audit/quality", operation_id="getQuality", response_model=c.Quality, response_model_exclude_unset=True
)
async def get_quality(request: Request, params: Annotated[filters.Version, Query()]):
    return await read(request, params)


@router.get(
    "/models/metrics", operation_id="getMetrics", response_model=c.Metrics, response_model_exclude_unset=True
)
async def get_metrics(request: Request, params: Annotated[filters.Metrics, Query()]):
    return await read(request, params)


@router.get(
    "/models/experiments",
    operation_id="listExperiments",
    response_model=c.Experiments,
    response_model_exclude_unset=True,
)
async def list_experiments(request: Request, params: Annotated[filters.Experiments, Query()]):
    return await read(request, params)
