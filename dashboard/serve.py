"""A-only local preview. B training and C server are not required."""
import os
import sys
from pathlib import Path
from functools import lru_cache
import uvicorn
from fastapi import FastAPI, Query
from fastapi.staticfiles import StaticFiles

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from realtime.replay_gateway import router
from build_dashboard_data import local_snapshot

app=FastAPI(title="雷电态势 · A 本地实况与 SSE 预览")
app.state.release_version="csv-local"
app.include_router(router)
cached=lru_cache(2)(local_snapshot)


@app.get("/api/meta")
def meta():
    return {**cached("2026-06-15")["meta"],"replay_available":True,"features":["previewDay","replay","getReplayStatus"]}


@app.get("/preview/day")
def day(date: str=Query(pattern=r"^2026-06-(0[1-9]|[12]\d|30)$")):
    return cached(date)


class DashboardFiles(StaticFiles):
    async def get_response(self, path, scope):
        response = await super().get_response(path, scope)
        # Always check the entry and build version, including requests to "/".
        if path in (".", "", "index.html") or Path(path).name == "version.json":
            response.headers["Cache-Control"] = "no-store"
        else:
            response.headers["Cache-Control"] = "no-cache"
        return response


app.mount("/", DashboardFiles(directory=HERE, html=True), name="dashboard")

if __name__=="__main__":
    uvicorn.run(app,host="127.0.0.1",port=int(os.getenv("APP_PORT", "8070")))
