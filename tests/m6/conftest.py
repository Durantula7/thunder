from __future__ import annotations

import asyncio
import time
from uuid import uuid4

import pytest

from tests.server.fixtures import make_release
from thunder.agent.graph import LightningAgent
from thunder.application.queries import Queries


@pytest.fixture(scope="module")
def q(tmp_path_factory):
    root = tmp_path_factory.mktemp("synthetic-m6")
    version = make_release(root)
    with pytest.MonkeyPatch.context() as patch:
        for name, value in (
            ("LIGHTNING_RELEASE", version),
            ("THUNDER_ARTIFACTS_DIR", root),
            ("THUNDER_RESULTS_DIR", root / "results"),
            ("THUNDER_ALLOW_FIXTURE", "1"),
        ):
            patch.setenv(name, str(value))
        queries = Queries.load()
        assert queries.mode == "fixture"
        try:
            yield queries
        finally:
            queries.close()


@pytest.fixture(scope="module")
def agent():
    return LightningAgent("rule")


@pytest.fixture
def ask(agent, q):
    def turn(
        text,
        *,
        previous=None,
        context=None,
        service=q,
        engine=agent,
        deadline=10,
        limit=6,
    ):
        return asyncio.run(
            engine.chat(
                service,
                text,
                context,
                previous or {},
                uuid4().hex,
                time.monotonic() + deadline,
                max_iterations=limit,
            )
        )

    return turn
