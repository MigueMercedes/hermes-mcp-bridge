from __future__ import annotations

from contextlib import contextmanager

import pytest
from fakes import PUBLIC, FakeGateway, Session, make_settings
from starlette.testclient import TestClient

from hermes_mcp_bridge import server


@pytest.fixture
def hermes():
    fake = FakeGateway()
    yield fake
    fake.close()


@pytest.fixture
def open_bridge(tmp_path, monkeypatch, hermes):
    """`with open_bridge(**settings) as s`: the full app on a temp folder, wired to the fake gateway."""
    monkeypatch.setenv("BRIDGE_STATE_DIR", str(tmp_path / "state"))

    @contextmanager
    def start(connector=None, runner=None, **overrides):
        settings = make_settings(tmp_path, **overrides)
        app = server.build_app(settings, connector=connector or hermes.connector, **({"runner": runner} if runner else {}))
        with TestClient(app, base_url=PUBLIC, follow_redirects=False) as client:
            yield Session(settings, client, hermes)
            if hermes.gate is not None:
                hermes.gate.set()
            app.service.pool.shutdown(wait=True)
    return start


@pytest.fixture
def s(open_bridge):
    with open_bridge() as session:
        yield session


@pytest.fixture
def slow(open_bridge):
    """An answer slower than 50 ms comes back as a job id."""
    with open_bridge(sync_wait_s=0.05) as session:
        yield session
