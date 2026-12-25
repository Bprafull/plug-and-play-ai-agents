from __future__ import annotations

import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from core.registry import discover_agents
from core.web import app

ROOT = Path(__file__).resolve().parents[1]
ANALYST = {"Authorization": "Bearer demo-analyst-token"}


@pytest.fixture(autouse=True)
def _demo_mode(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LOCAL_DEMO_MODE", "true")
    monkeypatch.delenv("AGENT_API_TOKENS", raising=False)


def test_auto_discovery_loads_demo_pack() -> None:
    agents = discover_agents(ROOT / "agents")
    assert "demo_sandbox" in agents
    assert agents["demo_sandbox"].config["circuit_breaker"]["max_steps"] == 8
    assert callable(agents["demo_sandbox"].build_graph)


def test_agents_endpoint_lists_pack_roles_and_rbac() -> None:
    with TestClient(app) as client:
        response = client.get("/api/agents")
    assert response.status_code == 200
    payload = response.json()
    assert any(agent["id"] == "demo_sandbox" for agent in payload["agents"])
    assert "analyst" in payload["roles"]
    assert "approve" in payload["rbac_matrix"]["demo_sandbox"]["reviewer"]


def test_prompt_longer_than_1000_characters_is_rejected() -> None:
    with TestClient(app) as client:
        response = client.post(
            "/api/run",
            json={"agent_id": "demo_sandbox", "role": "analyst", "prompt": "x" * 1001},
            headers=ANALYST,
        )
    assert response.status_code == 422


def test_stop_flag_cancels_active_run() -> None:
    with TestClient(app) as client:
        response = client.post(
            "/api/run",
            json={
                "agent_id": "demo_sandbox",
                "role": "analyst",
                "prompt": "Stop this synthetic test run.",
            },
            headers=ANALYST,
        )
        assert response.status_code == 202
        thread_id = response.json()["thread_id"]
        record = app.state.runtime.records[thread_id]
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline and not any(
            event["event"] == "step_started" and event.get("step") == "policy_lookup"
            for event in record.events
        ):
            time.sleep(0.05)
        assert any(
            event["event"] == "step_started" and event.get("step") == "policy_lookup"
            for event in record.events
        ), record.events
        stopped = client.post(f"/api/stop/{thread_id}", headers=ANALYST)
        assert stopped.status_code == 200
        stream = client.get(f"/api/stream/{thread_id}")
    assert stream.status_code == 200
    assert "event: stopped_by_user" in stream.text
    assert "event: stopped" in stream.text
    assert '"step": "hitl_gate"' not in stream.text
