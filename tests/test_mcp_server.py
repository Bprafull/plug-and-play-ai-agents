from __future__ import annotations

import asyncio
import sys
from types import SimpleNamespace

import pytest

import core.mcp_server as mcp_server

_CALLS: list[tuple[int, int]] = []


def add_numbers(left: int, right: int, idempotency_key: str | None = None) -> int:
    _CALLS.append((left, right))
    return left + right


def requires_approval(amount: float) -> str:
    _CALLS.append((int(amount), 0))
    return "executed"


def build_graph() -> None:
    return None


def _fake_pack() -> SimpleNamespace:
    module = sys.modules[__name__]
    return SimpleNamespace(
        agent_id="test_pack",
        config={
            "tools": {
                "add_numbers": {
                    "handler": "add_numbers",
                    "description": "Add two values.",
                    "allowed_roles": ["analyst"],
                },
                "approve_transfer": {
                    "handler": "requires_approval",
                    "description": "Transfer an amount.",
                    "allowed_roles": ["analyst"],
                    "requires_approval": True,
                },
            },
            "rbac": {
                "analyst": {
                    "allowed_tools": ["add_numbers", "approve_transfer"]
                }
            },
        },
        build_graph=module.build_graph,
    )


def test_build_mcp_server_registers_pack_tools_and_allows_role(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pack = _fake_pack()
    monkeypatch.setattr(mcp_server, "discover_agents", lambda _path: {"test_pack": pack})
    _CALLS.clear()

    server = mcp_server.build_mcp_server("test_pack", "analyst")
    tools = asyncio.run(server.list_tools())
    result = asyncio.run(server.call_tool("add_numbers", {"left": 2, "right": 3}))
    asyncio.run(
        server.call_tool(
            "add_numbers",
            {"left": 1, "right": 1, "idempotency_key": "request-1"},
        )
    )

    assert {tool.name for tool in tools} == {"add_numbers", "approve_transfer"}
    assert result.is_error is False
    with pytest.raises(Exception):
        asyncio.run(
            server.call_tool(
                "add_numbers",
                {"left": 1, "right": 1, "idempotency_key": "request-1"},
            )
        )
    assert _CALLS == [(2, 3), (1, 1)]


@pytest.mark.parametrize(
    ("role", "tool_name", "arguments"),
    [
        ("viewer", "add_numbers", {"left": 1, "right": 2}),
        ("analyst", "approve_transfer", {"amount": 10.0}),
    ],
)
def test_mcp_tool_guard_blocks_unauthorized_or_unapproved_calls(
    monkeypatch: pytest.MonkeyPatch,
    role: str,
    tool_name: str,
    arguments: dict[str, int | float],
) -> None:
    pack = _fake_pack()
    monkeypatch.setattr(mcp_server, "discover_agents", lambda _path: {"test_pack": pack})
    _CALLS.clear()
    server = mcp_server.build_mcp_server("test_pack", role)

    with pytest.raises(Exception):
        asyncio.run(server.call_tool(tool_name, arguments))

    assert _CALLS == []
