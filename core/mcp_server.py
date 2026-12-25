from __future__ import annotations

import argparse
import asyncio
import inspect
import sys
from collections.abc import Mapping
from functools import wraps
from pathlib import Path
from typing import Any, Callable

try:
    from mcp.server.fastmcp import FastMCP
except ModuleNotFoundError as exc:
    if exc.name != "mcp.server.fastmcp":
        raise
    from mcp.server.mcpserver import MCPServer as FastMCP

from core.guardrails import check_tool_call
from core.registry import AgentPack, discover_agents

ROOT = Path(__file__).resolve().parents[1]


def build_mcp_server(agent_name: str, default_role: str = "analyst") -> FastMCP:
    """Create an MCP server exposing the selected pack's declared tools."""
    packs = discover_agents(ROOT / "agents")
    try:
        pack = packs[agent_name]
    except KeyError as exc:
        raise ValueError(f"Unknown agent pack '{agent_name}'") from exc

    server = FastMCP(
        name=pack.agent_id,
        instructions=str(pack.config.get("description", "")),
    )
    executed_keys: set[str] = set()
    in_flight_keys: set[str] = set()
    idempotency_lock = asyncio.Lock()
    blocked = set(pack.config.get("mcp_blocked_tools", []) or [])
    for tool_name, declaration in _declared_tools(pack.config):
        if tool_name in blocked:
            raise ValueError(
                f"Tool '{tool_name}' is listed in mcp_blocked_tools and must not "
                "be exposed over MCP"
            )
        handler = _resolve_handler(pack, tool_name, declaration)
        description = str(declaration.get("description", ""))

        @wraps(handler)
        async def guarded_tool(
            *args: Any,
            _handler: Callable[..., Any] = handler,
            _tool_name: str = tool_name,
            **kwargs: Any,
        ) -> Any:
            if args:
                arguments = inspect.signature(_handler).bind(*args, **kwargs).arguments
            else:
                arguments = kwargs

            idempotency_key = arguments.get("idempotency_key")
            async with idempotency_lock:
                decision = check_tool_call(
                    role=default_role,
                    tool_name=_tool_name,
                    args=dict(arguments),
                    config=pack.config,
                    executed_keys=executed_keys | in_flight_keys,
                )
                if not decision.allowed:
                    raise PermissionError(
                        decision.blocked_reason
                        or "Tool call was rejected by guardrails"
                    )
                if decision.requires_approval:
                    raise PermissionError(
                        f"Tool '{_tool_name}' requires human approval before execution"
                    )
                if isinstance(idempotency_key, str):
                    in_flight_keys.add(idempotency_key)

            try:
                result = _handler(*args, **kwargs)
                if inspect.isawaitable(result):
                    result = await result
            except BaseException:
                if isinstance(idempotency_key, str):
                    async with idempotency_lock:
                        in_flight_keys.discard(idempotency_key)
                raise

            if isinstance(idempotency_key, str):
                async with idempotency_lock:
                    in_flight_keys.discard(idempotency_key)
                    executed_keys.add(idempotency_key)
            return result

        server.tool(
            name=tool_name,
            description=description,
        )(guarded_tool)
    return server


def _declared_tools(
    config: Mapping[str, Any],
) -> list[tuple[str, Mapping[str, Any]]]:
    declarations = config.get("tools", [])
    entries: list[tuple[str, Mapping[str, Any]]] = []
    if isinstance(declarations, Mapping):
        for name, value in declarations.items():
            if isinstance(value, str):
                value = {"handler": value}
            if not isinstance(value, Mapping):
                raise TypeError(f"Tool declaration '{name}' must be a mapping")
            entries.append((str(name), value))
    elif isinstance(declarations, list):
        for value in declarations:
            if not isinstance(value, Mapping) or not value.get("name"):
                raise TypeError("Each tool list declaration must include a name")
            entries.append((str(value["name"]), value))
    elif declarations:
        raise TypeError("The 'tools' configuration must be a mapping or list")

    names = [name for name, _ in entries]
    if len(names) != len(set(names)):
        raise ValueError("Tool declarations must use unique names")
    return entries


def _resolve_handler(
    pack: AgentPack,
    tool_name: str,
    declaration: Mapping[str, Any],
) -> Callable[..., Any]:
    handler_ref = declaration.get("handler", declaration.get("callable"))
    if callable(handler_ref):
        return handler_ref
    if not isinstance(handler_ref, str) or not handler_ref.strip():
        raise ValueError(
            f"Tool '{tool_name}' in agent '{pack.agent_id}' must declare a handler"
        )

    module = sys.modules.get(pack.build_graph.__module__)
    if module is None:
        raise ImportError(
            f"Graph module for agent '{pack.agent_id}' is not loaded"
        )
    handler: Any = module
    for attribute in handler_ref.split("."):
        handler = getattr(handler, attribute, None)
        if handler is None:
            break
    if not callable(handler):
        raise ValueError(
            f"Handler '{handler_ref}' for tool '{tool_name}' is not callable"
        )
    return handler


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Run an agent pack MCP server")
    parser.add_argument("--agent", required=True, help="Discovered agent pack ID")
    parser.add_argument("--role", default="analyst", help="Role used for tool checks")
    args = parser.parse_args(argv)
    server = build_mcp_server(args.agent, args.role)
    server.run(transport="stdio")


if __name__ == "__main__":
    main()
