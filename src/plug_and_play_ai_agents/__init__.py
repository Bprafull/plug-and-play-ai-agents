"""Console entry point for the plug-and-play agent control plane.

Usage (from a checkout, after ``uv sync --dev``)::

    uv run plug-and-play-ai-agents serve [--host 127.0.0.1] [--port 8000]
    uv run plug-and-play-ai-agents eval --agent ap_invoice [--live]
    uv run plug-and-play-ai-agents mcp --agent ap_invoice --role ap_clerk
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]


def _ensure_repo_on_path() -> None:
    # The runtime packages (core/, agents/) live at the repository root rather
    # than under src/, so the entry point must run from an editable checkout.
    if not (REPO_ROOT / "core").is_dir():
        raise SystemExit(
            "plug-and-play-ai-agents must be run from a source checkout "
            "(expected core/ next to src/)."
        )
    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="plug-and-play-ai-agents")
    sub = parser.add_subparsers(dest="command", required=True)
    serve = sub.add_parser("serve", help="Run the FastAPI control plane")
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8000)
    sub.add_parser("eval", help="Run an executable evaluation (see core.eval_runner)", add_help=False)
    sub.add_parser("mcp", help="Run an agent pack MCP server (stdio)", add_help=False)
    args, rest = parser.parse_known_args(argv)

    _ensure_repo_on_path()
    if args.command == "serve":
        import uvicorn

        uvicorn.run("core.web:app", host=args.host, port=args.port)
    elif args.command == "eval":
        from core.eval_runner import main as eval_main

        eval_main(rest)
    else:
        from core.mcp_server import main as mcp_main

        mcp_main(rest)


__all__ = ["main"]
