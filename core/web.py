from __future__ import annotations

import asyncio
import json
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel, Field
from starlette.middleware.base import BaseHTTPMiddleware

from core.auth import Identity, authenticate, warn_if_demo_mode
from core.registry import discover_agents
from core.runtime import AgentRuntime

ROOT = Path(__file__).resolve().parents[1]
TRACES_DIR = ROOT / "traces"
ALLOWED_ORIGINS = ["http://localhost:8000", "https://bprafull.github.io"]
RATE_LIMIT_REQUESTS = 60
RATE_LIMIT_WINDOW_S = 60


class RunRequest(BaseModel):
    agent_id: str = "demo_sandbox"
    # Optional: must be one of the roles assigned to the caller's token server-side.
    role: str | None = None
    prompt: str = Field(min_length=1, max_length=1000)


class ApprovalRequest(BaseModel):
    approved: bool
    rejection_reason: str | None = Field(default=None, max_length=1000)
    # SHA-256 of the exact staged payout shown in the paused_hitl event.
    payload_sha256: str | None = Field(default=None, max_length=128)
    # Explicit reviewer opt-in to persist the rejection rationale as a lesson.
    persist_lesson: bool = False


class PerIpRateLimitMiddleware(BaseHTTPMiddleware):
    def __init__(self, app: Any):
        super().__init__(app)
        self.requests: dict[str, list[float]] = {}
        self.lock = asyncio.Lock()

    async def dispatch(self, request: Request, call_next: Any) -> Any:
        if request.method == "POST" and request.url.path == "/api/run":
            ip = request.client.host if request.client else "unknown"
            now = time.monotonic()
            async with self.lock:
                recent = [
                    timestamp
                    for timestamp in self.requests.get(ip, [])
                    if now - timestamp < RATE_LIMIT_WINDOW_S
                ]
                if len(recent) >= RATE_LIMIT_REQUESTS:
                    self.requests[ip] = recent
                    return StreamingResponse(
                        iter([json.dumps({"detail": "Rate limit exceeded"})]),
                        status_code=429,
                        media_type="application/json",
                        headers={"Retry-After": str(RATE_LIMIT_WINDOW_S)},
                    )
                recent.append(now)
                self.requests[ip] = recent
        return await call_next(request)


@asynccontextmanager
async def lifespan(app: FastAPI):
    warn_if_demo_mode()
    agents = discover_agents(ROOT / "agents")
    runtime = AgentRuntime(agents, ROOT / "data" / "checkpoints.db")
    await runtime.start()
    app.state.agents = agents
    app.state.runtime = runtime
    try:
        yield
    finally:
        await runtime.close()


app = FastAPI(title="Plug-and-Play Agent Control Plane", lifespan=lifespan)
app.add_middleware(PerIpRateLimitMiddleware)
app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type", "Authorization", "X-API-Key"],
)


@app.get("/")
async def index() -> FileResponse:
    return FileResponse(ROOT / "docs" / "index.html")


@app.get("/reports/latest_eval.json")
async def latest_eval() -> FileResponse:
    return FileResponse(ROOT / "reports" / "latest_eval.json")


@app.get("/api/traces/{run_id}")
async def get_run_trace(run_id: str) -> FileResponse:
    if not run_id or Path(run_id).name != run_id or run_id in {".", ".."}:
        raise HTTPException(status_code=404, detail="Trace not found")
    trace_path = TRACES_DIR / f"{run_id}.json"
    if not trace_path.is_file():
        raise HTTPException(status_code=404, detail="Trace not found")
    return FileResponse(trace_path, media_type="application/json")


@app.get("/api/agents")
async def list_agents(request: Request) -> dict[str, Any]:
    packs = list(request.app.state.agents.values())
    return {
        "agents": [pack.public_metadata() for pack in packs],
        "roles": sorted({role for pack in packs for role in pack.config.get("roles", [])}),
        "rbac_matrix": {
            pack.agent_id: pack.config.get("rbac", {}) for pack in packs
        },
    }


def _resolve_role(identity: Identity, pack: Any, requested: str | None) -> str:
    pack_roles = [r for r in pack.config.get("roles", []) if r in identity.roles]
    if requested is not None:
        if requested not in identity.roles:
            raise HTTPException(
                status_code=403, detail="Requested role is not assigned to this caller"
            )
        return requested
    if not pack_roles:
        raise HTTPException(status_code=403, detail="Caller has no role for this agent")
    return pack_roles[0]


@app.post("/api/run", status_code=202)
async def run_agent(payload: RunRequest, request: Request) -> dict[str, str]:
    identity = authenticate(request)
    runtime: AgentRuntime = request.app.state.runtime
    pack = request.app.state.agents.get(payload.agent_id)
    if pack is None:
        raise HTTPException(status_code=404, detail=f"Unknown agent '{payload.agent_id}'")
    role = _resolve_role(identity, pack, payload.role)
    if "run" not in pack.config.get("rbac", {}).get(role, []):
        raise HTTPException(status_code=403, detail=f"Role '{role}' may not run this agent")
    try:
        thread_id = await runtime.create_run(
            payload.agent_id, payload.prompt, role, requested_by=identity.user
        )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except PermissionError as exc:
        raise HTTPException(status_code=403, detail=str(exc)) from exc
    return {"thread_id": thread_id, "role": role, "requested_by": identity.user}

@app.get("/api/stream/{thread_id}")
async def stream_run(
    thread_id: str,
    request: Request,
    after: int = Query(default=0, ge=0),
) -> StreamingResponse:
    runtime: AgentRuntime = request.app.state.runtime
    if thread_id not in runtime.records:
        raise HTTPException(status_code=404, detail="Unknown thread_id")

    async def events():
        async for event in runtime.stream_events(thread_id, after):
            yield (
                f"id: {event['sequence']}\nevent: {event['event']}\n"
                f"data: {json.dumps(event)}\n\n"
            )

    return StreamingResponse(
        events(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.post("/api/stop/{thread_id}")
async def stop_run(thread_id: str, request: Request) -> dict[str, Any]:
    identity = authenticate(request)
    runtime: AgentRuntime = request.app.state.runtime
    try:
        accepted = await runtime.stop(thread_id, actor=identity)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail="Unknown thread_id") from exc
    except PermissionError as exc:
        raise HTTPException(status_code=403, detail=str(exc)) from exc
    return {"thread_id": thread_id, "stopping": accepted}


@app.post("/api/approve/{thread_id}")
async def approve_run(
    thread_id: str, payload: ApprovalRequest, request: Request
) -> dict[str, str]:
    identity = authenticate(request)
    runtime: AgentRuntime = request.app.state.runtime
    try:
        await runtime.approve(
            thread_id,
            payload.approved,
            payload.rejection_reason,
            actor=identity,
            payload_sha256=payload.payload_sha256,
            persist_lesson=payload.persist_lesson,
        )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail="Unknown thread_id") from exc
    except ValueError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except PermissionError as exc:
        raise HTTPException(status_code=403, detail=str(exc)) from exc
    return {"thread_id": thread_id, "status": "resuming", "decided_by": identity.user}