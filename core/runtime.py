from __future__ import annotations

import asyncio
import inspect
import logging
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, AsyncIterator
from uuid import uuid4

from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from langgraph.types import Command

from core.approval import hashes_match
from core.registry import AgentPack
from core.telemetry import record_run_trace

TERMINAL_EVENTS = {"completed", "paused_hitl", "stopped", "aborted"}
FINAL_STATUSES = {"completed", "stopped", "aborted"}
logger = logging.getLogger(__name__)


class StopRequested(Exception):
    pass


class CircuitBreakerExceeded(Exception):
    pass


@dataclass
class RunRecord:
    thread_id: str
    pack: AgentPack
    prompt: str
    role: str
    events: list[dict[str, Any]] = field(default_factory=list)
    condition: asyncio.Condition = field(default_factory=asyncio.Condition)
    status: str = "queued"
    steps: int = 0
    requested_by: str = ""
    pending_interrupt: Any = None
    payload_hash: str | None = None


class AgentRuntime:
    def __init__(self, agents: dict[str, AgentPack], checkpoint_path: Path | str):
        self.agents = agents
        self.checkpoint_path = Path(checkpoint_path)
        self.stop_flags: dict[str, bool] = {}
        self.active_tasks: dict[str, asyncio.Task[None]] = {}
        self.records: dict[str, RunRecord] = {}
        self._saver: AsyncSqliteSaver | None = None

    async def start(self) -> None:
        self.checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
        self._saver_context = AsyncSqliteSaver.from_conn_string(
            str(self.checkpoint_path)
        )
        self._saver = await self._saver_context.__aenter__()

    async def close(self) -> None:
        await self._saver_context.__aexit__(None, None, None)
        self._saver = None

    @staticmethod
    def _actor_has(record: RunRecord, actor: Any, permission: str) -> str | None:
        """Return the first of the actor's server-assigned roles granting permission."""
        rbac = record.pack.config.get("rbac", {})
        pack_roles = set(record.pack.config.get("roles", []))
        for role in sorted(getattr(actor, "roles", ()) or ()):
            if role in pack_roles and permission in rbac.get(role, []):
                return role
        return None

    async def create_run(
        self, agent_id: str, prompt: str, role: str, requested_by: str = ""
    ) -> str:
        if self._saver is None:
            raise RuntimeError("Agent runtime has not been started")
        pack = self.agents.get(agent_id)
        if pack is None:
            raise KeyError(f"Unknown agent '{agent_id}'")
        if role not in pack.config.get("roles", []):
            raise PermissionError(f"Role '{role}' is not allowed for '{agent_id}'")

        thread_id = str(uuid4())
        record = RunRecord(thread_id, pack, prompt, role, requested_by=requested_by)
        self.records[thread_id] = record
        self.stop_flags[thread_id] = False
        await self._publish(record, "queued", {"thread_id": thread_id})
        self._schedule(record)
        return thread_id

    def _schedule(self, record: RunRecord, resume: Any = None) -> None:
        task = asyncio.create_task(self._execute(record, resume))
        self.active_tasks[record.thread_id] = task

    async def _publish(
        self, record: RunRecord, event: str, data: dict[str, Any] | None = None
    ) -> None:
        async with record.condition:
            payload = {
                "event": event,
                "thread_id": record.thread_id,
                "sequence": len(record.events) + 1,
                **(data or {}),
            }
            record.events.append(payload)
            record.condition.notify_all()

    async def stream_events(
        self, thread_id: str, after_event: int = 0
    ) -> AsyncIterator[dict[str, Any]]:
        record = self.records.get(thread_id)
        if record is None:
            raise KeyError(thread_id)
        index = max(0, after_event)
        while True:
            async with record.condition:
                while index >= len(record.events):
                    await record.condition.wait()
                batch = record.events[index:]
                index = len(record.events)
            for event in batch:
                yield event
                if event["event"] in TERMINAL_EVENTS:
                    return

    async def stop(self, thread_id: str, *, actor: Any) -> bool:
        record = self.records.get(thread_id)
        if record is None:
            raise KeyError(thread_id)
        if self._actor_has(record, actor, "stop") is None:
            raise PermissionError("Caller is not allowed to stop this run")
        is_owner = getattr(actor, "user", None) == record.requested_by
        if not is_owner and self._actor_has(record, actor, "approve") is None:
            raise PermissionError("Only the requester or a reviewer may stop this run")
        if record.status in FINAL_STATUSES:
            return False
        self.stop_flags[thread_id] = True
        task = self.active_tasks.get(thread_id)
        if record.status == "queued":
            record.status = "stopped"
            await self._publish(record, "stopped_by_user")
            await self._publish(record, "stopped")
            if task is not None:
                self.active_tasks.pop(thread_id, None)
        if task is not None and not task.done():
            task.cancel()
        if task is not None:
            await asyncio.gather(task, return_exceptions=True)
        elif record.status == "paused_hitl":
            await self._publish(record, "stopped_by_user")
            record.status = "stopped"
            await self._publish(record, "stopped")
        return True

    async def approve(
        self,
        thread_id: str,
        approved: bool,
        rejection_reason: str | None = None,
        *,
        actor: Any,
        payload_sha256: str | None = None,
        persist_lesson: bool = False,
    ) -> None:
        record = self.records.get(thread_id)
        if record is None:
            raise KeyError(thread_id)
        if record.status != "paused_hitl":
            raise ValueError("This run is not paused for human approval")
        permission = "approve" if approved else "reject"
        approver_role = self._actor_has(record, actor, permission)
        if approver_role is None:
            raise PermissionError(f"Caller is not allowed to {permission} this run")
        approver = str(getattr(actor, "user", "") or "")
        if not approver or approver == record.requested_by:
            raise PermissionError(
                "Separation of duties: the requester cannot approve or reject "
                "their own run"
            )
        if approved and record.payload_hash is not None and not hashes_match(
            record.payload_hash, payload_sha256
        ):
            raise ValueError(
                "payload_sha256 does not match the staged payout awaiting approval"
            )
        # Lessons are only persisted when the reviewer explicitly asks AND holds
        # the curate_lessons permission (see agents/ap_invoice/graph.py).
        lesson_authorized = bool(persist_lesson) and (
            self._actor_has(record, actor, "curate_lessons") is not None
        )
        self.stop_flags[thread_id] = False
        record.pending_interrupt = None
        self._schedule(
            record,
            {
                "approved": approved,
                "rejection_reason": rejection_reason,
                "approved_by": approver,
                "approver_role": approver_role,
                "payload_sha256": payload_sha256,
                "persist_lesson": lesson_authorized,
            },
        )

    async def _execute(self, record: RunRecord, resume: Any) -> None:
        thread_id = record.thread_id
        try:
            record.status = "running"
            await self._publish(record, "running")
            builder = record.pack.build_graph()
            if not hasattr(builder, "nodes") or not hasattr(builder, "compile"):
                raise TypeError(
                    f"Agent '{record.pack.agent_id}' build_graph() must return "
                    "an uncompiled LangGraph StateGraph"
                )
            wrapped = self._wrap_nodes(record, builder)
            graph = wrapped.compile(checkpointer=self._saver)
            config = {
                "configurable": {
                    "thread_id": thread_id,
                    "stop_flags": self.stop_flags,
                },
                "recursion_limit": int(
                    record.pack.config.get("circuit_breaker", {}).get("max_steps", 20)
                ),
            }
            if resume is None:
                result = await graph.ainvoke({"prompt": record.prompt, "role": record.role}, config)
            else:
                result = await graph.ainvoke(Command(resume=resume), config)

            if result.get("__interrupt__"):
                value = result["__interrupt__"][0].value
                record.status = "paused_hitl"
                record.pending_interrupt = value
                record.payload_hash = (
                    str(value["payload_sha256"])
                    if isinstance(value, dict) and value.get("payload_sha256")
                    else None
                )
                await self._publish(
                    record,
                    "paused_hitl",
                    {
                        "interrupt": str(value),
                        "interrupt_payload": value if isinstance(value, dict) else None,
                        "payload_sha256": record.payload_hash,
                    },
                )
            elif result.get("approved") is False:
                record.status = "aborted"
                await self._publish(
                    record,
                    "aborted",
                    {"reason": result.get("rejection_reason") or "Rejected by reviewer"},
                )
            else:
                record.status = "completed"
                await self._publish(record, "completed", {"result": result})
        except asyncio.CancelledError:
            record.status = "stopped"
            await self._publish(record, "stopped_by_user")
            await self._publish(record, "stopped")
        except StopRequested:
            record.status = "stopped"
            await self._publish(record, "stopped_by_user")
            await self._publish(record, "stopped")
        except Exception as exc:
            record.status = "aborted"
            await self._publish(
                record, "aborted", {"reason": str(exc), "error": type(exc).__name__}
            )
        finally:
            if record.status in FINAL_STATUSES:
                self._record_trace(record)
            current = self.active_tasks.get(thread_id)
            if current is asyncio.current_task():
                self.active_tasks.pop(thread_id, None)

    def _record_trace(self, record: RunRecord) -> None:
        config = record.pack.config
        results = [
            event.get("result")
            for event in record.events
            if isinstance(event.get("result"), dict)
        ]
        result = results[-1] if results else {}
        guardrail_events = [
            event
            for event in record.events
            if "guardrail" in event.get("event", "").casefold()
        ]
        is_simulation = record.pack.agent_id == "demo_sandbox"
        try:
            record_run_trace(
                run_id=record.thread_id,
                agent_name=record.pack.agent_id,
                role=record.role,
                steps=record.events,
                retrieved_doc_ids=result.get("retrieved_doc_ids", []),
                guardrail_events=result.get("guardrail_events", guardrail_events),
                tokens=result.get("tokens", 0 if is_simulation else None),
                cost_usd=result.get("cost_usd", 0.0 if is_simulation else None),
                model_id=result.get(
                    "model_id",
                    config.get(
                        "model_id", "simulation" if is_simulation else "not_reported"
                    ),
                ),
                prompt_version=config.get("prompt_version", "unknown"),
                rag_index_hash=config.get("rag_index_hash", "unknown"),
                traces_dir=Path(__file__).resolve().parents[1] / "traces",
                runs_log_path=Path(__file__).resolve().parents[1] / "runs.jsonl",
            )
        except Exception:
            logger.exception("Could not persist run trace for %s", record.thread_id)

    def _wrap_nodes(self, record: RunRecord, builder: Any) -> Any:
        breaker = record.pack.config.get("circuit_breaker", {})
        max_steps = int(breaker.get("max_steps", 20))
        timeout_s = float(breaker.get("node_timeout_s", 30))

        for node_name, node_spec in list(builder.nodes.items()):
            action = node_spec.runnable

            async def guarded(
                state: Any,
                config: RunnableConfig,
                *,
                _name: str = node_name,
                _action: Any = action,
            ) -> Any:
                if self.stop_flags.get(record.thread_id, False):
                    raise StopRequested
                record.steps += 1
                if record.steps > max_steps:
                    raise CircuitBreakerExceeded(
                        f"Run exceeded max_steps={max_steps}"
                    )
                await self._publish(record, "step_started", {"step": _name})
                try:
                    result = _action.ainvoke(state, config)
                    if inspect.isawaitable(result):
                        result = await asyncio.wait_for(result, timeout=timeout_s)
                    if self.stop_flags.get(record.thread_id, False):
                        raise StopRequested
                    await self._publish(record, "step_completed", {"step": _name})
                    return result
                except asyncio.TimeoutError as exc:
                    raise TimeoutError(
                        f"Node '{_name}' exceeded node_timeout_s={timeout_s}"
                    ) from exc

            builder.nodes[node_name] = replace(node_spec, runnable=guarded)
        return builder
