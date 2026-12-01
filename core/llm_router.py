from __future__ import annotations

import asyncio
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

from dotenv import load_dotenv
from google import genai
from google.genai import errors as genai_errors
from google.genai import types as genai_types
from openai import APIError, AsyncOpenAI

_PROJECT_ENV = Path(__file__).resolve().parents[1] / ".env"


@dataclass(frozen=True, slots=True)
class LLMResult:
    content: Any
    model_used: str
    provider: str
    input_tokens: int
    output_tokens: int
    cost_usd: float | None
    fallback_triggered: bool


class LLMRouterError(RuntimeError):
    """Raised when all configured model providers fail."""


class LLMRouterConfigurationError(ValueError):
    """Raised when a configured model does not have its required API key."""


class LLMRouter:
    """Route async model requests through a primary and backup provider."""

    max_retries_per_provider = 2
    retry_backoff_seconds = 0.5
    request_timeout_seconds = 60.0

    def __init__(self) -> None:
        load_dotenv(dotenv_path=_PROJECT_ENV, override=False)
        self.primary_model = os.getenv("PRIMARY_MODEL", "").strip()
        self.backup_model = os.getenv("BACKUP_MODEL", "").strip()
        self.gemini_api_key = os.getenv("GEMINI_API_KEY", "").strip()
        self.openrouter_api_key = os.getenv("OPENROUTER_API_KEY", "").strip()
        self._openrouter_client: AsyncOpenAI | None = None
        self._gemini_client: genai.Client | None = None

    async def generate(
        self,
        messages: str | Sequence[Mapping[str, Any]],
        system_prompt: str | None = None,
        response_schema: Any = None,
        replay_trace_path: str | Path | None = None,
    ) -> LLMResult:
        openai_messages = self._prepare_openai_messages(messages, system_prompt)
        gemini_contents, gemini_system_prompt = self._prepare_gemini_messages(
            messages, system_prompt
        )

        failures: list[Exception] = []
        configured_models = (
            (self.primary_model, False),
            (self.backup_model, True),
        )
        for model, fallback_triggered in configured_models:
            if not model:
                failures.append(
                    LLMRouterConfigurationError(
                        "PRIMARY_MODEL or BACKUP_MODEL is not configured"
                    )
                )
                continue
            try:
                return await self._generate_with_retries(
                    model=model,
                    openai_messages=openai_messages,
                    gemini_contents=gemini_contents,
                    system_prompt=gemini_system_prompt,
                    response_schema=response_schema,
                    fallback_triggered=fallback_triggered,
                )
            except Exception as exc:
                failures.append(exc)

        if replay_trace_path is not None:
            try:
                return self._load_replay(replay_trace_path)
            except Exception as replay_error:
                raise LLMRouterError(
                    f"Model providers failed and replay trace "
                    f"{str(replay_trace_path)!r} could not be loaded: {replay_error}"
                ) from replay_error

        details = "; ".join(
            f"{type(error).__name__}: {error}" for error in failures
        ) or "No model provider is configured"
        raise LLMRouterError(f"All model providers failed: {details}") from (
            failures[-1] if failures else None
        )

    async def _generate_with_retries(
        self,
        *,
        model: str,
        openai_messages: list[dict[str, Any]],
        gemini_contents: list[dict[str, Any]],
        system_prompt: str | None,
        response_schema: Any,
        fallback_triggered: bool,
    ) -> LLMResult:
        provider = self._provider_for(model)
        for attempt in range(self.max_retries_per_provider + 1):
            try:
                if provider == "gemini":
                    return await self._generate_gemini(
                        model,
                        gemini_contents,
                        system_prompt,
                        response_schema,
                        fallback_triggered,
                    )
                return await self._generate_openrouter(
                    model,
                    openai_messages,
                    response_schema,
                    fallback_triggered,
                )
            except Exception as exc:
                if not self._is_provider_error(exc):
                    raise
                if attempt >= self.max_retries_per_provider:
                    raise
                await asyncio.sleep(self.retry_backoff_seconds * (2**attempt))
        raise AssertionError("Retry loop exited without a result or provider error")

    async def _generate_openrouter(
        self,
        model: str,
        messages: list[dict[str, Any]],
        response_schema: Any,
        fallback_triggered: bool,
    ) -> LLMResult:
        if not self.openrouter_api_key:
            raise LLMRouterConfigurationError(
                "OPENROUTER_API_KEY is required for non-Gemini models"
            )
        if self._openrouter_client is None:
            self._openrouter_client = AsyncOpenAI(
                api_key=self.openrouter_api_key,
                base_url="https://openrouter.ai/api/v1",
                timeout=self.request_timeout_seconds,
            )

        request: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "extra_body": {"usage": {"include": True}},
        }
        response_format = self._openai_response_format(response_schema)
        if response_format is not None:
            request["response_format"] = response_format

        response = await asyncio.wait_for(
            self._openrouter_client.chat.completions.create(**request),
            timeout=self.request_timeout_seconds,
        )
        choice = response.choices[0] if response.choices else None
        content = choice.message.content if choice is not None else ""
        usage = response.usage
        return LLMResult(
            content=content,
            model_used=response.model or model,
            provider="openrouter",
            input_tokens=self._read_int(usage, "prompt_tokens"),
            output_tokens=self._read_int(usage, "completion_tokens"),
            cost_usd=self._read_cost(response, usage),
            fallback_triggered=fallback_triggered,
        )

    async def _generate_gemini(
        self,
        model: str,
        contents: list[dict[str, Any]],
        system_prompt: str | None,
        response_schema: Any,
        fallback_triggered: bool,
    ) -> LLMResult:
        if not self.gemini_api_key:
            raise LLMRouterConfigurationError(
                "GEMINI_API_KEY is required for Gemini models"
            )
        if self._gemini_client is None:
            self._gemini_client = genai.Client(
                api_key=self.gemini_api_key,
                http_options=genai_types.HttpOptions(
                    timeout=int(self.request_timeout_seconds * 1000)
                ),
            )

        config_values: dict[str, Any] = {}
        if system_prompt:
            config_values["system_instruction"] = system_prompt
        if response_schema is not None:
            config_values["response_mime_type"] = "application/json"
            config_values["response_schema"] = self._gemini_response_schema(
                response_schema
            )
        config = (
            genai_types.GenerateContentConfig(**config_values)
            if config_values
            else None
        )
        response = await asyncio.wait_for(
            self._gemini_client.aio.models.generate_content(
                model=model,
                contents=contents,
                config=config,
            ),
            timeout=self.request_timeout_seconds,
        )
        usage = response.usage_metadata
        return LLMResult(
            content=response.text or "",
            model_used=model,
            provider="gemini",
            input_tokens=self._read_int(usage, "prompt_token_count"),
            output_tokens=self._read_int(usage, "candidates_token_count"),
            cost_usd=self._read_cost(response, usage),
            fallback_triggered=fallback_triggered,
        )

    async def aclose(self) -> None:
        """Close cached async SDK clients when the router is no longer needed."""
        if self._openrouter_client is not None:
            await self._openrouter_client.close()
            self._openrouter_client = None
        if self._gemini_client is not None:
            await self._gemini_client.aio.aclose()
            self._gemini_client = None

    @staticmethod
    def _provider_for(model: str) -> str:
        return "gemini" if model.lower().startswith("gemini-") else "openrouter"

    @staticmethod
    def _prepare_openai_messages(
        messages: str | Sequence[Mapping[str, Any]], system_prompt: str | None
    ) -> list[dict[str, Any]]:
        if isinstance(messages, str):
            prepared: list[dict[str, Any]] = [{"role": "user", "content": messages}]
        else:
            prepared = [dict(message) for message in messages]
        if system_prompt:
            prepared.insert(0, {"role": "system", "content": system_prompt})
        return prepared

    @classmethod
    def _prepare_gemini_messages(
        cls,
        messages: str | Sequence[Mapping[str, Any]],
        system_prompt: str | None,
    ) -> tuple[list[dict[str, Any]], str | None]:
        if isinstance(messages, str):
            source_messages: Sequence[Mapping[str, Any]] = (
                {"role": "user", "content": messages},
            )
        else:
            source_messages = messages

        system_parts = [system_prompt] if system_prompt else []
        contents: list[dict[str, Any]] = []
        for message in source_messages:
            role = str(message.get("role", "user")).lower()
            text = cls._message_text(message.get("content", ""))
            if role in {"system", "developer"}:
                system_parts.append(text)
                continue
            gemini_role = "model" if role in {"assistant", "model"} else "user"
            contents.append({"role": gemini_role, "parts": [{"text": text}]})
        combined_system_prompt = "\n\n".join(part for part in system_parts if part)
        return contents, combined_system_prompt or None

    @staticmethod
    def _message_text(content: Any) -> str:
        if isinstance(content, str):
            return content
        return json.dumps(content, ensure_ascii=False, default=str)

    @classmethod
    def _openai_response_format(cls, schema: Any) -> dict[str, Any] | None:
        if schema is None:
            return None
        if isinstance(schema, Mapping) and schema.get("type") in {
            "json_schema",
            "json_object",
        }:
            return dict(schema)
        json_schema, schema_name = cls._schema_json(schema)
        return {
            "type": "json_schema",
            "json_schema": {
                "name": schema_name,
                "strict": True,
                "schema": json_schema,
            },
        }

    @classmethod
    def _gemini_response_schema(cls, schema: Any) -> Any:
        if isinstance(schema, Mapping) and schema.get("type") == "json_schema":
            nested = schema.get("json_schema", {})
            return nested.get("schema", nested)
        if isinstance(schema, Mapping) and schema.get("type") == "json_object":
            return None
        return schema

    @staticmethod
    def _schema_json(schema: Any) -> tuple[dict[str, Any], str]:
        if isinstance(schema, Mapping):
            if schema.get("type") == "json_schema":
                nested = schema.get("json_schema", {})
                return dict(nested.get("schema", nested)), str(
                    nested.get("name", "response")
                )
            return dict(schema), str(schema.get("title", "response"))
        schema_method = getattr(schema, "model_json_schema", None)
        if callable(schema_method):
            return schema_method(), getattr(schema, "__name__", "response")
        if not isinstance(schema, type) and callable(
            getattr(type(schema), "model_json_schema", None)
        ):
            model_type = type(schema)
            return model_type.model_json_schema(), model_type.__name__
        raise TypeError("response_schema must be a JSON Schema mapping or Pydantic model")

    @staticmethod
    def _read_int(source: Any, name: str) -> int:
        value = getattr(source, name, 0) if source is not None else 0
        try:
            return int(value or 0)
        except (TypeError, ValueError):
            return 0

    @staticmethod
    def _read_cost(response: Any, usage: Any) -> float | None:
        candidates = [
            getattr(usage, "cost", None) if usage is not None else None,
            getattr(response, "cost", None),
        ]
        for source in (usage, response):
            extra = getattr(source, "model_extra", None)
            if isinstance(extra, Mapping):
                candidates.append(extra.get("cost"))
        for value in candidates:
            try:
                if value is not None and not isinstance(value, bool):
                    return float(value)
            except (TypeError, ValueError):
                continue
        return None

    @staticmethod
    def _is_provider_error(error: Exception) -> bool:
        if isinstance(error, (APIError, genai_errors.APIError, TimeoutError)):
            return True
        if "timeout" in type(error).__name__.lower():
            return True
        status_code = getattr(error, "status_code", None)
        if status_code is None:
            response = getattr(error, "response", None)
            status_code = getattr(response, "status_code", None)
        return status_code == 429 or (
            isinstance(status_code, int) and status_code >= 500
        )

    def _load_replay(self, trace_path: str | Path) -> LLMResult:
        path = Path(trace_path)
        raw = path.read_text(encoding="utf-8")
        try:
            payload: Any = json.loads(raw)
        except json.JSONDecodeError:
            entries = [json.loads(line) for line in raw.splitlines() if line.strip()]
            if not entries:
                raise ValueError("Replay trace is empty")
            payload = entries[-1]

        if isinstance(payload, list):
            if not payload:
                raise ValueError("Replay trace contains no response entries")
            payload = payload[-1]
        if not isinstance(payload, Mapping):
            raise ValueError("Replay trace must contain a JSON object")

        metadata = dict(payload)
        response_payload: Any = payload
        for key in ("response_payload", "response", "result"):
            nested = payload.get(key)
            if isinstance(nested, (Mapping, str)):
                response_payload = nested
                if isinstance(nested, Mapping):
                    metadata = {**metadata, **nested}
                break

        content = self._replay_content(response_payload)
        return LLMResult(
            content=content,
            model_used=str(
                metadata.get("model_used")
                or metadata.get("model")
                or self.primary_model
                or self.backup_model
                or "replay"
            ),
            provider=str(metadata.get("provider") or "replay"),
            input_tokens=self._mapping_int(metadata, "input_tokens", "prompt_tokens"),
            output_tokens=self._mapping_int(
                metadata, "output_tokens", "completion_tokens"
            ),
            cost_usd=self._mapping_cost(metadata, "cost_usd", "cost"),
            fallback_triggered=True,
        )

    @classmethod
    def _replay_content(cls, payload: Any) -> Any:
        if isinstance(payload, str):
            return payload
        if not isinstance(payload, Mapping):
            return payload
        for key in ("content", "text", "output"):
            if key in payload:
                return payload[key]
        choices = payload.get("choices")
        if isinstance(choices, list) and choices:
            message = choices[0].get("message", {})
            if isinstance(message, Mapping) and "content" in message:
                return message["content"]
        candidates = payload.get("candidates")
        if isinstance(candidates, list) and candidates:
            content = candidates[0].get("content", {})
            parts = content.get("parts", []) if isinstance(content, Mapping) else []
            if parts:
                return parts[0].get("text", "")
        return dict(payload)

    @staticmethod
    def _mapping_int(
        payload: Mapping[str, Any], *names: str
    ) -> int:
        for name in names:
            try:
                if payload.get(name) is not None:
                    return int(payload[name])
            except (TypeError, ValueError):
                continue
        return 0

    @staticmethod
    def _mapping_cost(payload: Mapping[str, Any], *names: str) -> float | None:
        for name in names:
            value = payload.get(name)
            try:
                if value is not None and not isinstance(value, bool):
                    return float(value)
            except (TypeError, ValueError):
                continue
        return None
