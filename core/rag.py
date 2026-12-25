from __future__ import annotations

import hashlib
import json
import math
import os
import time
import re
import threading
import textwrap
from abc import ABC, abstractmethod
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import lancedb
import yaml
from dotenv import load_dotenv
from google import genai
from google.genai import types as genai_types
from lancedb.index import FTS

from core.guardrails import sanitize_retrieved_text

ROOT = Path(__file__).resolve().parents[1]
LANCEDB_PATH = ROOT / "data" / "lancedb"
EMBEDDING_CACHE_PATH = ROOT / "data" / "embedding_cache.json"
EMBEDDING_MODEL = "gemini-embedding-001"
EMBEDDING_DIMENSIONS = 768
_CHUNK_SIZE_CHARS = 1400
_RRF_K = 60
_ENV_PATH = ROOT / ".env"

EmbedFn = Callable[[str], Sequence[float]]
_cache_lock = threading.RLock()
_embedding_caches: dict[Path, dict[str, list[float]]] = {}
_embedding_client: genai.Client | None = None

load_dotenv(dotenv_path=_ENV_PATH, override=False)


def embed_text(
    text: str,
    embed_fn: EmbedFn | None = None,
    *,
    cache_path: Path | str | None = None,
) -> list[float]:
    """Return a cached 768-dimension embedding, using Gemini on a cache miss.

    Custom (local, deterministic) embedders bypass the disk cache: their cache
    key would be based on id(embed_fn), which is not stable across processes.
    """
    if embed_fn is not None:
        vector = _as_vector(embed_fn(text))
        _validate_vector(vector)
        return list(vector)
    cache_file = Path(cache_path or EMBEDDING_CACHE_PATH).resolve()
    embedder = EMBEDDING_MODEL if embed_fn is None else f"custom:{id(embed_fn)}"
    cache_key = (
        f"{embedder}:{EMBEDDING_DIMENSIONS}:"
        f"{hashlib.sha256(text.encode('utf-8')).hexdigest()}"
    )

    with _cache_lock:
        cache = _load_embedding_cache(cache_file)
        if cache_key in cache:
            vector = list(cache[cache_key])
            _validate_vector(vector)
            return vector

        if embed_fn is None:
            vector = _google_embedding(text)
        else:
            vector = _as_vector(embed_fn(text))
        _validate_vector(vector)

        cache[cache_key] = vector
        _save_embedding_cache(cache_file, cache)
        return list(vector)


def index_agent_knowledge(
    agent_name: str,
    knowledge_dir: Path,
    *,
    embed_fn: EmbedFn | None = None,
    db_path: Path | str | None = None,
) -> int:
    """Parse Markdown knowledge and upsert its section chunks into LanceDB."""
    table_name = _knowledge_table_name(agent_name)
    directory = Path(knowledge_dir)
    if not directory.is_dir():
        raise FileNotFoundError(f"Knowledge directory does not exist: {directory}")

    rows: list[dict[str, Any]] = []
    source_files: set[str] = set()
    for markdown_path in sorted(directory.rglob("*.md")):
        relative_path = markdown_path.relative_to(directory).as_posix()
        source_files.add(relative_path)
        document_text = markdown_path.read_text(encoding="utf-8-sig")
        metadata, markdown = _parse_front_matter(document_text, markdown_path)
        doc_id = str(metadata.get("doc_id") or Path(relative_path).with_suffix("").as_posix())
        visibilities = _normalize_visibilities(metadata.get("role_visibility"))
        effective_date = _normalize_date(metadata.get("effective_date"))

        for section_index, (section_title, section_text) in enumerate(
            _markdown_sections(markdown)
        ):
            for chunk_index, chunk_text in enumerate(
                _split_section(section_title, section_text)
            ):
                vector = embed_text(chunk_text, embed_fn=embed_fn)
                for visibility in visibilities:
                    chunk_id = _stable_id(
                        agent_name,
                        relative_path,
                        doc_id,
                        str(section_index),
                        str(chunk_index),
                        visibility,
                    )
                    rows.append(
                        {
                            "chunk_id": chunk_id,
                            "agent_name": agent_name,
                            "doc_id": doc_id,
                            "source_file": relative_path,
                            "section_title": section_title,
                            "role_visibility": visibility,
                            "effective_date": effective_date,
                            "chunk_text": chunk_text,
                            "vector": vector,
                        }
                    )

    database = _connect(db_path)
    if database.table_exists([table_name]):
        table = database.open_table(table_name)
        if rows:
            table.merge_insert("chunk_id").when_matched_update_all().when_not_matched_insert_all().execute(rows)
        _delete_stale_chunks(table, rows, source_files, agent_name)
        if rows:
            _ensure_fts_index(table)
    elif rows:
        table = database.create_table(table_name, data=rows)
        _ensure_fts_index(table)
    return len(rows)


def search_knowledge(
    agent_name: str,
    query: str,
    role: str,
    allowed_visibilities: list[str],
    top_k: int = 3,
    *,
    embed_fn: EmbedFn | None = None,
    db_path: Path | str | None = None,
) -> list[dict[str, Any]]:
    """Search only visibility-authorized rows, then fuse vector and BM25 ranks."""
    if not role.strip():
        raise ValueError("role must not be empty")
    if top_k <= 0 or not allowed_visibilities or not query.strip():
        return []

    table_name = _knowledge_table_name(agent_name)
    database = _connect(db_path)
    if not database.table_exists([table_name]):
        return []
    table = database.open_table(table_name)
    if table.count_rows() == 0:
        return []

    visibility_filter = _sql_in_filter(
        "role_visibility", list(dict.fromkeys(allowed_visibilities))
    )
    _ensure_fts_index(table)
    query_vector = embed_text(query, embed_fn=embed_fn)
    candidate_count = max(top_k * 4, top_k)

    vector_rows = (
        table.search(query_vector, query_type="vector")
        .where(visibility_filter, prefilter=True)
        .limit(candidate_count)
        .to_list()
    )
    keyword_rows = (
        table.search(query, query_type="fts")
        .where(visibility_filter, prefilter=True)
        .limit(candidate_count)
        .to_list()
    )

    allowed = set(allowed_visibilities)
    fused: dict[str, dict[str, Any]] = {}
    for ranked_rows in (vector_rows, keyword_rows):
        for rank, row in enumerate(ranked_rows, start=1):
            if row.get("role_visibility") not in allowed:
                continue
            chunk_id = str(row["chunk_id"])
            entry = fused.setdefault(chunk_id, {**row, "hybrid_score": 0.0})
            entry["hybrid_score"] += 1.0 / (_RRF_K + rank)

    results = sorted(
        fused.values(), key=lambda row: row["hybrid_score"], reverse=True
    )[:top_k]
    for result in results:
        result["chunk_text"] = sanitize_retrieved_text(result["chunk_text"])
        result.pop("vector", None)
    return results


class MemoryStore(ABC):
    """Interface for approved, role-scoped long-term lessons."""

    @abstractmethod
    def store_lesson(
        self,
        lesson_id: str,
        agent_name: str,
        role: str,
        rule_text: str,
        approved_by: str,
        created_at: str | datetime | None = None,
    ) -> None:
        """Store a lesson that has an approving human identity."""

    @abstractmethod
    def retrieve_lessons(
        self,
        agent_name: str,
        query: str,
        role: str,
        top_k: int = 3,
    ) -> list[dict[str, Any]]:
        """Retrieve relevant approved lessons only for the specified role."""


class LanceDBMemoryStore(MemoryStore):
    def __init__(
        self,
        *,
        db_path: Path | str | None = None,
        embed_fn: EmbedFn | None = None,
    ) -> None:
        self.db_path = db_path
        self.embed_fn = embed_fn

    def store_lesson(
        self,
        lesson_id: str,
        agent_name: str,
        role: str,
        rule_text: str,
        approved_by: str,
        created_at: str | datetime | None = None,
    ) -> None:
        if not approved_by.strip():
            raise ValueError("approved_by must identify the human who approved the lesson")
        if not all(value.strip() for value in (lesson_id, agent_name, role, rule_text)):
            raise ValueError("lesson_id, agent_name, role, and rule_text are required")

        row = {
            "lesson_id": lesson_id,
            "agent_name": agent_name,
            "role": role,
            "rule_text": rule_text,
            "approved_by": approved_by,
            "created_at": _normalize_created_at(created_at),
            "vector": embed_text(rule_text, embed_fn=self.embed_fn),
        }
        database = _connect(self.db_path)
        if database.table_exists(["approved_lessons"]):
            table = database.open_table("approved_lessons")
            table.merge_insert(["lesson_id", "agent_name"]).when_matched_update_all().when_not_matched_insert_all().execute(
                [row]
            )
        else:
            database.create_table("approved_lessons", data=[row])

    def retrieve_lessons(
        self,
        agent_name: str,
        query: str,
        role: str,
        top_k: int = 3,
    ) -> list[dict[str, Any]]:
        if top_k <= 0 or not query.strip():
            return []
        database = _connect(self.db_path)
        if not database.table_exists(["approved_lessons"]):
            return []
        table = database.open_table("approved_lessons")
        if table.count_rows() == 0:
            return []

        role_filter = (
            f"agent_name = {_sql_literal(agent_name)} "
            f"AND role = {_sql_literal(role)}"
        )
        if table.count_rows(filter=role_filter) == 0:
            return []
        query_vector = embed_text(query, embed_fn=self.embed_fn)
        rows = (
            table.search(query_vector, query_type="vector")
            .where(role_filter, prefilter=True)
            .limit(top_k)
            .to_list()
        )
        for row in rows:
            row["rule_text"] = sanitize_retrieved_text(row["rule_text"])
            row.pop("vector", None)
        return rows


def _google_embedding(text: str) -> list[float]:
    global _embedding_client
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY is required to create uncached embeddings")
    if _embedding_client is None:
        _embedding_client = genai.Client(api_key=api_key)
    response = _embedding_client.models.embed_content(
        model=EMBEDDING_MODEL,
        contents=text,
        config=genai_types.EmbedContentConfig(
            output_dimensionality=EMBEDDING_DIMENSIONS
        ),
    )
    if not response.embeddings:
        raise RuntimeError("Gemini returned no embedding")
    return _as_vector(response.embeddings[0].values)


def _as_vector(value: Any) -> list[float]:
    if hasattr(value, "values"):
        value = value.values
    if hasattr(value, "tolist"):
        value = value.tolist()
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes)):
        raise TypeError("embed_fn must return a numeric sequence")
    return [float(dimension) for dimension in value]


def _validate_vector(vector: Sequence[float]) -> None:
    if len(vector) != EMBEDDING_DIMENSIONS:
        raise ValueError(
            f"Embedding must have exactly {EMBEDDING_DIMENSIONS} dimensions; "
            f"received {len(vector)}"
        )
    if not all(math.isfinite(value) for value in vector):
        raise ValueError("Embedding contains a non-finite value")


def _load_embedding_cache(cache_path: Path) -> dict[str, list[float]]:
    cache_path = cache_path.resolve()
    cached = _embedding_caches.get(cache_path)
    if cached is not None:
        return cached
    if not cache_path.exists():
        cache: dict[str, list[float]] = {}
    else:
        loaded = json.loads(cache_path.read_text(encoding="utf-8"))
        if not isinstance(loaded, dict):
            raise ValueError(f"Embedding cache must be a JSON object: {cache_path}")
        cache = {}
        for key, value in loaded.items():
            if isinstance(value, list):
                vector = _as_vector(value)
                _validate_vector(vector)
                cache[str(key)] = vector
    _embedding_caches[cache_path] = cache
    return cache


def _save_embedding_cache(cache_path: Path, cache: Mapping[str, Sequence[float]]) -> None:
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = cache_path.with_suffix(cache_path.suffix + ".tmp")
    temporary_path.write_text(json.dumps(cache, separators=(",", ":")), encoding="utf-8")
    for attempt in range(5):
        try:
            os.replace(temporary_path, cache_path)
            return
        except PermissionError:
            # Windows: another process/AV scanner may briefly hold the file.
            if attempt == 4:
                raise
            time.sleep(0.05 * (attempt + 1))


def _google_embedding_client_reset() -> None:
    """Clear the cached Gemini client, primarily for controlled process shutdown."""
    global _embedding_client
    if _embedding_client is not None:
        _embedding_client.close()
        _embedding_client = None


def _connect(db_path: Path | str | None = None) -> Any:
    path = Path(db_path) if db_path is not None else LANCEDB_PATH
    path.mkdir(parents=True, exist_ok=True)
    return lancedb.connect(str(path))


def _knowledge_table_name(agent_name: str) -> str:
    if not re.fullmatch(r"[A-Za-z0-9_-]+", agent_name):
        raise ValueError("agent_name may contain only letters, digits, underscores, and hyphens")
    return f"knowledge_{agent_name}"


def _parse_front_matter(
    document: str, source: Path
) -> tuple[dict[str, Any], str]:
    lines = document.splitlines()
    if not lines or lines[0].strip() != "---":
        return {}, document
    closing = next(
        (index for index in range(1, len(lines)) if lines[index].strip() in {"---", "..."}),
        None,
    )
    if closing is None:
        raise ValueError(f"Unclosed YAML frontmatter in {source}")
    raw_metadata = yaml.safe_load("\n".join(lines[1:closing])) or {}
    if not isinstance(raw_metadata, Mapping):
        raise ValueError(f"YAML frontmatter must be a mapping in {source}")
    return dict(raw_metadata), "\n".join(lines[closing + 1 :])


def _normalize_visibilities(value: Any) -> list[str]:
    if value is None:
        return ["public"]
    if isinstance(value, str):
        values = [value]
    elif isinstance(value, (list, tuple, set)):
        values = [str(item) for item in value]
    else:
        raise ValueError("role_visibility frontmatter must be a string or list of strings")
    return list(dict.fromkeys(item.strip() for item in values if item.strip()))


def _normalize_date(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, (date, datetime)):
        return value.isoformat()
    return str(value)


def _normalize_created_at(value: str | datetime | None) -> str:
    if value is None:
        return datetime.now(timezone.utc).isoformat()
    if isinstance(value, datetime):
        return value.isoformat()
    if not value.strip():
        raise ValueError("created_at must not be empty")
    return value


def _markdown_sections(markdown: str) -> list[tuple[str, str]]:
    sections: list[tuple[str, str]] = []
    title = "Introduction"
    body: list[str] = []
    heading_seen = False

    for line in markdown.splitlines():
        if re.match(r"^#{1,6}\s+\S", line):
            if any(part.strip() for part in body):
                sections.append((title, "\n".join(body).strip()))
            title = line.strip()
            body = []
            heading_seen = True
        else:
            body.append(line)

    if any(part.strip() for part in body) or heading_seen:
        sections.append((title, "\n".join(body).strip()))
    return sections


def _split_section(title: str, body: str) -> list[str]:
    prefix = title.strip()
    body = body.strip()
    if not body:
        return [prefix] if prefix else []

    paragraphs = [part.strip() for part in re.split(r"\n\s*\n", body) if part.strip()]
    chunks: list[str] = []
    current: list[str] = []
    current_length = len(prefix) + 2
    max_body_size = max(200, _CHUNK_SIZE_CHARS - current_length)
    for paragraph in paragraphs:
        pieces = (
            textwrap.wrap(
                paragraph,
                width=max_body_size,
                break_long_words=True,
                break_on_hyphens=False,
            )
            if len(paragraph) > max_body_size
            else [paragraph]
        )
        for piece in pieces:
            piece_length = len(piece) + (2 if current else 0)
            if current and current_length + piece_length > _CHUNK_SIZE_CHARS:
                chunks.append(f"{prefix}\n\n{'\n\n'.join(current)}")
                current = []
                current_length = len(prefix) + 2
                piece_length = len(piece)
            current.append(piece)
            current_length += piece_length
    if current:
        chunks.append(f"{prefix}\n\n{'\n\n'.join(current)}")
    return chunks


def _stable_id(*parts: str) -> str:
    value = "\0".join(parts).encode("utf-8")
    return hashlib.sha256(value).hexdigest()


def _delete_stale_chunks(
    table: Any,
    rows: list[dict[str, Any]],
    source_files: set[str],
    agent_name: str,
) -> None:
    if not source_files:
        table.delete(f"agent_name = {_sql_literal(agent_name)}")
        return

    source_list = ", ".join(_sql_literal(source) for source in source_files)
    table.delete(f"source_file NOT IN ({source_list})")
    rows_by_source: dict[str, set[str]] = {source: set() for source in source_files}
    for row in rows:
        rows_by_source.setdefault(row["source_file"], set()).add(row["chunk_id"])
    for source_file, chunk_ids in rows_by_source.items():
        if not chunk_ids:
            table.delete(f"source_file = {_sql_literal(source_file)}")
            continue
        chunk_list = ", ".join(_sql_literal(chunk_id) for chunk_id in chunk_ids)
        table.delete(
            f"source_file = {_sql_literal(source_file)} "
            f"AND chunk_id NOT IN ({chunk_list})"
        )


def _ensure_fts_index(table: Any) -> None:
    if table.count_rows() > 0:
        table.create_index("chunk_text", config=FTS(), exist_ok=True)


def _sql_literal(value: str) -> str:
    return "'" + value.replace("'", "''") + "'"


def _sql_in_filter(column: str, values: list[str]) -> str:
    if not values:
        return "false"
    return f"{column} IN ({', '.join(_sql_literal(value) for value in values)})"
