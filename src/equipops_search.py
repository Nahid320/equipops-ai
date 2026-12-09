"""EquipOps AI Step 4/24: persistent, source-traceable semantic/hybrid retrieval.

Indexes the verified Step 3 extracted-document catalog. SQLite FTS5 provides
BM25 lexical search; optional OpenAI embeddings provide cosine search; hybrid
combines independent ranks using reciprocal-rank fusion. Source references and
character offsets always refer to the original extracted blocks.

This is a single-process/local index, not a transactional fleet database or a
large-scale vector database. No LLM answer generation occurs in this module.
"""

from __future__ import annotations

from contextlib import closing
import argparse
import hashlib
import json
import math
import os
import re
import sqlite3
import sys
from pathlib import Path
from typing import Any, Protocol

from equipops_documents import DEFAULT_STORE, DocumentError, iter_blocks, list_documents

DEFAULT_INDEX_NAME = "search.sqlite3"
DEFAULT_EMBEDDING_MODEL = "text-embedding-3-small"
INDEX_SCHEMA = "1"
DEFAULT_CHUNK_CHARS = 1000
DEFAULT_OVERLAP_CHARS = 160
MAX_INDEX_CHUNKS = 20_000
MAX_QUERY_CHARS = 2_000
MAX_EMBED_BATCH = 64
RRF_K = 60
PROJECT_ROOT = Path(__file__).resolve().parents[1]


class SearchError(ValueError):
    """Invalid search input, index state, or embedding service response."""


class Embedder(Protocol):
    model: str

    def embed_many(self, texts: list[str]) -> list[list[float]]:
        """Return one numeric vector per input, in the original input order."""


class OpenAIEmbedder:
    """OpenAI embedding adapter; loads project-root .env before SDK creation."""

    def __init__(self, model: str | None = None, *, client: Any = None):
        try:
            from dotenv import load_dotenv
        except ImportError as exc:
            raise SearchError("Missing python-dotenv; install requirements.txt.") from exc
        load_dotenv(dotenv_path=PROJECT_ROOT / ".env", override=False)
        self.model = model or os.getenv("OPENAI_EMBEDDING_MODEL", DEFAULT_EMBEDDING_MODEL)
        if not isinstance(self.model, str) or not self.model.strip():
            raise SearchError("OPENAI_EMBEDDING_MODEL must not be blank.")
        if client is None:
            if not os.getenv("OPENAI_API_KEY"):
                raise SearchError("Missing OPENAI_API_KEY in project-root .env.")
            try:
                from openai import OpenAI
            except ImportError as exc:
                raise SearchError("Missing openai; install requirements.txt.") from exc
            client = OpenAI(api_key=os.environ["OPENAI_API_KEY"], timeout=60.0, max_retries=2)
        self._client = client

    def embed_many(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        if len(texts) > MAX_EMBED_BATCH or any(not isinstance(t, str) or not t.strip() for t in texts):
            raise SearchError("Embedding requests require 1–64 nonempty text inputs.")
        try:
            response = self._client.embeddings.create(model=self.model, input=texts)
            items = list(response.data)
            if len(items) != len(texts):
                raise SearchError("Embedding service returned an incorrect vector count.")
            results: list[list[float] | None] = [None] * len(texts)
            for item in items:
                index = item.index
                if not isinstance(index, int) or not 0 <= index < len(texts) or results[index] is not None:
                    raise SearchError("Embedding service returned invalid or duplicate input indexes.")
                results[index] = item.embedding
            if any(value is None for value in results):
                raise SearchError("Embedding service omitted an input vector.")
            return results  # type: ignore[return-value]
        except SearchError:
            raise
        except Exception as exc:
            raise SearchError(f"Embedding request failed ({type(exc).__name__}); check API access and network.") from exc


def _digest(data: Any) -> str:
    raw = json.dumps(data, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _catalog_signature(store: str | Path) -> str:
    """Reflect changes to sources, asset associations, and document revisions."""
    docs = list_documents(store)
    fields = [{"id": doc["id"], "content_digest": doc["content_digest"],
               "title": doc["title"], "format": doc["format"],
               "sources": sorted(doc["sources"], key=lambda s: (s["path"], s["asset_id"] or ""))}
              for doc in docs]
    return _digest(fields)


def _validate_chunk_config(chunk_chars: int, overlap_chars: int) -> None:
    if (not isinstance(chunk_chars, int) or isinstance(chunk_chars, bool)
            or not 200 <= chunk_chars <= 4000):
        raise SearchError("chunk_chars must be between 200 and 4000.")
    if (not isinstance(overlap_chars, int) or isinstance(overlap_chars, bool)
            or overlap_chars < 0 or overlap_chars >= chunk_chars // 2):
        raise SearchError("overlap_chars must be nonnegative and less than half the chunk size.")


def chunk_block(block: dict[str, Any], *, chunk_chars: int = DEFAULT_CHUNK_CHARS,
                overlap_chars: int = DEFAULT_OVERLAP_CHARS) -> list[dict[str, Any]]:
    """Make stable character-window chunks without losing source positions.

    Natural whitespace boundaries are preferred. Overlap is approximate and
    offsets are exclusive-end offsets into Step 3's *original extracted text*.
    """
    _validate_chunk_config(chunk_chars, overlap_chars)
    text = block["text"]
    if not isinstance(text, str):
        raise SearchError("Document block contains non-text content.")
    if not text.strip():
        return []
    result = []
    start = 0
    while start < len(text):
        while start < len(text) and text[start].isspace():
            start += 1
        if start == len(text):
            break
        end = min(start + chunk_chars, len(text))
        if end < len(text):
            boundary = max(text.rfind(" ", start + (chunk_chars * 3 // 5), end),
                           text.rfind("\n", start + (chunk_chars * 3 // 5), end))
            if boundary > start:
                end = boundary
        while end > start and text[end - 1].isspace():
            end -= 1
        if end <= start:
            raise SearchError("Chunker failed to make forward progress.")
        value = text[start:end]
        identity = {"document_id": block["document_id"], "reference": block["reference"],
                    "start": start, "end": end, "sha": hashlib.sha256(value.encode("utf-8")).hexdigest()}
        result.append({"chunk_id": "CHK-" + _digest(identity)[:32].upper(),
                       "document_id": block["document_id"], "reference": block["reference"],
                       "locator": block["locator"], "title": block["title"],
                       "format": block["format"], "asset_ids": sorted(set(block["asset_ids"])),
                       "start_offset": start, "end_offset": end, "text": value})
        if end == len(text):
            break
        next_start = max(start + 1, end - overlap_chars)
        if next_start > 0 and next_start < len(text) and not text[next_start - 1].isspace():
            while next_start < end and not text[next_start].isspace():
                next_start += 1
        start = min(next_start, end)
    return result


def _normalize(vector: Any, *, expected_dimensions: int | None = None) -> list[float]:
    if (not isinstance(vector, (list, tuple)) or not 1 <= len(vector) <= 4096
            or (expected_dimensions is not None and len(vector) != expected_dimensions)):
        raise SearchError("Embedding has missing, unsupported, or inconsistent dimensions.")
    if any(isinstance(x, bool) or not isinstance(x, (float, int)) for x in vector):
        raise SearchError("Embedding contains non-numeric values.")
    values = [float(x) for x in vector]
    if not all(math.isfinite(x) for x in values):
        raise SearchError("Embedding contains non-finite values.")
    length = math.sqrt(sum(x * x for x in values))
    if length <= 1e-12 or not math.isfinite(length):
        raise SearchError("Embedding has zero or invalid magnitude.")
    return [v / length for v in values]


def _index_path(store: str | Path, index_path: str | Path | None) -> Path:
    return Path(index_path) if index_path is not None else Path(store) / DEFAULT_INDEX_NAME


def _connect(path: Path) -> sqlite3.Connection:
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        conn = sqlite3.connect(str(path), timeout=15)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys=ON")
        conn.execute("PRAGMA busy_timeout=15000")
        return conn
    except sqlite3.Error as exc:
        raise SearchError(f"Could not open retrieval index: {exc}") from exc


def _setup(conn: sqlite3.Connection) -> None:
    try:
        conn.executescript("""
            CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS chunks (
                chunk_id TEXT PRIMARY KEY, document_id TEXT NOT NULL, reference TEXT NOT NULL,
                locator TEXT NOT NULL, title TEXT NOT NULL, format TEXT NOT NULL,
                asset_ids TEXT NOT NULL, start_offset INTEGER NOT NULL, end_offset INTEGER NOT NULL,
                text TEXT NOT NULL, embedding TEXT, embed_model TEXT
            );
            CREATE INDEX IF NOT EXISTS idx_chunks_doc ON chunks(document_id);
            CREATE TABLE IF NOT EXISTS chunk_assets (
                chunk_id TEXT NOT NULL REFERENCES chunks(chunk_id) ON DELETE CASCADE,
                asset_id TEXT NOT NULL, PRIMARY KEY (chunk_id, asset_id)
            );
            CREATE INDEX IF NOT EXISTS idx_chunk_assets_asset ON chunk_assets(asset_id);
            CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(
                chunk_id UNINDEXED, title, body, tokenize='unicode61 remove_diacritics 2'
            );
        """)
    except sqlite3.OperationalError as exc:
        if "fts5" in str(exc).lower():
            raise SearchError("This Python SQLite build lacks FTS5; use a Python build with FTS5 enabled.") from exc
        raise SearchError(f"Cannot initialize search index: {exc}") from exc


def _meta(conn: sqlite3.Connection) -> dict[str, str]:
    return {row["key"]: row["value"] for row in conn.execute("SELECT key, value FROM meta")}


def _write_meta(conn: sqlite3.Connection, fields: dict[str, str]) -> None:
    for key, value in fields.items():
        conn.execute("INSERT INTO meta (key, value) VALUES (?, ?) ON CONFLICT(key) DO UPDATE SET value=excluded.value",
                     (key, value))


def _desired(store: str | Path, chunk_chars: int, overlap_chars: int) -> dict[str, dict[str, Any]]:
    desired: dict[str, dict[str, Any]] = {}
    for block in iter_blocks(store):
        for chunk in chunk_block(block, chunk_chars=chunk_chars, overlap_chars=overlap_chars):
            if chunk["chunk_id"] in desired:
                raise SearchError("Chunk ID collision or duplicate source reference.")
            desired[chunk["chunk_id"]] = chunk
            if len(desired) > MAX_INDEX_CHUNKS:
                raise SearchError(f"Index limit of {MAX_INDEX_CHUNKS} chunks exceeded.")
    return desired


def sync_index(*, store: str | Path = DEFAULT_STORE, index_path: str | Path | None = None,
               embedder: Embedder | None = None, rebuild: bool = False,
               chunk_chars: int = DEFAULT_CHUNK_CHARS,
               overlap_chars: int = DEFAULT_OVERLAP_CHARS) -> dict[str, Any]:
    """Synchronize Step 3 documents transactionally; embed only missing chunks.

    `embedder=None` supports offline BM25 indexing without pretending that
    semantic search is available. A subsequent embedding sync fills gaps.
    """
    _validate_chunk_config(chunk_chars, overlap_chars)
    signature = _catalog_signature(store)
    desired = _desired(store, chunk_chars, overlap_chars)
    path = _index_path(store, index_path)
    with closing(_connect(path)) as conn:
        _setup(conn)
        settings = _meta(conn)
        if settings.get("schema_version", INDEX_SCHEMA) != INDEX_SCHEMA:
            raise SearchError("Unsupported search index version; migrate or rebuild with a compatible release.")
        if settings and not rebuild:
            if (settings.get("chunk_chars") != str(chunk_chars)
                    or settings.get("overlap_chars") != str(overlap_chars)):
                raise SearchError("Chunk configuration changed; reindex with --rebuild.")
        existing = {} if rebuild else {row["chunk_id"]: dict(row) for row in conn.execute("SELECT * FROM chunks")}
        prior_model = "" if rebuild else settings.get("embedding_model", "")
        if embedder is not None:
            model = getattr(embedder, "model", None)
            if not isinstance(model, str) or not model.strip():
                raise SearchError("Embedder must expose a nonempty model name.")
            if prior_model and prior_model != model:
                raise SearchError("Embedding model changed; reindex with --rebuild.")
        else:
            model = prior_model
        dimensions = 0 if rebuild else int(settings.get("embedding_dimensions", "0"))
        pending: list[str] = []
        vectors: dict[str, list[float]] = {}
        reused_vectors = 0
        for chunk_id in sorted(desired):
            row = existing.get(chunk_id)
            if row and row["embedding"] is not None and row["embed_model"] == model:
                reused_vectors += 1
            elif embedder is not None:
                pending.append(chunk_id)
        # Collect every API embedding before changing the live index. A failed
        # batch leaves previously indexed documents and FTS rankings untouched.
        for offset in range(0, len(pending), MAX_EMBED_BATCH):
            batch_ids = pending[offset:offset + MAX_EMBED_BATCH]
            raw = embedder.embed_many([desired[key]["text"] for key in batch_ids])  # type: ignore[union-attr]
            if len(raw) != len(batch_ids):
                raise SearchError("Embedder returned an incorrect vector count.")
            for key, vector in zip(batch_ids, raw):
                unit = _normalize(vector, expected_dimensions=dimensions or None)
                if not dimensions:
                    dimensions = len(unit)
                vectors[key] = unit
        # Ensure the source files/catalog were not revised while embedding.
        if _catalog_signature(store) != signature:
            raise SearchError("Documents changed during indexing; retry after ingestion finishes.")
        removed = set(existing) - set(desired)
        added = set(desired) - set(existing)
        metadata_updated = 0
        conn.execute("BEGIN IMMEDIATE")
        try:
            if rebuild:
                conn.execute("DELETE FROM chunks_fts")
                conn.execute("DELETE FROM chunks")
                conn.execute("DELETE FROM meta")
            else:
                for chunk_id in sorted(removed):
                    conn.execute("DELETE FROM chunks_fts WHERE chunk_id=?", (chunk_id,))
                    conn.execute("DELETE FROM chunks WHERE chunk_id=?", (chunk_id,))
            for chunk_id, chunk in sorted(desired.items()):
                row = existing.get(chunk_id)
                assets = json.dumps(chunk["asset_ids"], separators=(",", ":"))
                new_vector = vectors.get(chunk_id)
                embedding = (json.dumps(new_vector, separators=(",", ":")) if new_vector is not None
                             else (row["embedding"] if row is not None else None))
                embed_model = (model if embedding is not None else None)
                fields = (chunk_id, chunk["document_id"], chunk["reference"], chunk["locator"],
                          chunk["title"], chunk["format"], assets, chunk["start_offset"],
                          chunk["end_offset"], chunk["text"], embedding, embed_model)
                if row is None:
                    conn.execute("INSERT INTO chunks VALUES (?,?,?,?,?,?,?,?,?,?,?,?)", fields)
                    conn.execute("INSERT INTO chunks_fts(chunk_id,title,body) VALUES (?,?,?)",
                                 (chunk_id, chunk["title"], chunk["text"]))
                    for asset_id in chunk["asset_ids"]:
                        conn.execute("INSERT INTO chunk_assets(chunk_id,asset_id) VALUES (?,?)", (chunk_id, asset_id))
                else:
                    old_fields = (row["document_id"], row["reference"], row["locator"],
                                  row["title"], row["format"], row["asset_ids"],
                                  row["start_offset"], row["end_offset"], row["text"])
                    new_fields = fields[1:10]
                    if old_fields != new_fields:
                        metadata_updated += 1
                        conn.execute("UPDATE chunks SET document_id=?,reference=?,locator=?,title=?,format=?,asset_ids=?,start_offset=?,end_offset=?,text=? WHERE chunk_id=?",
                                     (*new_fields, chunk_id))
                        if row["title"] != chunk["title"] or row["text"] != chunk["text"]:
                            conn.execute("DELETE FROM chunks_fts WHERE chunk_id=?", (chunk_id,))
                            conn.execute("INSERT INTO chunks_fts(chunk_id,title,body) VALUES (?,?,?)",
                                         (chunk_id, chunk["title"], chunk["text"]))
                        if row["asset_ids"] != assets:
                            conn.execute("DELETE FROM chunk_assets WHERE chunk_id=?", (chunk_id,))
                            for asset_id in chunk["asset_ids"]:
                                conn.execute("INSERT INTO chunk_assets(chunk_id,asset_id) VALUES (?,?)", (chunk_id, asset_id))
                    if row["embedding"] != embedding or row["embed_model"] != embed_model:
                        conn.execute("UPDATE chunks SET embedding=?, embed_model=? WHERE chunk_id=?",
                                     (embedding, embed_model, chunk_id))
            _write_meta(conn, {"schema_version": INDEX_SCHEMA, "chunk_chars": str(chunk_chars),
                               "overlap_chars": str(overlap_chars), "embedding_model": model,
                               "embedding_dimensions": str(dimensions),
                               "catalog_signature": signature})
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        return {"index_path": str(path), "documents": len(list_documents(store)),
                "chunks": len(desired), "added_chunks": len(added),
                "removed_chunks": len(removed), "metadata_updated": metadata_updated,
                "embedded_chunks": len(vectors), "reused_embeddings": reused_vectors,
                "missing_embeddings": len(desired) - reused_vectors - len(vectors),
                "embedding_model": model or None, "lexical_ready": True,
                "semantic_ready": bool(desired) and len(desired) == reused_vectors + len(vectors)}


def index_status(*, store: str | Path = DEFAULT_STORE,
                 index_path: str | Path | None = None) -> dict[str, Any]:
    path = _index_path(store, index_path)
    if not path.is_file():
        return {"index_path": str(path), "exists": False, "stale": True,
                "documents": len(list_documents(store)), "chunks": 0,
                "embedded_chunks": 0, "missing_embeddings": 0}
    with closing(_connect(path)) as conn:
        try:
            settings = _meta(conn)
            if not settings:
                return {"index_path": str(path), "exists": False, "stale": True,
                        "documents": len(list_documents(store)), "chunks": 0,
                        "embedded_chunks": 0, "missing_embeddings": 0}
            if settings.get("schema_version") != INDEX_SCHEMA:
                raise SearchError("Index has unsupported or missing schema; rebuild it.")
            count = conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]
            embedded = conn.execute("SELECT COUNT(*) FROM chunks WHERE embedding IS NOT NULL").fetchone()[0]
            signature = _catalog_signature(store)
        except sqlite3.Error as exc:
            raise SearchError(f"Cannot inspect search index: {exc}") from exc
    return {"index_path": str(path), "exists": True, "stale": signature != settings["catalog_signature"],
            "documents": len(list_documents(store)), "chunks": count,
            "embedded_chunks": embedded, "missing_embeddings": count - embedded,
            "embedding_model": settings.get("embedding_model") or None,
            "chunk_chars": int(settings["chunk_chars"]), "overlap_chars": int(settings["overlap_chars"]),
            "lexical_ready": True, "semantic_ready": bool(count) and count == embedded}


def _fts_query(query: str) -> str:
    words = re.findall(r"[^\W_]+", query.casefold(), flags=re.UNICODE)
    if not words:
        raise SearchError("Search query must contain at least one letter or digit.")
    # Quotes neutralize FTS operators and turn each term into a safe literal.
    return " OR ".join('"' + word.replace('"', '""') + '"' for word in dict.fromkeys(words[:24]))


def _validate_asset(asset_id: str | None) -> str | None:
    if asset_id is None:
        return None
    if not isinstance(asset_id, str) or not re.fullmatch(r"[A-Z][A-Z0-9_-]{1,19}", asset_id.strip().upper()):
        raise SearchError("Invalid equipment ID filter.")
    return asset_id.strip().upper()


def _ranked_lexical(conn: sqlite3.Connection, query: str, asset_id: str | None,
                    candidate_limit: int) -> list[tuple[str, float]]:
    where = " AND EXISTS (SELECT 1 FROM chunk_assets a WHERE a.chunk_id=c.chunk_id AND a.asset_id=?)" if asset_id else ""
    rows = conn.execute(
        "SELECT c.chunk_id, bm25(chunks_fts, 0.0, 2.0, 1.0) AS rank "
        "FROM chunks_fts JOIN chunks c ON chunks_fts.chunk_id=c.chunk_id "
        "WHERE chunks_fts MATCH ?" + where + " ORDER BY rank ASC, c.chunk_id ASC LIMIT ?",
        (_fts_query(query), *((asset_id,) if asset_id else ()), candidate_limit),
    ).fetchall()
    return [(row["chunk_id"], float(row["rank"])) for row in rows]


def _ranked_semantic(conn: sqlite3.Connection, vector: list[float], asset_id: str | None,
                     model: str, candidate_limit: int) -> list[tuple[str, float]]:
    sql = "SELECT c.chunk_id, c.embedding FROM chunks c WHERE c.embedding IS NOT NULL AND c.embed_model=?"
    args: list[Any] = [model]
    if asset_id:
        sql += " AND EXISTS (SELECT 1 FROM chunk_assets a WHERE a.chunk_id=c.chunk_id AND a.asset_id=?)"
        args.append(asset_id)
    matches = []
    for row in conn.execute(sql, args):
        try:
            candidate = _normalize(json.loads(row["embedding"]), expected_dimensions=len(vector))
        except (ValueError, TypeError) as exc:
            raise SearchError(f"Corrupt stored embedding for {row['chunk_id']}.") from exc
        score = sum(x * y for x, y in zip(vector, candidate))
        matches.append((row["chunk_id"], score))
    matches.sort(key=lambda item: (-item[1], item[0]))
    return matches[:candidate_limit]


def search_documents(query: str, *, store: str | Path = DEFAULT_STORE,
                     index_path: str | Path | None = None, mode: str = "hybrid",
                     embedder: Embedder | None = None, asset_id: str | None = None,
                     limit: int = 5, min_similarity: float = -1.0) -> list[dict[str, Any]]:
    """Retrieve passages with exact Step 3 source references; never generate an answer."""
    if not isinstance(query, str) or not query.strip() or len(query) > MAX_QUERY_CHARS:
        raise SearchError(f"Query must contain 1–{MAX_QUERY_CHARS} characters.")
    if mode not in {"lexical", "semantic", "hybrid"}:
        raise SearchError("Mode must be lexical, semantic, or hybrid.")
    if not isinstance(limit, int) or isinstance(limit, bool) or not 1 <= limit <= 20:
        raise SearchError("Result limit must be between 1 and 20.")
    if not isinstance(min_similarity, (float, int)) or not -1.0 <= min_similarity <= 1.0:
        raise SearchError("min_similarity must be between -1 and 1.")
    asset_id = _validate_asset(asset_id)
    _fts_query(query)  # Validate queries even if semantic-only.
    status = index_status(store=store, index_path=index_path)
    if not status["exists"]:
        raise SearchError("No search index yet. Run the index command first.")
    if status["stale"]:
        raise SearchError("Document catalog changed; rerun the index command before searching.")
    if mode != "lexical":
        if status["missing_embeddings"] or not status["embedding_model"]:
            raise SearchError("Semantic index is incomplete; run index without --lexical-only.")
        if embedder is None:
            embedder = OpenAIEmbedder()
        if embedder.model != status["embedding_model"]:
            raise SearchError("Query embedding model differs from the index; use the indexed model or rebuild.")
        vector = _normalize(embedder.embed_many([query])[0],
                            expected_dimensions=None)  # Dimensional check against stored vectors below.
    else:
        vector = None
    candidate_limit = max(50, limit * 10)
    path = _index_path(store, index_path)
    with closing(_connect(path)) as conn:
        lexical = (_ranked_lexical(conn, query, asset_id, candidate_limit)
                   if mode in {"lexical", "hybrid"} else [])
        semantic = (_ranked_semantic(conn, vector, asset_id, status["embedding_model"], candidate_limit)
                    if mode in {"semantic", "hybrid"} else [])
        ranks: dict[str, dict[str, Any]] = {}
        for position, (key, value) in enumerate(lexical, 1):
            ranks.setdefault(key, {})["lexical_rank"] = position
            ranks[key]["bm25"] = value
        for position, (key, value) in enumerate(semantic, 1):
            ranks.setdefault(key, {})["semantic_rank"] = position
            ranks[key]["similarity"] = round(value, 6)
        if min_similarity > -1 and mode != "lexical":
            ranks = {key: data for key, data in ranks.items()
                     if data.get("similarity", -2) >= min_similarity}
        for key, info in ranks.items():
            if mode == "hybrid":
                info["score"] = sum(1.0 / (RRF_K + info[rank])
                                    for rank in ("lexical_rank", "semantic_rank") if rank in info)
            elif mode == "semantic":
                info["score"] = info["similarity"]
            else:
                info["score"] = -info["bm25"]
        winners = sorted(ranks, key=lambda key: (-ranks[key]["score"], key))[:limit]
        results: list[dict[str, Any]] = []
        for key in winners:
            row = conn.execute("SELECT * FROM chunks WHERE chunk_id=?", (key,)).fetchone()
            if row is None:
                raise SearchError("Search index is inconsistent; rebuild it.")
            info = ranks[key]
            results.append({"chunk_id": key, "document_id": row["document_id"],
                            "title": row["title"], "format": row["format"],
                            "asset_ids": json.loads(row["asset_ids"]),
                            "reference": row["reference"], "locator": row["locator"],
                            "start_offset": row["start_offset"], "end_offset": row["end_offset"],
                            "text": row["text"], "score": round(info["score"], 8),
                            "lexical_rank": info.get("lexical_rank"),
                            "semantic_rank": info.get("semantic_rank"),
                            "similarity": info.get("similarity")})
        return results


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="EquipOps AI persistent semantic / hybrid document search (Step 4/24)")
    parser.add_argument("--store", type=Path, default=DEFAULT_STORE, help="Step 3 document store")
    parser.add_argument("--db", type=Path, default=None, help="Optional SQLite retrieval-index path")
    sub = parser.add_subparsers(dest="command", required=True)
    index = sub.add_parser("index", help="Synchronize the index from Step 3 ingested documents")
    index.add_argument("--lexical-only", action="store_true", help="Offline FTS5 index; embeddings can be added later")
    index.add_argument("--rebuild", action="store_true", help="Recreate the index when chunk or model settings change")
    index.add_argument("--chunk-chars", type=int, default=DEFAULT_CHUNK_CHARS)
    index.add_argument("--overlap-chars", type=int, default=DEFAULT_OVERLAP_CHARS)
    search = sub.add_parser("search", help="Find passages with document references and offsets")
    search.add_argument("query", help="Question or technical search terms")
    search.add_argument("--mode", choices=("lexical", "semantic", "hybrid"), default="hybrid")
    search.add_argument("--asset", help="Filter results by an existing indexed equipment link")
    search.add_argument("--limit", type=int, default=5)
    search.add_argument("--min-similarity", type=float, default=-1.0)
    sub.add_parser("status", help="Inspect index coverage and freshness")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        if args.command == "index":
            result = sync_index(store=args.store, index_path=args.db,
                                embedder=None if args.lexical_only else OpenAIEmbedder(),
                                rebuild=args.rebuild, chunk_chars=args.chunk_chars,
                                overlap_chars=args.overlap_chars)
        elif args.command == "search":
            result = {"query": args.query, "mode": args.mode,
                      "results": search_documents(args.query, store=args.store,
                                                  index_path=args.db, mode=args.mode,
                                                  asset_id=args.asset, limit=args.limit,
                                                  min_similarity=args.min_similarity)}
        else:
            result = index_status(store=args.store, index_path=args.db)
        print(json.dumps(result, indent=2, ensure_ascii=False))
        return 0
    except (SearchError, DocumentError, sqlite3.Error, OSError) as exc:
        print(f"EquipOps search error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
