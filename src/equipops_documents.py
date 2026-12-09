"""EquipOps AI Step 3/24: local technical-document ingestion and provenance.

Read text-native PDF, DOCX, and TXT manuals, validate and normalize their
contents, link them to EXISTING Step 1 equipment IDs, and persist stable
content-addressed documents with source locators for future search/RAG.

This module neither calls a model nor sends document text to a provider.
It exposes `iter_blocks()` as the input interface for Step 4 indexing.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import tempfile
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

from equipops_core import DEFAULT_DATA_PATH, EquipOpsError, load_state

CATALOG_SCHEMA = 1
DEFAULT_STORE = Path("data/documents")
SUPPORTED_TYPES = frozenset({".pdf", ".docx", ".txt"})
DOC_ID_PATTERN = re.compile(r"DOC-[A-F0-9]{24}\Z")
MAX_SOURCE_BYTES = 25 * 1024 * 1024
MAX_TEXT_CHARS = 2_000_000
MAX_PDF_PAGES = 300
MAX_DOCX_UNCOMPRESSED_BYTES = 100 * 1024 * 1024
MAX_DOCX_MEMBERS = 1500
MAX_BATCH_FILES = 250


class DocumentError(ValueError):
    """Invalid input, unsupported content, or a damaged document catalog."""


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _canonical_bytes(value: Any) -> bytes:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")


def _digest(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _validate_id(doc_id: str) -> str:
    if not isinstance(doc_id, str) or not DOC_ID_PATTERN.fullmatch(doc_id):
        raise DocumentError("Invalid document ID; expected DOC- followed by 24 hexadecimal characters.")
    return doc_id


def _atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary: str | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=path.parent,
            prefix=".equipops-doc-", suffix=".tmp", delete=False,
        ) as handle:
            temporary = handle.name
            json.dump(value, handle, ensure_ascii=False, sort_keys=True, indent=2)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        if temporary and os.path.exists(temporary):
            os.unlink(temporary)


def _read_json(path: Path) -> Any:
    try:
        with path.open("r", encoding="utf-8") as handle:
            return json.load(handle)
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise DocumentError(f"Could not read {path}: {exc}") from exc


def _catalog_path(store: str | Path) -> Path:
    return Path(store) / "catalog.json"


def load_catalog(store: str | Path = DEFAULT_STORE) -> dict[str, Any]:
    """Read the document manifest without modifying disk; empty if absent."""
    path = _catalog_path(store)
    if not path.exists():
        return {"schema_version": CATALOG_SCHEMA, "documents": {}}
    catalog = _read_json(path)
    if (not isinstance(catalog, dict) or catalog.get("schema_version") != CATALOG_SCHEMA
            or not isinstance(catalog.get("documents"), dict)):
        raise DocumentError("Unsupported or corrupt document catalog schema.")
    for key, entry in catalog["documents"].items():
        _validate_id(key)
        if (not isinstance(entry, dict) or entry.get("id") != key
                or not isinstance(entry.get("sha256"), str)
                or len(entry["sha256"]) != 64
                or not isinstance(entry.get("sources"), list)
                or not isinstance(entry.get("content_digest"), str)):
            raise DocumentError(f"Corrupt document catalog entry: {key}.")
    return catalog


def _blocks_path(store: str | Path, doc_id: str) -> Path:
    return Path(store) / "blocks" / f"{_validate_id(doc_id)}.json"


def load_blocks(store: str | Path, doc_id: str) -> list[dict[str, Any]]:
    """Load verified extracted blocks, each with a stable citation locator."""
    entry = get_document(store, doc_id)
    payload = _read_json(_blocks_path(store, doc_id))
    if (not isinstance(payload, dict) or payload.get("schema_version") != CATALOG_SCHEMA
            or payload.get("document_id") != doc_id
            or payload.get("sha256") != entry["sha256"]
            or not isinstance(payload.get("blocks"), list)
            or _digest(_canonical_bytes(payload)) != entry["content_digest"]):
        raise DocumentError(f"Document content is missing or corrupted: {doc_id}.")
    return payload["blocks"]


def _clean(text: str) -> str:
    """Preserve case, numbers, and layout breaks; remove unsafe control chars."""
    if not isinstance(text, str):
        raise DocumentError("Text extractor returned a non-text value.")
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = "".join(ch for ch in text if ch in "\n\t" or ord(ch) >= 32)
    return re.sub(r"\n{4,}", "\n\n\n", text).strip()


def _source_bytes(source: Path) -> bytes:
    if not source.is_file() or source.is_symlink():
        raise DocumentError(f"File does not exist or is a symbolic link: {source}.")
    if source.suffix.lower() not in SUPPORTED_TYPES:
        raise DocumentError(f"Unsupported file type {source.suffix!r}. Use PDF, DOCX, or TXT.")
    try:
        size = source.stat().st_size
        if not 0 < size <= MAX_SOURCE_BYTES:
            raise DocumentError(f"File must be between 1 byte and {MAX_SOURCE_BYTES} bytes.")
        content = source.read_bytes()
    except OSError as exc:
        raise DocumentError(f"Could not read file {source}: {exc}") from exc
    if not 0 < len(content) <= MAX_SOURCE_BYTES:
        raise DocumentError("Input file changed during reading or exceeded the size limit.")
    return content


def _text_blocks(raw: bytes) -> tuple[list[dict[str, Any]], list[str], int | None]:
    if raw.startswith((b"\xff\xfe", b"\xfe\xff")):
        codec = "utf-16"
    else:
        codec = "utf-8-sig"
    try:
        contents = raw.decode(codec)
    except UnicodeDecodeError as exc:
        raise DocumentError("TXT must use UTF-8 or BOM-marked UTF-16 (no lossy decoding).") from exc
    if "\x00" in contents:
        raise DocumentError("TXT appears to contain binary data (NUL bytes).")
    lines = contents.replace("\r\n", "\n").replace("\r", "\n").split("\n")
    blocks: list[dict[str, Any]] = []
    first: int | None = None
    pending: list[str] = []

    def flush(end_line: int) -> None:
        nonlocal first, pending
        if pending and first is not None:
            text = _clean("\n".join(pending))
            if text:
                blocks.append({"locator": f"lines:{first}-{end_line}",
                               "kind": "txt_paragraph", "line_start": first,
                               "line_end": end_line, "text": text})
        first, pending = None, []

    for index, line in enumerate(lines, 1):
        if line.strip():
            if first is None:
                first = index
            pending.append(line)
        else:
            flush(index - 1)
    flush(len(lines))
    return blocks, [], None


def _pdf_blocks(source: Path) -> tuple[list[dict[str, Any]], list[str], int]:
    try:
        from pypdf import PdfReader
    except ImportError as exc:
        raise DocumentError("Missing pypdf. Install dependencies with: python -m pip install -r requirements.txt") from exc
    try:
        reader = PdfReader(str(source), strict=False)
        if reader.is_encrypted:
            raise DocumentError("Password-protected PDFs are not supported; provide a decrypted copy.")
        page_count = len(reader.pages)
        if page_count > MAX_PDF_PAGES:
            raise DocumentError(f"PDF has {page_count} pages; maximum is {MAX_PDF_PAGES}.")
        blocks = []
        warnings = []
        for i, page in enumerate(reader.pages, 1):
            text = _clean(page.extract_text() or "")
            if text:
                blocks.append({"locator": f"page:{i}", "kind": "pdf_page",
                               "page": i, "text": text})
            else:
                warnings.append(f"Page {i} has no extractable text; scanned pages require OCR.")
        return blocks, warnings, page_count
    except DocumentError:
        raise
    except Exception as exc:
        raise DocumentError(f"Cannot extract PDF text from {source.name}: {exc}") from exc


def _docx_blocks(source: Path) -> tuple[list[dict[str, Any]], list[str], None]:
    try:
        from docx import Document
        from docx.table import Table
        from docx.text.paragraph import Paragraph
    except ImportError as exc:
        raise DocumentError("Missing python-docx. Install from requirements.txt.") from exc
    try:
        with zipfile.ZipFile(source) as archive:
            members = archive.infolist()
            if (len(members) > MAX_DOCX_MEMBERS or
                    sum(item.file_size for item in members) > MAX_DOCX_UNCOMPRESSED_BYTES):
                raise DocumentError("DOCX has excessive uncompressed content; refusing to unpack.")
        document = Document(str(source))
        blocks: list[dict[str, Any]] = []
        table_number = 0
        for ordinal, item in enumerate(document.iter_inner_content(), 1):
            if isinstance(item, Paragraph):
                text = _clean(item.text)
                if text:
                    blocks.append({"locator": f"paragraph:{ordinal}",
                                   "kind": "docx_paragraph", "text": text})
            elif isinstance(item, Table):
                table_number += 1
                for row_number, row in enumerate(item.rows, 1):
                    cells = [_clean(cell.text) for cell in row.cells]
                    if any(cells):
                        blocks.append({"locator": f"table:{table_number}:row:{row_number}",
                                       "kind": "docx_table_row", "text": " | ".join(cells)})
        return blocks, [], None
    except DocumentError:
        raise
    except Exception as exc:
        raise DocumentError(f"Cannot extract DOCX text from {source.name}: {exc}") from exc


def _extract(source: Path, data: bytes) -> tuple[list[dict[str, Any]], list[str], int | None]:
    if source.suffix.lower() == ".txt":
        blocks, warnings, pages = _text_blocks(data)
    elif source.suffix.lower() == ".pdf":
        blocks, warnings, pages = _pdf_blocks(source)
    else:
        blocks, warnings, pages = _docx_blocks(source)
    if len(blocks) > 100_000 or sum(len(block["text"]) for block in blocks) > MAX_TEXT_CHARS:
        raise DocumentError("Extracted text exceeds the document-ingestion limits.")
    if sum(char.isalnum() for block in blocks for char in block["text"]) < 12:
        raise DocumentError(
            "Document contains insufficient extractable text. Image-only/scanned PDF files require OCR."
        )
    if len({block["locator"] for block in blocks}) != len(blocks):
        raise DocumentError("Extractor produced duplicate source locators.")
    return blocks, warnings, pages


def _resolve_asset(asset_id: str | None, data_path: str | Path) -> str | None:
    if asset_id is None:
        return None
    if not isinstance(asset_id, str) or not re.fullmatch(r"[A-Z][A-Z0-9_-]{1,19}", asset_id.strip().upper()):
        raise DocumentError("Invalid asset ID.")
    normalized = asset_id.strip().upper()
    try:
        state = load_state(data_path)
    except EquipOpsError as exc:
        raise DocumentError(f"Cannot verify asset ID: {exc}") from exc
    if normalized not in state["assets"]:
        raise DocumentError(f"Unknown equipment ID {normalized}; register it in Step 1 first.")
    return normalized


def _public(entry: dict[str, Any]) -> dict[str, Any]:
    result = dict(entry)
    result["asset_ids"] = sorted({src["asset_id"] for src in entry["sources"] if src["asset_id"]})
    result["source_count"] = len(entry["sources"])
    return result


def ingest_file(source: str | Path, *, store: str | Path = DEFAULT_STORE,
                asset_id: str | None = None,
                data_path: str | Path = DEFAULT_DATA_PATH) -> dict[str, Any]:
    """Import or relink a file; deduplicate by content, not by filename.

    A source's link to its previous content is replaced on re-import.
    A content blob may be shared by multiple source paths or equipment IDs.
    Existing catalog records are not changed on extraction failure.
    """
    path = Path(source)
    content = _source_bytes(path)
    verified_asset = _resolve_asset(asset_id, data_path)
    resolved_path = str(path.resolve())
    sha = _digest(content)
    doc_id = f"DOC-{sha[:24].upper()}"
    catalog = load_catalog(store)
    documents = catalog["documents"]
    previous_id: str | None = None
    previous_asset: str | None = None
    for current_id, entry in documents.items():
        for linked in entry["sources"]:
            if linked["path"] == resolved_path:
                previous_id = current_id
                previous_asset = linked["asset_id"]
                break
        if previous_id:
            break
    associated_asset = verified_asset if asset_id is not None else previous_asset
    prior_entry = documents.get(doc_id)
    new_content = prior_entry is None
    if prior_entry is not None and prior_entry["sha256"] != sha:
        raise DocumentError("Document ID hash collision; refusing to overwrite existing content.")
    if not new_content:
        load_blocks(store, doc_id)  # Reject a damaged blob rather than silently skipping extraction.
        entry = prior_entry
    else:
        blocks, warnings, pages = _extract(path, content)
        payload = {"schema_version": CATALOG_SCHEMA, "document_id": doc_id,
                   "sha256": sha, "blocks": blocks}
        entry = {"id": doc_id, "title": path.stem, "format": path.suffix.lower()[1:],
                 "sha256": sha, "size_bytes": len(content), "blocks_count": len(blocks),
                 "characters": sum(len(block["text"]) for block in blocks),
                 "page_count": pages, "warnings": warnings,
                 "extracted_at": _utc_now(), "content_digest": _digest(_canonical_bytes(payload)),
                 "sources": []}

    # A source path points to at most one content revision. Work in memory until
    # the new blob is successfully written, then atomically update the manifest.
    if previous_id is not None and previous_id != doc_id:
        old = documents[previous_id]
        old["sources"] = [src for src in old["sources"] if src["path"] != resolved_path]
        if not old["sources"]:
            del documents[previous_id]
    documents[doc_id] = entry
    existing = next((src for src in entry["sources"] if src["path"] == resolved_path), None)
    source_updated = False
    if existing is None:
        entry["sources"].append({"path": resolved_path, "asset_id": associated_asset})
        source_updated = True
    elif existing["asset_id"] != associated_asset:
        existing["asset_id"] = associated_asset
        source_updated = True

    if new_content:
        _atomic_json(_blocks_path(store, doc_id), payload)
    if new_content or source_updated or (previous_id is not None and previous_id != doc_id):
        _atomic_json(_catalog_path(store), catalog)
    if previous_id is not None and previous_id != doc_id and previous_id not in documents:
        _blocks_path(store, previous_id).unlink(missing_ok=True)
    status = ("revised" if previous_id is not None and previous_id != doc_id
              else "added" if new_content
              else "linked" if source_updated else "unchanged")
    return {"status": status, "document": _public(entry),
            "replaced_document_id": previous_id if status == "revised" else None}


def list_documents(store: str | Path = DEFAULT_STORE,
                   *, asset_id: str | None = None) -> list[dict[str, Any]]:
    entries = [_public(entry) for entry in load_catalog(store)["documents"].values()]
    if asset_id is not None:
        needle = asset_id.strip().upper()
        entries = [entry for entry in entries if needle in entry["asset_ids"]]
    return sorted(entries, key=lambda entry: entry["id"])


def get_document(store: str | Path, doc_id: str) -> dict[str, Any]:
    doc_id = _validate_id(doc_id)
    entry = load_catalog(store)["documents"].get(doc_id)
    if entry is None:
        raise DocumentError(f"Unknown document: {doc_id}.")
    return _public(entry)


def iter_blocks(store: str | Path = DEFAULT_STORE, *,
                asset_id: str | None = None) -> Iterator[dict[str, Any]]:
    """Stable retrieval/indexing boundary for Step 4 and grounded citations.

    Each item includes document ID, source locator, unaltered text and linked
    equipment IDs. It is locally stored; this module never calls an LLM.
    """
    for entry in list_documents(store, asset_id=asset_id):
        for block in load_blocks(store, entry["id"]):
            yield {"document_id": entry["id"], "title": entry["title"],
                   "format": entry["format"], "asset_ids": entry["asset_ids"],
                   "reference": f"{entry['id']}#{block['locator']}", **block}


def remove_document(store: str | Path, doc_id: str) -> dict[str, Any]:
    doc_id = _validate_id(doc_id)
    catalog = load_catalog(store)
    if doc_id not in catalog["documents"]:
        raise DocumentError(f"Unknown document: {doc_id}.")
    removed = _public(catalog["documents"].pop(doc_id))
    _atomic_json(_catalog_path(store), catalog)
    _blocks_path(store, doc_id).unlink(missing_ok=True)
    return {"removed": removed["id"], "source_count": removed["source_count"]}


def document_stats(store: str | Path = DEFAULT_STORE) -> dict[str, Any]:
    entries = list_documents(store)
    return {"documents": len(entries), "linked_assets": len({a for d in entries for a in d["asset_ids"]}),
            "source_files": sum(d["source_count"] for d in entries),
            "extracted_blocks": sum(d["blocks_count"] for d in entries),
            "extracted_characters": sum(d["characters"] for d in entries),
            "formats": {suffix: sum(e["format"] == suffix for e in entries)
                        for suffix in sorted({e["format"] for e in entries})}}


def _candidate_files(path: Path, recursive: bool) -> tuple[list[Path], int]:
    if path.is_file():
        return [path], 0
    if not path.is_dir():
        raise DocumentError(f"Not a file or folder: {path}.")
    paths = (path.rglob("*") if recursive else path.iterdir())
    files, skipped = [], 0
    for child in paths:
        if child.is_symlink() or not child.is_file():
            continue
        if child.suffix.lower() in SUPPORTED_TYPES:
            files.append(child)
            if len(files) > MAX_BATCH_FILES:
                raise DocumentError(f"Import batches may contain at most {MAX_BATCH_FILES} supported files.")
        else:
            skipped += 1
    return sorted(files), skipped


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="EquipOps AI technical-document ingestion (Step 3/24)")
    parser.add_argument("--store", type=Path, default=DEFAULT_STORE,
                        help="Local document store (default data/documents)")
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA_PATH,
                        help="Step 1 equipment store for validating --asset")
    commands = parser.add_subparsers(dest="command", required=True)
    ingest = commands.add_parser("ingest", help="Import a PDF, DOCX, TXT file or a folder")
    ingest.add_argument("path", type=Path)
    ingest.add_argument("--asset", help="Associate with an existing Step 1 equipment ID")
    ingest.add_argument("--recursive", action="store_true", help="Include subfolders")
    list_cmd = commands.add_parser("list", help="List cataloged documents")
    list_cmd.add_argument("--asset", help="Filter by linked equipment ID")
    inspect_cmd = commands.add_parser("inspect", help="View metadata and source-located text excerpts")
    inspect_cmd.add_argument("id")
    inspect_cmd.add_argument("--limit", type=int, default=5)
    commands.add_parser("stats", help="Document and source statistics")
    delete = commands.add_parser("remove", help="Delete a document and its extracted text")
    delete.add_argument("id")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        if args.command == "ingest":
            files, skipped = _candidate_files(args.path, args.recursive)
            if not files:
                raise DocumentError("No supported PDF, DOCX, or TXT files found.")
            result: dict[str, Any] = {"documents": [], "errors": [], "skipped_unsupported": skipped}
            for path in files:
                try:
                    result["documents"].append(ingest_file(
                        path, store=args.store, asset_id=args.asset, data_path=args.data))
                except (DocumentError, EquipOpsError) as exc:
                    result["errors"].append({"path": str(path), "error": str(exc)})
            if len(files) == 1 and not result["errors"]:
                output = result["documents"][0]
            else:
                output = result
            code = 1 if result["errors"] and result["documents"] else 2 if result["errors"] else 0
        elif args.command == "list":
            output = list_documents(args.store, asset_id=args.asset)
            code = 0
        elif args.command == "stats":
            output = document_stats(args.store)
            code = 0
        elif args.command == "inspect":
            if not 1 <= args.limit <= 50:
                raise DocumentError("--limit must be between 1 and 50.")
            entry = get_document(args.store, args.id)
            excerpts = [{"reference": f"{entry['id']}#{block['locator']}",
                         "text": block["text"][:300]}
                        for block in load_blocks(args.store, args.id)[:args.limit]]
            output = {"document": entry, "excerpts": excerpts,
                      "excerpts_truncated": entry["blocks_count"] > args.limit}
            code = 0
        else:
            output = remove_document(args.store, args.id)
            code = 0
        print(json.dumps(output, ensure_ascii=False, indent=2))
        return code
    except (DocumentError, EquipOpsError, OSError) as exc:
        print(f"EquipOps documents error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
