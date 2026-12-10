"""Step 19: localhost-only FastAPI facade for existing EquipOps services.

No new fleet store, no credentials in API requests and no implied authorization.
Step 20 must add authentication/authorization before any network exposure.
"""
from __future__ import annotations

import argparse
import json
from contextlib import contextmanager
from datetime import date
from pathlib import Path
from typing import Any, Callable, Iterator

from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.encoders import jsonable_encoder
from pydantic import BaseModel, Field, ConfigDict

from equipops_database import DEFAULT_DB_PATH, load_database_state, available_assets
from equipops_documents import DEFAULT_STORE, document_stats, list_documents
from equipops_dashboard import (fleet, rental, maintenance, import_document,
                                temporary_upload, upload_bytes, DashboardError)
from equipops_search import index_status, search_documents
from equipops_multimodal import (start as session_start, history as session_history,
                                  ask as session_ask, memory as session_memory,
                                  attach_image, attach_audio)
from equipops_agent import run_tool, AgentError

MAX_UPLOAD_BYTES = 20 * 1024 * 1024


class StrictModel(BaseModel):
    model_config = ConfigDict(extra='forbid', str_strip_whitespace=True)


class QuoteRequest(StrictModel):
    asset_id: str = Field(min_length=1, max_length=80)
    start: date
    end: date


class SessionRequest(StrictModel):
    asset_id: str = Field(min_length=1, max_length=80)
    remember: bool = False


class QuestionRequest(StrictModel):
    question: str = Field(min_length=1, max_length=1500)


class MemoryRequest(StrictModel):
    enabled: bool


class ApiConfig:
    def __init__(self, *, db_path: str | Path = DEFAULT_DB_PATH,
                 store: str | Path = DEFAULT_STORE,
                 uploads: str | Path | None = None,
                 ask_agent: Callable[..., dict[str, Any]] | None = None,
                 image_processor: Callable[..., dict[str, Any]] | None = None,
                 audio_processor: Callable[..., dict[str, Any]] | None = None) -> None:
        self.db_path = Path(db_path)
        self.store = Path(store)
        self.uploads = Path(uploads) if uploads is not None else Path(__file__).resolve().parents[1] / 'data' / 'api_uploads'
        self.ask_agent = ask_agent
        self.image_processor = image_processor
        self.audio_processor = audio_processor


def _failure(exc: Exception) -> HTTPException:
    """Sanitize errors. Never return stack traces, secrets or arbitrary file paths."""
    if isinstance(exc, (ValueError, TypeError, KeyError)):
        return HTTPException(422, detail={'error': type(exc).__name__, 'message': str(exc)[:240]})
    if isinstance(exc, FileNotFoundError):
        return HTTPException(503, detail='Required local data is missing. Initialize the database or index.')
    return HTTPException(500, detail='Operation failed. Check the local server logs.')


def _perform(func: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
    try:
        return func(*args, **kwargs)
    except HTTPException:
        raise
    except Exception as exc:
        raise _failure(exc) from exc


def _interval(start: date, end: date) -> tuple[str, str]:
    from equipops_dashboard import period
    return period(start, end)


async def _bounded_upload(upload: UploadFile) -> bytes:
    """Read at most one byte beyond the ceiling; close upload under all conditions."""
    try:
        content = await upload.read(MAX_UPLOAD_BYTES + 1)
        if not content or len(content) > MAX_UPLOAD_BYTES:
            raise HTTPException(413, 'Upload must be between 1 byte and 20 MB.')
        return content
    finally:
        await upload.close()


def create_app(*, db_path: str | Path = DEFAULT_DB_PATH,
               store: str | Path = DEFAULT_STORE,
               uploads: str | Path | None = None,
               ask_agent: Callable[..., dict[str, Any]] | None = None,
               image_processor: Callable[..., dict[str, Any]] | None = None,
               audio_processor: Callable[..., dict[str, Any]] | None = None) -> FastAPI:
    """Application factory. Inject isolated stores and mocked AI for offline tests."""
    config = ApiConfig(db_path=db_path, store=store, uploads=uploads,
                       ask_agent=ask_agent, image_processor=image_processor,
                       audio_processor=audio_processor)
    app = FastAPI(title='EquipOps AI Local API', version='0.19.0',
                  description='Local development API. No authentication: do not expose publicly.')
    app.state.equipops = config

    @app.get('/health')
    def health() -> dict[str, str]:
        return {'status': 'ok', 'service': 'equipops-ai', 'mode': 'local-development'}

    @app.get('/ready')
    def ready() -> dict[str, Any]:
        try:
            state = load_database_state(config.db_path)
        except Exception as exc:
            raise HTTPException(503, detail='Fleet database is not ready.') from exc
        return {'ready': True, 'asset_count': len(state['assets'])}

    @app.get('/api/v1/fleet')
    def fleet_summary() -> dict[str, Any]:
        return _perform(fleet, config.db_path)

    @app.get('/api/v1/assets')
    def assets(category: str | None = Query(None, max_length=80)) -> dict[str, Any]:
        payload = _perform(fleet, config.db_path)
        items = payload['assets']
        if category is not None:
            items = [a for a in items if a['category'] == category]
        return {'items': items, 'count': len(items)}

    @app.get('/api/v1/availability')
    def availability(start: date, end: date,
                     category: str | None = Query(None, max_length=80)) -> dict[str, Any]:
        first, last = _perform(_interval, start, end)
        rows = _perform(available_assets, config.db_path, first, last, category=category)
        return {'start': first, 'end': last, 'count': len(rows), 'assets': rows}

    @app.post('/api/v1/quotes')
    def quote(body: QuoteRequest) -> dict[str, Any]:
        first, last = _perform(_interval, body.start, body.end)
        return _perform(run_tool, 'rental_quote', {'asset_id': body.asset_id, 'start': first, 'end': last},
                        db_path=config.db_path, store=config.store)

    @app.get('/api/v1/rentals/report')
    def rentals_report(start: date, end: date,
                       category: str | None = Query(None, max_length=80)) -> dict[str, Any]:
        return _perform(rental, start, end, db_path=config.db_path, category=category)

    @app.get('/api/v1/maintenance')
    def maintenance_report(as_of: date | None = None) -> dict[str, Any]:
        return _perform(maintenance, db_path=config.db_path, as_of=as_of)

    @app.get('/api/v1/documents')
    def documents() -> dict[str, Any]:
        return _perform(lambda: {'stats': document_stats(config.store),
                                 'documents': list_documents(config.store)})

    @app.post('/api/v1/documents/upload')
    async def document_upload(file: UploadFile = File(...)) -> dict[str, Any]:
        payload = await _bounded_upload(file)
        return _perform(import_document, file.filename or '', payload,
                        store=config.store, uploads=config.uploads)

    @app.get('/api/v1/search')
    def search(q: str = Query(min_length=1, max_length=500),
               mode: str = Query('lexical', pattern='^(lexical|hybrid|semantic)$')) -> dict[str, Any]:
        return _perform(search_documents, q, store=config.store, mode=mode)

    @app.get('/api/v1/index/status')
    def document_index_status() -> dict[str, Any]:
        return _perform(index_status, store=config.store)

    @app.post('/api/v1/sessions', status_code=201)
    def new_session(body: SessionRequest) -> dict[str, Any]:
        return _perform(session_start, body.asset_id, remember=body.remember, db_path=config.db_path)

    @app.get('/api/v1/sessions/{session_id}/history')
    def session_events(session_id: str, limit: int = Query(50, ge=1, le=200)) -> dict[str, Any]:
        return _perform(session_history, session_id, db_path=config.db_path, limit=limit)

    @app.patch('/api/v1/sessions/{session_id}/memory')
    def set_session_memory(session_id: str, body: MemoryRequest) -> dict[str, Any]:
        return _perform(session_memory, session_id, body.enabled, db_path=config.db_path)

    @app.post('/api/v1/sessions/{session_id}/ask')
    def ask_session(session_id: str, body: QuestionRequest) -> dict[str, Any]:
        kw: dict[str, Any] = {'db_path': config.db_path, 'store': config.store}
        if config.ask_agent is not None:
            kw['agent'] = config.ask_agent
        return _perform(session_ask, session_id, body.question, **kw)

    @app.post('/api/v1/sessions/{session_id}/image')
    async def session_image(session_id: str, file: UploadFile = File(...)) -> dict[str, Any]:
        payload = await _bounded_upload(file)
        suffix, payload = _perform(upload_bytes, file.filename or '', payload)
        if suffix not in ('.jpeg', '.jpg', '.png', '.webp'):
            raise HTTPException(422, 'Expected a JPEG, PNG or WebP image.')
        with temporary_upload(file.filename or '', payload, folder=config.uploads) as path:
            kwargs: dict[str, Any] = {'db_path': config.db_path}
            if config.image_processor is not None:
                kwargs['vision'] = config.image_processor
            else:
                kwargs['image_dir'] = config.uploads / 'inspections'
            return _perform(attach_image, session_id, path, **kwargs)

    @app.post('/api/v1/sessions/{session_id}/audio')
    async def session_audio(session_id: str, file: UploadFile = File(...)) -> dict[str, Any]:
        payload = await _bounded_upload(file)
        suffix, payload = _perform(upload_bytes, file.filename or '', payload)
        if suffix not in ('.wav', '.mp3', '.m4a', '.mp4', '.webm', '.ogg', '.flac'):
            raise HTTPException(422, 'Unsupported audio format.')
        with temporary_upload(file.filename or '', payload, folder=config.uploads) as path:
            kwargs: dict[str, Any] = {'db_path': config.db_path}
            if config.audio_processor is not None:
                kwargs['processor'] = config.audio_processor
            return _perform(attach_audio, session_id, path, **kwargs)

    return app


app = create_app()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description='Run the local EquipOps FastAPI backend')
    parser.add_argument('--host', default='127.0.0.1')
    parser.add_argument('--port', type=int, default=8000)
    args = parser.parse_args(argv)
    if args.host not in ('127.0.0.1', 'localhost', '::1'):
        parser.error('Unauthenticated Step 19 API may only bind to localhost.')
    if not 1 <= args.port <= 65535:
        parser.error('Port must be between 1 and 65535.')
    import uvicorn
    uvicorn.run(app, host=args.host, port=args.port, access_log=False)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
