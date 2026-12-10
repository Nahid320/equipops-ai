"""Step 21: local request observability and diagnostics for the secured EquipOps API.

Run this entry point instead of the Step 19 or Step 20 server. It preserves Step
20's bearer-token security; metrics and diagnostics are admin-only. Operational
logs contain no request bodies, headers, query strings, or bearer credentials.

Metrics are bounded, in-memory, per worker, and reset when the process exits.
They are not a distributed tracing service or a production observability stack.
"""
from __future__ import annotations

import argparse
import json
import logging
import re
import threading
import time
import uuid
from collections import Counter, deque
from dataclasses import dataclass, field
from datetime import datetime, timezone
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import Any, Callable

from fastapi import FastAPI
from fastapi.responses import JSONResponse

from equipops_database import DEFAULT_DB_PATH, load_database_state
from equipops_documents import DEFAULT_STORE, document_stats
from equipops_search import index_status
from equipops_security import SecurityConfigError, SecuritySettings, create_secure_app

ROOT = Path(__file__).resolve().parents[1]
STATUS_BUCKETS = ('2xx', '3xx', '4xx', '5xx')
LATENCY_LIMITS_MS = (25, 100, 250, 500, 1000, 5000)
MAX_ROUTE_KEYS = 60
MAX_SAMPLES = 2000


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec='seconds')


def public_route(method: str, raw_path: str) -> str:
    """Canonical, low-cardinality route label, never a raw untrusted path."""
    method = method if method in {'GET', 'POST', 'PUT', 'PATCH', 'DELETE', 'HEAD', 'OPTIONS'} else 'OTHER'
    path = raw_path.split('?', 1)[0]
    known = {'/health', '/ready', '/openapi.json', '/docs', '/redoc',
             '/ops/metrics', '/ops/diagnostics'}
    if path in known:
        return f'{method} {path}'
    patterns = (
        (r'/api/v1/sessions/[0-9a-f]{32}/(ask|image|audio|memory|history)', '/api/v1/sessions/{id}/action'),
        (r'/api/v1/sessions/[0-9a-f]{32}', '/api/v1/sessions/{id}'),
        (r'/api/v1/[a-z-]+(?:/[a-z-]+)?', None),
    )
    for pattern, canonical in patterns:
        if re.fullmatch(pattern, path):
            if canonical is not None:
                return f'{method} {canonical}'
            # Only label a fixed allowlist, otherwise collapse to unknown.
            if path in {'/api/v1/fleet','/api/v1/assets','/api/v1/availability',
                        '/api/v1/rentals/report','/api/v1/maintenance',
                        '/api/v1/documents','/api/v1/documents/upload',
                        '/api/v1/search','/api/v1/index/status', '/api/v1/quotes',
                        '/api/v1/sessions'}:
                return f'{method} {path}'
    return f'{method} other'


@dataclass
class RequestMetrics:
    """Lock-protected, bounded aggregates. No user identifiers are retained."""
    clock: Callable[[], float] = time.monotonic
    started: float = field(init=False)
    _lock: threading.Lock = field(default_factory=threading.Lock, init=False, repr=False)
    _statuses: Counter = field(default_factory=Counter, init=False, repr=False)
    _routes: Counter = field(default_factory=Counter, init=False, repr=False)
    _latency: deque[float] = field(default_factory=lambda: deque(maxlen=MAX_SAMPLES), init=False, repr=False)
    _total: int = 0
    _sum_ms: float = 0.0

    def __post_init__(self):
        self.started = self.clock()

    def record(self, method: str, path: str, status: int, duration_ms: float) -> None:
        route = public_route(method, path)
        if not 100 <= status <= 599:
            status = 500
        bucket = f'{status//100}xx'
        duration_ms = max(0.0, float(duration_ms))
        with self._lock:
            self._total += 1
            self._statuses[bucket] += 1
            self._routes[route if route in self._routes or len(self._routes) < MAX_ROUTE_KEYS else 'other'] += 1
            self._latency.append(duration_ms)
            self._sum_ms += duration_ms

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            observations = sorted(self._latency)
            n = len(observations)
            p95 = observations[min(n-1, max(0, (95*n+99)//100 - 1))] if n else None
            return {
                'uptime_seconds': round(max(0.0, self.clock() - self.started), 3),
                'request_count': self._total,
                'responses': {key: self._statuses[key] for key in STATUS_BUCKETS},
                'route_counts': dict(sorted(self._routes.items())),
                'latency_ms': {
                    'mean': round(self._sum_ms/self._total, 2) if self._total else None,
                    'p95_recent': round(p95, 2) if p95 is not None else None,
                    'sample_size': n,
                    'recent_at_or_below_buckets': {
                        str(bound): sum(x <= bound for x in observations) for bound in LATENCY_LIMITS_MS
                    }
                },
                'scope': 'single_process_since_start',
            }


class CompactJsonFormatter(logging.Formatter):
    """Serialize only explicitly selected safe fields."""
    def format(self, record: logging.LogRecord) -> str:
        fields = getattr(record, 'safe_fields', {})
        return json.dumps({'timestamp_utc': utc_now(), 'level': record.levelname,
                           'event': 'http_request', 'request_id': fields.get('request_id', ''),
                           'route': fields.get('route', 'other'),
                           'status': fields.get('status', 500),
                           'duration_ms': fields.get('duration_ms', 0)}, separators=(',', ':'))


def configure_logger(*, log_file: str | Path | None = None) -> logging.Logger:
    """Local bounded operational logs; log file should be inside ignored data/."""
    logger = logging.getLogger('equipops.operations')
    logger.setLevel(logging.INFO)
    logger.propagate = False
    for handler in list(logger.handlers):
        logger.removeHandler(handler)
        handler.close()
    if log_file is None:
        handler: logging.Handler = logging.StreamHandler()
    else:
        path = Path(log_file).resolve()
        allowed = (ROOT / 'data').resolve()
        if path == allowed or allowed not in path.parents:
            raise ValueError('Operational log files must be stored under project data/.')
        path.parent.mkdir(parents=True, exist_ok=True)
        handler = RotatingFileHandler(path, maxBytes=2_000_000, backupCount=3, encoding='utf-8')
    handler.setFormatter(CompactJsonFormatter())
    logger.addHandler(handler)
    return logger


class ObservabilityMiddleware:
    """Outer ASGI instrumentation: also measures rejected auth requests."""
    def __init__(self, app: Any, *, metrics: RequestMetrics, logger: logging.Logger) -> None:
        self.app, self.metrics, self.logger = app, metrics, logger

    async def __call__(self, scope: dict, receive: Callable, send: Callable) -> None:
        if scope['type'] != 'http':
            await self.app(scope, receive, send)
            return
        method, path = scope.get('method', 'GET'), scope.get('path', '')
        route = public_route(method, path)
        request_id = uuid.uuid4().hex  # not client-supplied
        begun = time.monotonic()
        status = 500
        emitted = False

        async def observing_send(message: dict):
            nonlocal status, emitted
            if message['type'] == 'http.response.start':
                status = message['status']
                headers = list(message.get('headers', []))
                headers.append((b'x-request-id', request_id.encode('ascii')))
                message = {**message, 'headers': headers}
                emitted = True
            await send(message)

        try:
            await self.app(scope, receive, observing_send)
        except Exception:
            # Preserve framework exceptions; never put exception text in logs.
            raise
        finally:
            ms = round((time.monotonic() - begun) * 1000, 2)
            self.metrics.record(method, path, status, ms)
            self.logger.info('', extra={'safe_fields': {'request_id': request_id,
                'route': route, 'status': status, 'duration_ms': ms}})


def diagnostics(*, db_path: str | Path = DEFAULT_DB_PATH,
                store: str | Path = DEFAULT_STORE) -> tuple[int, dict[str, Any]]:
    """Local dependencies only; no provider API calls, file paths, or secrets exposed."""
    components: dict[str, Any] = {}
    overall = 'ready'
    try:
        state = load_database_state(db_path)
        components['fleet_database'] = {'status': 'ready', 'asset_count': len(state['assets'])}
    except Exception:
        components['fleet_database'] = {'status': 'unavailable'}
        overall = 'unavailable'

    try:
        stats = document_stats(store)
        components['documents'] = {'status': 'ready', 'count': stats['documents']}
    except Exception:
        components['documents'] = {'status': 'unavailable'}
        if overall == 'ready':
            overall = 'degraded'

    try:
        result = index_status(store=store)
        if not result.get('exists'):
            index_state = 'not_initialized'
        elif result.get('stale'):
            index_state = 'stale'
        else:
            index_state = 'ready'
        components['search_index'] = {'status': index_state,
                                      'chunks': result.get('chunks', 0)}
        if index_state != 'ready' and overall == 'ready':
            overall = 'degraded'
    except Exception:
        components['search_index'] = {'status': 'unavailable'}
        if overall == 'ready':
            overall = 'degraded'
    return (503 if overall == 'unavailable' else 200), {
        'status': overall, 'checked_at_utc': utc_now(), 'components': components,
        'scope': 'local_dependencies_only',
    }


def create_monitored_app(*, settings: SecuritySettings | None = None,
                         db_path: str | Path = DEFAULT_DB_PATH,
                         store: str | Path = DEFAULT_STORE,
                         metrics: RequestMetrics | None = None,
                         logger: logging.Logger | None = None,
                         **api_kwargs: Any) -> FastAPI:
    """Step 20 security + Step 19 APIs + admin-only monitoring routes."""
    stats = metrics if metrics is not None else RequestMetrics()
    event_logger = logger if logger is not None else configure_logger()
    secure = create_secure_app(settings=settings, db_path=db_path, store=store, **api_kwargs)
    secure.title = 'EquipOps AI Secured & Monitored API'
    secure.version = '0.21.0'
    # Security Middleware from Step 20 permits admin requests to these routes.
    @secure.get('/ops/metrics', include_in_schema=False)
    def metrics_endpoint() -> dict[str, Any]:
        return stats.snapshot()

    @secure.get('/ops/diagnostics', include_in_schema=False)
    def diagnostics_endpoint():
        status, payload = diagnostics(db_path=db_path, store=store)
        return JSONResponse(payload, status_code=status)

    # Add after Step 20: last FastAPI middleware is outermost, capturing 401/403.
    secure.add_middleware(ObservabilityMiddleware, metrics=stats, logger=event_logger)
    secure.state.operations_metrics = stats
    return secure


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description='Run local secured and monitored EquipOps API')
    parser.add_argument('--host', default='127.0.0.1')
    parser.add_argument('--port', type=int, default=8000)
    parser.add_argument('--log-file', default=None,
                        help='Optional JSON-lines log under project data/; defaults to stderr.')
    args = parser.parse_args(argv)
    if args.host not in ('127.0.0.1', 'localhost', '::1'):
        parser.error('Monitoring API must bind to localhost; TLS deployment belongs to Step 24.')
    if not 1 <= args.port <= 65535:
        parser.error('Port must be 1–65535.')
    try:
        logger = configure_logger(log_file=args.log_file)
        app = create_monitored_app(logger=logger)
    except (SecurityConfigError, ValueError) as exc:
        parser.error(str(exc))
    import uvicorn
    uvicorn.run(app, host=args.host, port=args.port, access_log=False)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
