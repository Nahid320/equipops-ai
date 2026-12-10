"""Step 20: fail-closed local authentication and authorization for the Step 19 API.

Bearer tokens are high-entropy, independent secrets loaded from project-root .env.
This is local/single-organization API protection, NOT multi-tenant user auth.
"""
from __future__ import annotations

import argparse
import hashlib
import hmac
import json
import re
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Mapping

from dotenv import dotenv_values
from fastapi import FastAPI

from equipops_api import create_app as create_base_app

ROOT = Path(__file__).resolve().parents[1]
TOKEN_ENV = {'viewer': 'EQUIPOPS_VIEWER_TOKEN', 'operator': 'EQUIPOPS_OPERATOR_TOKEN',
             'admin': 'EQUIPOPS_ADMIN_TOKEN'}
MAX_REQUEST_BYTES = 21 * 1024 * 1024  # includes multipart overhead; file cap remains 20 MiB
MAX_TOKEN_LENGTH = 256
SECURITY_HEADERS = (
    (b'x-content-type-options', b'nosniff'),
    (b'x-frame-options', b'DENY'),
    (b'referrer-policy', b'no-referrer'),
    (b'cache-control', b'no-store'),
    (b'content-security-policy', b"default-src 'none'; frame-ancestors 'none'"),
)


class SecurityConfigError(ValueError):
    """Security configuration is missing or invalid; server must not start."""


def _fingerprint(value: str) -> bytes:
    return hashlib.sha256(value.encode('utf-8')).digest()


@dataclass
class SecuritySettings:
    """Application credentials are stored only as SHA256 digests in process memory."""
    token_hashes: dict[str, bytes]
    requests_per_minute: int = 60
    max_request_bytes: int = MAX_REQUEST_BYTES
    clock: Callable[[], float] = time.monotonic
    _hits: dict[str, deque[float]] = field(default_factory=dict, init=False, repr=False)
    _lock: threading.Lock = field(default_factory=threading.Lock, init=False, repr=False)

    @classmethod
    def from_mapping(cls, config: Mapping[str, str | None], *, requests_per_minute: int = 60,
                     max_request_bytes: int = MAX_REQUEST_BYTES,
                     clock: Callable[[], float] = time.monotonic) -> 'SecuritySettings':
        hashes: dict[str, bytes] = {}
        for role, key in TOKEN_ENV.items():
            value = config.get(key)
            if not isinstance(value, str) or len(value) < 32 or len(value) > MAX_TOKEN_LENGTH or value != value.strip():
                raise SecurityConfigError(f'{key} must be a unique, unpadded token of 32–256 characters in .env.')
            hashes[role] = _fingerprint(value)
        if len(set(hashes.values())) != len(hashes):
            raise SecurityConfigError('All API role tokens must be different.')
        if not 1 <= requests_per_minute <= 10000:
            raise SecurityConfigError('Invalid request limit.')
        if not 1024 <= max_request_bytes <= 100 * 1024 * 1024:
            raise SecurityConfigError('Invalid request size limit.')
        return cls(hashes, requests_per_minute, max_request_bytes, clock)

    @classmethod
    def from_dotenv(cls, path: Path = ROOT / '.env') -> 'SecuritySettings':
        if not Path(path).is_file():
            raise SecurityConfigError('Project-root .env is required for API authentication.')
        return cls.from_mapping(dotenv_values(path))

    def authenticate(self, authorization: str | None) -> str | None:
        if not authorization or len(authorization) > MAX_TOKEN_LENGTH + 8:
            return None
        scheme, separator, token = authorization.partition(' ')
        if separator != ' ' or scheme.lower() != 'bearer' or not token or token != token.strip():
            return None
        digest = _fingerprint(token)
        matched: str | None = None
        # Compare against every configured token to avoid role-dependent early exit.
        for role, expected in self.token_hashes.items():
            if hmac.compare_digest(digest, expected):
                matched = role
        return matched

    def allow_request(self, role: str) -> bool:
        now = self.clock()
        with self._lock:
            events = self._hits.setdefault(role, deque())
            while events and events[0] <= now - 60:
                events.popleft()
            if len(events) >= self.requests_per_minute:
                return False
            events.append(now)
            return True


def authorized(role: str, method: str, path: str) -> bool:
    """Explicit default-deny RBAC. Session records are NOT isolated by identity."""
    if path in ('/docs', '/redoc', '/docs/oauth2-redirect'):
        return False  # Interactive docs cannot securely inject the server-side bearer token.
    if role == 'admin':
        return True
    if path == '/openapi.json':
        return False
    if path == '/ready':
        return True
    if not path.startswith('/api/v1/'):
        return False
    read_routes = {'/api/v1/fleet', '/api/v1/assets', '/api/v1/availability',
                   '/api/v1/rentals/report', '/api/v1/maintenance',
                   '/api/v1/documents', '/api/v1/search', '/api/v1/index/status'}
    if method == 'GET' and path in read_routes:
        return True
    if method == 'POST' and path == '/api/v1/quotes':
        return True  # read-only quotation despite POST
    if role != 'operator':
        return False
    if method == 'POST' and path in {'/api/v1/documents/upload', '/api/v1/sessions'}:
        return True
    if re.fullmatch(r'/api/v1/sessions/[0-9a-f]{32}/(ask|image|audio)', path) and method == 'POST':
        return True
    if re.fullmatch(r'/api/v1/sessions/[0-9a-f]{32}/memory', path) and method == 'PATCH':
        return True
    if re.fullmatch(r'/api/v1/sessions/[0-9a-f]{32}/history', path) and method == 'GET':
        return True
    return False


async def _deny(send: Callable[..., Any], code: int, message: str, *, authenticate: bool = False,
                extra_headers: tuple[tuple[bytes, bytes], ...] = ()) -> None:
    payload = json.dumps({'detail': message}).encode('utf-8')
    headers = [(b'content-type', b'application/json'), (b'content-length', str(len(payload)).encode())]
    headers.extend(SECURITY_HEADERS)
    headers.extend(extra_headers)
    if authenticate:
        headers.append((b'www-authenticate', b'Bearer'))
    await send({'type': 'http.response.start', 'status': code, 'headers': headers})
    await send({'type': 'http.response.body', 'body': payload})


class SecurityMiddleware:
    """Pure ASGI middleware: auth, RBAC, rate limiting, and streaming body guard."""
    def __init__(self, app: Any, *, settings: SecuritySettings):
        self.app = app
        self.settings = settings

    async def __call__(self, scope: dict, receive: Callable, send: Callable) -> None:
        if scope['type'] != 'http':
            await self.app(scope, receive, send)
            return
        path = scope.get('path', '')
        method = scope.get('method', 'GET').upper()
        headers = scope.get('headers', [])
        h = {key.lower(): value for key, value in headers}
        if path == '/health' and method == 'GET':
            await self._forward(scope, receive, send)
            return
        raw = h.get(b'authorization', b'')
        try:
            auth_header = raw.decode('ascii')
        except UnicodeDecodeError:
            auth_header = ''
        role = self.settings.authenticate(auth_header)
        if role is None:
            await _deny(send, 401, 'Bearer authentication required.', authenticate=True)
            return
        if not authorized(role, method, path):
            await _deny(send, 403, 'Insufficient permissions.')
            return
        if not self.settings.allow_request(role):
            await _deny(send, 429, 'Request limit exceeded.', extra_headers=((b'retry-after', b'60'),))
            return
        raw_length = h.get(b'content-length')
        if raw_length is not None:
            try:
                length = int(raw_length.decode('ascii'))
            except (UnicodeDecodeError, ValueError):
                await _deny(send, 400, 'Invalid content length.')
                return
            if length < 0 or length > self.settings.max_request_bytes:
                await _deny(send, 413, 'Request body too large.')
                return
        # Buffer up to the configured cap BEFORE the framework parses a request.
        # Otherwise Starlette may convert a streaming over-limit error into 400.
        chunks: list[bytes] = []
        total = 0
        while True:
            msg = await receive()
            if msg['type'] == 'http.disconnect':
                return
            if msg['type'] != 'http.request':
                continue
            block = msg.get('body', b'')
            total += len(block)
            if total > self.settings.max_request_bytes:
                await _deny(send, 413, 'Request body too large.')
                return
            chunks.append(block)
            if not msg.get('more_body', False):
                break
        body = b''.join(chunks)
        delivered = False

        async def buffered_receive():
            nonlocal delivered
            if not delivered:
                delivered = True
                return {'type': 'http.request', 'body': body, 'more_body': False}
            return {'type': 'http.disconnect'}

        async def security_send(msg):
            if msg['type'] == 'http.response.start':
                msg = dict(msg)
                msg['headers'] = list(msg.get('headers', [])) + list(SECURITY_HEADERS)
            await send(msg)

        await self.app(scope, buffered_receive, security_send)

    async def _forward(self, scope, receive, send):
        async def with_headers(msg):
            if msg['type'] == 'http.response.start':
                msg = dict(msg)
                msg['headers'] = list(msg.get('headers', [])) + list(SECURITY_HEADERS)
            await send(msg)
        await self.app(scope, receive, with_headers)


def create_secure_app(*, settings: SecuritySettings | None = None, **api_kwargs: Any) -> FastAPI:
    """Build the original Step 19 API with mandatory, fail-closed security middleware."""
    settings = settings if settings is not None else SecuritySettings.from_dotenv()
    api = create_base_app(**api_kwargs)
    api.title = 'EquipOps AI Secured Local API'
    api.version = '0.20.0'
    api.description = 'Protected local API with role-scoped opaque bearer tokens.'
    api.add_middleware(SecurityMiddleware, settings=settings)
    api.state.security = settings
    return api


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description='Run secured EquipOps API on localhost')
    parser.add_argument('--host', default='127.0.0.1')
    parser.add_argument('--port', type=int, default=8000)
    args = parser.parse_args(argv)
    if args.host not in ('127.0.0.1', 'localhost', '::1'):
        parser.error('Step 20 API must bind to localhost; TLS/reverse-proxy deployment is not yet configured.')
    if not 1 <= args.port <= 65535:
        parser.error('Port must be 1–65535.')
    try:
        app = create_secure_app()
    except SecurityConfigError as exc:
        parser.error(str(exc))
    import uvicorn
    uvicorn.run(app, host=args.host, port=args.port, access_log=False)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
