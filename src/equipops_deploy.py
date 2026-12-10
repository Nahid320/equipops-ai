"""EquipOps AI Step 24: guarded single-host cloud rollout and acceptance checks.

No cloud account is provisioned automatically. Production uses the Step 23 GHCR
images and the Step 22 local-persistence design on a single Linux host.
"""
from __future__ import annotations

import argparse
import getpass
import base64
import json
import re
import sqlite3
import sys
import urllib.error
import urllib.request
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

ROOT = Path(__file__).resolve().parents[1]
REGISTRY = 'ghcr.io/nahid320/equipops-ai'
DOM_RE = re.compile(r'(?=.{4,253}$)(?:[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?\.)+[a-z]{2,63}$', re.I)
TAG_RE = re.compile(r'v[0-9]+\.[0-9]+\.[0-9]+(?:-[0-9A-Za-z.-]+)?\Z')
HASH_RE = re.compile(r'\$2[aby]\$\d\d\$[./A-Za-z0-9]{53}\Z')
USER_RE = re.compile(r'[A-Za-z][A-Za-z0-9_-]{2,40}\Z')


@dataclass(frozen=True)
class Result:
    name: str
    passed: bool
    detail: str


def valid_domain(value: str) -> bool:
    return bool(DOM_RE.fullmatch(value)) and not value.endswith('.local')


def image_refs(tag: str) -> dict[str, str]:
    if not TAG_RE.fullmatch(tag):
        raise ValueError('release tag must be vMAJOR.MINOR.PATCH')
    return {service: f'{REGISTRY}-{service}:{tag}' for service in ('api', 'dashboard')}


def render_gateway(app_domain: str, api_domain: str, username: str, password_hash: str) -> str:
    if not valid_domain(app_domain) or not valid_domain(api_domain) or app_domain == api_domain:
        raise ValueError('distinct public DNS hostnames are required for app and API')
    if not USER_RE.fullmatch(username):
        raise ValueError('username must be 3–41 letters, numbers, underscores or hyphens')
    if not HASH_RE.fullmatch(password_hash):
        raise ValueError('provide a bcrypt hash from caddy hash-password, never plaintext')
    return (f'{app_domain} {{\n'
            f'    encode zstd gzip\n'
            f'    basic_auth bcrypt {{\n'
            f'        {username} {password_hash}\n'
            f'    }}\n'
            f'    reverse_proxy dashboard:8501\n'
            f'}}\n\n'
            f'{api_domain} {{\n'
            f'    encode zstd gzip\n'
            f'    reverse_proxy api:8000\n'
            f'}}\n')


def write_gateway(root: Path, app_domain: str, api_domain: str, username: str, password_hash: str) -> Path:
    config = render_gateway(app_domain, api_domain, username, password_hash)
    target = root / '.caddy' / 'Caddyfile'
    target.parent.mkdir(parents=True, exist_ok=True)
    # Avoid creating an unsafe default with a readably stored *plaintext* password.
    target.write_text(config, encoding='utf-8')
    try:
        target.chmod(0o600)
    except OSError:
        pass
    return target


def check_files(root: Path, *, tag: str | None = None) -> list[Result]:
    paths = ('Dockerfile', 'compose.yaml', 'compose.cloud.yaml', '.dockerignore',
             '.gitignore', 'requirements.txt', '.github/workflows/ci-cd.yml',
             'src/equipops_monitoring.py', 'src/equipops_dashboard.py',
             'src/equipops_deploy.py', '.caddy/Caddyfile', '.env')
    out = [Result(f'file:{path}', (root/path).is_file(), 'present' if (root/path).is_file() else 'missing')
           for path in paths]
    gitignore = (root/'.gitignore').read_text(encoding='utf-8-sig') if (root/'.gitignore').is_file() else ''
    dockerignore = (root/'.dockerignore').read_text(encoding='utf-8-sig') if (root/'.dockerignore').is_file() else ''
    out.append(Result('gitignore:gateway-config', '.caddy/' in gitignore.splitlines(), 'private gateway configuration excluded'))
    for p in ('.env', 'data/', '.venv/', '.git/'):
        out.append(Result(f'dockerignore:{p}', p in dockerignore.splitlines(), 'excluded from image context'))
    compose = (root/'compose.cloud.yaml').read_text(encoding='utf-8-sig') if (root/'compose.cloud.yaml').is_file() else ''
    out.extend([Result('cloud:tls-gateway', '443:443' in compose and '80:80' in compose, 'HTTPS ingress defined'),
                Result('cloud:private-ports', '127.0.0.1:8000:8000' in (root/'compose.yaml').read_text(encoding='utf-8-sig') if (root/'compose.yaml').is_file() else False, 'API host port loopback only'),
                Result('cloud:single-host-persistence', './data:/app/data' in (root/'compose.yaml').read_text(encoding='utf-8-sig') if (root/'compose.yaml').is_file() else False, 'host data mount configured'),
                Result('cloud:release-images', f'{REGISTRY}-api' in compose and f'{REGISTRY}-dashboard' in compose, 'GHCR release images referenced')])
    if tag is not None:
        try:
            image_refs(tag)
            out.append(Result('release:tag', True, 'versioned images selected'))
        except ValueError as exc:
            out.append(Result('release:tag', False, str(exc)))
    return out


def sqlite_backup(source: Path, dest: Path) -> dict:
    """Make a consistent online backup using sqlite backup API, never raw copy.

    This backs up *one* SQLite file. A multi-DB deployment needs a coordinated
    application pause and separately backed-up document and media files.
    """
    source = Path(source)
    dest = Path(dest)
    if not source.is_file():
        raise ValueError('source database does not exist')
    if source.resolve() == dest.resolve():
        raise ValueError('backup destination must differ from source')
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        raise ValueError('backup destination already exists; refusing to overwrite')
    try:
        src = sqlite3.connect(f'file:{source.resolve().as_posix()}?mode=ro', uri=True, timeout=10)
        try:
            dst = sqlite3.connect(dest)
            try:
                src.backup(dst)
                status = dst.execute('PRAGMA integrity_check').fetchone()[0]
                if status != 'ok':
                    raise ValueError('backup integrity check failed')
            finally:
                dst.close()
        finally:
            src.close()
    except BaseException:
        if dest.exists():
            dest.unlink()
        raise
    return {'backup': str(dest), 'integrity': 'ok', 'bytes': dest.stat().st_size}


def probe(url: str, *, username: str | None = None, password: str | None = None,
          timeout: float = 8, opener: Callable | None = None) -> Result:
    """Observe HTTPS endpoint status. Never print/return credentials or body."""
    if not url.startswith('https://'):
        return Result('https', False, 'HTTPS URL required')
    request = urllib.request.Request(url, method='GET')
    if username is not None and password is not None:
        token = base64.b64encode(f'{username}:{password}'.encode('utf-8')).decode('ascii')
        request.add_header('Authorization', f'Basic {token}')
    call = opener if opener is not None else urllib.request.urlopen
    try:
        with call(request, timeout=timeout) as response:
            status = response.status
        return Result('http', 200 <= status < 400, f'HTTP {status}')
    except urllib.error.HTTPError as exc:
        return Result('http', False, f'HTTP {exc.code}')
    except (urllib.error.URLError, OSError, TimeoutError) as exc:
        # Never echo underlying error: it can include URLs, userinfo or headers.
        return Result('network', False, type(exc).__name__)


def acceptance(app_domain: str, api_domain: str, *, username: str | None = None,
               password: str | None = None, opener: Callable | None = None) -> list[Result]:
    if not valid_domain(app_domain) or not valid_domain(api_domain) or app_domain == api_domain:
        raise ValueError('valid, distinct DNS names required')
    out = []
    # Unauthenticated dashboard must return 401 from Caddy.
    dash = probe(f'https://{app_domain}/', opener=opener)
    out.append(Result('dashboard:unauthenticated-denied', dash.detail == 'HTTP 401', dash.detail))
    if username is not None and password is not None:
        auth = probe(f'https://{app_domain}/', username=username, password=password, opener=opener)
        out.append(Result('dashboard:authenticated-access', auth.passed, auth.detail))
    api = probe(f'https://{api_domain}/health', opener=opener)
    out.append(Result('api:health', api.passed, api.detail))
    # At a minimum, API assets must reject unauthenticated requests (Step 20).
    private = probe(f'https://{api_domain}/api/v1/assets', opener=opener)
    out.append(Result('api:unauthenticated-denied', private.detail == 'HTTP 401', private.detail))
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description='EquipOps AI Step 24 cloud deployment preflight')
    sub = parser.add_subparsers(dest='command', required=True)
    c = sub.add_parser('configure', help='create private HTTPS gateway config')
    c.add_argument('--app-domain', required=True)
    c.add_argument('--api-domain', required=True)
    c.add_argument('--user', required=True)
    c.add_argument('--bcrypt-hash', required=True)
    c.add_argument('--root', type=Path, default=ROOT)
    p = sub.add_parser('preflight')
    p.add_argument('--root', type=Path, default=ROOT)
    p.add_argument('--tag')
    b = sub.add_parser('backup-db')
    b.add_argument('--source', type=Path, required=True)
    b.add_argument('--out', type=Path, required=True)
    s = sub.add_parser('smoke')
    s.add_argument('--app-domain', required=True)
    s.add_argument('--api-domain', required=True)
    s.add_argument('--username')
    args = parser.parse_args(argv)
    try:
        if args.command == 'configure':
            location = write_gateway(args.root, args.app_domain, args.api_domain, args.user, args.bcrypt_hash)
            print(json.dumps({'gateway_config': str(location), 'contains_plaintext_password': False}, indent=2))
            return 0
        if args.command == 'preflight':
            checks = check_files(args.root, tag=args.tag)
            print(json.dumps({'ok': all(x.passed for x in checks), 'checks': [asdict(x) for x in checks]}, indent=2))
            return 0 if all(x.passed for x in checks) else 1
        if args.command == 'backup-db':
            print(json.dumps(sqlite_backup(args.source, args.out), indent=2))
            return 0
        if args.command == 'smoke':
            password = getpass.getpass('Dashboard password (not echoed): ') if args.username else None
            results = acceptance(args.app_domain, args.api_domain, username=args.username, password=password)
            print(json.dumps({'ok': all(x.passed for x in results), 'checks': [asdict(x) for x in results]}, indent=2))
            return 0 if all(x.passed for x in results) else 1
    except (OSError, ValueError, sqlite3.Error) as exc:
        print(f'Error: {type(exc).__name__}: {exc}', file=sys.stderr)
        return 2
    return 2


if __name__ == '__main__':
    raise SystemExit(main())
