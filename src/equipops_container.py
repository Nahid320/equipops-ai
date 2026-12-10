"""EquipOps Step 22: Docker deployment preflight and local container smoke checks.

Docker Compose starts the existing Step 21 secured API and Step 18 UI, not a
replacement business service. All secrets stay in a *runtime* read-only .env
mount and existing SQLite/document files stay in a local data bind mount.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import urllib.error
import urllib.request
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable

ROOT = Path(__file__).resolve().parents[1]
REQUIRED_FILES = ('Dockerfile', 'compose.yaml', '.dockerignore',
                  'requirements.txt', 'src/equipops_monitoring.py',
                  'src/equipops_dashboard.py', 'src/equipops_security.py')
REQUIRED_IGNORE = ('.env', 'data/', '.venv/', '.git/', 'tests/')
ROLES = ('EQUIPOPS_VIEWER_TOKEN', 'EQUIPOPS_OPERATOR_TOKEN', 'EQUIPOPS_ADMIN_TOKEN')


@dataclass(frozen=True)
class Check:
    name: str
    status: str
    detail: str


def check_repository(root: Path = ROOT, *, require_credentials: bool = False,
                     require_database: bool = False) -> list[Check]:
    """Validate packaging without sending secrets to stdout or making API calls.

    Inspections of the compose file are guardrails, not a full YAML parser or
    Docker runtime verification. `docker compose config` validates the YAML.
    """
    root = Path(root)
    results: list[Check] = []
    for relative in REQUIRED_FILES:
        good = (root / relative).is_file()
        results.append(Check(relative, 'pass' if good else 'fail',
                             'present' if good else 'missing'))
    ignore = (root / '.dockerignore').read_text(encoding='utf-8') if (root / '.dockerignore').is_file() else ''
    rules = {line.strip() for line in ignore.splitlines() if line.strip() and not line.startswith('#')}
    for entry in REQUIRED_IGNORE:
        results.append(Check(f'dockerignore:{entry}', 'pass' if entry in rules else 'fail',
                             'excluded from image' if entry in rules else 'not excluded'))
    compose = (root / 'compose.yaml').read_text(encoding='utf-8') if (root / 'compose.yaml').is_file() else ''
    for port in ('127.0.0.1:8000:8000', '127.0.0.1:8501:8501'):
        results.append(Check(f'local-port:{port}', 'pass' if port in compose else 'fail',
                             'host-loopback-only' if port in compose else 'host-loopback binding missing'))
    for mount in ('./data:/app/data', './.env:/app/.env:ro'):
        results.append(Check(f'mount:{mount}', 'pass' if mount in compose else 'fail',
                             'configured' if mount in compose else 'missing'))
    for hardening in ('no-new-privileges:true', 'cap_drop:', 'read_only: true'):
        results.append(Check(f'hardening:{hardening}', 'pass' if hardening in compose else 'fail',
                             'configured' if hardening in compose else 'missing'))
    dockerfile = (root / 'Dockerfile').read_text(encoding='utf-8') if (root / 'Dockerfile').is_file() else ''
    results.append(Check('nonroot-container', 'pass' if 'USER equipops' in dockerfile else 'fail',
                         'non-root user configured' if 'USER equipops' in dockerfile else 'missing'))
    results.append(Check('secured-api-entrypoint',
                         'pass' if 'equipops_monitoring:create_monitored_app' in dockerfile else 'fail',
                         'Step 21 factory' if 'equipops_monitoring:create_monitored_app' in dockerfile else 'missing'))
    if require_credentials:
        env_path = root / '.env'
        if not env_path.is_file():
            results.append(Check('runtime-env', 'fail', '.env missing (not displayed)'))
        else:
            from dotenv import dotenv_values
            config = dotenv_values(env_path)
            tokens = [config.get(role) for role in ROLES]
            valid = all(isinstance(t, str) and 32 <= len(t) <= 256 and t == t.strip() for t in tokens)
            valid = valid and len(set(tokens)) == len(tokens)
            results.append(Check('runtime-env', 'pass' if valid else 'fail',
                                 'role-token format validated' if valid else 'three distinct role tokens required'))
    if require_database:
        db = root / 'data' / 'equipops.sqlite3'
        results.append(Check('fleet-database', 'pass' if db.is_file() else 'fail',
                             'existing SQLite database found' if db.is_file() else 'initialize or migrate Step 6 data first'))
    return results


def check_docker(*, runner: Callable[..., object] = subprocess.run) -> list[Check]:
    """Check Docker tooling and compose syntax without starting containers."""
    checks = []
    for name, argv in (('docker-engine', ['docker', 'version', '--format', '{{.Server.Version}}']),
                       ('compose-config', ['docker', 'compose', 'config', '--quiet'])):
        try:
            result = runner(argv, cwd=ROOT, capture_output=True, text=True, timeout=25, check=False)
            success = result.returncode == 0
        except (OSError, subprocess.TimeoutExpired):
            success = False
        checks.append(Check(name, 'pass' if success else 'fail',
                            'available and validated' if success else 'unavailable or configuration invalid'))
    return checks


def probe_local_services(*, opener: Callable[..., object] = urllib.request.urlopen) -> list[Check]:
    """Probe only hard-coded loopback endpoints. Does not expose bearer tokens."""
    endpoints = {'api-health': 'http://127.0.0.1:8000/health',
                 'dashboard-health': 'http://127.0.0.1:8501/_stcore/health'}
    checks = []
    for name, url in endpoints.items():
        try:
            with opener(url, timeout=4) as response:
                good = response.status == 200
        except (urllib.error.URLError, TimeoutError, OSError):
            good = False
        checks.append(Check(name, 'pass' if good else 'fail',
                            'reachable over host loopback' if good else 'not reachable'))
    return checks


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description='Validate Step 22 local Docker packaging and health')
    parser.add_argument('command', choices=('preflight', 'smoke'))
    parser.add_argument('--require-credentials', action='store_true')
    parser.add_argument('--require-database', action='store_true')
    parser.add_argument('--skip-docker', action='store_true', help='Offline repository checks only')
    args = parser.parse_args(argv)
    checks = check_repository(require_credentials=args.require_credentials,
                              require_database=args.require_database)
    if not args.skip_docker:
        checks += check_docker()
    if args.command == 'smoke':
        checks += probe_local_services()
    print(json.dumps({'status': 'pass' if all(c.status == 'pass' for c in checks) else 'fail',
                      'checks': [asdict(c) for c in checks]}, indent=2))
    return 0 if all(c.status == 'pass' for c in checks) else 1


if __name__ == '__main__':
    raise SystemExit(main())
