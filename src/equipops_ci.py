"""Step 23: offline CI/CD contract and release preflight for EquipOps AI.

Checks the *existing* multi-target Step 22 Docker deployment and repository
security contract without needing API credentials or talking to GitHub.
The GitHub Actions workflow performs the actual tests, builds, and publishing.
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable

ROOT = Path(__file__).resolve().parents[1]
REQUIRED = (
    "README.md", "requirements.txt", "Dockerfile", "compose.yaml",
    ".dockerignore", ".gitignore", ".github/workflows/ci-cd.yml",
    "src/equipops_monitoring.py", "src/equipops_dashboard.py",
    "src/equipops_container.py", "src/equipops_ci.py",
)
IGNORES = (".env", "data/", ".venv/", ".git/", "tests/")
GIT_IGNORES = (".env", "data/", ".venv/")
TARGETS = ("api", "dashboard")


@dataclass(frozen=True)
class Check:
    name: str
    ok: bool
    explanation: str


def _ignore_rules(path: Path) -> set[str]:
    if not path.is_file():
        return set()
    return {s.strip() for s in path.read_text(encoding="utf-8-sig").splitlines()
            if s.strip() and not s.lstrip().startswith("#")}


def _target_names(dockerfile: str) -> set[str]:
    return set(re.findall(r"(?im)^\s*FROM\s+\S+\s+AS\s+([a-zA-Z][\w-]*)\s*$", dockerfile))


def check_repository(root: Path = ROOT, *, git_runner: Callable[..., object] = subprocess.run) -> list[Check]:
    """Check known deployment requirements; no secrets or business data are read."""
    root = Path(root)
    checks = []
    for filename in REQUIRED:
        exists = (root / filename).is_file()
        checks.append(Check(f"file:{filename}", exists, "present" if exists else "missing"))

    docker_rules = _ignore_rules(root / ".dockerignore")
    git_rules = _ignore_rules(root / ".gitignore")
    for rule in IGNORES:
        checks.append(Check(f"dockerignore:{rule}", rule in docker_rules,
                            "excluded" if rule in docker_rules else "not excluded"))
    for rule in GIT_IGNORES:
        checks.append(Check(f"gitignore:{rule}", rule in git_rules,
                            "excluded" if rule in git_rules else "not excluded"))
    for sensitive in (".env", "data", ".venv"):
        # Git index check cannot be replaced by .gitignore alone: tracked secrets
        # remain tracked after an ignore rule is added.
        try:
            proc = git_runner(["git", "ls-files", "--cached", "--", sensitive],
                              cwd=root, capture_output=True, text=True, timeout=10, check=False)
            safe = proc.returncode == 0 and not proc.stdout.strip()
            msg = "not tracked" if safe else "tracked, or Git index unavailable"
        except (OSError, subprocess.TimeoutExpired):
            safe, msg = False, "unable to inspect Git index"
        checks.append(Check(f"git-tracked:{sensitive}", safe, msg))

    dockerfile = (root / "Dockerfile").read_text(encoding="utf-8-sig") if (root / "Dockerfile").is_file() else ""
    stages = _target_names(dockerfile)
    for target in TARGETS:
        checks.append(Check(f"docker-target:{target}", target in stages,
                            "present" if target in stages else "missing"))
    checks.append(Check("monitored-entrypoint",
                        "equipops_monitoring:create_monitored_app" in dockerfile,
                        "secured Step 21 app" if "equipops_monitoring:create_monitored_app" in dockerfile else "missing secured entry point"))

    compose = (root / "compose.yaml").read_text(encoding="utf-8-sig") if (root / "compose.yaml").is_file() else ""
    for port in ("127.0.0.1:8000:8000", "127.0.0.1:8501:8501"):
        checks.append(Check(f"local-port:{port}", port in compose,
                            "loopback only" if port in compose else "missing loopback binding"))
    for mount in ("./.env:/app/.env:ro", "./data:/app/data"):
        checks.append(Check(f"compose-mount:{mount}", mount in compose,
                            "mounted at runtime" if mount in compose else "missing"))
    return checks


def release_manifest(repository: str, tag: str, sha: str) -> dict:
    """Construct immutable GHCR image references; reject unsafe tag parameters."""
    if not re.fullmatch(r"[a-z0-9][a-z0-9_.-]*/[a-z0-9][a-z0-9_.-]*", repository):
        raise ValueError("repository must look like owner/repository in lowercase")
    if not re.fullmatch(r"v[0-9]+\.[0-9]+\.[0-9]+(?:-[0-9A-Za-z.-]+)?", tag):
        raise ValueError("tag must be a semantic version such as v1.0.0")
    if not re.fullmatch(r"[0-9a-f]{40}", sha):
        raise ValueError("sha must be a full 40-character Git commit hash")
    prefix = f"ghcr.io/{repository}"
    return {"repository": repository, "source_sha": sha, "tag": tag,
            "images": {target: f"{prefix}-{target}:{tag}" for target in TARGETS},
            "deployment_status": "images_only_not_deployed"}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="EquipOps AI CI/CD preflight")
    sub = parser.add_subparsers(dest="command", required=True)
    check = sub.add_parser("check", help="Check tracked secrets, Docker targets, and packaging")
    check.add_argument("--root", type=Path, default=ROOT)
    manifest = sub.add_parser("manifest", help="Create deterministic versioned image metadata")
    manifest.add_argument("--repository", required=True)
    manifest.add_argument("--tag", required=True)
    manifest.add_argument("--sha", required=True)
    args = parser.parse_args(argv)
    if args.command == "check":
        checks = check_repository(args.root)
        print(json.dumps({"ok": all(x.ok for x in checks), "checks": [asdict(x) for x in checks]}, indent=2))
        return 0 if all(x.ok for x in checks) else 1
    try:
        print(json.dumps(release_manifest(args.repository, args.tag, args.sha), indent=2))
    except ValueError as exc:
        print(f"Invalid release: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
