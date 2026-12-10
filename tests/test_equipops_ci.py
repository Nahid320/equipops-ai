"""Offline Step 23 CI/CD tests; no Docker, credentials or network required."""
from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock

MODULE = Path(__file__).resolve().parents[1] / "src" / "equipops_ci.py"
spec = importlib.util.spec_from_file_location("equipops_ci", MODULE)
ci = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = ci
spec.loader.exec_module(ci)


class CICDTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        for name in ci.REQUIRED:
            p = self.root / name
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text("", encoding="utf-8")
        (self.root / ".dockerignore").write_text("\n".join(ci.IGNORES), encoding="utf-8")
        (self.root / ".gitignore").write_text("\n".join(ci.GIT_IGNORES), encoding="utf-8")
        (self.root / "Dockerfile").write_text("FROM python:3.13 AS runtime\nFROM runtime AS api\nFROM runtime AS dashboard\nCMD [\"equipops_monitoring:create_monitored_app\"]\n", encoding="utf-8")
        (self.root / "compose.yaml").write_text("127.0.0.1:8000:8000\n127.0.0.1:8501:8501\n./.env:/app/.env:ro\n./data:/app/data\n", encoding="utf-8")

    @staticmethod
    def git_clean(*args, **kwargs):
        return Mock(returncode=0, stdout="", stderr="")

    def check(self):
        return ci.check_repository(self.root, git_runner=self.git_clean)

    def test_complete_repository_contract(self):
        self.assertTrue(all(check.ok for check in self.check()))

    def test_missing_dockerignore_is_a_failure(self):
        (self.root / ".dockerignore").unlink()
        self.assertFalse(all(x.ok for x in self.check()))

    def test_missing_gitignore_is_a_failure(self):
        (self.root / ".gitignore").unlink()
        self.assertFalse(all(x.ok for x in self.check()))

    def test_env_and_data_exclusions_required(self):
        (self.root / ".dockerignore").write_text(".git/\n", encoding="utf-8")
        failed = [x.name for x in self.check() if not x.ok]
        self.assertIn("dockerignore:.env", failed)
        self.assertIn("dockerignore:data/", failed)

    def test_real_git_index_catches_tracked_secrets(self):
        def tracked(command, **kwargs):
            value = ".env\n" if command[-1] == ".env" else ""
            return Mock(returncode=0, stdout=value, stderr="")
        checks = ci.check_repository(self.root, git_runner=tracked)
        self.assertIn("git-tracked:.env", [x.name for x in checks if not x.ok])

    def test_missing_image_target_is_a_failure(self):
        (self.root / "Dockerfile").write_text("FROM python:3.13 AS api\n", encoding="utf-8")
        self.assertIn("docker-target:dashboard", [x.name for x in self.check() if not x.ok])

    def test_insecure_compose_binding_is_a_failure(self):
        (self.root / "compose.yaml").write_text("8000:8000\n8501:8501\n", encoding="utf-8")
        self.assertIn("local-port:127.0.0.1:8000:8000", [x.name for x in self.check() if not x.ok])

    def test_manifest_has_both_targets(self):
        data = ci.release_manifest("nahid320/equipops-ai", "v1.0.0", "a" * 40)
        self.assertEqual(data["images"]["api"], "ghcr.io/nahid320/equipops-ai-api:v1.0.0")
        self.assertEqual(data["images"]["dashboard"], "ghcr.io/nahid320/equipops-ai-dashboard:v1.0.0")
        self.assertEqual(data["deployment_status"], "images_only_not_deployed")

    def test_manifest_rejects_untrusted_names(self):
        for repo, tag, sha in [("owner/../bad", "v1.0.0", "a"*40),
                                ("nahid320/equipops-ai", "latest", "a"*40),
                                ("nahid320/equipops-ai", "v1.0.0", "123")]:
            with self.subTest(repo=repo, tag=tag):
                with self.assertRaises(ValueError):
                    ci.release_manifest(repo, tag, sha)

    def test_real_workflow_has_required_gates(self):
        text = (MODULE.parents[1] / ".github/workflows/ci-cd.yml").read_text(encoding="utf-8")
        for fragment in ("python -m unittest discover -s tests -v", "windows-latest", "'3.14'",
                         "docker build --target api", "docker build --target dashboard",
                         "needs: [tests, dependency-audit, docker-build]", "packages: write",
                         "docker/build-push-action@v6", "startsWith(github.ref, 'refs/tags/v')"):
            with self.subTest(fragment=fragment):
                self.assertIn(fragment, text)

    def test_workflow_does_not_require_real_api_keys(self):
        text = (MODULE.parents[1] / ".github/workflows/ci-cd.yml").read_text(encoding="utf-8")
        self.assertNotIn("OPENAI_API_KEY", text)
        self.assertNotIn("ANTHROPIC_API_KEY", text)
        self.assertNotIn("EQUIPOPS_ADMIN_TOKEN", text)

    def test_cli_manifest_output(self):
        proc = subprocess.run([sys.executable, str(MODULE), "manifest", "--repository", "nahid320/equipops-ai",
                               "--tag", "v1.2.3", "--sha", "b"*40], capture_output=True, text=True)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertEqual(json.loads(proc.stdout)["tag"], "v1.2.3")

    def test_cli_rejects_invalid_manifest(self):
        proc = subprocess.run([sys.executable, str(MODULE), "manifest", "--repository", "nahid320/equipops-ai",
                               "--tag", "invalid", "--sha", "b"*40], capture_output=True, text=True)
        self.assertEqual(proc.returncode, 2)


if __name__ == "__main__":
    unittest.main()
