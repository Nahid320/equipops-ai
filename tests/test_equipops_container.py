"""Offline container security and deployment-contract tests. No Docker required."""
import importlib.util
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from urllib.error import URLError

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('equipops_container', ROOT/'src'/'equipops_container.py')
module = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = module
spec.loader.exec_module(module)


class ContainerTests(unittest.TestCase):
    def test_real_repository_contract(self):
        results = module.check_repository(ROOT)
        self.assertGreaterEqual(len(results), 20)
        self.assertTrue(all(x.status == 'pass' for x in results), results)

    def test_missing_required_files_fails(self):
        with tempfile.TemporaryDirectory() as d:
            self.assertTrue(any(x.status == 'fail' for x in module.check_repository(Path(d))))

    def test_missing_env_fails_only_when_required(self):
        with tempfile.TemporaryDirectory() as d:
            result = module.check_repository(Path(d), require_credentials=True)
            self.assertTrue(any(c.name == 'runtime-env' and c.status == 'fail' for c in result))
            self.assertNotIn('ANTHROPIC_API_KEY=', str(result))

    def test_database_requirement_does_not_create_data(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            result = module.check_repository(root, require_database=True)
            self.assertTrue(any(c.name == 'fleet-database' and c.status == 'fail' for c in result))
            self.assertFalse((root/'data'/'equipops.sqlite3').exists())

    def test_api_and_dashboard_are_local_only(self):
        compose = (ROOT/'compose.yaml').read_text()
        self.assertIn('127.0.0.1:8000:8000', compose)
        self.assertIn('127.0.0.1:8501:8501', compose)
        self.assertNotIn('"8000:8000"', compose)
        self.assertNotIn('"8501:8501"', compose)

    def test_env_never_copied_into_image(self):
        dockerfile = (ROOT/'Dockerfile').read_text()
        self.assertNotIn('COPY . .', dockerfile)
        self.assertIn('COPY --chown=equipops:equipops src/', dockerfile)
        self.assertIn('.env', (ROOT/'.dockerignore').read_text())

    def test_compose_requires_ro_secret_mount(self):
        self.assertIn('./.env:/app/.env:ro', (ROOT/'compose.yaml').read_text())

    def test_docker_entrypoints_reuse_project(self):
        dockerfile = (ROOT/'Dockerfile').read_text()
        self.assertIn('equipops_monitoring:create_monitored_app', dockerfile)
        self.assertIn('src/equipops_dashboard.py', dockerfile)

    def test_build_runs_as_nonroot(self):
        self.assertIn('USER equipops', (ROOT/'Dockerfile').read_text())

    def test_no_app_code_mount(self):
        self.assertNotIn('./src:/app/src', (ROOT/'compose.yaml').read_text())

    def test_docker_runner_success(self):
        commands = []
        def runner(argv, **kwargs):
            commands.append(argv)
            return SimpleNamespace(returncode=0)
        result = module.check_docker(runner=runner)
        self.assertEqual([x.status for x in result], ['pass', 'pass'])
        self.assertEqual(commands[1][:3], ['docker', 'compose', 'config'])

    def test_docker_runner_absent(self):
        def runner(*args, **kwargs):
            raise FileNotFoundError('docker')
        self.assertTrue(all(x.status == 'fail' for x in module.check_docker(runner=runner)))

    def test_docker_config_rejection(self):
        result = module.check_docker(runner=lambda *a, **k: SimpleNamespace(returncode=1))
        self.assertTrue(all(x.status == 'fail' for x in result))

    def test_probe_success(self):
        class Response:
            status = 200
            def __enter__(self): return self
            def __exit__(self, *a): pass
        calls = []
        def opener(url, **kw):
            calls.append(url)
            return Response()
        result = module.probe_local_services(opener=opener)
        self.assertTrue(all(x.status == 'pass' for x in result))
        self.assertTrue(all('127.0.0.1' in u for u in calls))

    def test_probe_failure(self):
        result = module.probe_local_services(opener=lambda *a, **k: (_ for _ in ()).throw(URLError('offline')))
        self.assertTrue(all(x.status == 'fail' for x in result))

    def test_no_readme_credentials(self):
        readme = (ROOT/'README.md').read_text()
        self.assertNotIn('EQUIPOPS_ADMIN_TOKEN=sk-', readme)

    def test_cli_preflight_offline(self):
        with patch('builtins.print') as printed:
            code = module.main(['preflight', '--skip-docker'])
        self.assertEqual(code, 0)
        obj = json.loads(printed.call_args.args[0])
        self.assertEqual(obj['status'], 'pass')


if __name__ == '__main__':
    unittest.main()
