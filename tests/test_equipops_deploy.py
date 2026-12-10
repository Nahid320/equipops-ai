"""Offline Step 24 deployment contract tests. No cloud credentials required."""
import json
import sqlite3
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import importlib.util
import sys
import urllib.error

SRC = Path(__file__).resolve().parents[1] / 'src' / 'equipops_deploy.py'
spec = importlib.util.spec_from_file_location('equipops_deploy', SRC)
module = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = module
spec.loader.exec_module(module)

VALID_HASH = '$2a$14$' + 'A' * 53


class Response:
    def __init__(self, code): self.status = code
    def __enter__(self): return self
    def __exit__(self, *args): return False


class DeploymentTests(unittest.TestCase):
    def test_tag_and_image_contract(self):
        r = module.image_refs('v1.2.3')
        self.assertEqual(r['api'], 'ghcr.io/nahid320/equipops-ai-api:v1.2.3')
        self.assertEqual(r['dashboard'], 'ghcr.io/nahid320/equipops-ai-dashboard:v1.2.3')

    def test_invalid_tags(self):
        for tag in ('main', 'latest', 'v1', 'v1.2.3;echo', 'v1.2.3/evil', 'V1.2.3'):
            with self.subTest(tag=tag), self.assertRaises(ValueError): module.image_refs(tag)

    def test_gateway_has_auth_and_proxy(self):
        text = module.render_gateway('app.example.com','api.example.com','operator',VALID_HASH)
        self.assertIn('basic_auth bcrypt', text)
        self.assertIn('reverse_proxy dashboard:8501', text)
        self.assertIn('reverse_proxy api:8000', text)
        self.assertIn('operator ' + VALID_HASH, text)

    def test_gateway_rejects_plaintext(self):
        with self.assertRaises(ValueError): module.render_gateway('app.example.com','api.example.com','operator','password123')

    def test_gateway_rejects_same_host(self):
        with self.assertRaises(ValueError): module.render_gateway('api.example.com','api.example.com','operator',VALID_HASH)

    def test_gateway_rejects_invalid_hosts(self):
        for name in ('localhost', '127.0.0.1','my domain', 'notadomain'):
            with self.subTest(name=name), self.assertRaises(ValueError): module.render_gateway(name,'api.example.com','operator',VALID_HASH)

    def test_gateway_rejects_user_injection(self):
        with self.assertRaises(ValueError): module.render_gateway('app.example.com','api.example.com','bad user\nreverse_proxy attacker',VALID_HASH)

    def test_gateway_saved_in_hidden_directory(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            target=module.write_gateway(root,'app.example.com','api.example.com','operator',VALID_HASH)
            self.assertEqual(target,root/'.caddy'/'Caddyfile')
            self.assertTrue(target.exists())
            self.assertNotIn('password123',target.read_text())

    def test_declared_cloud_services(self):
        cloud = (SRC.parents[1]/'compose.cloud.yaml').read_text()
        self.assertIn('  gateway:', cloud)
        self.assertIn('  api:', cloud)
        self.assertIn('  dashboard:', cloud)
        self.assertIn('ghcr.io/nahid320/equipops-ai-api',cloud)
        self.assertIn('ghcr.io/nahid320/equipops-ai-dashboard',cloud)
        self.assertIn('80:80',cloud)
        self.assertIn('443:443',cloud)
        self.assertIn('      - internal',cloud)

    def test_gitignore_excludes_gateway_secrets(self):
        contents=(SRC.parents[1]/'.gitignore').read_text().splitlines()
        for expected in ('.caddy/','.env','data/','.venv/'):
            self.assertIn(expected,contents)

    def test_no_new_runtime_dependency(self):
        req=(SRC.parents[1]/'requirements.txt').read_text()
        for package in ('openai', 'python-dotenv', 'fastapi', 'streamlit'):
            self.assertIn(package, req)

    def test_preflight_reports_missing_contracts(self):
        with tempfile.TemporaryDirectory() as tmp:
            checks=module.check_files(Path(tmp),tag='v1.0.0')
            self.assertTrue(any(not c.passed for c in checks))
            self.assertTrue(any(c.name=='file:.env' for c in checks))

    def test_preflight_rejects_invalid_tag(self):
        with tempfile.TemporaryDirectory() as tmp:
            checks=module.check_files(Path(tmp),tag='latest')
            self.assertFalse(next(c for c in checks if c.name=='release:tag').passed)

    def test_backup_consistent_and_readable(self):
        with tempfile.TemporaryDirectory() as tmp:
            base=Path(tmp)
            db=base/'fleet.sqlite3'
            backup=base/'archive'/'fleet.sqlite3'
            conn=sqlite3.connect(db)
            try:
                conn.execute('CREATE TABLE assets(id INTEGER PRIMARY KEY, name TEXT)')
                conn.execute('INSERT INTO assets(name) VALUES (?)',('excavator',))
                conn.commit()
            finally:
                conn.close()
            result=module.sqlite_backup(db,backup)
            self.assertEqual(result['integrity'],'ok')
            verify=sqlite3.connect(backup)
            try:
                self.assertEqual(verify.execute('SELECT name FROM assets').fetchone()[0],'excavator')
            finally:
                verify.close()

    def test_backup_refuses_overwrite(self):
        with tempfile.TemporaryDirectory() as tmp:
            db=Path(tmp)/'source.db'
            conn=sqlite3.connect(db); conn.close()
            with self.assertRaises(ValueError): module.sqlite_backup(db,db)
            out=Path(tmp)/'copy.db';out.write_bytes(b'x')
            with self.assertRaises(ValueError): module.sqlite_backup(db,out)

    def test_backup_missing_database(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(ValueError): module.sqlite_backup(Path(tmp)/'missing.db',Path(tmp)/'save.db')

    def test_probe_requires_tls(self):
        self.assertFalse(module.probe('http://example.com').passed)

    def test_probe_authenticated_header_not_leaked(self):
        seen=[]
        def fake(req,timeout):
            seen.append(req.get_header('Authorization'))
            return Response(200)
        result=module.probe('https://app.example.com/',username='operator',password='secret',opener=fake)
        self.assertTrue(result.passed)
        self.assertTrue(seen[0].startswith('Basic '))
        self.assertNotIn('secret',result.detail)

    def test_probe_http_error(self):
        def fake(req,timeout):
            raise urllib.error.HTTPError(req.full_url,401,'Unauthorized',{},None)
        self.assertEqual(module.probe('https://app.example.com',opener=fake).detail,'HTTP 401')

    def test_acceptance_denies_unauthed_dashboard_and_api(self):
        def fake(req,timeout):
            if req.full_url.endswith('/api/v1/assets') or req.full_url=='https://app.example.com/':
                raise urllib.error.HTTPError(req.full_url,401,'Unauthorized',{},None)
            return Response(200)
        checks=module.acceptance('app.example.com','api.example.com',opener=fake)
        self.assertTrue(all(c.passed for c in checks),checks)

    def test_acceptance_detects_exposed_dashboard(self):
        checks=module.acceptance('app.example.com','api.example.com',opener=lambda req,timeout:Response(200))
        self.assertFalse(next(c for c in checks if c.name=='dashboard:unauthenticated-denied').passed)

    def test_acceptance_authenticated_access(self):
        def fake(req,timeout):
            if req.full_url=='https://app.example.com/' and req.get_header('Authorization') is None:
                raise urllib.error.HTTPError(req.full_url,401,'Unauthorized',{},None)
            if req.full_url.endswith('/api/v1/assets'):
                raise urllib.error.HTTPError(req.full_url,401,'Unauthorized',{},None)
            return Response(200)
        checks=module.acceptance('app.example.com','api.example.com',username='operator',password='secret',opener=fake)
        self.assertTrue(all(c.passed for c in checks),checks)

    def test_cli_preflight_fail_closed(self):
        with tempfile.TemporaryDirectory() as tmp:
            with patch('sys.stdout'):
                exitcode=module.main(['preflight','--root',tmp,'--tag','v1.0.0'])
            self.assertEqual(exitcode,1)

    def test_cli_configure_without_plaintext(self):
        with tempfile.TemporaryDirectory() as tmp:
            with patch('sys.stdout'):
                exitcode=module.main(['configure','--root',tmp,'--app-domain','app.example.com','--api-domain','api.example.com','--user','operator','--bcrypt-hash',VALID_HASH])
            self.assertEqual(exitcode,0)
            self.assertIn('basic_auth', (Path(tmp)/'.caddy'/'Caddyfile').read_text())

if __name__=='__main__': unittest.main()
