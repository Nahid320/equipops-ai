"""Step 20 security regression tests: real Step 19 routes and isolated SQL stores."""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

SRC = Path(__file__).resolve().parents[1] / 'src'
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from fastapi.testclient import TestClient
from equipops_database import initialize
from equipops_security import (SecuritySettings, SecurityConfigError, create_secure_app,
                               authorized, main)

TOKENS = {'viewer': 'V' * 40, 'operator': 'O' * 40, 'admin': 'A' * 40}
CONFIG = {'EQUIPOPS_VIEWER_TOKEN': TOKENS['viewer'],
          'EQUIPOPS_OPERATOR_TOKEN': TOKENS['operator'],
          'EQUIPOPS_ADMIN_TOKEN': TOKENS['admin']}


class SecurityTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        root = Path(self.temp.name)
        self.db = root / 'fleet.sqlite3'
        initialize(self.db, demo=True)
        self.settings = SecuritySettings.from_mapping(CONFIG)
        self.app = create_secure_app(settings=self.settings, db_path=self.db,
                                     store=root/'docs', uploads=root/'uploads',
                                     ask_agent=lambda prompt, **kw: {'answer':'mock answer','citations':[],
                                                                     'tool_calls':[],'usage':{}})
        self.client = TestClient(self.app)
        self.addCleanup(self.client.close)

    def headers(self, role='viewer'):
        return {'Authorization': f'Bearer {TOKENS[role]}'}

    def test_health_public_and_secured_headers(self):
        response = self.client.get('/health')
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.headers['x-content-type-options'], 'nosniff')
        self.assertEqual(response.headers['cache-control'], 'no-store')

    def test_missing_invalid_and_wrong_scheme_return_401(self):
        for headers in ({}, {'Authorization':'Bearer nope'}, {'Authorization':'Basic ' + TOKENS['viewer']}):
            response = self.client.get('/api/v1/assets', headers=headers)
            self.assertEqual(response.status_code, 401, response.text)
            self.assertEqual(response.headers['www-authenticate'], 'Bearer')
        self.assertEqual(self.client.get('/ready').status_code,401)

    def test_live_sql_fleet_with_viewer(self):
        response = self.client.get('/api/v1/assets', headers=self.headers())
        self.assertEqual(response.status_code, 200, response.text)
        self.assertGreater(response.json()['count'],0)
        self.assertEqual(self.client.get('/ready',headers=self.headers()).status_code,200)

    def test_viewer_may_quote_but_not_upload_or_create_sessions(self):
        assets = self.client.get('/api/v1/assets',headers=self.headers()).json()['items']
        response = self.client.post('/api/v1/quotes',headers=self.headers(),json={
            'asset_id':assets[0]['id'],'start':'2027-06-01','end':'2027-06-03'})
        self.assertEqual(response.status_code,200,response.text)
        self.assertFalse(response.json()['reservation_created'])
        response = self.client.post('/api/v1/sessions',headers=self.headers(),json={'asset_id':assets[0]['id']})
        self.assertEqual(response.status_code,403)
        self.assertEqual(self.client.post('/api/v1/documents/upload',headers=self.headers()).status_code,403)

    def test_operator_sessions_and_uploads_integrate_existing_services(self):
        assets=self.client.get('/api/v1/assets',headers=self.headers()).json()['items']
        created=self.client.post('/api/v1/sessions',headers=self.headers('operator'),
                                 json={'asset_id':assets[0]['id'],'remember':True})
        self.assertEqual(created.status_code,201,created.text)
        sid=created.json()['session_id']
        answer=self.client.post(f'/api/v1/sessions/{sid}/ask',headers=self.headers('operator'),
                                json={'question':'What is the fleet status?'})
        self.assertEqual(answer.status_code,200,answer.text)
        self.assertEqual(answer.json()['answer'],'mock answer')
        self.assertEqual(self.client.get(f'/api/v1/sessions/{sid}/history',
                                         headers=self.headers('operator')).status_code,200)
        self.assertEqual(self.client.get(f'/api/v1/sessions/{sid}/history',
                                         headers=self.headers()).status_code,403)
        upload=self.client.post('/api/v1/documents/upload',headers=self.headers('operator'),
            files={'file':('inspection.txt',b'Check hydraulic fittings before use.','text/plain')})
        self.assertEqual(upload.status_code,200,upload.text)

    def test_docs_admin_only(self):
        self.assertEqual(self.client.get('/openapi.json').status_code,401)
        self.assertEqual(self.client.get('/openapi.json',headers=self.headers()).status_code,403)
        self.assertEqual(self.client.get('/openapi.json',headers=self.headers('admin')).status_code,200)
        self.assertEqual(self.client.get('/docs',headers=self.headers('operator')).status_code,403)
        self.assertEqual(self.client.get('/docs',headers=self.headers('admin')).status_code,403)

    def test_unknown_path_is_denied_to_operator(self):
        self.assertEqual(self.client.post('/api/v1/bookings',headers=self.headers('operator'),json={}).status_code,403)
        self.assertEqual(self.client.post('/api/v1/bookings',headers=self.headers('admin'),json={}).status_code,404)

    def test_huge_declared_request_rejected_pre_upload(self):
        response=self.client.post('/api/v1/sessions',headers={**self.headers('operator'),
                          'content-length':str(30*1024*1024)},content=b'hello')
        self.assertEqual(response.status_code,413)

    def test_streaming_request_body_limit_without_content_length(self):
        settings=SecuritySettings.from_mapping(CONFIG,max_request_bytes=1024)
        root=Path(self.temp.name)
        api=create_secure_app(settings=settings,db_path=self.db,store=root/'docs')
        with TestClient(api) as client:
            def chunks():
                yield b'x'*700
                yield b'x'*700
            response=client.post('/api/v1/sessions',headers=self.headers('operator'),
                                 content=chunks())
            self.assertEqual(response.status_code,413,response.text)

    def test_rate_limit_recovery_and_role_isolation(self):
        now=[0.0]
        settings=SecuritySettings.from_mapping(CONFIG,requests_per_minute=2,clock=lambda:now[0])
        api=create_secure_app(settings=settings,db_path=self.db)
        with TestClient(api) as client:
            for _ in range(2):
                self.assertEqual(client.get('/api/v1/assets',headers=self.headers()).status_code,200)
            r=client.get('/api/v1/assets',headers=self.headers())
            self.assertEqual(r.status_code,429)
            self.assertEqual(r.headers['retry-after'],'60')
            self.assertEqual(client.get('/api/v1/assets',headers=self.headers('operator')).status_code,200)
            now[0]=60.01
            self.assertEqual(client.get('/api/v1/assets',headers=self.headers()).status_code,200)

    def test_invalid_token_configuration_fails_closed(self):
        for alteration in ({'EQUIPOPS_ADMIN_TOKEN':None},
                           {'EQUIPOPS_VIEWER_TOKEN':'short'},
                           {'EQUIPOPS_ADMIN_TOKEN':TOKENS['viewer']},
                           {'EQUIPOPS_OPERATOR_TOKEN':' '+TOKENS['operator']}):
            config={**CONFIG,**alteration}
            with self.subTest(config=alteration), self.assertRaises(SecurityConfigError):
                SecuritySettings.from_mapping(config)

    def test_dotenv_is_authoritative_and_no_shell_credentials(self):
        f=Path(self.temp.name)/'.env'
        f.write_text('\n'.join(f'{key}={value}' for key,value in CONFIG.items()),encoding='utf-8')
        with patch.dict('os.environ', {k:'BAD_ENV_VALUE' for k in CONFIG}):
            settings=SecuritySettings.from_dotenv(f)
        self.assertEqual(settings.authenticate('Bearer '+TOKENS['admin']),'admin')
        self.assertIsNone(settings.authenticate('Bearer BAD_ENV_VALUE'))

    def test_config_has_no_token_in_repr(self):
        self.assertNotIn(TOKENS['admin'],repr(self.settings))
        self.assertNotIn(TOKENS['viewer'],repr(self.settings))

    def test_default_deny_roles(self):
        self.assertFalse(authorized('viewer','GET','/api/v1/sessions/'+'a'*32+'/history'))
        self.assertFalse(authorized('operator','DELETE','/api/v1/assets'))
        self.assertFalse(authorized('operator','GET','/unknown'))
        self.assertTrue(authorized('operator','PATCH','/api/v1/sessions/'+'a'*32+'/memory'))

    def test_only_localhost_cli_bind(self):
        with self.assertRaises(SystemExit):
            main(['--host','0.0.0.0'])
        with self.assertRaises(SystemExit):
            main(['--host','127.0.0.1','--port','0'])


if __name__=='__main__':
    unittest.main()
