"""Step 21: telemetry, security, and real-SQL operational tests."""
from __future__ import annotations

import io
import json
import logging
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
from equipops_security import SecuritySettings
from equipops_monitoring import (RequestMetrics, public_route, CompactJsonFormatter,
                                   configure_logger, create_monitored_app, diagnostics,
                                   main, MAX_SAMPLES, MAX_ROUTE_KEYS)

TOKENS = {'viewer': 'V'*40, 'operator': 'O'*40, 'admin': 'A'*40}
CONFIG = {'EQUIPOPS_VIEWER_TOKEN': TOKENS['viewer'],
          'EQUIPOPS_OPERATOR_TOKEN': TOKENS['operator'],
          'EQUIPOPS_ADMIN_TOKEN': TOKENS['admin']}

class MonitoringTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        root = Path(self.temp.name)
        self.db = root/'fleet.sqlite3'
        self.store = root/'docs'
        initialize(self.db, demo=True)
        self.log_stream = io.StringIO()
        self.logger = logging.getLogger('equipops.test.monitor')
        self.logger.handlers.clear()
        self.logger.propagate = False
        self.logger.setLevel(logging.INFO)
        handler = logging.StreamHandler(self.log_stream)
        handler.setFormatter(CompactJsonFormatter())
        self.logger.addHandler(handler)
        self.addCleanup(handler.close)
        self.metrics = RequestMetrics()
        self.app = create_monitored_app(
            settings=SecuritySettings.from_mapping(CONFIG),
            db_path=self.db, store=self.store, uploads=root/'uploads',
            metrics=self.metrics, logger=self.logger,
            ask_agent=lambda *args, **kwargs: {'answer':'offline','citations':[], 'tool_calls':[], 'usage':{}})
        self.client = TestClient(self.app)
        self.addCleanup(self.client.close)

    @staticmethod
    def headers(role='viewer'):
        return {'Authorization': 'Bearer ' + TOKENS[role]}

    def test_auth_mandatory_for_metrics_and_diagnostics(self):
        for path in ('/ops/metrics', '/ops/diagnostics'):
            self.assertEqual(self.client.get(path).status_code, 401)
            self.assertEqual(self.client.get(path, headers=self.headers('viewer')).status_code, 403)
            self.assertEqual(self.client.get(path, headers=self.headers('operator')).status_code, 403)
            self.assertIn(self.client.get(path, headers=self.headers('admin')).status_code, (200, 503))

    def test_real_fleet_and_request_counters(self):
        response = self.client.get('/api/v1/assets', headers=self.headers())
        self.assertEqual(response.status_code, 200)
        self.assertGreater(response.json()['count'], 0)
        self.assertEqual(self.client.get('/api/v1/assets').status_code, 401)
        report = self.client.get('/ops/metrics', headers=self.headers('admin'))
        self.assertEqual(report.status_code, 200)
        metrics = report.json()
        # The metrics query itself is observed only after its response completes.
        self.assertGreaterEqual(metrics['request_count'], 2)
        self.assertGreaterEqual(metrics['responses']['2xx'], 1)
        self.assertGreaterEqual(metrics['responses']['4xx'], 1)
        self.assertIn('GET /api/v1/assets', metrics['route_counts'])
        self.assertEqual(metrics['scope'], 'single_process_since_start')

    def test_no_tokens_query_strings_or_request_body_in_logs(self):
        secret = 'unloggable_secret_XYZ'
        response = self.client.get('/api/v1/assets?password=' + secret,
                                   headers={'Authorization': 'Bearer ' + TOKENS['viewer']})
        self.assertEqual(response.status_code, 200)
        invalid = self.client.post('/api/v1/sessions',
                                   headers=self.headers('operator'),
                                   json={'question': secret})
        self.assertEqual(invalid.status_code, 422)
        raw = self.log_stream.getvalue()
        self.assertNotIn(secret, raw)
        for token in TOKENS.values():
            self.assertNotIn(token, raw)
        for line in raw.splitlines():
            entry = json.loads(line)
            self.assertEqual(entry['event'], 'http_request')
            self.assertEqual(set(entry), {'timestamp_utc','level','event','request_id','route','status','duration_ms'})

    def test_request_id_is_generated_not_client_supplied(self):
        a = self.client.get('/health', headers={'X-Request-ID':'attacker-controlled'})
        b = self.client.get('/health')
        self.assertEqual(a.status_code, 200)
        self.assertRegex(a.headers['x-request-id'], r'^[0-9a-f]{32}$')
        self.assertNotEqual(a.headers['x-request-id'], 'attacker-controlled')
        self.assertNotEqual(a.headers['x-request-id'], b.headers['x-request-id'])
        self.assertEqual(a.headers['cache-control'], 'no-store')

    def test_health_public_metrics_private(self):
        self.assertEqual(self.client.get('/health').status_code, 200)
        self.assertEqual(self.client.get('/ops/metrics').status_code, 401)

    def test_diagnostics_real_db_and_missing_index_is_degraded(self):
        status, result = diagnostics(db_path=self.db, store=self.store)
        self.assertEqual(status, 200)
        self.assertEqual(result['status'], 'degraded')
        self.assertEqual(result['components']['fleet_database']['status'], 'ready')
        self.assertGreater(result['components']['fleet_database']['asset_count'], 0)
        self.assertEqual(result['components']['search_index']['status'], 'not_initialized')
        self.assertNotIn(str(self.temp.name), json.dumps(result))

    def test_missing_database_is_503_with_no_file_paths(self):
        status, payload = diagnostics(db_path=Path(self.temp.name)/'missing.sqlite3', store=self.store)
        self.assertEqual(status, 503)
        self.assertEqual(payload['status'], 'unavailable')
        self.assertNotIn('sqlite3', json.dumps(payload))
        # An actual route also reports non-readiness to the admin.
        with patch('equipops_monitoring.diagnostics', return_value=(503,payload)):
            resp = self.client.get('/ops/diagnostics', headers=self.headers('admin'))
        self.assertEqual(resp.status_code, 503)

    def test_metrics_bucket_math_and_no_requests(self):
        now=[10.0]
        m=RequestMetrics(clock=lambda:now[0])
        initial=m.snapshot()
        self.assertEqual(initial['request_count'], 0)
        self.assertIsNone(initial['latency_ms']['p95_recent'])
        m.record('GET','/health',200,10)
        m.record('GET','/health',401,200)
        m.record('GET','/health',503,1000)
        snap=m.snapshot()
        self.assertEqual(snap['request_count'],3)
        self.assertEqual(snap['responses']['4xx'],1)
        self.assertEqual(snap['latency_ms']['p95_recent'],1000)
        self.assertEqual(snap['latency_ms']['recent_at_or_below_buckets']['100'],1)
        now[0]=15.0
        self.assertEqual(m.snapshot()['uptime_seconds'],5.0)

    def test_bounded_metric_cardinality(self):
        m=RequestMetrics()
        for i in range(MAX_SAMPLES+25):
            m.record('GET','/user-supplied/'+str(i),404,1)
        snap=m.snapshot()
        self.assertEqual(snap['request_count'],MAX_SAMPLES+25)
        self.assertEqual(snap['latency_ms']['sample_size'],MAX_SAMPLES)
        self.assertLessEqual(len(snap['route_counts']),MAX_ROUTE_KEYS)

    def test_route_labels_hide_session_ids(self):
        a='a'*32
        label=public_route('POST',f'/api/v1/sessions/{a}/audio')
        self.assertEqual(label,'POST /api/v1/sessions/{id}/action')
        self.assertNotIn(a,label)
        self.assertEqual(public_route('GET','/private/customer/secret'),'GET other')
        self.assertEqual(public_route('GET','/health?secret=hi'),'GET /health')

    def test_bad_credentials_status_is_logged_without_secret(self):
        response = self.client.get('/api/v1/assets',headers={'Authorization':'Bearer INVALID'+'a'*60})
        self.assertEqual(response.status_code,401)
        events = [json.loads(s) for s in self.log_stream.getvalue().splitlines()]
        self.assertEqual(events[-1]['status'],401)
        self.assertNotIn('INVALID',self.log_stream.getvalue())

    def test_existing_security_restrictions_hold(self):
        response = self.client.post('/api/v1/sessions', headers=self.headers('viewer'),json={})
        self.assertEqual(response.status_code,403)
        self.assertEqual(self.client.get('/openapi.json',headers=self.headers('viewer')).status_code,403)
        self.assertEqual(self.client.get('/api/v1/assets',headers=self.headers('viewer')).status_code,200)

    def test_logfile_is_restricted_to_ignored_data_directory(self):
        with self.assertRaises(ValueError):
            configure_logger(log_file=Path(self.temp.name)/'unsafe.jsonl')
        # A new logger handler should not write credentials in operation log files.
        target=Path(__file__).resolve().parents[1]/'data'/'monitoring_test.jsonl'
        try:
            logger=configure_logger(log_file=target)
            logger.info('unused',extra={'safe_fields': {'route':'GET /health','status':200,'request_id':'f'*32,'duration_ms':1}})
            raw=target.read_text(encoding='utf-8')
            self.assertIn('GET /health',raw)
            self.assertNotIn('unused',raw)
        finally:
            for handler in list(logger.handlers):
                logger.removeHandler(handler)
                handler.close()
            target.unlink(missing_ok=True)

    def test_cli_rejects_public_binding(self):
        with self.assertRaises(SystemExit):
            main(['--host','0.0.0.0'])
        with self.assertRaises(SystemExit):
            main(['--port','0'])

    def test_exceptions_cannot_expose_sensitive_error_text(self):
        with patch('equipops_monitoring.load_database_state',side_effect=RuntimeError('API KEY ABCD')):
            status, payload=diagnostics(db_path=self.db,store=self.store)
        self.assertEqual(status,503)
        self.assertNotIn('ABCD',json.dumps(payload))

if __name__=='__main__':
    unittest.main()
