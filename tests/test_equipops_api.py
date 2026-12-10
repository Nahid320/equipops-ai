"""Step 19 FastAPI integration tests: real SQLite and document stores, no API charges."""
from __future__ import annotations

import io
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
from equipops_api import create_app


class APITests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.base = Path(self.temp.name)
        self.db = self.base / 'fleet.sqlite3'
        self.store = self.base / 'documents'
        self.uploads = self.base / 'uploads'
        initialize(self.db, demo=True)
        self.agent_calls = []

        def agent(prompt, **kwargs):
            self.agent_calls.append(prompt)
            return {'answer': 'SQLite fleet answer', 'citations': [], 'tool_calls': [], 'usage': {}}

        self.api = create_app(db_path=self.db, store=self.store, uploads=self.uploads, ask_agent=agent)
        self.client = TestClient(self.api)
        self.addCleanup(self.client.close)

    def test_openapi_and_health(self):
        self.assertEqual(self.client.get('/health').json()['mode'], 'local-development')
        schema = self.client.get('/openapi.json').json()
        self.assertIn('/api/v1/assets', schema['paths'])
        self.assertIn('/api/v1/sessions/{session_id}/audio', schema['paths'])

    def test_readiness_requires_database(self):
        self.assertTrue(self.client.get('/ready').json()['ready'])
        other = create_app(db_path=self.base / 'missing.db')
        self.assertEqual(TestClient(other).get('/ready').status_code, 503)

    def test_assets_read_real_sqlite(self):
        res = self.client.get('/api/v1/assets')
        self.assertEqual(res.status_code, 200)
        self.assertGreater(res.json()['count'], 0)
        self.assertEqual(res.json()['count'], len(res.json()['items']))

    def test_category_filter(self):
        assets = self.client.get('/api/v1/assets').json()['items']
        category = assets[0]['category']
        out = self.client.get('/api/v1/assets', params={'category': category}).json()['items']
        self.assertTrue(out)
        self.assertTrue(all(a['category'] == category for a in out))

    def test_fleet_includes_sql_summary_and_reservations(self):
        payload = self.client.get('/api/v1/fleet').json()
        self.assertIn('summary', payload)
        self.assertIn('bookings', payload)

    def test_availability_real_business_logic(self):
        response = self.client.get('/api/v1/availability', params={'start':'2027-06-01','end':'2027-06-03'})
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()['start'], '2027-06-01')

    def test_quote_is_read_only(self):
        assets = self.client.get('/api/v1/assets').json()['items']
        before = self.client.get('/api/v1/fleet').json()['bookings']
        res = self.client.post('/api/v1/quotes', json={'asset_id':assets[0]['id'], 'start':'2027-06-01','end':'2027-06-03'})
        self.assertEqual(res.status_code, 200, res.text)
        self.assertFalse(res.json()['reservation_created'])
        after = self.client.get('/api/v1/fleet').json()['bookings']
        self.assertEqual(before, after)

    def test_reject_invalid_dates_and_extra_fields(self):
        self.assertEqual(self.client.get('/api/v1/availability', params={'start':'2027-06-04','end':'2027-06-01'}).status_code,422)
        self.assertEqual(self.client.post('/api/v1/quotes', json={'asset_id':'EX-101','start':'2027-01-01','end':'2027-01-01','admin':True}).status_code,422)

    def test_rental_analytics_and_maintenance(self):
        res = self.client.get('/api/v1/rentals/report', params={'start':'2027-01-01','end':'2027-01-31'})
        self.assertEqual(res.status_code,200,res.text)
        self.assertIn('booked_utilization_pct',res.json())
        res = self.client.get('/api/v1/maintenance',params={'as_of':'2027-01-31'})
        self.assertEqual(res.status_code,200,res.text)
        self.assertIn('due',res.json())

    def test_documents_upload_persist_and_catalog(self):
        response=self.client.post('/api/v1/documents/upload',files={'file':('hydraulics.txt',b'Hydraulic hoses require inspection before use.','text/plain')})
        self.assertEqual(response.status_code,200,response.text)
        docs=self.client.get('/api/v1/documents').json()
        self.assertGreaterEqual(len(docs['documents']),1)
        self.assertEqual(len(list((self.uploads/'manuals').glob('*.txt'))),1)

    def test_bad_uploads_rejected(self):
        self.assertEqual(self.client.post('/api/v1/documents/upload',files={'file':('bad.exe',b'hello','application/octet-stream')}).status_code,422)
        self.assertEqual(self.client.post('/api/v1/documents/upload',files={'file':('empty.txt',b'','text/plain')}).status_code,413)
        self.assertEqual(self.client.post('/api/v1/documents/upload',files={'file':('../bad.txt',b'data','text/plain')}).status_code,422)

    def test_index_status(self):
        res=self.client.get('/api/v1/index/status')
        self.assertEqual(res.status_code,200,res.text)

    def test_session_create_memory_question_history(self):
        aid=self.client.get('/api/v1/assets').json()['items'][0]['id']
        res=self.client.post('/api/v1/sessions',json={'asset_id':aid,'remember':True})
        self.assertEqual(res.status_code,201,res.text)
        sid=res.json()['session_id']
        answer=self.client.post(f'/api/v1/sessions/{sid}/ask',json={'question':'What is the status?'})
        self.assertEqual(answer.status_code,200,answer.text)
        self.assertEqual(answer.json()['answer'],'SQLite fleet answer')
        self.assertTrue(self.agent_calls)
        history=self.client.get(f'/api/v1/sessions/{sid}/history')
        self.assertEqual(history.status_code,200)
        self.assertEqual([e['kind'] for e in history.json()['events']],['question','answer'])
        off=self.client.patch(f'/api/v1/sessions/{sid}/memory',json={'enabled':False})
        self.assertEqual(off.status_code,200)
        self.assertFalse(off.json()['memory_enabled'])

    def test_unknown_session_and_unknown_equipment(self):
        self.assertEqual(self.client.post('/api/v1/sessions',json={'asset_id':'MISSING'}).status_code,422)
        self.assertEqual(self.client.get('/api/v1/sessions/'+'a'*32+'/history').status_code,422)

    def test_model_failure_no_partial_session_history(self):
        aid=self.client.get('/api/v1/assets').json()['items'][0]['id']
        sid=self.client.post('/api/v1/sessions',json={'asset_id':aid}).json()['session_id']
        def bad_agent(*args,**kwargs): raise RuntimeError('provider secret must not leak')
        app=create_app(db_path=self.db,store=self.store,ask_agent=bad_agent)
        with TestClient(app) as client:
            res=client.post(f'/api/v1/sessions/{sid}/ask',json={'question':'A question'})
        self.assertEqual(res.status_code,500)
        self.assertNotIn('provider secret',res.text)
        self.assertEqual(self.client.get(f'/api/v1/sessions/{sid}/history').json()['events'],[])

    def test_media_validation_happens_before_model(self):
        aid=self.client.get('/api/v1/assets').json()['items'][0]['id']
        sid=self.client.post('/api/v1/sessions',json={'asset_id':aid}).json()['session_id']
        res=self.client.post(f'/api/v1/sessions/{sid}/image',files={'file':('x.exe',b'bad','application/octet-stream')})
        self.assertEqual(res.status_code,422)
        res=self.client.post(f'/api/v1/sessions/{sid}/audio',files={'file':('x.txt',b'bad','text/plain')})
        self.assertEqual(res.status_code,422)

    def test_image_attachment_does_not_leave_temp_upload(self):
        aid=self.client.get('/api/v1/assets').json()['items'][0]['id']
        sid=self.client.post('/api/v1/sessions',json={'asset_id':aid}).json()['session_id']
        def image_processor(path,asset_id,**kwargs):
            self.assertTrue(Path(path).exists())
            return {'inspection_id':'a'*32,'asset_id':asset_id,'observations':{'summary':'mocked'}}
        app=create_app(db_path=self.db,store=self.store,uploads=self.uploads,image_processor=image_processor)
        with TestClient(app) as client:
            res=client.post(f'/api/v1/sessions/{sid}/image',files={'file':('x.png',b'png data','image/png')})
        self.assertEqual(res.status_code,200,res.text)
        self.assertEqual(list(self.uploads.glob('ui-*')),[])

    def test_audio_attachment_does_not_leave_temp_upload(self):
        aid=self.client.get('/api/v1/assets').json()['items'][0]['id']
        sid=self.client.post('/api/v1/sessions',json={'asset_id':aid}).json()['session_id']
        def audio_processor(path,asset_id,**kwargs):
            self.assertTrue(Path(path).exists())
            return {'report_id':'b'*32,'asset_id':asset_id}
        app=create_app(db_path=self.db,store=self.store,uploads=self.uploads,audio_processor=audio_processor)
        with TestClient(app) as client:
            res=client.post(f'/api/v1/sessions/{sid}/audio',files={'file':('x.wav',b'wave','audio/wav')})
        self.assertEqual(res.status_code,200,res.text)
        self.assertEqual(list(self.uploads.glob('ui-*')),[])

    def test_cannot_create_booking_through_api(self):
        schema=self.client.get('/openapi.json').json()
        self.assertNotIn('/api/v1/bookings',schema['paths'])
        self.assertEqual(self.client.post('/api/v1/bookings',json={}).status_code,404)


if __name__ == '__main__':
    unittest.main()
