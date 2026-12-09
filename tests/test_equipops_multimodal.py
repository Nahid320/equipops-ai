"""Step 17 end-to-end session, multimodal, and Windows-safe SQL tests."""
import json
import sqlite3
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

SRC = Path(__file__).resolve().parents[1] / 'src'
if not SRC.is_dir():
    SRC = Path(__file__).resolve().parents[2] / 'src'
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import equipops_multimodal as m
from equipops_database import initialize as init_db


class MultimodalTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.db = Path(self.temp.name) / 'fleet.sqlite3'
        init_db(self.db, demo=True)
        self.asset = 'EX-101'
        self.s = m.start(self.asset, remember=True, db_path=self.db)['session_id']

    def fake_agent(self, prompt, **kwargs):
        self.last_prompt = prompt
        self.assertEqual(Path(kwargs['db_path']), self.db)
        return {'answer': 'Schedule a technician review.', 'citations': [], 'tool_calls': [], 'usage': None}

    def test_new_session_is_linked_to_real_asset(self):
        record = m.history(self.s, db_path=self.db)
        self.assertEqual(record['session']['asset_id'], self.asset)
        self.assertEqual(record['events'], [])

    def test_unknown_asset_rejected_without_session(self):
        with self.assertRaises(m.SessionError):
            m.start('DOES-NOT-EXIST', db_path=self.db)
        with m._db(self.db) as conn:
            self.assertEqual(conn.execute('SELECT count(*) FROM ai_sessions').fetchone()[0], 1)

    def test_invalid_memory_type(self):
        with self.assertRaises(m.SessionError):
            m.start(self.asset, remember=1, db_path=self.db)

    def test_memorized_conversation_uses_only_same_session(self):
        m.note(self.s, 'The component reported was a hose.', db_path=self.db)
        m.ask(self.s, 'What is next?', db_path=self.db, agent=self.fake_agent)
        self.assertIn('component reported was a hose', self.last_prompt)
        self.assertIn('What is next?', self.last_prompt)
        self.assertEqual([x['kind'] for x in m.history(self.s, db_path=self.db)['events']],
                         ['note', 'question', 'answer'])

    def test_no_memory_does_not_replay_prior_messages(self):
        sid = m.start(self.asset, db_path=self.db)['session_id']
        m.ask(sid, 'First question secretlike', db_path=self.db, agent=self.fake_agent)
        m.ask(sid, 'Second question', db_path=self.db, agent=self.fake_agent)
        self.assertNotIn('First question secretlike', self.last_prompt)
        self.assertIn('Second question', self.last_prompt)
        self.assertEqual(len(m.history(sid, db_path=self.db)['events']), 4)

    def test_memory_is_session_isolated(self):
        other = m.start(self.asset, remember=True, db_path=self.db)['session_id']
        m.note(self.s, 'Private session marker ALPHA', db_path=self.db)
        m.ask(other, 'Status?', db_path=self.db, agent=self.fake_agent)
        self.assertNotIn('ALPHA', self.last_prompt)

    def test_failed_agent_call_leaves_no_session_events(self):
        def broken(prompt, **kwargs):
            raise RuntimeError('network offline')
        with self.assertRaises(RuntimeError):
            m.ask(self.s, 'Report?', db_path=self.db, agent=broken)
        self.assertEqual(m.history(self.s, db_path=self.db)['events'], [])

    def test_invalid_agent_output_not_saved(self):
        with self.assertRaises(m.SessionError):
            m.ask(self.s, 'Report?', db_path=self.db, agent=lambda *a, **k: {'answer': ''})
        self.assertEqual(m.history(self.s, db_path=self.db)['events'], [])

    def test_long_context_bounded(self):
        for n in range(15):
            m.note(self.s, f'note{n}' + ('x' * 500), db_path=self.db)
        m.ask(self.s, 'Inspect?', db_path=self.db, agent=self.fake_agent)
        self.assertLess(len(self.last_prompt), 7000)
        self.assertIn('note14', self.last_prompt)
        self.assertNotIn('note0', self.last_prompt)

    def test_note_requires_explicit_memory(self):
        sid = m.start(self.asset, db_path=self.db)['session_id']
        with self.assertRaises(m.SessionError):
            m.note(sid, 'Do not store', db_path=self.db)
        m.memory(sid, True, db_path=self.db)
        m.note(sid, 'Now store', db_path=self.db)
        m.memory(sid, False, db_path=self.db)
        m.ask(sid, 'Status?', db_path=self.db, agent=self.fake_agent)
        self.assertNotIn('Now store', self.last_prompt)

    def test_image_links_existing_inspection_reference(self):
        reference = 'a' * 32
        def mocked(image, asset, **kwargs):
            self.assertEqual(asset, self.asset)
            return {'inspection_id': reference, 'asset_id': asset, 'observations': {'summary': 'unverified'}}
        output = m.attach_image(self.s, 'sample.jpg', db_path=self.db, vision=mocked)
        self.assertEqual(output['inspection_id'], reference)
        event = m.history(self.s, db_path=self.db)['events'][0]
        self.assertEqual((event['kind'], event['source_id']), ('image', reference))
        self.assertNotIn('unverified visual findings', self.last_prompt if hasattr(self,'last_prompt') else '')

    def test_multimodal_context_reads_real_sql_media_summaries(self):
        import equipops_vision as v
        import equipops_audio as a
        v.initialize(self.db)
        a.initialize(self.db)
        image_id, audio_id = 'c'*32, 'd'*32
        with m._db(self.db) as conn:
            with m._transaction(conn):
                conn.execute('INSERT INTO visual_inspections '
                    '(id,asset_id,created_at,model,image_sha256,image_file,image_width,image_height,observations_json) '
                    'VALUES (?,?,?,?,?,?,?,?,?)',
                    (image_id,self.asset,m._utc(),'mock','abc','demo.jpg',100,100,
                     json.dumps({'summary':'Check hydraulic fitting visually'})))
                conn.execute('INSERT INTO audio_reports '
                    '(id,asset_id,created_at,audio_sha256,audio_format,transcription_model,extraction_model,transcript,summary) '
                    'VALUES (?,?,?,?,?,?,?,?,?)',
                    (audio_id,self.asset,m._utc(),'abc','wav','mock','mock',
                     'Hose looks damp','Technician reported a damp hose'))
        m.attach_image(self.s,'demo.jpg',db_path=self.db,
                       vision=lambda *args,**kwargs: {'inspection_id':image_id,'asset_id':self.asset})
        m.attach_audio(self.s,'demo.wav',db_path=self.db,
                       processor=lambda *args,**kwargs: {'report_id':audio_id,'asset_id':self.asset})
        m.ask(self.s,'Give a combined assessment',db_path=self.db,agent=self.fake_agent)
        self.assertIn('Check hydraulic fitting visually',self.last_prompt)
        self.assertIn('Technician reported a damp hose',self.last_prompt)
        self.assertIn('not a verified diagnosis',self.last_prompt)

    def test_image_rejects_wrong_asset_reference(self):
        def mocked(*args, **kwargs):
            return {'inspection_id': 'a'*32, 'asset_id': 'SOMEONE-ELSE'}
        with self.assertRaises(m.SessionError):
            m.attach_image(self.s, 'photo.jpg', db_path=self.db, vision=mocked)
        self.assertEqual(m.history(self.s, db_path=self.db)['events'], [])

    def test_audio_links_existing_draft_reference(self):
        def mocked(path, asset, **kwargs):
            return {'report_id': 'b' * 32, 'asset_id': asset}
        result = m.attach_audio(self.s, 'voice.wav', db_path=self.db, processor=mocked)
        self.assertEqual(result['status'], 'pending_review')
        event = m.history(self.s, db_path=self.db)['events'][0]
        self.assertEqual((event['kind'], event['source_id']), ('audio', 'b'*32))

    def test_audio_rejects_wrong_asset(self):
        with self.assertRaises(m.SessionError):
            m.attach_audio(self.s, 'voice.wav', db_path=self.db,
                           processor=lambda *args, **kw: {'report_id': 'b'*32, 'asset_id': 'X'})

    def test_media_processing_failure_does_not_write_event(self):
        def broken(*args, **kwargs):
            raise ValueError('invalid media')
        with self.assertRaises(ValueError):
            m.attach_audio(self.s, 'bad.wav', db_path=self.db, processor=broken)
        self.assertEqual(m.history(self.s, db_path=self.db)['events'], [])

    def test_forget_removes_only_local_session_records(self):
        other = m.start(self.asset, db_path=self.db)['session_id']
        m.note(self.s, 'disposable', db_path=self.db)
        m.forget(self.s, db_path=self.db)
        with self.assertRaises(m.SessionError):
            m.history(self.s, db_path=self.db)
        self.assertEqual(m.history(other, db_path=self.db)['events'], [])
        with m._db(self.db) as conn:
            self.assertIsNotNone(conn.execute('SELECT 1 FROM assets WHERE id=?',(self.asset,)).fetchone())

    def test_invalid_session_id_rejected(self):
        for bad in ('../escape', '', '0'*31, 'X'*32):
            with self.assertRaises(m.SessionError):
                m.history(bad, db_path=self.db)

    def test_invalid_payloads(self):
        for invalid in ('', ' ' * 7, 'x' * 1501):
            with self.assertRaises(m.SessionError):
                m.ask(self.s, invalid, db_path=self.db, agent=self.fake_agent)

    def test_history_limit_bounds(self):
        for limit in (0, -1, 201, 1.1, True):
            with self.assertRaises(m.SessionError):
                m.history(self.s, db_path=self.db, limit=limit)

    def test_sql_foreign_key_integrity(self):
        with m._db(self.db) as conn:
            fk = conn.execute('PRAGMA foreign_key_check').fetchall()
            self.assertEqual(fk, [])
            self.assertEqual(conn.execute('PRAGMA foreign_keys').fetchone()[0], 1)

    def test_many_starts_do_not_lock_temporary_database(self):
        for _ in range(8):
            m.start(self.asset, db_path=self.db)
        with m._db(self.db) as conn:
            self.assertGreater(conn.execute('SELECT count(*) FROM ai_sessions').fetchone()[0], 8)

    def test_read_only_agent_response_propagates_citations(self):
        evidence = [{'statement':'Check fluid level','reference':'page 3','evidence_quote':'Check fluid level'}]
        result = m.ask(self.s, 'What should I check?', db_path=self.db,
                       agent=lambda *_a,**_kw: {'answer':'Check fluid level', 'citations':evidence})
        self.assertEqual(result['citations'], evidence)

    def test_memory_flag_changes_context_only(self):
        m.note(self.s, 'saved-before-disable', db_path=self.db)
        m.memory(self.s, False, db_path=self.db)
        m.ask(self.s, 'Next', db_path=self.db, agent=self.fake_agent)
        self.assertNotIn('saved-before-disable', self.last_prompt)
        self.assertTrue(any('saved-before-disable' in row['content'] for row in m.history(self.s, db_path=self.db)['events']))


if __name__ == '__main__':
    unittest.main()
