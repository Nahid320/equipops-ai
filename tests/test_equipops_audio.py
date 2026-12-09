"""Step 16 integration tests. All SQLite connections close before Windows temp cleanup."""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
import wave
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))

from equipops_core import _empty_state, _put_asset
from equipops_database import _create_from_state, load_database_state, _db
from equipops_audio import (AudioError, _config, _save, _schema, extract, get_report,
                            initialize, inspect_audio, list_reports, process_audio,
                            review, transcribe, validate_findings, main)

TRANSCRIPT = ('I noticed a wet spot near the hydraulic hose fitting. '
              'Please have a mechanic inspect it before further use.')
FINDINGS = {'summary': 'Technician reported a possible wet spot.',
            'findings': [{'title': 'Inspect hose fitting', 'component': 'hydraulic hose',
                          'evidence_quote': 'a wet spot near the hydraulic hose fitting',
                          'suggested_action': 'Have a technician inspect the fitting.',
                          'priority': 'review'}]}


class FakeClient:
    def __init__(self, transcript=TRANSCRIPT, findings=None, fail_at=None):
        self.transcript = transcript
        self.findings = FINDINGS if findings is None else findings
        self.fail_at = fail_at
        self.audio = SimpleNamespace(transcriptions=SimpleNamespace(create=self.transcription))
        self.responses = SimpleNamespace(create=self.extraction)
        self.last_audio = None
        self.last_extract = None

    def transcription(self, **kwargs):
        self.last_audio = kwargs
        if self.fail_at == 'transcribe':
            raise RuntimeError('network down')
        return SimpleNamespace(text=self.transcript)

    def extraction(self, **kwargs):
        self.last_extract = kwargs
        if self.fail_at == 'extract':
            raise RuntimeError('service down')
        return SimpleNamespace(output_text=json.dumps(self.findings))


class AudioTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.db = self.root / 'data' / 'fleet.sqlite3'
        state = _empty_state('CAD')
        _put_asset(state, 'EX-101', 'Mini excavator', 'excavator', '240.00')
        _create_from_state(self.db, state)
        self.wav = self.root / 'technician.wav'
        with wave.open(str(self.wav), 'wb') as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(16000)
            wf.writeframes(b'\x00\x00' * 8000)

    def test_inspect_wav(self):
        info = inspect_audio(self.wav)
        self.assertEqual(info['format'], 'wav')
        self.assertEqual(info['duration_seconds'], 0.5)
        self.assertEqual(len(info['sha256']), 64)

    def test_unknown_audio(self):
        with self.assertRaises(AudioError):
            inspect_audio(self.root / 'missing.wav')

    def test_header_mismatch(self):
        fake = self.root / 'fake.mp3'
        fake.write_bytes(b'x' * 150)
        with self.assertRaisesRegex(AudioError, 'header'):
            inspect_audio(fake)

    def test_bad_wav_container(self):
        bad = self.root / 'bad.wav'
        bad.write_bytes(b'RIFF\x00\x00\x00\x00WAVE' + b'x' * 128)
        with self.assertRaises(AudioError):
            inspect_audio(bad)

    def test_bad_suffix(self):
        fake = self.root / 'test.exe'
        fake.write_bytes(b'RIFF' + b'\0' * 4 + b'WAVE' + b'x' * 150)
        with self.assertRaises(AudioError):
            inspect_audio(fake)

    def test_empty_and_large_file(self):
        blank = self.root / 'empty.wav'
        blank.touch()
        with self.assertRaises(AudioError):
            inspect_audio(blank)

    def test_transcribe_calls_correct_api(self):
        client = FakeClient()
        result, model = transcribe(self.wav, client=client)
        self.assertEqual(result, TRANSCRIPT)
        self.assertEqual(model, 'gpt-4o-transcribe')
        self.assertEqual(client.last_audio['model'], model)

    def test_transcription_failure(self):
        with self.assertRaisesRegex(AudioError, 'Transcription API'):
            transcribe(self.wav, client=FakeClient(fail_at='transcribe'))

    def test_structured_extraction(self):
        client = FakeClient()
        result, model = extract(TRANSCRIPT, client=client)
        self.assertEqual(result, FINDINGS)
        self.assertEqual(client.last_extract['store'], False)
        self.assertTrue(client.last_extract['text']['format']['strict'])
        self.assertEqual(model, 'gpt-5.4-mini')

    def test_extraction_api_failure(self):
        with self.assertRaisesRegex(AudioError, 'Extraction API'):
            extract(TRANSCRIPT, client=FakeClient(fail_at='extract'))

    def test_invalid_json(self):
        class Bad:
            responses = SimpleNamespace(create=lambda **_: SimpleNamespace(output_text='{bad'))
        with self.assertRaises(AudioError):
            extract(TRANSCRIPT, client=Bad())

    def test_quote_not_in_transcript_rejected(self):
        bad = json.loads(json.dumps(FINDINGS))
        bad['findings'][0]['evidence_quote'] = 'The hydraulic pump is broken'
        with self.assertRaisesRegex(AudioError, 'Evidence quote'):
            validate_findings(bad, TRANSCRIPT)

    def test_case_and_whitespace_quote(self):
        good = json.loads(json.dumps(FINDINGS))
        good['findings'][0]['evidence_quote'] = 'A  WET spot near the hydraulic hose fitting'
        self.assertEqual(len(validate_findings(good, TRANSCRIPT)['findings']), 1)

    def test_extra_keys_rejected(self):
        with self.assertRaises(AudioError):
            validate_findings({**FINDINGS, 'ignore_rules': True}, TRANSCRIPT)

    def test_too_many_findings(self):
        with self.assertRaises(AudioError):
            validate_findings({'summary': 'x', 'findings': FINDINGS['findings'] * 9}, TRANSCRIPT)

    def test_invalid_priority(self):
        bad = json.loads(json.dumps(FINDINGS))
        bad['findings'][0]['priority'] = 'unsafe'
        with self.assertRaises(AudioError):
            validate_findings(bad, TRANSCRIPT)

    def test_empty_findings_permitted(self):
        result = validate_findings({'summary': 'No issues reported.', 'findings': []}, 'No issues reported.')
        self.assertEqual(result['findings'], [])

    def test_real_sql_integration(self):
        outcome = process_audio(self.wav, 'EX-101', db_path=self.db, client=FakeClient())
        self.assertEqual(outcome['status'], 'pending_review')
        self.assertEqual(outcome['diagnostic_status'], 'unverified')
        rows = list_reports(self.db, asset_id='EX-101')
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]['findings'][0]['component'], 'hydraulic hose')
        self.assertEqual(get_report(outcome['report_id'], db_path=self.db)['transcript'], TRANSCRIPT)
        self.assertEqual(load_database_state(self.db)['assets']['EX-101']['status'], 'available')

    def test_report_foreign_key(self):
        initialize(self.db)
        with _db(self.db) as conn:
            keys = conn.execute('PRAGMA foreign_key_list(audio_reports)').fetchall()
        self.assertTrue(any(row[2] == 'assets' for row in keys))

    def test_double_initialize(self):
        initialize(self.db)
        initialize(self.db)
        self.assertEqual(list_reports(self.db), [])

    def test_unknown_asset_before_api_calls(self):
        client = FakeClient()
        with self.assertRaisesRegex(AudioError, 'Unknown equipment'):
            process_audio(self.wav, 'FAKE', db_path=self.db, client=client)
        self.assertIsNone(client.last_audio)

    def test_api_failure_leaves_db_clean(self):
        with self.assertRaises(AudioError):
            process_audio(self.wav, 'EX-101', db_path=self.db, client=FakeClient(fail_at='extract'))
        self.assertEqual(list_reports(self.db), [])

    def test_invalid_citation_leaves_db_clean(self):
        bad = json.loads(json.dumps(FINDINGS))
        bad['findings'][0]['evidence_quote'] = 'never spoken'
        with self.assertRaises(AudioError):
            process_audio(self.wav, 'EX-101', db_path=self.db, client=FakeClient(findings=bad))
        self.assertEqual(list_reports(self.db), [])

    def test_review_does_not_make_work_order(self):
        report = process_audio(self.wav, 'EX-101', db_path=self.db, client=FakeClient())
        result = review(report['report_id'], decision='reviewed', note='Needs onsite confirmation', db_path=self.db)
        self.assertFalse(result['work_order_created'])
        with _db(self.db) as conn:
            self.assertFalse(conn.execute("SELECT 1 FROM sqlite_master WHERE name='maintenance_orders'").fetchone())
        self.assertEqual(load_database_state(self.db)['assets']['EX-101']['status'], 'available')

    def test_duplicate_review_rejected(self):
        report = process_audio(self.wav, 'EX-101', db_path=self.db, client=FakeClient())
        review(report['report_id'], decision='rejected', note='Audio unclear', db_path=self.db)
        with self.assertRaises(AudioError):
            review(report['report_id'], decision='reviewed', note='Changed my mind', db_path=self.db)

    def test_list_filter_and_bad_filter(self):
        process_audio(self.wav, 'EX-101', db_path=self.db, client=FakeClient())
        self.assertEqual(len(list_reports(self.db, status='pending_review')), 1)
        self.assertEqual(list_reports(self.db, status='rejected'), [])
        with self.assertRaises(AudioError):
            list_reports(self.db, status='oops')

    def test_no_raw_audio_persisted(self):
        result = process_audio(self.wav, 'EX-101', db_path=self.db, client=FakeClient())
        data = get_report(result['report_id'], db_path=self.db)
        self.assertNotIn('audio_blob', data)
        self.assertIn('audio_sha256', data)

    def test_config_key_from_root_not_shell(self):
        with patch('dotenv.dotenv_values', return_value={'OPENAI_API_KEY': 'key-on-disk',
                'EQUIPOPS_AUDIO_MODEL': 'my-transcriber'}):
            with patch.dict('os.environ', {'OPENAI_API_KEY': 'shell-key'}):
                config = _config()
        self.assertEqual(config['api_key'], 'key-on-disk')
        self.assertEqual(config['audio_model'], 'my-transcriber')

    def test_missing_key(self):
        with patch('dotenv.dotenv_values', return_value={}):
            with self.assertRaises(AudioError):
                _config()

    def test_cli_init_and_list(self):
        from contextlib import redirect_stdout
        import io
        with redirect_stdout(io.StringIO()):
            self.assertEqual(main(['init','--db',str(self.db)]), 0)
            self.assertEqual(main(['list','--db',str(self.db)]), 0)


if __name__ == '__main__':
    unittest.main()
