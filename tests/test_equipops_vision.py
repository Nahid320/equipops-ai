"""Step 15 regression/integration tests; no API credentials or network needed."""
from __future__ import annotations

import io
from contextlib import closing
import json
import os
import sqlite3
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))

from PIL import Image
from equipops_core import _empty_state, _put_asset
from equipops_database import _create_from_state, load_database_state
from equipops_vision import (VisionError, _asset_exists, _schema, analyze_image,
                             configuration, create_demo_image, initialize, inspect,
                             list_inspections, prepare_image, review,
                             validate_observations)


def good_result():
    return {'summary': 'A machine is visible.', 'image_quality': 'adequate',
            'observations': [{'component': 'wheel', 'visible_evidence': 'A dark wheel shape is visible.',
                              'possible_concern': 'Condition cannot be established.', 'priority': 'review'}],
            'recommended_next_step': 'Request a qualified human inspection.'}


class FakeClient:
    def __init__(self, payload=None, failure=None):
        self.payload = good_result() if payload is None else payload
        self.failure = failure
        self.last = None
        self.responses = self

    def create(self, **kwargs):
        self.last = kwargs
        if self.failure:
            raise self.failure
        return SimpleNamespace(output_text=json.dumps(self.payload),
                               usage=SimpleNamespace(input_tokens=123, output_tokens=45))


class VisionTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.db = self.root / 'data' / 'fleet.sqlite3'
        state = _empty_state('CAD')
        _put_asset(state, 'EX-101', 'Test excavator', 'excavator', '250.00')
        _create_from_state(self.db, state)
        self.image = self.root / 'photo.jpg'
        Image.new('RGB', (320, 240), (240, 196, 40)).save(self.image)
        self.photos = self.root / 'private_photos'

    def _inspect(self, client=None):
        return inspect(self.image, 'EX-101', db_path=self.db,
                       image_dir=self.photos, client=client or FakeClient())

    def test_actual_sql_asset_link_and_record(self):
        result = self._inspect()
        self.assertEqual(result['asset_id'], 'EX-101')
        self.assertEqual(result['status'], 'unverified')
        self.assertEqual(len(list_inspections(db_path=self.db)), 1)
        self.assertEqual(load_database_state(self.db)['assets']['EX-101']['status'], 'available')

    def test_unknown_asset_rejected_before_model(self):
        with self.assertRaisesRegex(VisionError, 'Unknown equipment'):
            inspect(self.image, 'MISSING', db_path=self.db, image_dir=self.photos, client=FakeClient())
        self.assertFalse(self.photos.exists())

    def test_creates_sql_table_with_foreign_key(self):
        initialize(self.db)
        with closing(sqlite3.connect(self.db)) as conn:
            keys = conn.execute('PRAGMA foreign_key_list(visual_inspections)').fetchall()
        self.assertTrue(any(x[2] == 'assets' for x in keys))

    def test_does_not_break_step6_schema_or_state(self):
        initialize(self.db)
        initialize(self.db)
        state = load_database_state(self.db)
        self.assertIn('EX-101', state['assets'])

    def test_asset_filter(self):
        self._inspect()
        self.assertEqual(len(list_inspections(db_path=self.db, asset_id='EX-101')), 1)
        with self.assertRaises(VisionError):
            list_inspections(db_path=self.db, asset_id='NOT-HERE')

    def test_reviewer_annotation_does_not_change_asset(self):
        entry = self._inspect()
        updated = review(entry['inspection_id'], 'Reviewed; arrange on-site inspection.', db_path=self.db)
        self.assertEqual(updated['status'], 'reviewed')
        stored = list_inspections(db_path=self.db)[0]
        self.assertIn('on-site', stored['reviewer_note'])
        self.assertEqual(load_database_state(self.db)['assets']['EX-101']['status'], 'available')

    def test_second_review_rejected(self):
        entry = self._inspect()
        review(entry['inspection_id'], 'Seen by mechanic', db_path=self.db)
        with self.assertRaisesRegex(VisionError, 'already reviewed'):
            review(entry['inspection_id'], 'Seen twice', db_path=self.db)

    def test_no_raw_image_data_in_database(self):
        self._inspect()
        record = list_inspections(db_path=self.db)[0]
        self.assertNotIn('image_file', record)
        self.assertEqual(len(record['image_sha256']), 64)
        self.assertEqual(len(list(self.photos.glob('*.jpg'))), 1)

    def test_jpeg_output_strips_exif(self):
        image = Image.new('RGB', (320, 240), 'yellow')
        exif = Image.Exif()
        exif[271] = 'PRIVATE CAMERA IDENTIFIER'
        image.save(self.image, exif=exif)
        raw, _meta = prepare_image(self.image)
        self.assertNotIn(b'PRIVATE CAMERA IDENTIFIER', raw)
        with Image.open(io.BytesIO(raw)) as cleaned:
            self.assertEqual(cleaned.getexif().get(271), None)

    def test_resizing_and_rgba_conversion(self):
        img = self.root / 'transparent.png'
        Image.new('RGBA', (1800, 1000), (255, 0, 0, 100)).save(img)
        raw, meta = prepare_image(img)
        self.assertLessEqual(max(meta['width'], meta['height']), 1600)
        with Image.open(io.BytesIO(raw)) as output:
            self.assertEqual(output.mode, 'RGB')

    def test_format_and_bad_content_rejected(self):
        invalid = self.root / 'fake.png'
        invalid.write_bytes(b'garbage')
        with self.assertRaises(VisionError):
            prepare_image(invalid)
        invalid = self.root / 'notes.txt'
        invalid.write_bytes(b'hello')
        with self.assertRaises(VisionError):
            prepare_image(invalid)

    def test_tiny_image_rejected(self):
        Image.new('RGB', (12, 12)).save(self.image)
        with self.assertRaisesRegex(VisionError, 'dimensions'):
            prepare_image(self.image)

    def test_payload_schema_rejects_extra_fields(self):
        p = good_result()
        p['command'] = 'disable equipment'
        with self.assertRaises(VisionError):
            validate_observations(p)

    def test_payload_schema_rejects_invalid_priority(self):
        p = good_result()
        p['observations'][0]['priority'] = 'machine_is_broken'
        with self.assertRaises(VisionError):
            validate_observations(p)

    def test_payload_schema_rejects_long_list(self):
        p = good_result()
        p['observations'] *= 9
        with self.assertRaises(VisionError):
            validate_observations(p)

    def test_api_receives_sanitized_base64_image_and_schema(self):
        fake = FakeClient()
        result = self._inspect(fake)
        content = fake.last['input'][0]['content']
        self.assertEqual(content[1]['type'], 'input_image')
        self.assertTrue(content[1]['image_url'].startswith('data:image/jpeg;base64,'))
        self.assertFalse(fake.last['store'])
        self.assertEqual(fake.last['text']['format']['type'], 'json_schema')
        self.assertEqual(result['usage']['input_tokens'], 123)

    def test_api_error_does_not_save_image_or_record(self):
        with self.assertRaisesRegex(VisionError, 'API request failed'):
            self._inspect(FakeClient(failure=RuntimeError('offline')))
        self.assertEqual(list_inspections(db_path=self.db), [])
        self.assertFalse(self.photos.exists())

    def test_invalid_model_result_not_stored(self):
        with self.assertRaises(VisionError):
            self._inspect(FakeClient(payload={'summary': 'incomplete'}))
        self.assertEqual(list_inspections(db_path=self.db), [])

    def test_synthetic_demo_image_is_labeled(self):
        path = self.root / 'demo.jpg'
        result = create_demo_image(path)
        self.assertTrue(result['synthetic'])
        self.assertGreater(path.stat().st_size, 1000)
        prepare_image(path)

    def test_dotenv_reads_project_root_key_not_shell(self):
        from equipops_vision import ROOT as project_root
        with patch('dotenv.dotenv_values', return_value={'OPENAI_API_KEY': 'from-file',
                                                          'OPENAI_MODEL': 'vision-model'}) as load:
            with patch.dict(os.environ, {'OPENAI_API_KEY': 'STALE-KEY'}):
                config = configuration()
        load.assert_called_once_with(project_root / '.env')
        self.assertEqual(config, {'api_key': 'from-file', 'model': 'vision-model'})

    def test_missing_key_rejected(self):
        with patch('dotenv.dotenv_values', return_value={}):
            with self.assertRaisesRegex(VisionError, 'OPENAI_API_KEY'):
                configuration()

    def test_inspection_id_validation(self):
        with self.assertRaises(VisionError):
            review('../wrong', 'test', db_path=self.db)

    def test_unknown_inspection_rejected(self):
        with self.assertRaises(VisionError):
            review('a' * 32, 'test', db_path=self.db)


if __name__ == '__main__':
    unittest.main()
