"""Integration and regression tests for the Step 18 dashboard (offline, Windows-safe)."""
import io
import os
import sys
import tempfile
import unittest
from datetime import date
from pathlib import Path
from unittest.mock import MagicMock, patch

SRC = Path(__file__).resolve().parents[1] / 'src'
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))
from equipops_database import initialize as init_fleet
from equipops_database import reserve, load_database_state
from equipops_dashboard import (DashboardError, PAGE_NAMES, fleet, rental, maintenance,
                                 period, normalize_name, upload_bytes, temporary_upload,
                                 import_document, run_dashboard, MAX_UPLOAD_BYTES)


class DashboardTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.base = Path(self.temp.name)
        self.db = self.base / 'data' / 'fleet.sqlite3'
        init_fleet(self.db, demo=True)

    def test_navigation_covers_five_real_workspaces(self):
        self.assertEqual(PAGE_NAMES, ('Overview','Rentals','Maintenance','Documents','AI Workspace'))

    def test_overview_reads_sql_equipment(self):
        actual = fleet(self.db)
        self.assertGreater(actual['summary']['asset_count'], 0)
        self.assertEqual(len(actual['assets']), actual['summary']['asset_count'])

    def test_sql_rentals_present_without_csv(self):
        actual = rental(date(2027,1,1), date(2027,1,31), db_path=self.db)
        self.assertEqual(actual['start'], '2027-01-01')
        self.assertIn('scheduled_gross_value_in_window', actual)

    def test_maintenance_reads_existing_database_without_disconnection(self):
        result = maintenance(db_path=self.db, as_of=date(2027,1,1))
        self.assertIn('due', result)
        self.assertIn('orders', result)

    def test_period_validation(self):
        self.assertEqual(period(date(2027,1,1),date(2027,1,2)),('2027-01-01','2027-01-02'))
        with self.assertRaises(DashboardError): period(date(2027,2,2),date(2027,2,1))
        with self.assertRaises(DashboardError): period('2027-01-01',date(2027,2,1))
        with self.assertRaises(DashboardError): period(date(2000,1,1),date(2027,1,1))

    def test_filename_rejects_path_traversal(self):
        for value in ('../evil.txt','C:\\evil.pdf','../temp.jpg','evil.exe','', 'x'*256+'.txt'):
            with self.subTest(value=value), self.assertRaises(DashboardError):
                normalize_name(value)
        self.assertEqual(normalize_name('MANUAL.PDF'), '.pdf')

    def test_upload_rejects_empty_large_and_nonbytes(self):
        for value in (b'', b'x'*(MAX_UPLOAD_BYTES+1), 'text'):
            with self.subTest(value=type(value)), self.assertRaises(DashboardError):
                upload_bytes('a.txt', value)

    def test_temp_upload_removed_after_success(self):
        with temporary_upload('manual.txt', b'hello', folder=self.base) as target:
            self.assertEqual(target.read_bytes(), b'hello')
        self.assertFalse(target.exists())

    def test_temp_upload_removed_after_exception(self):
        with self.assertRaises(RuntimeError):
            with temporary_upload('record.wav', b'hello', folder=self.base) as target:
                raise RuntimeError('mock API failed')
        self.assertFalse(target.exists())

    def test_document_import_uses_stable_content_address(self):
        store = self.base / 'documents'
        uploads = self.base / 'uploads'
        result = import_document('actual-manual.txt', b'Inspect hydraulic hoses before each shift.\n', store=store, uploads=uploads)
        self.assertTrue(result)
        sources = list((uploads / 'manuals').glob('*.txt'))
        self.assertEqual(len(sources), 1)
        self.assertEqual(sources[0].read_bytes(), b'Inspect hydraulic hoses before each shift.\n')
        import_document('another.txt', b'Inspect hydraulic hoses before each shift.\n', store=store, uploads=uploads)
        self.assertEqual(len(list((uploads / 'manuals').glob('*.txt'))), 1)

    def test_document_import_rejects_media_extensions(self):
        with self.assertRaises(DashboardError):
            import_document('foo.jpg', b'pretend', store=self.base / 'documents', uploads=self.base)

    def test_document_import_removes_new_source_on_failure(self):
        with patch('equipops_dashboard.ingest_file', side_effect=RuntimeError('bad format')):
            with self.assertRaises(RuntimeError):
                import_document('bad.pdf', b'not pdf', store=self.base / 'documents', uploads=self.base)
        self.assertFalse(list((self.base / 'manuals').glob('*')))

    def test_missing_database_stops_before_other_services(self):
        st = MagicMock()
        st.stop.side_effect = RuntimeError('stopped')
        with self.assertRaisesRegex(RuntimeError, 'stopped'):
            run_dashboard(db_path=self.base/'missing.sqlite3', st_module=st)
        st.error.assert_called_once()
        st.stop.assert_called_once()

    def test_overview_streamlit_mock_reads_actual_sql(self):
        st = MagicMock()
        st.sidebar.radio.return_value = 'Overview'
        st.columns.return_value = [MagicMock() for _ in range(4)]
        run_dashboard(db_path=self.db, st_module=st)
        self.assertTrue(st.columns.called)
        self.assertTrue(st.subheader.called)

    def test_rental_reversed_dates_rejected_before_query(self):
        with patch('equipops_dashboard.rental_report') as business:
            with self.assertRaises(DashboardError):
                rental(date(2027,4,4), date(2027,4,1), db_path=self.db)
            business.assert_not_called()

    def test_import_does_not_invent_sql_asset_link(self):
        with patch('equipops_dashboard.ingest_file', return_value={'ok': True}) as backend:
            import_document('manual.txt', b'valid', store=self.base/'docs', uploads=self.base)
        self.assertIsNone(backend.call_args.kwargs['asset_id'])


if __name__ == '__main__':
    unittest.main()
