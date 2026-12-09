"""Step 6 SQLite repository integration and migration regression tests."""
from __future__ import annotations

import concurrent.futures
from contextlib import closing
import json
import sqlite3
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))

import equipops_core as core
import equipops_database as db


class DatabaseTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.sql = self.root / 'data' / 'fleet.sqlite3'
        self.json = self.root / 'fleet.json'

    def init(self, demo=False):
        return db.initialize(self.sql, demo=demo)

    def test_initialize_and_schema(self):
        result = self.init()
        self.assertEqual(result['schema_version'], 2)
        self.assertEqual(db.integrity(self.sql)['asset_count'], 0)
        with closing(sqlite3.connect(self.sql)) as conn:
            self.assertEqual(conn.execute('PRAGMA user_version').fetchone()[0], 2)
            self.assertEqual(conn.execute('PRAGMA journal_mode').fetchone()[0], 'delete')

    def test_demo_matches_step_one_shape(self):
        self.init(True)
        state = db.load_database_state(self.sql)
        self.assertEqual(set(state['assets']), {'EX-101','WL-201','SK-301'})
        self.assertEqual(len(state['bookings']), 2)
        self.assertEqual(db.summarize(self.sql)['booking_count'], 2)

    def test_file_already_exists_remains_untouched(self):
        self.sql.parent.mkdir(parents=True)
        self.sql.write_bytes(b'existing')
        with self.assertRaises(db.DatabaseError):
            self.init()
        self.assertEqual(self.sql.read_bytes(), b'existing')

    def test_import_existing_json_preserves_every_record_and_source(self):
        core.initialize(self.json, demo=True)
        core.add_asset(self.json, 'EX-555', 'Test', 'excavator', '100.00')
        before = core.load_state(self.json)
        original_bytes = self.json.read_bytes()
        response = db.migrate_json(self.json, self.sql)
        self.assertTrue(response['source_untouched'])
        self.assertEqual(db.load_database_state(self.sql), before)
        self.assertEqual(self.json.read_bytes(), original_bytes)

    def test_import_rejects_invalid_json_without_creating_db(self):
        self.json.write_text('{not json}', encoding='utf-8')
        with self.assertRaises(core.EquipOpsError):
            db.migrate_json(self.json, self.sql)
        self.assertFalse(self.sql.exists())

    def test_import_no_overwrite_or_duplicate(self):
        core.initialize(self.json)
        db.migrate_json(self.json, self.sql)
        with self.assertRaises(db.DatabaseError):
            db.migrate_json(self.json, self.sql)

    def test_add_book_close_and_money_snapshot(self):
        self.init()
        db.add_asset(self.sql, 'EX-99', 'Mini excavator', 'excavator', '123.45')
        booking = db.reserve(self.sql, 'EX-99', 'Example Customer', '2027-03-01', '2027-03-03')
        self.assertEqual(booking['total_cents'], 37035)
        self.assertEqual(booking['rental_days'], 3)
        self.assertEqual(db.summarize(self.sql)['scheduled_gross_value'], '370.35')
        self.assertEqual(db.close_booking(self.sql, booking['id'])['status'], 'closed')
        self.assertEqual(db.integrity(self.sql)['event_count'], 3)
        with self.assertRaises(core.EquipOpsError):
            db.close_booking(self.sql, booking['id'])

    def test_reserved_and_closed_block_overlapping_periods(self):
        self.init()
        db.add_asset(self.sql, 'EX-99', 'Mini', 'excavator', '200')
        db.reserve(self.sql, 'EX-99', 'A', '2027-04-10', '2027-04-12')
        with self.assertRaisesRegex(core.EquipOpsError, 'already booked'):
            db.reserve(self.sql, 'EX-99', 'B', '2027-04-12', '2027-04-13')
        self.assertEqual(db.reserve(self.sql, 'EX-99', 'B', '2027-04-13', '2027-04-15')['id'], 'R-00002')
        db.close_booking(self.sql, 'R-00001')
        with self.assertRaises(core.EquipOpsError):
            db.reserve(self.sql, 'EX-99', 'C', '2027-04-10', '2027-04-11')
        self.assertEqual(len(db.load_database_state(self.sql)['bookings']), 2)

    def test_maintenance_and_date_validation(self):
        self.init()
        db.add_asset(self.sql, 'EX-99', 'Mini', 'excavator', '99')
        db.change_status(self.sql, 'EX-99', 'maintenance')
        self.assertEqual(db.available_assets(self.sql, '2027-02-10','2027-02-12'), [])
        with self.assertRaises(core.EquipOpsError):
            db.reserve(self.sql, 'EX-99','Test', '2027-02-10','2027-02-12')
        db.change_status(self.sql, 'EX-99', 'available')
        self.assertEqual(db.available_assets(self.sql, '2027-02-10','2027-02-12')[0]['id'], 'EX-99')
        with self.assertRaises(core.EquipOpsError):
            db.reserve(self.sql, 'EX-99','Test', '2027-02-13','2027-02-12')
        with self.assertRaises(core.EquipOpsError):
            db.add_asset(self.sql, 'EX-99', 'Duplicate', 'excavator', '50')

    def test_category_filter(self):
        self.init()
        db.add_asset(self.sql,'EX-99','Mini','excavator','100')
        db.add_asset(self.sql,'WL-99','Loader','loader','100')
        self.assertEqual([a['id'] for a in db.available_assets(self.sql,'2027-01-01','2027-01-05',category='loader')], ['WL-99'])

    def test_concurrent_booking_does_not_double_book(self):
        self.init()
        db.add_asset(self.sql, 'EX-99', 'Mini', 'excavator', '100')
        def attempt(i):
            try:
                return db.reserve(self.sql, 'EX-99', f'Customer{i}', '2027-07-01','2027-07-05')['id']
            except core.EquipOpsError:
                return None
        with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
            outcomes = list(pool.map(attempt, range(12)))
        self.assertEqual(len([r for r in outcomes if r]), 1)
        self.assertEqual(db.summarize(self.sql)['booking_count'], 1)
        self.assertEqual(db.integrity(self.sql)['foreign_key_violations'],0)

    def test_sql_constraints_prevent_direct_overlap(self):
        self.init()
        db.add_asset(self.sql,'EX-99','Mini','excavator','100')
        b = db.reserve(self.sql,'EX-99','One','2027-08-01','2027-08-05')
        with closing(sqlite3.connect(self.sql)) as conn:
            with self.assertRaises(sqlite3.IntegrityError):
                conn.execute('''INSERT INTO bookings VALUES (?,?,?,?,?,?,?,?,?,?,?)''',
                             ('R-99999','EX-99','Two','2027-08-05','2027-08-06',2,10000,20000,'reserved',b['created_at'],None))

    def test_sql_constraints_prevent_unknown_asset_and_bad_money(self):
        self.init()
        with closing(sqlite3.connect(self.sql)) as conn:
            conn.execute('PRAGMA foreign_keys=ON')
            with self.assertRaises(sqlite3.IntegrityError):
                conn.execute('INSERT INTO assets VALUES (?,?,?,?,?)', ('AA','test','cat',0,'available'))
            with self.assertRaises(sqlite3.IntegrityError):
                conn.execute('''INSERT INTO bookings VALUES (?,?,?,?,?,?,?,?,?,?,?)''',
                             ('R-00001','GHOST','X','2027-01-01','2027-01-02',2,100,200,'reserved','2027-01-01',None))

    def test_upgrade_is_idempotent(self):
        self.init()
        self.assertEqual(db.upgrade(self.sql)['schema_version'], 2)
        self.assertEqual(db.upgrade(self.sql)['schema_version'], 2)

    def test_newer_schema_rejected_without_changes(self):
        self.init()
        with closing(sqlite3.connect(self.sql)) as conn:
            conn.execute('PRAGMA user_version=99')
        with self.assertRaises(db.DatabaseError):
            db.upgrade(self.sql)
        with closing(sqlite3.connect(self.sql)) as conn:
            self.assertEqual(conn.execute('PRAGMA user_version').fetchone()[0], 99)

    def test_no_mutation_after_failed_operation(self):
        self.init()
        db.add_asset(self.sql,'EX-99','Mini','excavator','100')
        before = db.load_database_state(self.sql)
        with self.assertRaises(core.EquipOpsError):
            db.reserve(self.sql,'EX-99','Customer','2027-01-09','2027-01-01')
        self.assertEqual(db.load_database_state(self.sql), before)

    def test_cli_lifecycle(self):
        self.assertEqual(db.main(['--db',str(self.sql),'init','--demo']), 0)
        self.assertEqual(db.main(['--db',str(self.sql),'report']), 0)
        self.assertEqual(db.main(['--db',str(self.sql),'integrity']), 0)
        self.assertEqual(db.main(['--db',str(self.sql),'book','--asset','WL-201',
                                  '--customer','Demo','--start','2027-08-01','--end','2027-08-02']),0)
        self.assertEqual(db.main(['--db',str(self.sql),'assets']),0)

    def test_events_survive_migration_and_subsequent_writes(self):
        core.initialize(self.json, demo=True)
        events = len(core.load_state(self.json)['events'])
        db.migrate_json(self.json, self.sql)
        db.add_asset(self.sql, 'EX-99', 'Mini', 'excavator', '100')
        self.assertEqual(db.integrity(self.sql)['event_count'], events + 1)


if __name__ == '__main__':
    unittest.main()
