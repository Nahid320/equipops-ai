"""Step 7 regression tests against Step 6's real transactional SQL repository."""
from __future__ import annotations

import csv
from contextlib import closing
import json
import sqlite3
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))

import equipops_database as db
import equipops_analytics as analytics


class AnalyticsTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.db = self.root / 'fleet.sqlite3'
        self.csv = self.root / 'actuals.csv'
        db.initialize(self.db)
        db.add_asset(self.db, 'EX-01', 'Mini excavator', 'excavator', '150.00')
        db.add_asset(self.db, 'WL-01', 'Wheel loader', 'loader', '300.00')
        self.first = db.reserve(self.db, 'EX-01', 'Example Company', '2027-04-01', '2027-04-05')
        self.second = db.reserve(self.db, 'WL-01', 'Example Company', '2027-04-03', '2027-04-04')

    def row(self, booking=None, **updates):
        booking = booking or self.first
        raw = dict(zip(analytics.COLUMNS, [booking['id'], booking['asset_id'],
            booking['start'], booking['end'], '650.00', '170.00', '250.00', 'Checked against invoice']))
        raw.update(updates)
        return raw

    def write(self, rows, headings=None):
        with self.csv.open('w', newline='', encoding='utf-8') as file:
            writer = csv.DictWriter(file, fieldnames=headings or analytics.COLUMNS)
            writer.writeheader()
            writer.writerows(rows)
        return self.csv

    def test_initialize_is_idempotent_and_preserves_step6_schema(self):
        a = analytics.initialize_analytics(self.db)
        b = analytics.initialize_analytics(self.db)
        self.assertEqual(a, b)
        self.assertEqual(a['analytics_schema'], 1)
        self.assertEqual(db.integrity(self.db)['schema_version'], 2)
        self.assertEqual(db.summarize(self.db)['booking_count'], 2)

    def test_template_uses_real_bookings_and_no_invented_actuals(self):
        path = self.root / 'template.csv'
        result = analytics.export_template(path, self.db)
        self.assertEqual(result['bookings'], 2)
        rows = analytics._parse_csv(path)
        self.assertEqual(set(r['booking_id'] for r in rows), {self.first['id'], self.second['id']})
        self.assertTrue(all(r['actual_start'] == '' and r['invoiced_amount'] == '' for r in rows))
        with self.assertRaises(analytics.AnalyticsError):
            analytics.export_template(path, self.db)
        result = analytics.import_actuals(path, self.db, dry_run=True)
        self.assertEqual(result['skipped'], 2)
        self.assertEqual(result['inserted'], 0)
        result = analytics.import_actuals(path, self.db)
        self.assertEqual(result['skipped'], 2)
        self.assertEqual(result['inserted'], 0)
        self.assertEqual(analytics.report('2027-04-01', '2027-04-05', self.db)['recorded_actual_days'], 0)

    def test_mixed_template_imports_only_completed_rows(self):
        blank = self.row(self.second, actual_start='', actual_end='',
                         invoiced_amount='', direct_cost='', amount_received='', notes='')
        result = analytics.import_actuals(self.write([self.row(), blank]), self.db)
        self.assertEqual(result['inserted'], 1)
        self.assertEqual(result['skipped'], 1)
        self.assertEqual(analytics.report('2027-04-01', '2027-04-05', self.db)['recorded_actual_days'], 5)

    def test_partial_template_rows_are_rejected_atomically(self):
        for changes in [dict(actual_start='2027-04-03'),
                        dict(invoiced_amount='250.00'),
                        dict(notes='Returned according to customer')]:
            with self.subTest(changes=changes):
                blank = self.row(self.second, actual_start='', actual_end='',
                                 invoiced_amount='', direct_cost='', amount_received='', notes='')
                blank.update(changes)
                with self.assertRaises(analytics.AnalyticsError):
                    analytics.import_actuals(self.write([self.row(), blank]), self.db)
                self.assertEqual(analytics.report('2027-04-01', '2027-04-05', self.db)['recorded_actual_days'], 0)

    def test_import_and_integrity_with_audit(self):
        analytics.import_actuals(self.write([self.row()]), self.db)
        self.assertEqual(db.integrity(self.db)['booking_count'], 2)
        with closing(sqlite3.connect(self.db)) as conn:
            self.assertEqual(conn.execute('SELECT COUNT(*) FROM rental_actuals').fetchone()[0], 1)
            self.assertEqual(conn.execute("SELECT COUNT(*) FROM events WHERE action='rental_actual_recorded'").fetchone()[0], 1)

    def test_idempotent_reimport_no_extra_event(self):
        self.write([self.row()])
        analytics.import_actuals(self.csv, self.db)
        result = analytics.import_actuals(self.csv, self.db)
        self.assertEqual(result['unchanged'], 1)
        self.assertEqual(result['inserted'], 0)
        with closing(sqlite3.connect(self.db)) as conn:
            self.assertEqual(conn.execute("SELECT COUNT(*) FROM events WHERE action='rental_actual_recorded'").fetchone()[0], 1)

    def test_replace_requires_explicit_flag(self):
        self.write([self.row()])
        analytics.import_actuals(self.csv, self.db)
        self.write([self.row(invoiced_amount='700.00')])
        with self.assertRaises(analytics.AnalyticsError):
            analytics.import_actuals(self.csv, self.db)
        report_before = analytics.report('2027-04-01', '2027-04-30', self.db)
        self.assertEqual(report_before['financials_completed_in_window']['invoiced_value'], '650.00')
        changed = analytics.import_actuals(self.csv, self.db, replace=True)
        self.assertEqual(changed['replaced'], 1)
        self.assertEqual(analytics.report('2027-04-01', '2027-04-30', self.db)['financials_completed_in_window']['invoiced_value'], '700.00')

    def test_dry_run_does_not_import_actuals(self):
        r = analytics.import_actuals(self.write([self.row()]), self.db, dry_run=True)
        self.assertTrue(r['dry_run'])
        self.assertEqual(r['inserted'], 1)
        self.assertEqual(analytics.report('2027-04-01','2027-04-30',self.db)['recorded_actual_days'], 0)

    def test_bad_second_row_rolls_back_first(self):
        rows = [self.row(), self.row(self.second, asset_id='EX-01')]
        with self.assertRaises(analytics.AnalyticsError):
            analytics.import_actuals(self.write(rows), self.db)
        self.assertEqual(analytics.report('2027-04-01','2027-04-30',self.db)['recorded_actual_days'], 0)

    def test_duplicate_row_rejected_atomically(self):
        with self.assertRaisesRegex(analytics.AnalyticsError, 'Duplicate booking'):
            analytics.import_actuals(self.write([self.row(),self.row()]),self.db)
        self.assertEqual(analytics.report('2027-04-01','2027-04-30',self.db)['recorded_actual_days'], 0)

    def test_mismatched_asset_and_unknown_booking_rejected(self):
        for item in [self.row(asset_id='WL-01'), self.row(booking_id='R-99999')]:
            with self.subTest(item=item):
                with self.assertRaises(analytics.AnalyticsError):
                    analytics.import_actuals(self.write([item]),self.db)

    def test_actual_dates_must_be_inside_booking(self):
        for item in [self.row(actual_start='2027-03-31'),
                     self.row(actual_end='2027-04-06'),
                     self.row(actual_start='2027-04-04', actual_end='2027-04-03'),
                     self.row(actual_start='not-a-date')]:
            with self.subTest(item=item):
                with self.assertRaises(analytics.AnalyticsError):
                    analytics.import_actuals(self.write([item]),self.db)

    def test_money_rejects_invalid_precision_and_negative(self):
        for wrong in ['-1.00','1.001','NaN','Infinity','1,000','abc']:
            with self.subTest(wrong=wrong):
                with self.assertRaises(analytics.AnalyticsError):
                    analytics.import_actuals(self.write([self.row(invoiced_amount=wrong)]),self.db)

    def test_received_cannot_exceed_invoice(self):
        with self.assertRaises(analytics.AnalyticsError):
            analytics.import_actuals(self.write([self.row(invoiced_amount='1', amount_received='2')]),self.db)

    def test_unknown_values_remain_unknown_not_zero(self):
        analytics.import_actuals(self.write([self.row(invoiced_amount='', direct_cost='', amount_received='')]),self.db)
        f = analytics.report('2027-04-01','2027-04-30',self.db)['financials_completed_in_window']
        self.assertEqual(f['completed_actuals'],1)
        self.assertEqual(f['incomplete_financial_records'],1)
        self.assertIsNone(f['invoiced_value'])
        self.assertIsNone(f['estimated_contribution'])

    def test_partial_actual_days_and_window_overlap(self):
        analytics.import_actuals(self.write([self.row(actual_start='2027-04-02',actual_end='2027-04-04')]),self.db)
        r = analytics.report('2027-04-03','2027-04-04',self.db)
        self.assertEqual(r['fleet_calendar_capacity_days'],4)
        self.assertEqual(r['booked_days'],4)
        self.assertEqual(r['recorded_actual_days'],2)
        self.assertEqual(r['booked_utilization_pct'],100)
        self.assertEqual(r['recorded_actual_utilization_pct'],50)
        self.assertEqual(r['scheduled_gross_value_in_window'],'900.00')

    def test_booking_report_without_import_has_explicit_missing_actuals(self):
        r = analytics.report('2027-04-01','2027-04-05',self.db)
        self.assertEqual(r['asset_count'],2)
        self.assertEqual(r['booked_days'],7)
        self.assertEqual(r['recorded_actual_days'],0)
        self.assertIsNone(r['financials_completed_in_window']['cash_received'])
        self.assertEqual(r['scheduled_gross_value_in_window'],'1350.00')

    def test_financial_cohort_full_record_not_partial_allocation(self):
        analytics.import_actuals(self.write([self.row()]),self.db)
        early = analytics.report('2027-04-01','2027-04-03',self.db)
        self.assertEqual(early['financials_completed_in_window']['completed_actuals'],0)
        late = analytics.report('2027-04-04','2027-04-05',self.db)
        financial = late['financials_completed_in_window']
        self.assertEqual(financial['invoiced_value'],'650.00')
        self.assertEqual(financial['direct_cost'],'170.00')
        self.assertEqual(financial['cash_received'],'250.00')
        self.assertEqual(financial['estimated_contribution'],'480.00')
        self.assertEqual(financial['unreceived_invoiced_balance'],'400.00')

    def test_category_filter_and_no_asset_case(self):
        r = analytics.report('2027-04-01','2027-04-05',self.db,category='excavator')
        self.assertEqual(r['asset_count'],1)
        self.assertEqual(r['booked_days'],5)
        self.assertEqual(r['scheduled_gross_value_in_window'],'750.00')
        empty = analytics.report('2027-04-01','2027-04-05',self.db,category='crane')
        self.assertEqual(empty['asset_count'],0)
        self.assertIsNone(empty['booked_utilization_pct'])

    def test_csv_header_error(self):
        with self.assertRaises(analytics.AnalyticsError):
            analytics.import_actuals(self.write([self.row()],headings=list(reversed(analytics.COLUMNS))),self.db)

    def test_cli_end_to_end(self):
        from contextlib import redirect_stdout, redirect_stderr
        from io import StringIO
        out = StringIO()
        with redirect_stdout(out):
            self.assertEqual(analytics.main(['--db',str(self.db),'template','--out',str(self.csv)]),0)
        self.assertEqual(json.loads(out.getvalue())['bookings'],2)
        out = StringIO()
        with redirect_stdout(out):
            self.assertEqual(analytics.main(['--db',str(self.db),'report',
                '--start','2027-04-01','--end','2027-04-05']),0)
        self.assertEqual(json.loads(out.getvalue())['booked_days'],7)
        out = StringIO()
        with redirect_stdout(out):
            self.assertEqual(analytics.main(['--db',str(self.db),'import',str(self.csv)]),0)
        self.assertEqual(json.loads(out.getvalue())['skipped'], 2)

    def test_malformed_csv_or_nonexistent_csv(self):
        with self.assertRaises(analytics.AnalyticsError):
            analytics.import_actuals(self.root/'missing.csv',self.db)
        self.csv.write_text('this,is,not,the,correct,header\n',encoding='utf8')
        with self.assertRaises(analytics.AnalyticsError):
            analytics.import_actuals(self.csv,self.db)


if __name__ == '__main__':
    unittest.main()
