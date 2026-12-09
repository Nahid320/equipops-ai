"""EquipOps AI Step 7: validated rental actuals and SQL fleet analytics.

The Step 6 booking database is authoritative for asset/booking identities and booked
value. Imported actuals are separately recorded operational observations: invoice,
payment and cost amounts are NEVER invented or assumed to be recognized revenue.
"""
from __future__ import annotations

import argparse
import csv
import io
import json
import sqlite3
import sys
from datetime import date, datetime, timezone
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any

from equipops_core import EquipOpsError, _date, _money, _range
from equipops_database import DEFAULT_DB_PATH, _db, _ensure, _log_event, _transaction

COLUMNS = ('booking_id', 'asset_id', 'actual_start', 'actual_end',
           'invoiced_amount', 'direct_cost', 'amount_received', 'notes')
MAX_IMPORT_BYTES = 3 * 1024 * 1024
MAX_RECORDS = 10000


class AnalyticsError(EquipOpsError):
    """Invalid rental-actuals data or incompatible analytics storage."""


def _ensure_analytics(conn: sqlite3.Connection) -> None:
    """Additive, separately versioned extension to Step 6's SQL repository."""
    _ensure(conn)
    conn.execute('''CREATE TABLE IF NOT EXISTS analytics_versions
                    (component TEXT PRIMARY KEY, version INTEGER NOT NULL)''')
    record = conn.execute("SELECT version FROM analytics_versions WHERE component='rental_actuals'").fetchone()
    if record is not None and record['version'] != 1:
        raise AnalyticsError('Unsupported rental-actuals schema version.')
    conn.execute('''CREATE TABLE IF NOT EXISTS rental_actuals (
        booking_id TEXT PRIMARY KEY REFERENCES bookings(id) ON DELETE RESTRICT,
        asset_id TEXT NOT NULL REFERENCES assets(id) ON DELETE RESTRICT,
        actual_start TEXT NOT NULL, actual_end TEXT NOT NULL,
        actual_days INTEGER NOT NULL CHECK(actual_days>0),
        invoiced_cents INTEGER CHECK(invoiced_cents>=0),
        direct_cost_cents INTEGER CHECK(direct_cost_cents>=0),
        amount_received_cents INTEGER CHECK(amount_received_cents>=0),
        notes TEXT NOT NULL DEFAULT '', updated_at TEXT NOT NULL,
        CHECK(actual_end >= actual_start))''')
    conn.execute('CREATE INDEX IF NOT EXISTS idx_rental_actuals_asset_dates ON rental_actuals(asset_id,actual_start,actual_end)')
    if record is None:
        conn.execute("INSERT INTO analytics_versions(component,version) VALUES('rental_actuals',1)")


def initialize_analytics(path: str | Path = DEFAULT_DB_PATH) -> dict[str, Any]:
    with _db(path) as conn:
        with _transaction(conn):
            _ensure_analytics(conn)
        total = conn.execute('SELECT COUNT(*) FROM rental_actuals').fetchone()[0]
    return {'database': str(path), 'analytics_schema': 1, 'recorded_actuals': total}


def _cents(value: str, field: str) -> int | None:
    value = value.strip()
    if not value:
        return None  # Unknown is different from a genuine zero.
    try:
        amount = Decimal(value)
    except InvalidOperation as exc:
        raise AnalyticsError(f'{field}: invalid currency amount {value!r}.') from exc
    if not amount.is_finite() or amount < 0 or amount.as_tuple().exponent < -2:
        raise AnalyticsError(f'{field}: expected a nonnegative amount with at most two decimal places.')
    cents = int(amount * 100)
    if cents > 10**13:
        raise AnalyticsError(f'{field}: amount too large.')
    return cents


def _parse_csv(source: str | Path) -> list[dict[str, str]]:
    path = Path(source)
    if not path.is_file():
        raise AnalyticsError(f'CSV file not found: {path}')
    if path.stat().st_size > MAX_IMPORT_BYTES:
        raise AnalyticsError('CSV file exceeds the size limit.')
    try:
        content = path.read_text(encoding='utf-8-sig')
        stream = io.StringIO(content, newline='')
        reader = csv.DictReader(stream, strict=True)
        if reader.fieldnames is None or tuple(reader.fieldnames) != COLUMNS:
            raise AnalyticsError(f'CSV columns must be exactly: {", ".join(COLUMNS)}')
        rows = []
        for index, raw in enumerate(reader, start=2):
            if index > MAX_RECORDS + 1:
                raise AnalyticsError(f'CSV exceeds {MAX_RECORDS} records.')
            if None in raw or any(v is None for v in raw.values()):
                raise AnalyticsError(f'CSV line {index} has wrong column count.')
            if not any(v.strip() for v in raw.values()):
                continue
            rows.append({key: value.strip() for key, value in raw.items()})
        return rows
    except (OSError, UnicodeError, csv.Error) as exc:
        raise AnalyticsError(f'Cannot read CSV: {exc}') from exc


def _validate_row(conn: sqlite3.Connection, raw: dict[str, str]) -> dict[str, Any]:
    booking_id = raw['booking_id']
    booking = conn.execute('SELECT * FROM bookings WHERE id=?', (booking_id,)).fetchone()
    if booking is None:
        raise AnalyticsError(f'Unknown booking: {booking_id!r}. Create it in Step 6 first.')
    if raw['asset_id'] != booking['asset_id']:
        raise AnalyticsError(f'{booking_id}: asset_id differs from the booked equipment.')
    try:
        first, last = _range(raw['actual_start'], raw['actual_end'])
    except (ValueError, EquipOpsError) as exc:
        raise AnalyticsError(f'{booking_id}: invalid actual rental dates: {exc}') from exc
    if first < _date(booking['start']) or last > _date(booking['end']):
        raise AnalyticsError(f'{booking_id}: actual dates must fall within the Step 6 booking dates.')
    invoiced = _cents(raw['invoiced_amount'], 'invoiced_amount')
    cost = _cents(raw['direct_cost'], 'direct_cost')
    received = _cents(raw['amount_received'], 'amount_received')
    if received is not None and invoiced is not None and received > invoiced:
        raise AnalyticsError(f'{booking_id}: received amount exceeds invoiced amount.')
    if len(raw['notes']) > 500:
        raise AnalyticsError(f'{booking_id}: notes exceed 500 characters.')
    return {'booking_id': booking_id, 'asset_id': booking['asset_id'],
            'actual_start': first.isoformat(), 'actual_end': last.isoformat(),
            'actual_days': (last - first).days + 1,
            'invoiced_cents': invoiced, 'direct_cost_cents': cost,
            'amount_received_cents': received, 'notes': raw['notes']}


def import_actuals(source: str | Path, path: str | Path = DEFAULT_DB_PATH,
                   *, replace: bool = False, dry_run: bool = False) -> dict[str, Any]:
    """Validate completed records and write atomically; empty template rows are skipped.

    Source file can contain operational/financial details; it is not copied to SQLite
    as a blob and should never be committed to a public repository.
    """
    raw_rows = _parse_csv(source)
    counts = {'inserted': 0, 'unchanged': 0, 'replaced': 0, 'skipped': 0}
    with _db(path) as conn:
        with _transaction(conn):
            _ensure_analytics(conn)
            seen: set[str] = set()
            prepared = []
            for raw in raw_rows:
                # Exported templates intentionally have booking IDs but no actuals.
                # Treat untouched template rows as placeholders, not rental records.
                # Any partial dates or entered financial data still require validation.
                if not any(raw[key] for key in
                           ('actual_start', 'actual_end', 'invoiced_amount',
                            'direct_cost', 'amount_received', 'notes')):
                    counts['skipped'] += 1
                    continue
                row = _validate_row(conn, raw)
                if row['booking_id'] in seen:
                    raise AnalyticsError(f'Duplicate booking ID in CSV: {row["booking_id"]}')
                seen.add(row['booking_id'])
                old = conn.execute('SELECT * FROM rental_actuals WHERE booking_id=?',
                                   (row['booking_id'],)).fetchone()
                if old is not None:
                    same = all(old[field] == value for field, value in row.items())
                    if same:
                        counts['unchanged'] += 1
                        continue
                    if not replace:
                        raise AnalyticsError(f'{row["booking_id"]}: record already exists with different data; use --replace explicitly.')
                    counts['replaced'] += 1
                else:
                    counts['inserted'] += 1
                prepared.append((row, old is not None))
            if dry_run:
                # The DDL above may initialize extension tables, but writes to
                # actuals/events are skipped, and no existing actual is touched.
                return {'dry_run': True, 'rows': len(raw_rows), **counts}
            timestamp = datetime.now(timezone.utc).isoformat(timespec='seconds')
            for row, was_replaced in prepared:
                conn.execute('''INSERT INTO rental_actuals
                    (booking_id,asset_id,actual_start,actual_end,actual_days,
                     invoiced_cents,direct_cost_cents,amount_received_cents,notes,updated_at)
                    VALUES (:booking_id,:asset_id,:actual_start,:actual_end,:actual_days,
                            :invoiced_cents,:direct_cost_cents,:amount_received_cents,:notes,:updated_at)
                    ON CONFLICT(booking_id) DO UPDATE SET
                       asset_id=excluded.asset_id, actual_start=excluded.actual_start,
                       actual_end=excluded.actual_end, actual_days=excluded.actual_days,
                       invoiced_cents=excluded.invoiced_cents,
                       direct_cost_cents=excluded.direct_cost_cents,
                       amount_received_cents=excluded.amount_received_cents,
                       notes=excluded.notes,updated_at=excluded.updated_at''',
                             {**row, 'updated_at': timestamp})
                _log_event(conn, {'at': timestamp, 'action': 'rental_actual_recorded',
                                  'booking_id': row['booking_id'],
                                  'replaced': was_replaced})
    return {'dry_run': False, 'rows': len(raw_rows), **counts}


def export_template(output: str | Path, path: str | Path = DEFAULT_DB_PATH) -> dict[str, Any]:
    """Create a CSV with real booking IDs, leaving unverified actuals blank."""
    output = Path(output)
    if output.exists():
        raise AnalyticsError(f'Refusing to overwrite existing file: {output}')
    with _db(path) as conn:
        _ensure(conn)
        bookings = conn.execute('SELECT id,asset_id FROM bookings ORDER BY id').fetchall()
    output.parent.mkdir(parents=True, exist_ok=True)
    try:
        with output.open('x', newline='', encoding='utf-8-sig') as handle:
            writer = csv.DictWriter(handle, fieldnames=COLUMNS)
            writer.writeheader()
            for booking in bookings:
                writer.writerow({'booking_id': booking['id'], 'asset_id': booking['asset_id']})
    except FileExistsError as exc:
        raise AnalyticsError(f'Refusing to overwrite existing file: {output}') from exc
    return {'file': str(output), 'bookings': len(bookings),
            'note': 'Enter actual dates and known amounts; blank monetary cells remain unknown.'}


def _overlap_days(first: date, last: date, start: str, end: str) -> int:
    left, right = max(first, _date(start)), min(last, _date(end))
    return max(0, (right - left).days + 1)


def _totals(rows: list[sqlite3.Row]) -> dict[str, Any]:
    # Only sum a field when every included rental has a recorded value.
    def amount(key: str) -> str | None:
        return _money(sum(r[key] for r in rows)) if rows and all(r[key] is not None for r in rows) else None
    invoiced = amount('invoiced_cents')
    cost = amount('direct_cost_cents')
    cash = amount('amount_received_cents')
    return {'completed_actuals': len(rows),
            'invoiced_value': invoiced, 'direct_cost': cost, 'cash_received': cash,
            'estimated_contribution': (_money(sum(r['invoiced_cents'] - r['direct_cost_cents'] for r in rows))
                                       if invoiced is not None and cost is not None else None),
            'unreceived_invoiced_balance': (_money(sum(r['invoiced_cents'] - r['amount_received_cents'] for r in rows))
                                            if invoiced is not None and cash is not None else None),
            'incomplete_financial_records': sum(any(r[k] is None for k in
                ('invoiced_cents', 'direct_cost_cents', 'amount_received_cents')) for r in rows)}


def report(start: str, end: str, path: str | Path = DEFAULT_DB_PATH,
           *, category: str | None = None) -> dict[str, Any]:
    """Booking/actual utilization by calendar days, invoice cohort by actual end.

    Financial totals include ONLY actuals completing within the selected period.
    This is not accrual accounting, recognized revenue, or net profit.
    """
    first, last = _range(start, end)
    days = (last - first).days + 1
    with _db(path) as conn:
        _ensure(conn)
        # Report works even before a CSV is imported.
        _ensure_analytics(conn)
        assets = conn.execute('SELECT * FROM assets ORDER BY id').fetchall()
        if category is not None:
            assets = [a for a in assets if a['category'] == category]
        bookings = conn.execute('SELECT * FROM bookings').fetchall()
        actuals = conn.execute('SELECT * FROM rental_actuals').fetchall()
    per_asset = []
    used_bookings = []
    used_actuals = []
    for asset in assets:
        booked = [b for b in bookings if b['asset_id'] == asset['id']]
        observations = [a for a in actuals if a['asset_id'] == asset['id']]
        booked_days = sum(_overlap_days(first, last, b['start'], b['end']) for b in booked)
        actual_days = sum(_overlap_days(first, last, a['actual_start'], a['actual_end']) for a in observations)
        booked_cents = sum(_overlap_days(first, last, b['start'], b['end']) * b['daily_rate_cents']
                           for b in booked)
        cohort = [a for a in observations if first <= _date(a['actual_end']) <= last]
        used_bookings.extend(booked)
        used_actuals.extend(cohort)
        per_asset.append({'asset_id': asset['id'], 'category': asset['category'],
            'asset_name': asset['name'], 'calendar_days': days,
            'booked_days': booked_days, 'booked_utilization_pct': round(100 * booked_days / days, 2),
            'recorded_actual_days': actual_days,
            'recorded_actual_utilization_pct': round(100 * actual_days / days, 2),
            'scheduled_gross_value_in_window': _money(booked_cents),
            'financials_completed_in_window': _totals(cohort)})
    total_assets = len(per_asset)
    total_booked_days = sum(a['booked_days'] for a in per_asset)
    total_actual_days = sum(a['recorded_actual_days'] for a in per_asset)
    total_capacity = total_assets * days
    total_booked_cents = sum(_overlap_days(first, last, b['start'], b['end']) * b['daily_rate_cents']
                            for b in used_bookings)
    return {'start': first.isoformat(), 'end': last.isoformat(), 'currency':
            _get_currency(path), 'category': category, 'asset_count': total_assets,
            'fleet_calendar_capacity_days': total_capacity,
            'booked_days': total_booked_days,
            'booked_utilization_pct': round(100 * total_booked_days / total_capacity, 2) if total_capacity else None,
            'recorded_actual_days': total_actual_days,
            'recorded_actual_utilization_pct': round(100 * total_actual_days / total_capacity, 2) if total_capacity else None,
            'scheduled_gross_value_in_window': _money(total_booked_cents),
            'financials_completed_in_window': _totals(used_actuals),
            'assets': per_asset,
            'definitions': {
                'booked_utilization': 'Booked calendar days / asset calendar days; includes closed bookings as occupied history.',
                'recorded_actual_utilization': 'Imported actual rental days / asset calendar days; missing actuals are NOT proof of idle time.',
                'scheduled_gross_value': 'Booking daily-rate snapshots multiplied by overlapping days; not income, cash, or profit.',
                'financials': 'Invoiced/cost/cash from actual records ending within selected period (completion cohort), not accounting-period revenue.',
                'contribution': 'Invoiced minus direct cost, only when complete; excludes overhead, financing, taxes, depreciation and other expenses.',
            }}


def _get_currency(path: str | Path) -> str:
    with _db(path) as conn:
        _ensure(conn)
        row = conn.execute("SELECT value FROM settings WHERE key='currency'").fetchone()
    if row is None:
        raise AnalyticsError('Database currency is missing.')
    return row[0]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description='EquipOps rental actuals pipeline and SQL utilization/financial analytics')
    parser.add_argument('--db', type=Path, default=DEFAULT_DB_PATH, help='Existing Step 6 SQLite database')
    commands = parser.add_subparsers(dest='command', required=True)
    commands.add_parser('init', help='Initialize versioned analytics extension within the existing database')
    p = commands.add_parser('template', help='Export a non-overwriting CSV template populated from SQL bookings')
    p.add_argument('--out', type=Path, default=Path('data/rental_actuals_template.csv'))
    p = commands.add_parser('import', help='Validate and ingest rental actuals atomically')
    p.add_argument('csv_file', type=Path)
    p.add_argument('--replace', action='store_true', help='Explicitly replace changed existing observations')
    p.add_argument('--dry-run', action='store_true')
    p = commands.add_parser('report', help='Calendar utilization, scheduled gross value, and completed-rental finance cohort')
    p.add_argument('--start', required=True)
    p.add_argument('--end', required=True)
    p.add_argument('--category')
    args = parser.parse_args(argv)
    try:
        if args.command == 'init':
            result = initialize_analytics(args.db)
        elif args.command == 'template':
            result = export_template(args.out, args.db)
        elif args.command == 'import':
            result = import_actuals(args.csv_file, args.db, replace=args.replace, dry_run=args.dry_run)
        else:
            result = report(args.start, args.end, args.db, category=args.category)
        print(json.dumps(result, indent=2))
        return 0
    except (EquipOpsError, sqlite3.Error, OSError, ValueError) as exc:
        print(f'Error: {exc}', file=sys.stderr)
        return 2


if __name__ == '__main__':
    raise SystemExit(main())
