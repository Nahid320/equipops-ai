"""EquipOps AI Step 6: transactional SQLite fleet repository and JSON migration.

Shares Step 1 domain validation and rental rules. SQLite writes use BEGIN IMMEDIATE,
foreign keys, and constraints; JSON is imported explicitly and is never deleted.
The legacy Step 1-3 JSON readers remain separate until migrated to this backend.
"""
from __future__ import annotations

import argparse
import json
import sqlite3
import sys
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

from equipops_core import (
    DEFAULT_DATA_PATH, EquipOpsError, _book, _cents, _date, _empty_state,
    _id, _money, _put_asset, _range, _validate_state, load_state,
)

DEFAULT_DB_PATH = Path('data/equipops.sqlite3')
CURRENT_SCHEMA = 2


class DatabaseError(EquipOpsError):
    """Database is missing, incompatible, corrupt or operation was rejected."""


class _Connection(sqlite3.Connection):
    """SQLite connection context manager that also closes the file handle."""

    def __exit__(self, exc_type: Any, exc: Any, traceback: Any) -> None:
        try:
            super().__exit__(exc_type, exc, traceback)
        finally:
            self.close()


def _db(path: str | Path, *, must_exist: bool = True) -> sqlite3.Connection:
    target = Path(path)
    if must_exist and not target.is_file():
        raise DatabaseError(f'Database not found: {target}. Run init or migrate-json first.')
    if not must_exist:
        target.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(str(target), timeout=15, isolation_level=None, factory=_Connection)
    connection.row_factory = sqlite3.Row
    connection.execute('PRAGMA foreign_keys=ON')
    connection.execute('PRAGMA busy_timeout=15000')
    if connection.execute('PRAGMA foreign_keys').fetchone()[0] != 1:
        connection.close()
        raise DatabaseError('SQLite foreign-key support is required.')
    return connection


@contextmanager
def _transaction(connection: sqlite3.Connection) -> Iterator[None]:
    connection.execute('BEGIN IMMEDIATE')
    try:
        yield
    except BaseException:
        connection.rollback()
        raise
    else:
        connection.commit()


def _schema_version(connection: sqlite3.Connection) -> int:
    return int(connection.execute('PRAGMA user_version').fetchone()[0])


def _migrate_schema(connection: sqlite3.Connection) -> int:
    version = _schema_version(connection)
    if version > CURRENT_SCHEMA:
        raise DatabaseError(f'Database schema {version} is newer than supported {CURRENT_SCHEMA}.')
    if version == 0:
        # These are separate DDL statements under the caller's transaction: executescript()
        # would commit the transaction implicitly, so it is deliberately not used.
        for statement in [
            '''CREATE TABLE settings (key TEXT PRIMARY KEY, value TEXT NOT NULL)''',
            '''CREATE TABLE assets (
               id TEXT PRIMARY KEY, name TEXT NOT NULL, category TEXT NOT NULL,
               daily_rate_cents INTEGER NOT NULL CHECK(daily_rate_cents > 0),
               status TEXT NOT NULL CHECK(status IN ('available','maintenance')))''',
            '''CREATE TABLE bookings (
               id TEXT PRIMARY KEY, asset_id TEXT NOT NULL REFERENCES assets(id) ON DELETE RESTRICT,
               customer TEXT NOT NULL, start TEXT NOT NULL, end TEXT NOT NULL,
               rental_days INTEGER NOT NULL CHECK(rental_days > 0),
               daily_rate_cents INTEGER NOT NULL CHECK(daily_rate_cents > 0),
               total_cents INTEGER NOT NULL CHECK(total_cents > 0),
               status TEXT NOT NULL CHECK(status IN ('reserved','closed')),
               created_at TEXT NOT NULL, closed_at TEXT,
               CHECK(end >= start), CHECK(total_cents = rental_days * daily_rate_cents),
               CHECK ((status = 'reserved' AND closed_at IS NULL) OR
                      (status = 'closed' AND closed_at IS NOT NULL)))''',
            '''CREATE TABLE events (
               id INTEGER PRIMARY KEY AUTOINCREMENT, at TEXT NOT NULL,
               action TEXT NOT NULL, details_json TEXT NOT NULL)''',
        ]:
            connection.execute(statement)
        connection.execute('PRAGMA user_version=1')
        version = 1
    if version == 1:
        for statement in [
            '''CREATE INDEX idx_bookings_asset_dates ON bookings(asset_id,start,end)''',
            '''CREATE INDEX idx_bookings_status ON bookings(status)''',
            '''CREATE INDEX idx_assets_category ON assets(category)''',
            '''CREATE TRIGGER prevent_overlapping_bookings_insert BEFORE INSERT ON bookings
               WHEN EXISTS (SELECT 1 FROM bookings AS b WHERE b.asset_id=NEW.asset_id
                 AND b.start<=NEW.end AND NEW.start<=b.end)
               BEGIN SELECT RAISE(ABORT,'conflicting booking date range'); END''',
            '''CREATE TRIGGER prevent_overlapping_bookings_update BEFORE UPDATE OF asset_id,start,end ON bookings
               WHEN EXISTS (SELECT 1 FROM bookings AS b WHERE b.asset_id=NEW.asset_id
                 AND b.id<>OLD.id AND b.start<=NEW.end AND NEW.start<=b.end)
               BEGIN SELECT RAISE(ABORT,'conflicting booking date range'); END''',
            '''CREATE TRIGGER prevent_maintenance_booking BEFORE INSERT ON bookings
               WHEN EXISTS (SELECT 1 FROM assets WHERE id=NEW.asset_id AND status!='available')
               BEGIN SELECT RAISE(ABORT,'equipment is under maintenance'); END''',
        ]:
            connection.execute(statement)
        connection.execute('PRAGMA user_version=2')
    return _schema_version(connection)


def _ensure(connection: sqlite3.Connection) -> None:
    if _schema_version(connection) != CURRENT_SCHEMA:
        raise DatabaseError(f'Unsupported database schema; expected {CURRENT_SCHEMA}. Run upgrade.')
    # PRAGMA integrity_check identifies broken pages; quick_check is cheaper per operation.
    if connection.execute('PRAGMA quick_check').fetchone()[0] != 'ok':
        raise DatabaseError('Database integrity check failed.')


def _settings(connection: sqlite3.Connection) -> dict[str, str]:
    return {r['key']: r['value'] for r in connection.execute('SELECT key,value FROM settings')}


def _state(connection: sqlite3.Connection) -> dict[str, Any]:
    setting = _settings(connection)
    if set(setting) != {'currency', 'next_booking_number'}:
        raise DatabaseError('Missing or unexpected database settings.')
    try:
        state = _empty_state(setting['currency'])
        state['next_booking_number'] = int(setting['next_booking_number'])
        for row in connection.execute('SELECT * FROM assets ORDER BY id'):
            item = dict(row)
            state['assets'][item['id']] = item
        for row in connection.execute('SELECT * FROM bookings ORDER BY id'):
            item = dict(row)
            state['bookings'][item['id']] = item
        for row in connection.execute('SELECT at,action,details_json FROM events ORDER BY id'):
            obj = json.loads(row['details_json'])
            if not isinstance(obj, dict) or any(k in obj for k in ('at','action')):
                raise DatabaseError('Invalid event details.')
            state['events'].append({'at': row['at'], 'action': row['action'], **obj})
        return _validate_state(state)
    except (ValueError, TypeError, json.JSONDecodeError) as exc:
        raise DatabaseError(f'Invalid stored fleet state: {exc}') from exc


def _log_event(connection: sqlite3.Connection, event: dict[str, Any]) -> None:
    connection.execute('INSERT INTO events(at,action,details_json) VALUES (?,?,?)',
                       (event['at'], event['action'], json.dumps(
                           {k: v for k, v in event.items() if k not in ('at','action')},
                           sort_keys=True)))


def _insert_state(connection: sqlite3.Connection, state: dict[str, Any]) -> None:
    _validate_state(state)
    connection.execute('INSERT INTO settings(key,value) VALUES (?,?)', ('currency', state['currency']))
    connection.execute('INSERT INTO settings(key,value) VALUES (?,?)',
                       ('next_booking_number', str(state['next_booking_number'])))
    for a in state['assets'].values():
        connection.execute('INSERT INTO assets VALUES (?,?,?,?,?)',
                           (a['id'], a['name'], a['category'], a['daily_rate_cents'], a['status']))
    for b in state['bookings'].values():
        connection.execute('INSERT INTO bookings VALUES (?,?,?,?,?,?,?,?,?,?,?)',
                           (b['id'], b['asset_id'], b['customer'], b['start'], b['end'],
                            b['rental_days'], b['daily_rate_cents'], b['total_cents'],
                            b['status'], b['created_at'], b['closed_at']))
    for event in state['events']:
        _log_event(connection, event)


def initialize(path: str | Path = DEFAULT_DB_PATH, *, demo: bool = False,
               currency: str = 'CAD') -> dict[str, Any]:
    target = Path(path)
    if target.exists():
        raise DatabaseError(f'Database already exists: {target}; refusing to overwrite.')
    state = _empty_state(currency)
    if demo:
        from datetime import date, timedelta
        _put_asset(state, 'EX-101', 'Mini excavator', 'excavator', '240.00')
        _put_asset(state, 'WL-201', 'Wheel loader', 'loader', '325.00')
        _put_asset(state, 'SK-301', 'Skid steer', 'skid_steer', '185.00')
        day = date.today() + timedelta(days=7)
        _book(state, 'EX-101', 'Fictional North Works', day.isoformat(),
              (day + timedelta(days=2)).isoformat())
        _book(state, 'SK-301', 'Fictional Demo Builders',
              (day + timedelta(days=3)).isoformat(),
              (day + timedelta(days=4)).isoformat())
    return _create_from_state(target, state)


def _create_from_state(path: Path, state: dict[str, Any]) -> dict[str, Any]:
    _validate_state(state)
    if path.exists():
        raise DatabaseError(f'Database already exists: {path}; refusing to overwrite.')
    # Exclusive create prevents two processes racing to initialize the same DB.
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        with path.open('xb'):
            pass
    except FileExistsError:
        raise DatabaseError(f'Database already exists: {path}; refusing to overwrite.') from None
    try:
        with _db(path) as conn:
            with _transaction(conn):
                _migrate_schema(conn)
                _insert_state(conn, state)
        return {'database': str(path), 'schema_version': CURRENT_SCHEMA,
                'assets': len(state['assets']), 'bookings': len(state['bookings']),
                'currency': state['currency']}
    except BaseException:
        # Only remove the file we exclusively created, not an existing user DB.
        path.unlink(missing_ok=True)
        raise


def migrate_json(source: str | Path = DEFAULT_DATA_PATH,
                 target: str | Path = DEFAULT_DB_PATH) -> dict[str, Any]:
    """Import fully validated Step 1 JSON in one transaction, preserving original."""
    source, target = Path(source), Path(target)
    if source.resolve() == target.resolve():
        raise DatabaseError('Source and database must be different files.')
    state = load_state(source)
    result = _create_from_state(target, state)
    result['imported_from'] = str(source)
    result['source_untouched'] = True
    return result


def upgrade(path: str | Path = DEFAULT_DB_PATH) -> dict[str, Any]:
    with _db(path) as conn:
        with _transaction(conn):
            version = _migrate_schema(conn)
        _ensure(conn)
        return {'database': str(path), 'schema_version': version}


def load_database_state(path: str | Path = DEFAULT_DB_PATH) -> dict[str, Any]:
    """Step-1 compatible domain snapshot for services and future API adapters."""
    with _db(path) as conn:
        _ensure(conn)
        return _state(conn)


def _mutate(path: str | Path, operation: str, *args: Any) -> dict[str, Any]:
    with _db(path) as conn:
        with _transaction(conn):
            _ensure(conn)
            state = _state(conn)
            original_events = len(state['events'])
            if operation == 'add_asset':
                item = _put_asset(state, *args)
                conn.execute('INSERT INTO assets VALUES (?,?,?,?,?)',
                             (item['id'], item['name'], item['category'], item['daily_rate_cents'], item['status']))
            elif operation == 'reserve':
                item = _book(state, *args)
                conn.execute('INSERT INTO bookings VALUES (?,?,?,?,?,?,?,?,?,?,?)',
                             (item['id'], item['asset_id'], item['customer'], item['start'],
                              item['end'], item['rental_days'], item['daily_rate_cents'],
                              item['total_cents'], item['status'], item['created_at'], item['closed_at']))
                conn.execute("UPDATE settings SET value=? WHERE key='next_booking_number'",
                             (str(state['next_booking_number']),))
            elif operation == 'change_status':
                asset_id, status = _id(args[0]), args[1]
                if status not in {'available', 'maintenance'}:
                    raise DatabaseError("Status must be 'available' or 'maintenance'.")
                item = state['assets'].get(asset_id)
                if item is None:
                    raise DatabaseError(f'Unknown asset: {asset_id}.')
                if item['status'] != status:
                    item['status'] = status
                    from equipops_core import _log
                    _log(state, 'asset_status_changed', asset_id=asset_id, status=status)
                    conn.execute('UPDATE assets SET status=? WHERE id=?', (status, asset_id))
            elif operation == 'close_booking':
                booking_id = args[0]
                item = state['bookings'].get(booking_id)
                if item is None:
                    raise DatabaseError(f'Unknown booking: {booking_id}.')
                if item['status'] != 'reserved':
                    raise DatabaseError(f'Booking {booking_id} was already closed.')
                item['status'] = 'closed'
                item['closed_at'] = datetime.now(timezone.utc).isoformat(timespec='seconds')
                from equipops_core import _log
                _log(state, 'rental_closed', asset_id=item['asset_id'], booking_id=booking_id)
                conn.execute('UPDATE bookings SET status=?,closed_at=? WHERE id=?',
                             (item['status'], item['closed_at'], booking_id))
            else:
                raise DatabaseError(f'Unsupported operation: {operation}.')
            for event in state['events'][original_events:]:
                _log_event(conn, event)
            return dict(item)


def add_asset(path: str | Path, asset_id: str, name: str,
              category: str, daily_rate: str) -> dict[str, Any]:
    return _mutate(path, 'add_asset', asset_id, name, category, daily_rate)


def reserve(path: str | Path, asset_id: str, customer: str,
            start: str, end: str) -> dict[str, Any]:
    return _mutate(path, 'reserve', asset_id, customer, start, end)


def change_status(path: str | Path, asset_id: str, status: str) -> dict[str, Any]:
    return _mutate(path, 'change_status', asset_id, status)


def close_booking(path: str | Path, booking_id: str) -> dict[str, Any]:
    return _mutate(path, 'close_booking', booking_id)


def available_assets(path: str | Path, start: str, end: str,
                     *, category: str | None = None) -> list[dict[str, Any]]:
    first, last = _range(start, end)
    state = load_database_state(path)
    return sorted([
        dict(a) for a in state['assets'].values()
        if a['status'] == 'available' and (not category or a['category'] == category)
        and not any(b['asset_id'] == a['id'] and first <= _date(b['end'])
                    and _date(b['start']) <= last for b in state['bookings'].values())
    ], key=lambda a: a['id'])


def summarize(path: str | Path = DEFAULT_DB_PATH) -> dict[str, Any]:
    state = load_database_state(path)
    bookings = list(state['bookings'].values())
    return {
        'currency': state['currency'], 'asset_count': len(state['assets']),
        'available_assets': sum(a['status'] == 'available' for a in state['assets'].values()),
        'maintenance_assets': sum(a['status'] == 'maintenance' for a in state['assets'].values()),
        'booking_count': len(bookings),
        'open_bookings': sum(b['status'] == 'reserved' for b in bookings),
        'closed_bookings': sum(b['status'] == 'closed' for b in bookings),
        'scheduled_rental_days': sum(b['rental_days'] for b in bookings),
        'scheduled_gross_value': _money(sum(b['total_cents'] for b in bookings)),
        'closed_gross_value': _money(sum(b['total_cents'] for b in bookings if b['status'] == 'closed')),
        'note': 'Gross booking values only; not recognized revenue, cash receipts, or profit.',
    }


def integrity(path: str | Path = DEFAULT_DB_PATH) -> dict[str, Any]:
    with _db(path) as conn:
        _ensure(conn)
        state = _state(conn)
        foreign_keys = conn.execute('PRAGMA foreign_key_check').fetchall()
        return {'ok': not foreign_keys, 'schema_version': _schema_version(conn),
                'asset_count': len(state['assets']),
                'booking_count': len(state['bookings']),
                'event_count': len(state['events']),
                'foreign_key_violations': len(foreign_keys)}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description='EquipOps transactional SQLite database (Step 6)')
    parser.add_argument('--db', type=Path, default=DEFAULT_DB_PATH,
                        help='SQLite operations database path (default data/equipops.sqlite3)')
    commands = parser.add_subparsers(dest='command', required=True)
    p = commands.add_parser('init', help='Create a new empty or demo SQLite database')
    p.add_argument('--demo', action='store_true')
    p.add_argument('--currency', default='CAD')
    p = commands.add_parser('migrate-json', help='Import existing Step 1 JSON (non-destructive)')
    p.add_argument('--from-json', type=Path, default=DEFAULT_DATA_PATH)
    commands.add_parser('upgrade', help='Upgrade existing SQL schema')
    commands.add_parser('integrity', help='Validate schema, data and foreign keys')
    commands.add_parser('assets', help='List SQL equipment')
    commands.add_parser('bookings', help='List SQL reservations')
    commands.add_parser('events', help='List SQL audit events')
    commands.add_parser('report', help='SQL fleet summary')
    p = commands.add_parser('add-asset')
    p.add_argument('--id', required=True)
    p.add_argument('--name', required=True)
    p.add_argument('--category', required=True)
    p.add_argument('--daily-rate', required=True)
    p = commands.add_parser('set-status')
    p.add_argument('--id', required=True)
    p.add_argument('--status', required=True, choices=['available','maintenance'])
    p = commands.add_parser('available')
    p.add_argument('--start', required=True)
    p.add_argument('--end', required=True)
    p.add_argument('--category')
    p = commands.add_parser('book')
    p.add_argument('--asset', required=True)
    p.add_argument('--customer', required=True)
    p.add_argument('--start', required=True)
    p.add_argument('--end', required=True)
    p = commands.add_parser('close-booking')
    p.add_argument('--id', required=True)
    args = parser.parse_args(argv)
    try:
        if args.command == 'init':
            result = initialize(args.db, demo=args.demo, currency=args.currency)
        elif args.command == 'migrate-json':
            result = migrate_json(args.from_json, args.db)
        elif args.command == 'upgrade':
            result = upgrade(args.db)
        elif args.command == 'integrity':
            result = integrity(args.db)
        elif args.command == 'assets':
            result = list(load_database_state(args.db)['assets'].values())
        elif args.command == 'bookings':
            result = list(load_database_state(args.db)['bookings'].values())
        elif args.command == 'events':
            result = load_database_state(args.db)['events']
        elif args.command == 'report':
            result = summarize(args.db)
        elif args.command == 'add-asset':
            result = add_asset(args.db, args.id, args.name, args.category, args.daily_rate)
        elif args.command == 'set-status':
            result = change_status(args.db, args.id, args.status)
        elif args.command == 'available':
            result = available_assets(args.db, args.start, args.end, category=args.category)
        elif args.command == 'book':
            result = reserve(args.db, args.asset, args.customer, args.start, args.end)
        else:
            result = close_booking(args.db, args.id)
        print(json.dumps(result, indent=2, ensure_ascii=False))
        return 0
    except (EquipOpsError, sqlite3.Error, OSError) as exc:
        print(f'EquipOps database error: {exc}', file=sys.stderr)
        return 2


if __name__ == '__main__':
    raise SystemExit(main())
