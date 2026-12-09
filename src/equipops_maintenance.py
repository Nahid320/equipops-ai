"""Step 8: SQL-backed preventive maintenance, work orders and fleet risk reporting.

Use the Step 6 fleet database as the sole equipment authority. All writes occur
inside BEGIN IMMEDIATE transactions and are accompanied by audit events.
"""
from __future__ import annotations

import argparse
import json
import sqlite3
import sys
from datetime import date, datetime, timezone, timedelta
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any

from equipops_core import EquipOpsError, _date, _id, _range, _money
from equipops_database import DEFAULT_DB_PATH, _db, _ensure, _log_event, _transaction


class MaintenanceError(EquipOpsError):
    """Invalid maintenance operation, unsupported schema or inconsistent records."""


def _utc() -> str:
    return datetime.now(timezone.utc).isoformat(timespec='seconds')


def _text(value: str, field: str, limit: int = 500) -> str:
    if not isinstance(value, str) or not value.strip() or len(value.strip()) > limit:
        raise MaintenanceError(f'{field} must be nonempty and no longer than {limit} characters.')
    return value.strip()


def _money_cents(value: str | None) -> int | None:
    if value is None or value == '':
        return None
    try:
        amount = Decimal(str(value))
    except InvalidOperation as exc:
        raise MaintenanceError('Cost must be a decimal amount.') from exc
    if not amount.is_finite() or amount < 0 or amount.as_tuple().exponent < -2 or amount > 1000000000:
        raise MaintenanceError('Cost must be a nonnegative amount with at most two decimal places.')
    return int(amount * 100)


def _ensure_maintenance(conn: sqlite3.Connection) -> None:
    _ensure(conn)
    conn.execute('''CREATE TABLE IF NOT EXISTS maintenance_versions (
                    component TEXT PRIMARY KEY, version INTEGER NOT NULL)''')
    row = conn.execute("SELECT version FROM maintenance_versions WHERE component='maintenance'").fetchone()
    if row and row['version'] != 1:
        raise MaintenanceError('Unsupported maintenance schema; refusing to modify it.')
    conn.execute('''CREATE TABLE IF NOT EXISTS maintenance_plans (
        asset_id TEXT PRIMARY KEY REFERENCES assets(id) ON DELETE RESTRICT,
        interval_days INTEGER CHECK(interval_days > 0),
        interval_hours INTEGER CHECK(interval_hours > 0),
        baseline_date TEXT NOT NULL, baseline_hours INTEGER NOT NULL CHECK(baseline_hours>=0),
        last_service_date TEXT, last_service_hours INTEGER,
        CHECK(interval_days IS NOT NULL OR interval_hours IS NOT NULL))''')
    conn.execute('''CREATE TABLE IF NOT EXISTS meter_readings (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        asset_id TEXT NOT NULL REFERENCES assets(id) ON DELETE RESTRICT,
        reading_hours INTEGER NOT NULL CHECK(reading_hours>=0),
        recorded_at TEXT NOT NULL, UNIQUE(asset_id,reading_hours))''')
    conn.execute('CREATE INDEX IF NOT EXISTS idx_meters_asset ON meter_readings(asset_id,id)')
    conn.execute('''CREATE TABLE IF NOT EXISTS maintenance_orders (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        asset_id TEXT NOT NULL REFERENCES assets(id) ON DELETE RESTRICT,
        title TEXT NOT NULL, description TEXT NOT NULL DEFAULT '',
        state TEXT NOT NULL CHECK(state IN ('planned','open','completed','cancelled')),
        planned_start TEXT NOT NULL, planned_end TEXT NOT NULL,
        started_at TEXT, completed_at TEXT,
        actual_start TEXT, actual_end TEXT,
        service_hours INTEGER CHECK(service_hours>=0),
        cost_cents INTEGER CHECK(cost_cents>=0),
        CHECK(planned_end>=planned_start),
        CHECK(actual_end IS NULL OR actual_start IS NOT NULL),
        CHECK(actual_end IS NULL OR actual_end>=actual_start))''')
    conn.execute('CREATE INDEX IF NOT EXISTS idx_orders_asset ON maintenance_orders(asset_id,state)')
    conn.execute('''CREATE TABLE IF NOT EXISTS maintenance_locks (
        asset_id TEXT PRIMARY KEY REFERENCES assets(id) ON DELETE RESTRICT,
        status_before TEXT NOT NULL CHECK(status_before IN ('available','maintenance')))''')
    if row is None:
        conn.execute("INSERT INTO maintenance_versions VALUES ('maintenance',1)")


def initialize(path: str | Path = DEFAULT_DB_PATH) -> dict[str, Any]:
    with _db(path) as conn:
        with _transaction(conn):
            _ensure_maintenance(conn)
        return {'database': str(path), 'maintenance_schema': 1,
                'plans': conn.execute('SELECT COUNT(*) FROM maintenance_plans').fetchone()[0],
                'orders': conn.execute('SELECT COUNT(*) FROM maintenance_orders').fetchone()[0]}


def _asset(conn: sqlite3.Connection, asset_id: str) -> sqlite3.Row:
    row = conn.execute('SELECT * FROM assets WHERE id=?', (_id(asset_id),)).fetchone()
    if row is None:
        raise MaintenanceError(f'Unknown equipment ID: {asset_id}.')
    return row


def _audit(conn: sqlite3.Connection, action: str, **details: Any) -> None:
    _log_event(conn, {'at': _utc(), 'action': action, **details})


def set_plan(asset_id: str, baseline_date: str, *, interval_days: int | None = None,
             interval_hours: int | None = None, baseline_hours: int = 0,
             path: str | Path = DEFAULT_DB_PATH) -> dict[str, Any]:
    first = _date(baseline_date).isoformat()
    if not isinstance(baseline_hours, int) or baseline_hours < 0:
        raise MaintenanceError('Baseline hours must be a nonnegative integer.')
    if interval_days is None and interval_hours is None:
        raise MaintenanceError('Provide at least one interval.')
    if any(v is not None and (not isinstance(v, int) or v <= 0) for v in (interval_days, interval_hours)):
        raise MaintenanceError('Maintenance intervals must be positive integers.')
    with _db(path) as conn:
        with _transaction(conn):
            _ensure_maintenance(conn)
            _asset(conn, asset_id)
            old = conn.execute('SELECT * FROM maintenance_plans WHERE asset_id=?', (asset_id,)).fetchone()
            if old is not None:
                raise MaintenanceError('Plan already exists; changing service history requires a deliberate migration.')
            last = conn.execute('SELECT MAX(reading_hours) FROM meter_readings WHERE asset_id=?', (asset_id,)).fetchone()[0]
            if last is not None and baseline_hours > last:
                raise MaintenanceError('Baseline cannot exceed last recorded meter reading.')
            conn.execute('''INSERT INTO maintenance_plans
                (asset_id,interval_days,interval_hours,baseline_date,baseline_hours)
                VALUES (?,?,?,?,?)''', (asset_id,interval_days,interval_hours,first,baseline_hours))
            _audit(conn, 'maintenance_plan_created', asset_id=asset_id)
            return dict(conn.execute('SELECT * FROM maintenance_plans WHERE asset_id=?', (asset_id,)).fetchone())


def record_hours(asset_id: str, hours: int, path: str | Path = DEFAULT_DB_PATH) -> dict[str, Any]:
    if not isinstance(hours, int) or hours < 0:
        raise MaintenanceError('Meter reading must be a nonnegative integer.')
    with _db(path) as conn:
        with _transaction(conn):
            _ensure_maintenance(conn)
            _asset(conn, asset_id)
            last = conn.execute('SELECT MAX(reading_hours) FROM meter_readings WHERE asset_id=?', (asset_id,)).fetchone()[0]
            plan = conn.execute('SELECT baseline_hours,last_service_hours FROM maintenance_plans WHERE asset_id=?', (asset_id,)).fetchone()
            floor = max([n for n in (last, plan['baseline_hours'] if plan else None,
                            plan['last_service_hours'] if plan else None) if n is not None], default=-1)
            if hours <= floor:
                raise MaintenanceError(f'Meter readings must increase (latest/baseline: {floor}).')
            conn.execute('INSERT INTO meter_readings(asset_id,reading_hours,recorded_at) VALUES (?,?,?)',
                         (asset_id,hours,_utc()))
            _audit(conn,'meter_reading_recorded',asset_id=asset_id,hours=hours)
    return {'asset_id':asset_id,'hours':hours}


def plan_order(asset_id: str, title: str, start: str, end: str,
               *, description: str = '', path: str | Path = DEFAULT_DB_PATH) -> dict[str, Any]:
    first,last = _range(start,end)
    title = _text(title,'Title',120)
    if len(description) > 1000:
        raise MaintenanceError('Description exceeds 1000 characters.')
    with _db(path) as conn:
        with _transaction(conn):
            _ensure_maintenance(conn)
            _asset(conn,asset_id)
            collision = conn.execute('''SELECT id FROM bookings WHERE asset_id=?
                AND start<=? AND end>=? LIMIT 1''', (asset_id,last.isoformat(),first.isoformat())).fetchone()
            if collision:
                raise MaintenanceError(f'Maintenance window conflicts with reservation {collision["id"]}.')
            collision = conn.execute('''SELECT id FROM maintenance_orders WHERE asset_id=?
                AND state IN ('planned','open') AND planned_start<=? AND planned_end>=? LIMIT 1''',
                (asset_id,last.isoformat(),first.isoformat())).fetchone()
            if collision:
                raise MaintenanceError(f'Maintenance window conflicts with work order {collision["id"]}.')
            cursor = conn.execute('''INSERT INTO maintenance_orders
                (asset_id,title,description,state,planned_start,planned_end)
                VALUES (?,?,?,'planned',?,?)''',
                (asset_id,title,description.strip(),first.isoformat(),last.isoformat()))
            _audit(conn,'maintenance_order_planned',asset_id=asset_id,order_id=cursor.lastrowid)
            return dict(conn.execute('SELECT * FROM maintenance_orders WHERE id=?', (cursor.lastrowid,)).fetchone())


def _order(conn: sqlite3.Connection, order_id: int) -> sqlite3.Row:
    row = conn.execute('SELECT * FROM maintenance_orders WHERE id=?', (order_id,)).fetchone()
    if row is None:
        raise MaintenanceError(f'Unknown maintenance order {order_id}.')
    return row


def start_order(order_id: int, *, path: str | Path = DEFAULT_DB_PATH) -> dict[str, Any]:
    with _db(path) as conn:
        with _transaction(conn):
            _ensure_maintenance(conn)
            order = _order(conn, order_id)
            if order['state'] != 'planned':
                raise MaintenanceError('Only planned orders can be started.')
            # A work order is restricted to its reserved maintenance window.
            # No time-of-day inference is used for business scheduling.
            active = conn.execute('''SELECT id FROM bookings WHERE asset_id=?
                AND start<=? AND end>=? LIMIT 1''',
                (order['asset_id'],order['planned_end'],order['planned_start'])).fetchone()
            if active:
                raise MaintenanceError('A booking now conflicts with this maintenance window.')
            count = conn.execute('SELECT COUNT(*) FROM maintenance_orders WHERE asset_id=? AND state="open"',
                                 (order['asset_id'],)).fetchone()[0]
            if not count:
                status = _asset(conn,order['asset_id'])['status']
                conn.execute('INSERT INTO maintenance_locks(asset_id,status_before) VALUES (?,?)',
                             (order['asset_id'],status))
                conn.execute("UPDATE assets SET status='maintenance' WHERE id=?", (order['asset_id'],))
            conn.execute("UPDATE maintenance_orders SET state='open',started_at=? WHERE id=?", (_utc(),order_id))
            _audit(conn,'maintenance_order_started',asset_id=order['asset_id'],order_id=order_id)
            return dict(_order(conn,order_id))


def complete_order(order_id: int, actual_start: str, actual_end: str, *,
                   cost: str | None = None, service_hours: int | None = None,
                   path: str | Path = DEFAULT_DB_PATH) -> dict[str, Any]:
    first,last = _range(actual_start, actual_end)
    if service_hours is not None and (not isinstance(service_hours,int) or service_hours < 0):
        raise MaintenanceError('Service hours must be nonnegative integer.')
    cost_cents = _money_cents(cost)
    with _db(path) as conn:
        with _transaction(conn):
            _ensure_maintenance(conn)
            order = _order(conn,order_id)
            if order['state'] != 'open':
                raise MaintenanceError('Only open orders can be completed.')
            if first.isoformat() < order['planned_start'] or last.isoformat() > order['planned_end']:
                raise MaintenanceError('Actual downtime must fit the planned maintenance window.')
            if service_hours is not None:
                latest = conn.execute('SELECT MAX(reading_hours) FROM meter_readings WHERE asset_id=?',
                    (order['asset_id'],)).fetchone()[0]
                if latest is not None and service_hours > latest:
                    raise MaintenanceError('Service-hour reading cannot exceed latest meter reading.')
            conn.execute('''UPDATE maintenance_orders SET state='completed',completed_at=?,
                actual_start=?,actual_end=?,cost_cents=?,service_hours=? WHERE id=?''',
                (_utc(),first.isoformat(),last.isoformat(),cost_cents,service_hours,order_id))
            # A service completion advances date/hours baselines where a plan exists.
            conn.execute('''UPDATE maintenance_plans SET last_service_date=?,
                last_service_hours=COALESCE(?,last_service_hours)
                WHERE asset_id=?''', (last.isoformat(),service_hours,order['asset_id']))
            _release_lock(conn,order['asset_id'])
            _audit(conn,'maintenance_order_completed',asset_id=order['asset_id'],order_id=order_id,
                   cost_recorded=cost is not None)
            return dict(_order(conn,order_id))


def _release_lock(conn: sqlite3.Connection, asset_id: str) -> None:
    remaining = conn.execute("SELECT COUNT(*) FROM maintenance_orders WHERE asset_id=? AND state='open'",(asset_id,)).fetchone()[0]
    if remaining:
        return
    lock = conn.execute('SELECT status_before FROM maintenance_locks WHERE asset_id=?',(asset_id,)).fetchone()
    if lock:
        if lock['status_before']=='available':
            conn.execute("UPDATE assets SET status='available' WHERE id=?",(asset_id,))
        conn.execute('DELETE FROM maintenance_locks WHERE asset_id=?',(asset_id,))


def cancel_order(order_id: int, *, path: str | Path = DEFAULT_DB_PATH) -> dict[str, Any]:
    with _db(path) as conn:
        with _transaction(conn):
            _ensure_maintenance(conn)
            order = _order(conn,order_id)
            if order['state'] not in {'planned','open'}:
                raise MaintenanceError('Only planned or open orders may be cancelled.')
            conn.execute("UPDATE maintenance_orders SET state='cancelled' WHERE id=?",(order_id,))
            if order['state']=='open':
                _release_lock(conn,order['asset_id'])
            _audit(conn,'maintenance_order_cancelled',asset_id=order['asset_id'],order_id=order_id)
            return dict(_order(conn,order_id))


def due_report(*, as_of: str | None = None, path: str | Path = DEFAULT_DB_PATH) -> dict[str, Any]:
    cutoff = _date(as_of) if as_of is not None else date.today()
    with _db(path) as conn:
        _ensure_maintenance(conn)
        results=[]
        for plan in conn.execute('SELECT * FROM maintenance_plans ORDER BY asset_id'):
            hours = conn.execute('SELECT MAX(reading_hours) FROM meter_readings WHERE asset_id=?',
                                 (plan['asset_id'],)).fetchone()[0]
            base_day = _date(plan['last_service_date'] or plan['baseline_date'])
            due_date = (base_day + timedelta(days=plan['interval_days'])).isoformat() if plan['interval_days'] else None
            base_hours = plan['last_service_hours'] if plan['last_service_hours'] is not None else plan['baseline_hours']
            due_hours = base_hours + plan['interval_hours'] if plan['interval_hours'] else None
            calendar_due = due_date is not None and due_date <= cutoff.isoformat()
            meter_due = due_hours is not None and hours is not None and hours >= due_hours
            results.append({'asset_id':plan['asset_id'], 'due_date':due_date,'due_at_hours':due_hours,
                            'latest_recorded_hours':hours,'date_due':calendar_due,'meter_due':meter_due,
                            'due':bool(calendar_due or meter_due),
                            'meter_status':'unknown' if due_hours is not None and hours is None else 'recorded'})
    return {'as_of':cutoff.isoformat(),'plans':len(results),'due_count':sum(x['due'] for x in results),'items':results}


def orders(*, path: str | Path = DEFAULT_DB_PATH, state: str | None = None) -> list[dict[str, Any]]:
    if state is not None and state not in {'planned','open','completed','cancelled'}:
        raise MaintenanceError('Unknown work-order state.')
    with _db(path) as conn:
        _ensure_maintenance(conn)
        if state:
            rows=conn.execute('SELECT * FROM maintenance_orders WHERE state=? ORDER BY id',(state,))
        else:
            rows=conn.execute('SELECT * FROM maintenance_orders ORDER BY id')
        return [dict(x) for x in rows]


def report(start: str, end: str, *, path: str | Path = DEFAULT_DB_PATH) -> dict[str, Any]:
    first,last=_range(start,end)
    with _db(path) as conn:
        _ensure_maintenance(conn)
        fleet=conn.execute('SELECT COUNT(*) FROM assets').fetchone()[0]
        rows=conn.execute('''SELECT * FROM maintenance_orders WHERE state='completed'
            AND actual_start<=? AND actual_end>=? ORDER BY id''',(last.isoformat(),first.isoformat())).fetchall()
        days_by_asset:dict[str,set[str]]={}
        cost_cents=0
        missing_cost=0
        for x in rows:
            begin=max(first,_date(x['actual_start']))
            finish=min(last,_date(x['actual_end']))
            dates=days_by_asset.setdefault(x['asset_id'],set())
            for n in range((finish-begin).days+1):
                dates.add((begin+timedelta(days=n)).isoformat())
            if x['cost_cents'] is None:
                missing_cost+=1
            else:
                cost_cents+=x['cost_cents']
        downtime=sum(map(len,days_by_asset.values()))
        capacity=fleet*((last-first).days+1)
        open_count=conn.execute("SELECT COUNT(*) FROM maintenance_orders WHERE state='open'").fetchone()[0]
        return {'start':first.isoformat(),'end':last.isoformat(),'fleet_assets':fleet,
                'fleet_calendar_days':capacity,'recorded_maintenance_asset_days':downtime,
                'recorded_maintenance_downtime_pct':round(100*downtime/capacity,2) if capacity else None,
                'completed_orders_overlapping_period':len(rows), 'currently_open_orders':open_count,
                'recorded_cost_for_overlapping_orders':_money(cost_cents) if not missing_cost else None,
                'orders_with_unknown_cost':missing_cost,
                'cost_scope_note':'Whole-order costs for orders overlapping interval, not prorated by day.',
                'limitation':'Only completed orders with entered actual dates count as historic downtime; open orders have unknown actual completion.'}


def main(argv: list[str] | None = None) -> int:
    parser=argparse.ArgumentParser(description='EquipOps AI SQL maintenance operations')
    parser.add_argument('--db',default=str(DEFAULT_DB_PATH),help='Existing Step 6 SQLite database')
    commands=parser.add_subparsers(dest='command',required=True)
    commands.add_parser('init')
    p=commands.add_parser('plan'); p.add_argument('--asset',required=True);p.add_argument('--baseline',required=True)
    p.add_argument('--days',type=int);p.add_argument('--hours',type=int);p.add_argument('--baseline-hours',type=int,default=0)
    p=commands.add_parser('meter');p.add_argument('--asset',required=True);p.add_argument('--hours',type=int,required=True)
    p=commands.add_parser('schedule');p.add_argument('--asset',required=True);p.add_argument('--title',required=True)
    p.add_argument('--start',required=True);p.add_argument('--end',required=True);p.add_argument('--description',default='')
    p=commands.add_parser('start');p.add_argument('--order',type=int,required=True)
    p=commands.add_parser('complete');p.add_argument('--order',type=int,required=True);p.add_argument('--start',required=True)
    p.add_argument('--end',required=True);p.add_argument('--cost');p.add_argument('--service-hours',type=int)
    p=commands.add_parser('cancel');p.add_argument('--order',type=int,required=True)
    p=commands.add_parser('due');p.add_argument('--as-of')
    p=commands.add_parser('orders');p.add_argument('--state')
    p=commands.add_parser('report');p.add_argument('--start',required=True);p.add_argument('--end',required=True)
    args=parser.parse_args(argv)
    try:
        if args.command=='init': result=initialize(args.db)
        elif args.command=='plan': result=set_plan(args.asset,args.baseline,interval_days=args.days,
            interval_hours=args.hours,baseline_hours=args.baseline_hours,path=args.db)
        elif args.command=='meter': result=record_hours(args.asset,args.hours,args.db)
        elif args.command=='schedule': result=plan_order(args.asset,args.title,args.start,args.end,
            description=args.description,path=args.db)
        elif args.command=='start': result=start_order(args.order,path=args.db)
        elif args.command=='complete': result=complete_order(args.order,args.start,args.end,cost=args.cost,
            service_hours=args.service_hours,path=args.db)
        elif args.command=='cancel': result=cancel_order(args.order,path=args.db)
        elif args.command=='due': result=due_report(as_of=args.as_of,path=args.db)
        elif args.command=='orders': result=orders(path=args.db,state=args.state)
        elif args.command=='report': result=report(args.start,args.end,path=args.db)
        else: parser.error('Unknown command')
        print(json.dumps(result,indent=2,sort_keys=True));return 0
    except (EquipOpsError,ValueError,sqlite3.Error) as exc:
        print(f'Error: {exc}',file=sys.stderr);return 1


if __name__=='__main__':
    sys.exit(main())
