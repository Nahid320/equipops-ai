"""Step 8 integration/regression tests with the real Step 6 transactional fleet DB."""
from __future__ import annotations

import json
import sqlite3
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
import equipops_database as db
import equipops_analytics as analytics
import equipops_maintenance as m


class MaintenanceTests(unittest.TestCase):
    def setUp(self):
        temp=tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.db=Path(temp.name)/'fleet.sqlite3'
        db.initialize(self.db)
        db.add_asset(self.db,'EX-01','Excavator','excavator','250.00')
        db.add_asset(self.db,'WL-01','Loader','loader','350.00')

    def new_order(self,asset='EX-01',start='2027-05-01',end='2027-05-04'):
        return m.plan_order(asset,'Hydraulic inspection',start,end,path=self.db)

    def test_init_idempotent_and_database_compatible(self):
        first=m.initialize(self.db)
        self.assertEqual(m.initialize(self.db),first)
        self.assertEqual(db.integrity(self.db)['schema_version'],2)
        self.assertEqual(analytics.initialize_analytics(self.db)['analytics_schema'],1)

    def test_init_requires_existing_fleet(self):
        with self.assertRaises(db.DatabaseError):
            m.initialize(self.db.parent/'missing.sqlite3')

    def test_plan_due_calendar_boundary(self):
        m.set_plan('EX-01','2027-04-01',interval_days=30,path=self.db)
        self.assertEqual(m.due_report(as_of='2027-04-30',path=self.db)['due_count'],0)
        due=m.due_report(as_of='2027-05-01',path=self.db)
        self.assertEqual(due['due_count'],1)
        self.assertEqual(due['items'][0]['due_date'],'2027-05-01')

    def test_plan_meter_due_and_increasing_measurements(self):
        m.set_plan('EX-01','2027-04-01',interval_hours=100,baseline_hours=100,path=self.db)
        self.assertEqual(m.due_report(as_of='2027-04-02',path=self.db)['items'][0]['meter_status'],'unknown')
        m.record_hours('EX-01',150,self.db)
        self.assertEqual(m.due_report(as_of='2027-04-02',path=self.db)['due_count'],0)
        m.record_hours('EX-01',200,self.db)
        self.assertEqual(m.due_report(as_of='2027-04-02',path=self.db)['due_count'],1)
        for hours in (199,200,-1):
            with self.subTest(hours=hours),self.assertRaises(m.MaintenanceError):
                m.record_hours('EX-01',hours,self.db)

    def test_invalid_plan_rejected(self):
        for opts in ({},{'interval_days':0},{'interval_hours':-10}):
            with self.subTest(opts=opts),self.assertRaises(m.MaintenanceError):
                m.set_plan('EX-01','2027-01-01',path=self.db,**opts)
        with self.assertRaises(m.MaintenanceError):
            m.set_plan('BAD','2027-01-01',interval_days=90,path=self.db)

    def test_duplicate_plan_rejected(self):
        m.set_plan('EX-01','2027-01-01',interval_days=90,path=self.db)
        with self.assertRaisesRegex(m.MaintenanceError,'exists'):
            m.set_plan('EX-01','2027-01-01',interval_days=90,path=self.db)

    def test_plan_order_without_immediately_blocking_fleet(self):
        order=self.new_order()
        self.assertEqual(order['state'],'planned')
        self.assertEqual(db.load_database_state(self.db)['assets']['EX-01']['status'],'available')
        self.assertEqual(len(m.orders(path=self.db)),1)

    def test_schedule_rejects_reserved_window(self):
        db.reserve(self.db,'EX-01','Customer','2027-05-02','2027-05-03')
        with self.assertRaisesRegex(m.MaintenanceError,'reservation'):
            self.new_order()
        self.assertEqual(m.orders(path=self.db),[])

    def test_schedule_rejects_other_maintenance_windows(self):
        self.new_order()
        with self.assertRaisesRegex(m.MaintenanceError,'work order'):
            self.new_order(start='2027-05-04',end='2027-05-06')
        self.new_order(start='2027-05-05',end='2027-05-07')

    def test_start_locks_equipment_until_completion(self):
        order=self.new_order()
        m.start_order(order['id'],path=self.db)
        self.assertEqual(db.load_database_state(self.db)['assets']['EX-01']['status'],'maintenance')
        self.assertNotIn('EX-01',[a['id'] for a in db.available_assets(self.db,'2027-06-01','2027-06-02')])
        with self.assertRaises(db.EquipOpsError):
            db.reserve(self.db,'EX-01','Customer','2027-06-01','2027-06-02')
        result=m.complete_order(order['id'],'2027-05-01','2027-05-02',cost='75.50',path=self.db)
        self.assertEqual(result['state'],'completed')
        self.assertEqual(result['cost_cents'],7550)
        self.assertEqual(db.load_database_state(self.db)['assets']['EX-01']['status'],'available')

    def test_preexisting_maintenance_status_not_reset(self):
        db.change_status(self.db,'EX-01','maintenance')
        o=self.new_order()
        m.start_order(o['id'],path=self.db)
        m.complete_order(o['id'],'2027-05-01','2027-05-01',path=self.db)
        self.assertEqual(db.load_database_state(self.db)['assets']['EX-01']['status'],'maintenance')

    def test_cancel_planned_and_open(self):
        p=self.new_order()
        m.cancel_order(p['id'],path=self.db)
        self.assertEqual(db.load_database_state(self.db)['assets']['EX-01']['status'],'available')
        q=self.new_order(start='2027-05-05',end='2027-05-06')
        m.start_order(q['id'],path=self.db)
        m.cancel_order(q['id'],path=self.db)
        self.assertEqual(db.load_database_state(self.db)['assets']['EX-01']['status'],'available')
        with self.assertRaises(m.MaintenanceError):
            m.cancel_order(q['id'],path=self.db)

    def test_invalid_transition_and_invalid_completion_roll_back(self):
        order=self.new_order()
        with self.assertRaises(m.MaintenanceError):
            m.complete_order(order['id'],'2027-05-01','2027-05-02',path=self.db)
        m.start_order(order['id'],path=self.db)
        with self.assertRaises(m.MaintenanceError):
            m.start_order(order['id'],path=self.db)
        for start,end in [('2027-04-30','2027-05-02'),('2027-05-02','2027-05-05')]:
            with self.assertRaises(m.MaintenanceError):
                m.complete_order(order['id'],start,end,path=self.db)
        self.assertEqual(m.orders(path=self.db)[0]['state'],'open')

    def test_complete_advances_due_baseline(self):
        m.set_plan('EX-01','2027-01-01',interval_days=30,interval_hours=100,baseline_hours=0,path=self.db)
        m.record_hours('EX-01',150,self.db)
        self.assertEqual(m.due_report(as_of='2027-05-02',path=self.db)['due_count'],1)
        order=self.new_order()
        m.start_order(order['id'],path=self.db)
        m.complete_order(order['id'],'2027-05-01','2027-05-02',service_hours=150,path=self.db)
        self.assertEqual(m.due_report(as_of='2027-05-03',path=self.db)['due_count'],0)
        with self.assertRaises(m.MaintenanceError):
            m.record_hours('EX-01',149,self.db)

    def test_service_hours_cannot_exceed_latest_reading(self):
        m.record_hours('EX-01',40,self.db)
        order=self.new_order()
        m.start_order(order['id'],path=self.db)
        with self.assertRaises(m.MaintenanceError):
            m.complete_order(order['id'],'2027-05-01','2027-05-02',service_hours=50,path=self.db)

    def test_invalid_cost_rejected(self):
        order=self.new_order()
        m.start_order(order['id'],path=self.db)
        for cost in ('-4','not-money','1.234','Infinity'):
            with self.subTest(cost=cost),self.assertRaises(m.MaintenanceError):
                m.complete_order(order['id'],'2027-05-01','2027-05-02',cost=cost,path=self.db)

    def test_report_downtime_and_unknown_cost(self):
        a=self.new_order()
        m.start_order(a['id'],path=self.db)
        m.complete_order(a['id'],'2027-05-01','2027-05-03',cost='80.00',path=self.db)
        b=self.new_order('WL-01','2027-05-03','2027-05-05')
        m.start_order(b['id'],path=self.db)
        m.complete_order(b['id'],'2027-05-03','2027-05-04',path=self.db)
        result=m.report('2027-05-02','2027-05-03',path=self.db)
        self.assertEqual(result['recorded_maintenance_asset_days'],3)
        self.assertEqual(result['fleet_calendar_days'],4)
        self.assertEqual(result['orders_with_unknown_cost'],1)
        self.assertIsNone(result['recorded_cost_for_overlapping_orders'])

    def test_report_complete_costs_and_no_fake_downtime(self):
        o=self.new_order()
        m.start_order(o['id'],path=self.db)
        r=m.report('2027-05-01','2027-05-04',path=self.db)
        self.assertEqual(r['recorded_maintenance_asset_days'],0)
        self.assertEqual(r['currently_open_orders'],1)
        m.complete_order(o['id'],'2027-05-01','2027-05-03',cost='10.00',path=self.db)
        self.assertEqual(m.report('2027-05-01','2027-05-04',path=self.db)['recorded_cost_for_overlapping_orders'],'10.00')

    def test_audit_trail_and_analytics_still_work(self):
        analytics.initialize_analytics(self.db)
        m.set_plan('EX-01','2027-01-01',interval_days=90,path=self.db)
        order=self.new_order()
        m.start_order(order['id'],path=self.db)
        m.complete_order(order['id'],'2027-05-01','2027-05-02',path=self.db)
        with db._db(self.db) as conn:
            names=[r['action'] for r in conn.execute('SELECT action FROM events')]
        self.assertIn('maintenance_plan_created',names)
        self.assertIn('maintenance_order_completed',names)
        self.assertEqual(analytics.report('2027-05-01','2027-05-02',self.db)['asset_count'],2)  # SQL analytics unaffected

    def test_orders_state_filter(self):
        self.new_order()
        self.assertEqual(len(m.orders(path=self.db,state='planned')),1)
        self.assertEqual(len(m.orders(path=self.db,state='completed')),0)
        with self.assertRaises(m.MaintenanceError):
            m.orders(path=self.db,state='invented')

    def test_cli_full_workflow(self):
        def call(*args):
            from io import StringIO
            with patch('sys.stdout',new_callable=StringIO) as out:
                code=m.main(['--db',str(self.db),*args])
                self.assertEqual(code,0)
                return json.loads(out.getvalue())
        self.assertEqual(call('init')['maintenance_schema'],1)
        call('plan','--asset','EX-01','--baseline','2027-01-01','--days','90')
        call('meter','--asset','EX-01','--hours','100')
        order=call('schedule','--asset','EX-01','--title','Inspect','--start','2027-05-01','--end','2027-05-03')
        call('start','--order',str(order['id']))
        call('complete','--order',str(order['id']),'--start','2027-05-01','--end','2027-05-02','--cost','20.00')
        self.assertEqual(call('report','--start','2027-05-01','--end','2027-05-03')['recorded_maintenance_asset_days'],2)
        self.assertEqual(len(call('orders')),1)
        self.assertEqual(call('due','--as-of','2027-05-01')['plans'],1)


if __name__=='__main__':
    unittest.main()
