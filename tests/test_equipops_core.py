"""Step 1 core integration tests; isolated temporary JSON stores, no API access."""

from __future__ import annotations

import io
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from equipops_core import (
    EquipOpsError, _cents, _date, _money, add_asset, available_assets,
    change_status, close_booking, initialize, load_state, main, reserve, summarize,
)


class CoreTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.path = Path(self.directory.name) / "data" / "equipops.json"
        initialize(self.path)
        add_asset(self.path, "EX-101", "Mini excavator", "excavator", "240.00")
        add_asset(self.path, "WL-201", "Wheel loader", "loader", "300.00")

    def book(self, start="2030-03-10", end="2030-03-12", asset="EX-101"):
        return reserve(self.path, asset, "Test customer", start, end)

    def test_initialization_schema(self):
        state = load_state(self.path)
        self.assertEqual(state["schema_version"], 1)
        self.assertEqual(state["currency"], "CAD")
        self.assertEqual(state["next_booking_number"], 1)

    def test_data_persists_between_calls(self):
        self.assertEqual(len(load_state(self.path)["assets"]), 2)
        self.book()
        self.assertEqual(len(load_state(self.path)["bookings"]), 1)

    def test_no_overwrite(self):
        with self.assertRaisesRegex(EquipOpsError, "already exists"):
            initialize(self.path, demo=True)
        self.assertEqual(len(load_state(self.path)["assets"]), 2)

    def test_demo_seed_is_functional(self):
        demo = Path(self.directory.name) / "demo.json"
        report = initialize(demo, demo=True)
        self.assertEqual(report["asset_count"], 3)
        self.assertEqual(report["booking_count"], 2)
        self.assertEqual(report["scheduled_rental_days"], 5)
        self.assertEqual(report["scheduled_gross_value"], "1090.00")

    def test_different_currency(self):
        store = Path(self.directory.name) / "usd.json"
        self.assertEqual(initialize(store, currency="USD")["currency"], "USD")

    def test_invalid_currency(self):
        with self.assertRaises(EquipOpsError):
            initialize(Path(self.directory.name) / "lowercase.json", currency="usd")

    def test_normalizes_asset_id(self):
        asset = add_asset(self.path, " sk_302 ", "Compact skid steer", "loader", "190")
        self.assertEqual(asset["id"], "SK_302")
        self.assertIn("SK_302", load_state(self.path)["assets"])

    def test_duplicate_asset_rejected(self):
        with self.assertRaisesRegex(EquipOpsError, "already exists"):
            add_asset(self.path, "ex-101", "Different machine", "excavator", "150")

    def test_invalid_asset_id(self):
        for asset_id in ["", "A", "123", "EX.101", "x" * 21]:
            with self.subTest(asset_id=asset_id), self.assertRaises(EquipOpsError):
                add_asset(self.path, asset_id, "Machine", "loader", "150")

    def test_nonempty_asset_name(self):
        with self.assertRaises(EquipOpsError):
            add_asset(self.path, "EX-102", " ", "excavator", "130")

    def test_control_chars_rejected(self):
        with self.assertRaises(EquipOpsError):
            add_asset(self.path, "EX-102", "Bad\nname", "excavator", "130")

    def test_positive_exact_money(self):
        self.assertEqual(_cents("240.50"), 24050)
        self.assertEqual(_money(24050), "240.50")

    def test_invalid_money(self):
        for value in ["abc", "0", "-1", "1.001", "NaN", "Infinity", 1.23, True]:
            with self.subTest(value=value), self.assertRaises(EquipOpsError):
                _cents(value)

    def test_booking_total_inclusive_dates(self):
        item = self.book()
        self.assertEqual(item["rental_days"], 3)
        self.assertEqual(item["total_cents"], 72000)
        self.assertEqual(item["id"], "R-00001")

    def test_booking_single_day(self):
        self.assertEqual(self.book(end="2030-03-10")["rental_days"], 1)

    def test_booking_ids_increment(self):
        self.book()
        second = self.book(asset="WL-201")
        self.assertEqual(second["id"], "R-00002")

    def test_double_booking_rejected(self):
        self.book()
        with self.assertRaisesRegex(EquipOpsError, "already booked"):
            self.book("2030-03-12", "2030-03-15")

    def test_adjacent_booking_allowed(self):
        self.book()
        self.assertEqual(self.book("2030-03-13", "2030-03-14")["id"], "R-00002")

    def test_other_asset_can_overlap(self):
        self.book()
        self.assertEqual(self.book(asset="WL-201")["asset_id"], "WL-201")

    def test_invalid_date_format(self):
        for value in ["03/10/2030", "20300310", "2030-02-30"]:
            with self.subTest(value=value), self.assertRaises(EquipOpsError):
                _date(value)

    def test_backwards_range(self):
        with self.assertRaisesRegex(EquipOpsError, "End date"):
            self.book("2030-03-12", "2030-03-10")

    def test_empty_customer(self):
        with self.assertRaises(EquipOpsError):
            reserve(self.path, "EX-101", "", "2030-03-10", "2030-03-12")

    def test_unknown_asset(self):
        with self.assertRaisesRegex(EquipOpsError, "Unknown asset"):
            self.book(asset="ZZ-999")

    def test_maintenance_blocks_new_bookings(self):
        change_status(self.path, "EX-101", "maintenance")
        with self.assertRaisesRegex(EquipOpsError, "maintenance"):
            self.book()

    def test_return_to_available(self):
        change_status(self.path, "EX-101", "maintenance")
        change_status(self.path, "EX-101", "available")
        self.assertEqual(self.book()["status"], "reserved")

    def test_invalid_status(self):
        with self.assertRaises(EquipOpsError):
            change_status(self.path, "EX-101", "sold")

    def test_unknown_status_asset(self):
        with self.assertRaises(EquipOpsError):
            change_status(self.path, "AB-404", "maintenance")

    def test_available_assets_in_range(self):
        self.book()
        self.assertEqual([a["id"] for a in available_assets(self.path, "2030-03-11", "2030-03-11")],
                         ["WL-201"])

    def test_available_assets_with_category(self):
        result = available_assets(self.path, "2030-03-11", "2030-03-12", category="loader")
        self.assertEqual([a["id"] for a in result], ["WL-201"])

    def test_close_booking(self):
        booking = self.book()
        closed = close_booking(self.path, booking["id"])
        self.assertEqual(closed["status"], "closed")
        self.assertTrue(closed["closed_at"])

    def test_close_twice_rejected(self):
        booking = self.book()
        close_booking(self.path, booking["id"])
        with self.assertRaisesRegex(EquipOpsError, "already closed"):
            close_booking(self.path, booking["id"])

    def test_closed_historical_booking_still_blocks_overlap(self):
        booking = self.book()
        close_booking(self.path, booking["id"])
        with self.assertRaises(EquipOpsError):
            self.book()

    def test_unknown_booking(self):
        with self.assertRaisesRegex(EquipOpsError, "Unknown booking"):
            close_booking(self.path, "R-99999")

    def test_report_distinguishes_scheduled_and_closed(self):
        first = self.book()
        self.book(asset="WL-201", start="2030-03-14", end="2030-03-14")
        close_booking(self.path, first["id"])
        report = summarize(self.path)
        self.assertEqual(report["booking_count"], 2)
        self.assertEqual(report["closed_bookings"], 1)
        self.assertEqual(report["scheduled_rental_days"], 4)
        self.assertEqual(report["scheduled_gross_value"], "1020.00")
        self.assertEqual(report["closed_gross_value"], "720.00")
        self.assertIn("not recognized revenue", report["note"])

    def test_event_log_records_changes(self):
        booking = self.book()
        close_booking(self.path, booking["id"])
        actions = [row["action"] for row in load_state(self.path)["events"]]
        self.assertEqual(actions[-2:], ["rental_reserved", "rental_closed"])

    def test_failed_operation_does_not_modify_store(self):
        self.book()
        original = self.path.read_bytes()
        with self.assertRaises(EquipOpsError):
            self.book()
        self.assertEqual(self.path.read_bytes(), original)

    def test_missing_store_has_clear_error(self):
        with self.assertRaisesRegex(EquipOpsError, "init --demo"):
            load_state(Path(self.directory.name) / "not-here.json")

    def test_invalid_json_rejected(self):
        self.path.write_text("{", encoding="utf-8")
        with self.assertRaisesRegex(EquipOpsError, "Could not read"):
            load_state(self.path)

    def test_schema_version_mismatch_rejected(self):
        state = load_state(self.path)
        state["schema_version"] = 2
        self.path.write_text(json.dumps(state), encoding="utf-8")
        with self.assertRaisesRegex(EquipOpsError, "schema version"):
            load_state(self.path)

    def test_corrupted_asset_rate_rejected(self):
        state = load_state(self.path)
        state["assets"]["EX-101"]["daily_rate_cents"] = -1
        self.path.write_text(json.dumps(state), encoding="utf-8")
        with self.assertRaisesRegex(EquipOpsError, "invalid daily rate"):
            load_state(self.path)

    def test_corrupted_booking_total_rejected(self):
        self.book()
        state = load_state(self.path)
        state["bookings"]["R-00001"]["total_cents"] = 9
        self.path.write_text(json.dumps(state), encoding="utf-8")
        with self.assertRaisesRegex(EquipOpsError, "invalid booking total"):
            load_state(self.path)

    def test_cli_report_json(self):
        output = io.StringIO()
        with redirect_stdout(output):
            result = main(["--data", str(self.path), "report"])
        self.assertEqual(result, 0)
        self.assertEqual(json.loads(output.getvalue())["asset_count"], 2)

    def test_cli_booking_roundtrip(self):
        output = io.StringIO()
        with redirect_stdout(output):
            status = main(["--data", str(self.path), "book", "--asset", "EX-101",
                           "--customer", "Buyer", "--start", "2030-05-01",
                           "--end", "2030-05-03"])
        self.assertEqual(status, 0)
        self.assertEqual(json.loads(output.getvalue())["id"], "R-00001")

    def test_cli_errors_are_readable(self):
        stderr = io.StringIO()
        with redirect_stderr(stderr):
            status = main(["--data", str(self.path), "book", "--asset", "X-99",
                           "--customer", "Customer", "--start", "2030-05-01",
                           "--end", "2030-05-03"])
        self.assertEqual(status, 2)
        self.assertIn("Unknown asset", stderr.getvalue())


if __name__ == "__main__":
    unittest.main()
