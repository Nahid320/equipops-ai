"""EquipOps AI: validated equipment and rental operations core (Step 1/24).

Standard-library only. This module exposes reusable Python functions and a CLI;
future AI, database, API, and UI layers will call the same domain operations.
All rental date ranges are inclusive, and prices are stored as integer cents.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import tempfile
from datetime import date, datetime, timedelta, timezone
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any

SCHEMA_VERSION = 1
DEFAULT_DATA_PATH = Path("data/equipops.json")
ID_RE = re.compile(r"[A-Z][A-Z0-9_-]{1,19}\Z")
DATE_RE = re.compile(r"\d{4}-\d{2}-\d{2}\Z")
STATUSES = frozenset({"available", "maintenance"})


class EquipOpsError(ValueError):
    """An invalid operation, user input, or local data store."""


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _id(value: str, label: str = "Asset ID") -> str:
    if not isinstance(value, str):
        raise EquipOpsError(f"{label} must be a string.")
    normalized = value.strip().upper()
    if not ID_RE.fullmatch(normalized):
        raise EquipOpsError(f"{label} must be 2-20 letters, digits, '-' or '_', starting with a letter.")
    return normalized


def _text(value: str, label: str, *, max_length: int = 120) -> str:
    if not isinstance(value, str) or not value.strip():
        raise EquipOpsError(f"{label} must not be empty.")
    result = value.strip()
    if len(result) > max_length or any(ord(char) < 32 for char in result):
        raise EquipOpsError(f"{label} is too long or contains control characters.")
    return result


def _cents(value: str | int | Decimal) -> int:
    """Parse positive money, rejecting float imprecision and sub-cent amounts."""
    if isinstance(value, (float, bool)):
        raise EquipOpsError("Daily rate must be supplied as a decimal string, such as 240.00.")
    try:
        amount = Decimal(str(value).strip())
    except (InvalidOperation, ValueError):
        raise EquipOpsError("Daily rate must be a valid decimal amount.") from None
    if not amount.is_finite() or amount <= 0 or amount.as_tuple().exponent < -2:
        raise EquipOpsError("Daily rate must be positive and contain at most two decimal places.")
    result = int(amount * 100)
    if result > 100_000_000_000:
        raise EquipOpsError("Daily rate exceeds the supported range.")
    return result


def _money(cents: int) -> str:
    return f"{Decimal(cents) / 100:.2f}"


def _date(value: str) -> date:
    if not isinstance(value, str) or not DATE_RE.fullmatch(value):
        raise EquipOpsError("Dates must use YYYY-MM-DD.")
    try:
        return date.fromisoformat(value)
    except ValueError:
        raise EquipOpsError(f"Invalid calendar date: {value}.") from None


def _range(start: str, end: str) -> tuple[date, date]:
    first, last = _date(start), _date(end)
    if last < first:
        raise EquipOpsError("End date must not be earlier than start date.")
    return first, last


def _empty_state(currency: str = "CAD") -> dict[str, Any]:
    if not isinstance(currency, str) or not re.fullmatch(r"[A-Z]{3}", currency):
        raise EquipOpsError("Currency must be a three-letter uppercase code (e.g. CAD).")
    return {"schema_version": SCHEMA_VERSION, "currency": currency,
            "assets": {}, "bookings": {}, "events": [], "next_booking_number": 1}


def _validate_state(state: Any) -> dict[str, Any]:
    """Reject unreadable or incompatible state rather than silently resetting it."""
    if not isinstance(state, dict) or state.get("schema_version") != SCHEMA_VERSION:
        raise EquipOpsError("Unsupported or missing data schema version; expected version 1.")
    if not isinstance(state.get("assets"), dict) or not isinstance(state.get("bookings"), dict):
        raise EquipOpsError("Corrupt data: assets/bookings must be dictionaries.")
    if not isinstance(state.get("events"), list):
        raise EquipOpsError("Corrupt data: events must be a list.")
    if (not isinstance(state.get("currency"), str) or
            not re.fullmatch(r"[A-Z]{3}", state["currency"])):
        raise EquipOpsError("Corrupt data: invalid currency.")
    next_number = state.get("next_booking_number")
    if isinstance(next_number, bool) or not isinstance(next_number, int) or next_number < 1:
        raise EquipOpsError("Corrupt data: invalid next booking number.")
    for asset_id, asset in state["assets"].items():
        if not isinstance(asset, dict) or asset.get("id") != asset_id:
            raise EquipOpsError("Corrupt data: invalid asset record.")
        _id(asset_id)
        if asset.get("status") not in STATUSES:
            raise EquipOpsError(f"Corrupt data: invalid asset status for {asset_id}.")
        rate = asset.get("daily_rate_cents")
        if isinstance(rate, bool) or not isinstance(rate, int) or rate <= 0:
            raise EquipOpsError(f"Corrupt data: invalid daily rate for {asset_id}.")
        _text(asset.get("name"), "Asset name")
        _text(asset.get("category"), "Asset category")
    for booking_id, booking in state["bookings"].items():
        if not isinstance(booking, dict) or booking.get("id") != booking_id:
            raise EquipOpsError("Corrupt data: invalid booking record.")
        if booking.get("asset_id") not in state["assets"]:
            raise EquipOpsError(f"Corrupt data: unknown asset in booking {booking_id}.")
        first, last = _range(booking.get("start"), booking.get("end"))
        if booking.get("status") not in ("reserved", "closed"):
            raise EquipOpsError(f"Corrupt data: invalid booking status for {booking_id}.")
        _text(booking.get("customer"), "Customer")
        rate = booking.get("daily_rate_cents")
        if isinstance(rate, bool) or not isinstance(rate, int) or rate <= 0:
            raise EquipOpsError("Corrupt data: invalid booking rate.")
        if booking.get("total_cents") != (last - first).days * rate + rate:
            raise EquipOpsError(f"Corrupt data: invalid booking total for {booking_id}.")
    return state


def load_state(path: str | Path = DEFAULT_DATA_PATH) -> dict[str, Any]:
    location = Path(path)
    if not location.is_file():
        raise EquipOpsError(f"Data store not found: {location}. Run 'init --demo' first.")
    try:
        with location.open("r", encoding="utf-8") as handle:
            state = json.load(handle)
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise EquipOpsError(f"Could not read data store {location}: {exc}") from exc
    return _validate_state(state)


def _save_state(path: str | Path, state: dict[str, Any]) -> None:
    """Use atomic replacement so an interrupted write won't truncate data."""
    _validate_state(state)
    location = Path(path)
    location.parent.mkdir(parents=True, exist_ok=True)
    temporary: str | None = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=location.parent,
                                         prefix=".equipops-", suffix=".tmp", delete=False) as handle:
            temporary = handle.name
            json.dump(state, handle, indent=2, sort_keys=True, ensure_ascii=False)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, location)
    finally:
        if temporary and os.path.exists(temporary):
            os.unlink(temporary)


def _log(state: dict[str, Any], action: str, **details: Any) -> None:
    state["events"].append({"at": _now(), "action": action, **details})


def _put_asset(state: dict[str, Any], asset_id: str, name: str,
               category: str, daily_rate: str | int | Decimal) -> dict[str, Any]:
    asset_id = _id(asset_id)
    if asset_id in state["assets"]:
        raise EquipOpsError(f"Asset {asset_id} already exists.")
    asset = {"id": asset_id, "name": _text(name, "Asset name"),
             "category": _text(category, "Asset category"),
             "daily_rate_cents": _cents(daily_rate), "status": "available"}
    state["assets"][asset_id] = asset
    _log(state, "asset_created", asset_id=asset_id)
    return asset


def _book(state: dict[str, Any], asset_id: str, customer: str,
          start: str, end: str) -> dict[str, Any]:
    asset_id = _id(asset_id)
    first, last = _range(start, end)
    customer = _text(customer, "Customer")
    asset = state["assets"].get(asset_id)
    if asset is None:
        raise EquipOpsError(f"Unknown asset: {asset_id}.")
    if asset["status"] != "available":
        raise EquipOpsError(f"Asset {asset_id} is unavailable due to maintenance.")
    for other in state["bookings"].values():
        # Inclusive dates, and retain historical bookings even if returned.
        if (other["asset_id"] == asset_id and
                first <= _date(other["end"]) and _date(other["start"]) <= last):
            raise EquipOpsError(f"Asset {asset_id} is already booked for part of this date range.")
    number = state["next_booking_number"]
    booking_id = f"R-{number:05d}"
    if booking_id in state["bookings"]:
        raise EquipOpsError("Booking identifier collision; check data integrity.")
    days = (last - first).days + 1
    booking = {"id": booking_id, "asset_id": asset_id, "customer": customer,
               "start": start, "end": end, "rental_days": days,
               "daily_rate_cents": asset["daily_rate_cents"],
               "total_cents": days * asset["daily_rate_cents"],
               "status": "reserved", "created_at": _now(), "closed_at": None}
    state["bookings"][booking_id] = booking
    state["next_booking_number"] = number + 1
    _log(state, "rental_reserved", asset_id=asset_id, booking_id=booking_id)
    return booking


def initialize(path: str | Path = DEFAULT_DATA_PATH, *, demo: bool = False,
               currency: str = "CAD") -> dict[str, Any]:
    """Create a fresh store. Never overwrite an existing store implicitly."""
    location = Path(path)
    if location.exists():
        raise EquipOpsError(f"Data store already exists: {location}. Refusing to overwrite it.")
    state = _empty_state(currency)
    if demo:
        _put_asset(state, "EX-101", "Mini excavator", "excavator", "240.00")
        _put_asset(state, "WL-201", "Wheel loader", "loader", "325.00")
        _put_asset(state, "SK-301", "Skid steer", "skid_steer", "185.00")
        day = date.today() + timedelta(days=7)
        _book(state, "EX-101", "Fictional North Works", day.isoformat(),
              (day + timedelta(days=2)).isoformat())
        _book(state, "SK-301", "Fictional Demo Builders", (day + timedelta(days=3)).isoformat(),
              (day + timedelta(days=4)).isoformat())
    _save_state(location, state)
    return summarize(path)


def add_asset(path: str | Path, asset_id: str, name: str,
              category: str, daily_rate: str | int | Decimal) -> dict[str, Any]:
    state = load_state(path)
    result = _put_asset(state, asset_id, name, category, daily_rate)
    _save_state(path, state)
    return result


def change_status(path: str | Path, asset_id: str, status: str) -> dict[str, Any]:
    state = load_state(path)
    asset_id = _id(asset_id)
    asset = state["assets"].get(asset_id)
    if asset is None:
        raise EquipOpsError(f"Unknown asset: {asset_id}.")
    if status not in STATUSES:
        raise EquipOpsError("Status must be 'available' or 'maintenance'.")
    if asset["status"] != status:
        asset["status"] = status
        _log(state, "asset_status_changed", asset_id=asset_id, status=status)
        _save_state(path, state)
    return asset


def reserve(path: str | Path, asset_id: str, customer: str,
            start: str, end: str) -> dict[str, Any]:
    state = load_state(path)
    result = _book(state, asset_id, customer, start, end)
    _save_state(path, state)
    return result


def close_booking(path: str | Path, booking_id: str) -> dict[str, Any]:
    state = load_state(path)
    booking = state["bookings"].get(booking_id)
    if booking is None:
        raise EquipOpsError(f"Unknown booking: {booking_id}.")
    if booking["status"] != "reserved":
        raise EquipOpsError(f"Booking {booking_id} was already closed.")
    booking["status"] = "closed"
    booking["closed_at"] = _now()
    _log(state, "rental_closed", asset_id=booking["asset_id"], booking_id=booking_id)
    _save_state(path, state)
    return booking


def available_assets(path: str | Path, start: str, end: str,
                     *, category: str | None = None) -> list[dict[str, Any]]:
    state = load_state(path)
    first, last = _range(start, end)
    results = []
    for asset in state["assets"].values():
        if asset["status"] != "available" or (category and asset["category"] != category):
            continue
        if any(b["asset_id"] == asset["id"] and
               first <= _date(b["end"]) and _date(b["start"]) <= last
               for b in state["bookings"].values()):
            continue
        results.append(asset)
    return sorted(results, key=lambda item: item["id"])


def summarize(path: str | Path = DEFAULT_DATA_PATH) -> dict[str, Any]:
    state = load_state(path)
    bookings = list(state["bookings"].values())
    booked_value = sum(b["total_cents"] for b in bookings)
    closed_value = sum(b["total_cents"] for b in bookings if b["status"] == "closed")
    return {
        "currency": state["currency"],
        "asset_count": len(state["assets"]),
        "available_assets": sum(a["status"] == "available" for a in state["assets"].values()),
        "maintenance_assets": sum(a["status"] == "maintenance" for a in state["assets"].values()),
        "booking_count": len(bookings),
        "open_bookings": sum(b["status"] == "reserved" for b in bookings),
        "closed_bookings": sum(b["status"] == "closed" for b in bookings),
        "scheduled_rental_days": sum(b["rental_days"] for b in bookings),
        "scheduled_gross_value": _money(booked_value),
        "closed_gross_value": _money(closed_value),
        "note": "Gross booking values only; not recognized revenue, cash receipts, or profit.",
    }


def _output(value: Any) -> None:
    print(json.dumps(value, indent=2, ensure_ascii=False))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="EquipOps AI: validated rental operations (Step 1).")
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA_PATH,
                        help="JSON store path (default: data/equipops.json)")
    sub = parser.add_subparsers(dest="command", required=True)

    init = sub.add_parser("init", help="Create a fresh store; optionally seed fictional data")
    init.add_argument("--demo", action="store_true")
    init.add_argument("--currency", default="CAD", help="Three-letter currency code (default CAD)")

    sub.add_parser("assets", help="List equipment")
    sub.add_parser("bookings", help="List reservations")
    sub.add_parser("report", help="Show basic fleet metrics")

    add = sub.add_parser("add-asset", help="Register equipment")
    add.add_argument("--id", required=True)
    add.add_argument("--name", required=True)
    add.add_argument("--category", required=True)
    add.add_argument("--daily-rate", required=True, help="Decimal amount, e.g. 240.00")

    status = sub.add_parser("set-status", help="Set equipment availability or maintenance")
    status.add_argument("--id", required=True)
    status.add_argument("--status", choices=sorted(STATUSES), required=True)

    available = sub.add_parser("available", help="Find equipment available for inclusive dates")
    available.add_argument("--start", required=True)
    available.add_argument("--end", required=True)
    available.add_argument("--category")

    book = sub.add_parser("book", help="Reserve equipment for inclusive dates")
    book.add_argument("--asset", required=True)
    book.add_argument("--customer", required=True)
    book.add_argument("--start", required=True)
    book.add_argument("--end", required=True)

    close = sub.add_parser("close-booking", help="Mark a booking returned/closed")
    close.add_argument("--id", required=True)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        if args.command == "init":
            result = initialize(args.data, demo=args.demo, currency=args.currency)
        elif args.command == "assets":
            result = sorted(load_state(args.data)["assets"].values(), key=lambda x: x["id"])
        elif args.command == "bookings":
            result = sorted(load_state(args.data)["bookings"].values(), key=lambda x: x["id"])
        elif args.command == "report":
            result = summarize(args.data)
        elif args.command == "add-asset":
            result = add_asset(args.data, args.id, args.name, args.category, args.daily_rate)
        elif args.command == "set-status":
            result = change_status(args.data, args.id, args.status)
        elif args.command == "available":
            result = available_assets(args.data, args.start, args.end, category=args.category)
        elif args.command == "book":
            result = reserve(args.data, args.asset, args.customer, args.start, args.end)
        else:
            result = close_booking(args.data, args.id)
        _output(result)
        return 0
    except (EquipOpsError, OSError) as exc:
        print(f"EquipOps error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
