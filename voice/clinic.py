"""The clinic's real data: services, opening hours, and an appointment book in SQLite.

This module knows NOTHING about AI. It's plain Python with strict rules
(no Sunday bookings, no overlaps, no past times). The LLM can only touch
it through the tools in tools.py, so even if the model makes a mistake,
the calendar can't be corrupted. That separation is the core idea of B4.
"""

import sqlite3
from dataclasses import dataclass
from datetime import date, datetime, time, timedelta, timezone
from pathlib import Path

from voice import config

IST = timezone(timedelta(hours=5, minutes=30))  # India has no daylight saving

OPEN, CLOSE = time(10, 0), time(19, 0)
LUNCH_START, LUNCH_END = time(13, 0), time(14, 0)
SLOT_MINUTES = 30
CLOSED_WEEKDAYS = {6}  # Monday=0 ... Sunday=6
BOOKING_BUFFER_MINUTES = 30  # can't book a slot starting in the next 30 min
MAX_DAYS_AHEAD = 60


@dataclass(frozen=True)
class Service:
    key: str
    name: str
    fee_rupees: int
    minutes: int


SERVICES = {
    s.key: s for s in [
        Service("checkup", "Check-up", 500, 30),
        Service("cleaning", "Cleaning", 1200, 60),
        Service("filling", "Filling", 1500, 60),
        Service("root_canal", "Root canal", 6000, 90),
        Service("extraction", "Tooth extraction", 1000, 60),
    ]
}

FAQ = {
    "hours": "Monday to Saturday, 10 AM to 7 PM, with lunch from 1 to 2 PM. Closed on Sunday.",
    "address": "14, Gaurav Nagar, Malviya Nagar, Jaipur, near Gaurav Tower.",
    "parking": "Free two-wheeler parking in front; car parking on the lane behind the clinic.",
    "payment": "Cash, UPI and all major cards. No extra charge for cards.",
    "insurance": "We give itemised bills for insurance claims, but no cashless insurance yet.",
    "doctor": "Dr. Anjali Sharma, BDS, MDS, with 12 years of experience.",
    "emergency": "For severe pain with swelling, fever or heavy bleeding, come in today "
                 "or go to the nearest hospital emergency.",
}


class BookingError(ValueError):
    """A rule was broken. The message is safe to show the caller."""


def now_ist() -> datetime:
    return datetime.now(IST)


def parse_date(text: str) -> date:
    try:
        return date.fromisoformat(str(text).strip())
    except ValueError:
        raise BookingError(f"Date must look like YYYY-MM-DD, got '{text}'.")


def parse_time(text: str) -> time:
    try:
        return time.fromisoformat(str(text).strip()[:5])
    except ValueError:
        raise BookingError(f"Time must look like HH:MM (24-hour), got '{text}'.")


def get_service(key: str) -> Service:
    k = str(key).strip().lower().replace(" ", "_").replace("-", "_")
    if k not in SERVICES:
        raise BookingError(f"Unknown service '{key}'. Choose from: {', '.join(SERVICES)}.")
    return SERVICES[k]


def normalise_phone(phone: str) -> str:
    """Keep the last 10 digits (drops +91, spaces, dashes)."""
    digits = "".join(ch for ch in str(phone) if ch.isdigit())
    if len(digits) < 10:
        raise BookingError("Phone number must have 10 digits.")
    digits = digits[-10:]
    if digits[0] not in "6789":
        raise BookingError("That doesn't look like an Indian mobile number.")
    return digits


class ClinicCalendar:
    def __init__(self, db_path: Path | str = config.ROOT_DIR / "data" / "clinic.db",
                 now_fn=now_ist):
        self.now_fn = now_fn  # tests pass a fixed clock
        self.db_path = str(db_path)
        if self.db_path != ":memory:":
            Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(self.db_path, check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        self.conn.execute("""
            CREATE TABLE IF NOT EXISTS appointments (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                patient_name TEXT NOT NULL,
                phone TEXT NOT NULL,
                service TEXT NOT NULL,
                start TEXT NOT NULL,        -- 'YYYY-MM-DDTHH:MM' in IST
                minutes INTEGER NOT NULL,
                status TEXT NOT NULL DEFAULT 'confirmed',
                created_at TEXT NOT NULL
            )""")
        self.conn.commit()

    # ------------------------------------------------------------ helpers
    @staticmethod
    def booking_code(row_id: int) -> str:
        return f"SDC{row_id:04d}"

    @staticmethod
    def parse_code(code: str) -> int:
        digits = "".join(ch for ch in str(code) if ch.isdigit())
        if not digits:
            raise BookingError(f"'{code}' is not a valid booking code.")
        return int(digits)

    def _bookings_on(self, day: date) -> list[tuple[datetime, datetime]]:
        rows = self.conn.execute(
            "SELECT start, minutes FROM appointments WHERE status='confirmed' AND start LIKE ?",
            (f"{day.isoformat()}%",)).fetchall()
        out = []
        for r in rows:
            s = datetime.fromisoformat(r["start"])
            out.append((s, s + timedelta(minutes=r["minutes"])))
        return out

    def _check_day(self, day: date) -> None:
        today = self.now_fn().date()
        if day < today:
            raise BookingError("That date is in the past.")
        if day > today + timedelta(days=MAX_DAYS_AHEAD):
            raise BookingError(f"We only book up to {MAX_DAYS_AHEAD} days ahead.")
        if day.weekday() in CLOSED_WEEKDAYS:
            raise BookingError("The clinic is closed on Sunday.")

    # ------------------------------------------------------------ queries
    def free_slots(self, day: date, service: Service) -> list[time]:
        """Every start time on `day` where `service` fits. Empty if none."""
        self._check_day(day)
        busy = self._bookings_on(day)
        earliest = self.now_fn().replace(tzinfo=None) + timedelta(minutes=BOOKING_BUFFER_MINUTES)
        lunch = (datetime.combine(day, LUNCH_START), datetime.combine(day, LUNCH_END))
        slots = []
        cursor = datetime.combine(day, OPEN)
        close = datetime.combine(day, CLOSE)
        while cursor + timedelta(minutes=service.minutes) <= close:
            end = cursor + timedelta(minutes=service.minutes)
            overlaps = lambda a, b: cursor < b and a < end  # noqa: E731
            if (cursor >= earliest and not overlaps(*lunch)
                    and not any(overlaps(s, e) for s, e in busy)):
                slots.append(cursor.time())
            cursor += timedelta(minutes=SLOT_MINUTES)
        return slots

    def next_available(self, after: date, service: Service, days: int = 7):
        """First day after `after` with any free slot: (date, slots) or None."""
        for i in range(1, days + 1):
            day = after + timedelta(days=i)
            try:
                slots = self.free_slots(day, service)
            except BookingError:
                continue  # Sunday or too far ahead
            if slots:
                return day, slots
        return None

    # ------------------------------------------------------------ changes
    def book(self, patient_name: str, phone: str, service_key: str,
             day: date, start: time) -> dict:
        name = " ".join(str(patient_name).split())
        if len(name) < 2:
            raise BookingError("Please give the patient's name.")
        phone = normalise_phone(phone)
        service = get_service(service_key)
        if start not in self.free_slots(day, service):
            raise BookingError(f"{start.strftime('%H:%M')} on {day.isoformat()} is not available "
                               f"for {service.name}.")
        start_dt = datetime.combine(day, start)
        cur = self.conn.execute(
            "INSERT INTO appointments (patient_name, phone, service, start, minutes, created_at) "
            "VALUES (?, ?, ?, ?, ?, ?)",
            (name, phone, service.key, start_dt.isoformat(timespec="minutes"), service.minutes,
             self.now_fn().isoformat(timespec="seconds")))
        self.conn.commit()
        return self.get(cur.lastrowid)

    def cancel(self, code: str, phone: str) -> dict:
        row = self.conn.execute("SELECT * FROM appointments WHERE id=?",
                                (self.parse_code(code),)).fetchone()
        if row is None or row["phone"] != normalise_phone(phone):
            # Same message either way: don't reveal whether a code exists
            raise BookingError("No booking found with that code and phone number.")
        if row["status"] == "cancelled":
            raise BookingError("That booking is already cancelled.")
        self.conn.execute("UPDATE appointments SET status='cancelled' WHERE id=?", (row["id"],))
        self.conn.commit()
        return self.get(row["id"])

    def upcoming_for(self, phone: str) -> list[dict]:
        now = self.now_fn().replace(tzinfo=None).isoformat(timespec="minutes")
        rows = self.conn.execute(
            "SELECT id FROM appointments WHERE phone=? AND status='confirmed' AND start>=? "
            "ORDER BY start", (normalise_phone(phone), now)).fetchall()
        return [self.get(r["id"]) for r in rows]

    def get(self, row_id: int) -> dict:
        r = self.conn.execute("SELECT * FROM appointments WHERE id=?", (row_id,)).fetchone()
        start = datetime.fromisoformat(r["start"])
        return {
            "booking_code": self.booking_code(r["id"]),
            "patient_name": r["patient_name"],
            "phone": r["phone"],
            "service": SERVICES[r["service"]].name,
            "date": start.date().isoformat(),
            "weekday": start.strftime("%A"),
            "time": start.strftime("%H:%M"),
            "minutes": r["minutes"],
            "status": r["status"],
        }

    def all(self, day: date | None = None) -> list[dict]:
        if day:
            rows = self.conn.execute("SELECT id FROM appointments WHERE start LIKE ? ORDER BY start",
                                     (f"{day.isoformat()}%",)).fetchall()
        else:
            rows = self.conn.execute("SELECT id FROM appointments ORDER BY start").fetchall()
        return [self.get(r["id"]) for r in rows]

    def reset(self) -> None:
        self.conn.execute("DELETE FROM appointments")
        self.conn.execute("DELETE FROM sqlite_sequence WHERE name='appointments'")
        self.conn.commit()
