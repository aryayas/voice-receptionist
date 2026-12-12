"""Tests for the clinic calendar rules (in-memory SQLite, fixed clock)."""

from datetime import date, datetime, time

import pytest

from voice import clinic

MONDAY = date(2026, 12, 14)
TUESDAY = date(2026, 12, 15)
SUNDAY = date(2026, 12, 20)


def cal_at(hour=9, minute=0, day=MONDAY):
    now = datetime.combine(day, time(hour, minute), tzinfo=clinic.IST)
    return clinic.ClinicCalendar(":memory:", now_fn=lambda: now)


CHECKUP = clinic.SERVICES["checkup"]      # 30 min
CLEANING = clinic.SERVICES["cleaning"]    # 60 min
ROOT_CANAL = clinic.SERVICES["root_canal"]  # 90 min


# ------------------------------------------------------------ slots
def test_full_free_day_for_checkup():
    slots = cal_at().free_slots(TUESDAY, CHECKUP)
    assert slots[0] == time(10, 0) and slots[-1] == time(18, 30)
    assert time(13, 0) not in slots and time(13, 30) not in slots  # lunch
    assert len(slots) == 16  # 10:00-13:00 (6) + 14:00-19:00 (10)


def test_long_service_must_fit_before_lunch_and_closing():
    slots = cal_at().free_slots(TUESDAY, ROOT_CANAL)
    assert time(12, 0) not in slots      # 12:00-13:30 hits lunch
    assert time(11, 30) in slots         # 11:30-13:00 fits exactly
    assert time(17, 30) in slots and time(18, 0) not in slots  # must end by 19:00


def test_sunday_is_closed():
    with pytest.raises(clinic.BookingError, match="Sunday"):
        cal_at().free_slots(SUNDAY, CHECKUP)


def test_past_date_and_too_far_ahead_rejected():
    with pytest.raises(clinic.BookingError, match="past"):
        cal_at(day=TUESDAY).free_slots(MONDAY, CHECKUP)
    with pytest.raises(clinic.BookingError, match="days ahead"):
        cal_at().free_slots(date(2027, 6, 1), CHECKUP)


def test_today_hides_times_too_soon():
    slots = cal_at(hour=15, minute=10).free_slots(MONDAY, CHECKUP)
    assert slots[0] == time(16, 0)  # 15:30 is inside the 30-min buffer


def test_booked_time_disappears_including_overlaps():
    cal = cal_at()
    cal.book("Asha", "9829012345", "cleaning", TUESDAY, time(16, 0))  # 16:00-17:00
    slots = cal.free_slots(TUESDAY, CHECKUP)
    assert time(16, 0) not in slots and time(16, 30) not in slots
    assert time(15, 30) in slots and time(17, 0) in slots
    assert time(15, 30) not in cal.free_slots(TUESDAY, CLEANING)  # 15:30-16:30 would overlap


def test_next_available_skips_sunday():
    cal = cal_at(day=date(2026, 12, 19))  # Saturday
    day, slots = cal.next_available(date(2026, 12, 19), CHECKUP)
    assert day == date(2026, 12, 21) and slots  # Monday, not Sunday


# ------------------------------------------------------------ booking
def test_book_returns_code_and_details():
    b = cal_at().book("  Yash   Arya ", "+91 98290-12345", "checkup", TUESDAY, time(11, 0))
    assert b["booking_code"] == "SDC0001"
    assert b["patient_name"] == "Yash Arya" and b["phone"] == "9829012345"
    assert b["weekday"] == "Tuesday" and b["time"] == "11:00" and b["status"] == "confirmed"


def test_double_booking_is_impossible():
    cal = cal_at()
    cal.book("Asha", "9829012345", "checkup", TUESDAY, time(11, 0))
    with pytest.raises(clinic.BookingError, match="not available"):
        cal.book("Bala", "9829099999", "checkup", TUESDAY, time(11, 0))


@pytest.mark.parametrize("name, phone, service, t, msg", [
    ("", "9829012345", "checkup", time(11, 0), "name"),
    ("Yash", "12345", "checkup", time(11, 0), "10 digits"),
    ("Yash", "1234567890", "checkup", time(11, 0), "Indian mobile"),
    ("Yash", "9829012345", "massage", time(11, 0), "Unknown service"),
    ("Yash", "9829012345", "checkup", time(13, 0), "not available"),
    ("Yash", "9829012345", "checkup", time(11, 15), "not available"),  # off the 30-min grid
])
def test_booking_validation(name, phone, service, t, msg):
    with pytest.raises(clinic.BookingError, match=msg):
        cal_at().book(name, phone, service, TUESDAY, t)


# ------------------------------------------------------------ find / cancel
def test_find_and_cancel_flow():
    cal = cal_at()
    b = cal.book("Yash", "9829012345", "checkup", TUESDAY, time(11, 0))
    assert [x["booking_code"] for x in cal.upcoming_for("98290 12345")] == ["SDC0001"]

    with pytest.raises(clinic.BookingError, match="No booking found"):
        cal.cancel(b["booking_code"], "9829099999")       # wrong phone
    assert cal.cancel("sdc 0001", "9829012345")["status"] == "cancelled"
    with pytest.raises(clinic.BookingError, match="already cancelled"):
        cal.cancel("SDC0001", "9829012345")

    assert cal.upcoming_for("9829012345") == []
    assert time(11, 0) in cal.free_slots(TUESDAY, CHECKUP)  # slot is free again


def test_bad_codes():
    with pytest.raises(clinic.BookingError):
        cal_at().cancel("abc", "9829012345")
    with pytest.raises(clinic.BookingError, match="No booking"):
        cal_at().cancel("SDC0999", "9829012345")


@pytest.mark.parametrize("text, ok", [("2026-12-15", True), ("15/12/2026", False), ("kal", False)])
def test_parse_date(text, ok):
    if ok:
        assert clinic.parse_date(text) == TUESDAY
    else:
        with pytest.raises(clinic.BookingError):
            clinic.parse_date(text)


def test_service_names_are_forgiving():
    assert clinic.get_service("Root Canal").key == "root_canal"
    assert clinic.get_service("root-canal").key == "root_canal"


def test_data_survives_reopening(tmp_path):
    path = tmp_path / "clinic.db"
    now = lambda: datetime(2026, 12, 14, 9, 0, tzinfo=clinic.IST)  # noqa: E731
    clinic.ClinicCalendar(path, now_fn=now).book("Yash", "9829012345", "checkup", TUESDAY, time(11, 0))
    assert len(clinic.ClinicCalendar(path, now_fn=now).all()) == 1


def test_reset_clears_everything():
    cal = cal_at()
    cal.book("Yash", "9829012345", "checkup", TUESDAY, time(11, 0))
    cal.reset()
    assert cal.all() == []
    assert cal.book("New", "9829012345", "checkup", TUESDAY, time(11, 0))["booking_code"] == "SDC0001"
