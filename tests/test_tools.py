"""Tests for the tool layer: what the LLM can call, and how errors come back."""

from datetime import date, datetime, time

import pytest

from voice import clinic, tools

NOW = datetime(2026, 12, 14, 9, 0, tzinfo=clinic.IST)  # Monday 9 AM


@pytest.fixture
def box():
    return tools.Toolbox(clinic.ClinicCalendar(":memory:", now_fn=lambda: NOW))


def test_check_availability_offers_times_near_preference(box):
    r = box.call("check_availability", {"date": "2026-12-15", "service": "cleaning",
                                        "preferred_time": "17:00"})
    assert r["weekday"] == "Tuesday" and r["fee_rupees"] == 1200
    assert r["preferred_time_available"] is True
    assert len(r["available_times"]) == tools.MAX_SLOTS_OFFERED
    assert "17:00" in r["available_times"] and "10:00" not in r["available_times"]
    assert r["available_times"] == sorted(r["available_times"])


def test_full_day_suggests_next_available(box):
    cal = box.calendar
    tuesday = date(2026, 12, 15)
    for t in cal.free_slots(tuesday, clinic.SERVICES["checkup"]):
        cal.book("Xavier", "9829012345", "checkup", tuesday, t)
    r = box.call("check_availability", {"date": "2026-12-15", "service": "checkup"})
    assert r["available_times"] == []
    assert r["next_available"]["date"] == "2026-12-16"


def test_book_find_cancel_through_tools(box):
    booked = box.call("book_appointment", {"patient_name": "Yash", "phone": "9829012345",
                                           "service": "checkup", "date": "2026-12-15",
                                           "time": "11:00"})
    assert booked["booked"] is True and booked["booking_code"] == "SDC0001"
    assert box.call("find_appointments", {"phone": "9829012345"})["count"] == 1
    assert box.call("cancel_appointment", {"booking_code": "SDC0001",
                                           "phone": "9829012345"})["cancelled"] is True


def test_faq(box):
    assert "UPI" in box.call("clinic_faq", {"topic": "payment"})["answer"]
    assert "error" in box.call("clinic_faq", {"topic": "astrology"})


@pytest.mark.parametrize("name, args, fragment", [
    ("check_availability", {"date": "2026-12-20", "service": "checkup"}, "Sunday"),
    ("check_availability", {"date": "tomorrow", "service": "checkup"}, "YYYY-MM-DD"),
    ("check_availability", {"date": "2026-12-15", "service": "botox"}, "Unknown service"),
    ("check_availability", {"date": "2026-12-15"}, "Bad arguments"),
    ("book_appointment", {"patient_name": "Y", "phone": "1", "service": "checkup",
                          "date": "2026-12-15", "time": "11:00"}, "name"),
    ("teleport", {}, "Unknown tool"),
])
def test_errors_are_returned_never_raised(box, name, args, fragment):
    result = box.call(name, args)
    assert fragment in result["error"]


def test_internal_bug_is_contained(box, monkeypatch):
    monkeypatch.setattr(box.calendar, "upcoming_for", lambda phone: 1 / 0)
    result = box.call("find_appointments", {"phone": "9829012345"})
    assert result == {"error": "Internal error in find_appointments: ZeroDivisionError"}


def test_declarations_match_functions(box):
    decls = box.declarations()[0].function_declarations
    assert {d.name for d in decls} == set(box.functions)
    book = next(d for d in decls if d.name == "book_appointment")
    assert "yes" in book.description  # the confirmation rule lives in the description too


def test_describe_call():
    line = tools.describe_call("check_availability", {"date": "2026-12-15"},
                               {"available_times": ["10:00", "10:30"]})
    assert line == "check_availability(date='2026-12-15') -> 2 times"
    assert "ERROR" in tools.describe_call("x", {}, {"error": "nope"})


def test_today_line():
    assert tools.today_line(NOW) == ("Today is Monday, 14 December 2026 (2026-12-14). "
                                     "The time now is 09:00 IST.")


def test_nearest_without_preference_is_earliest():
    slots = [time(10, 0), time(10, 30), time(11, 0)]
    assert tools._nearest(slots, None, 2) == [time(10, 0), time(10, 30)]
