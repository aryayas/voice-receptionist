"""Clinic admin: look inside Priya's appointment book (data/clinic.db).

Examples:
    python clinic_admin.py list                     # every appointment
    python clinic_admin.py list --date 2026-12-15   # one day
    python clinic_admin.py slots 2026-12-15 cleaning
    python clinic_admin.py seed                     # add sample bookings for tomorrow
    python clinic_admin.py reset                    # delete ALL appointments
"""

import argparse
import sys
from datetime import timedelta

from voice import clinic


def show(rows) -> None:
    if not rows:
        print("  (no appointments)")
        return
    print(f"  {'Code':<9}{'Date':<12}{'Day':<11}{'Time':<7}{'Service':<18}{'Patient':<18}"
          f"{'Phone':<12}Status")
    print("  " + "-" * 95)
    for r in rows:
        print(f"  {r['booking_code']:<9}{r['date']:<12}{r['weekday']:<11}{r['time']:<7}"
              f"{r['service']:<18}{r['patient_name'][:17]:<18}{r['phone']:<12}{r['status']}")


def next_open_day(cal):
    day = cal.now_fn().date() + timedelta(days=1)
    while day.weekday() in clinic.CLOSED_WEEKDAYS:
        day += timedelta(days=1)
    return day


def main() -> int:
    parser = argparse.ArgumentParser(description="Inspect the clinic calendar.")
    sub = parser.add_subparsers(dest="command", required=True)
    p_list = sub.add_parser("list")
    p_list.add_argument("--date", help="YYYY-MM-DD")
    p_slots = sub.add_parser("slots")
    p_slots.add_argument("date")
    p_slots.add_argument("service", choices=list(clinic.SERVICES))
    sub.add_parser("seed")
    p_reset = sub.add_parser("reset")
    p_reset.add_argument("--yes", action="store_true", help="skip the confirmation question")
    args = parser.parse_args()

    cal = clinic.ClinicCalendar()
    try:
        if args.command == "list":
            show(cal.all(clinic.parse_date(args.date) if args.date else None))

        elif args.command == "slots":
            day = clinic.parse_date(args.date)
            slots = cal.free_slots(day, clinic.get_service(args.service))
            print(f"  {args.service} on {day.strftime('%A %d %b')}: "
                  + (", ".join(t.strftime("%H:%M") for t in slots) or "fully booked"))

        elif args.command == "seed":
            day = next_open_day(cal)
            samples = [("Ramesh Gupta", "9829011111", "cleaning", "11:00"),
                       ("Sunita Meena", "9829022222", "root_canal", "16:00"),
                       ("Arjun Singh", "9829033333", "checkup", "17:30")]
            for name, phone, service, t in samples:
                try:
                    cal.book(name, phone, service, day, clinic.parse_time(t))
                except clinic.BookingError as e:
                    print(f"  skipped {name}: {e}")
            print(f"  Seeded bookings for {day.strftime('%A %d %b %Y')}:")
            show(cal.all(day))

        elif args.command == "reset":
            if not args.yes and input("  Delete ALL appointments? Type yes: ").strip() != "yes":
                print("  Cancelled.")
                return 1
            cal.reset()
            print("  All appointments deleted.")
    except clinic.BookingError as e:
        print(f"  ERROR: {e}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
