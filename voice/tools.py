"""Tools: the ONLY way the LLM can read or change the clinic's data.

Function calling works like this:
  1. We describe each tool to Gemini (name, what it does, its parameters).
  2. Gemini doesn't run anything. It replies with "please call
     check_availability(date='2026-12-14', service='cleaning')".
  3. OUR code runs the real function, and sends the result back.
  4. Gemini uses that result to answer the caller.

Every tool returns a plain dict. Errors are returned as {"error": "..."}
instead of being raised, so Gemini can read them and recover
("Sunday is closed - shall I check Monday?").
"""

from datetime import datetime, time

from voice import clinic

MAX_SLOTS_OFFERED = 6


def _fmt(t: time) -> str:
    return t.strftime("%H:%M")


def _nearest(slots: list[time], preferred: time | None, n: int) -> list[time]:
    if preferred is None:
        return slots[:n]
    to_min = lambda t: t.hour * 60 + t.minute  # noqa: E731
    ranked = sorted(slots, key=lambda t: abs(to_min(t) - to_min(preferred)))[:n]
    return sorted(ranked)


class Toolbox:
    def __init__(self, calendar: clinic.ClinicCalendar):
        self.calendar = calendar
        self.functions = {
            "check_availability": self.check_availability,
            "book_appointment": self.book_appointment,
            "find_appointments": self.find_appointments,
            "cancel_appointment": self.cancel_appointment,
            "clinic_faq": self.clinic_faq,
        }

    # ---------------------------------------------------------------- tools
    def check_availability(self, date: str, service: str, preferred_time: str | None = None) -> dict:
        day = clinic.parse_date(date)
        svc = clinic.get_service(service)
        preferred = clinic.parse_time(preferred_time) if preferred_time else None
        slots = self.calendar.free_slots(day, svc)
        result = {
            "date": day.isoformat(), "weekday": day.strftime("%A"),
            "service": svc.name, "fee_rupees": svc.fee_rupees, "minutes": svc.minutes,
            "available_times": [_fmt(t) for t in _nearest(slots, preferred, MAX_SLOTS_OFFERED)],
        }
        if preferred is not None:
            result["preferred_time_available"] = preferred in slots
        if not slots:
            nxt = self.calendar.next_available(day, svc)
            if nxt:
                result["next_available"] = {
                    "date": nxt[0].isoformat(), "weekday": nxt[0].strftime("%A"),
                    "times": [_fmt(t) for t in nxt[1][:MAX_SLOTS_OFFERED]],
                }
        return result

    def book_appointment(self, patient_name: str, phone: str, service: str,
                         date: str, time: str) -> dict:
        booking = self.calendar.book(patient_name, phone, service,
                                     clinic.parse_date(date), clinic.parse_time(time))
        return {"booked": True, **booking}

    def find_appointments(self, phone: str) -> dict:
        found = self.calendar.upcoming_for(phone)
        return {"count": len(found), "appointments": found}

    def cancel_appointment(self, booking_code: str, phone: str) -> dict:
        return {"cancelled": True, **self.calendar.cancel(booking_code, phone)}

    def clinic_faq(self, topic: str) -> dict:
        key = str(topic).strip().lower()
        if key not in clinic.FAQ:
            return {"error": f"Unknown topic. Choose from: {', '.join(clinic.FAQ)}."}
        return {"topic": key, "answer": clinic.FAQ[key]}

    # ------------------------------------------------------------ dispatcher
    def call(self, name: str, args: dict | None) -> dict:
        """Run a tool by name. NEVER raises: errors come back as {'error': ...}."""
        fn = self.functions.get(name)
        if fn is None:
            return {"error": f"Unknown tool '{name}'."}
        try:
            return fn(**(args or {}))
        except clinic.BookingError as e:
            return {"error": str(e)}
        except TypeError as e:  # missing / unexpected arguments from the model
            return {"error": f"Bad arguments for {name}: {e}"}
        except Exception as e:  # a real bug: still don't crash the call
            return {"error": f"Internal error in {name}: {type(e).__name__}"}

    # ------------------------------------------------------- tool descriptions
    def declarations(self) -> list:
        """Describe the tools to Gemini. Descriptions matter: they're prompts too."""
        from google.genai import types

        service_keys = list(clinic.SERVICES)
        date_param = {"type": "string", "description": "Date as YYYY-MM-DD."}
        phone_param = {"type": "string", "description": "Caller's 10-digit mobile number."}
        return [types.Tool(function_declarations=[
            types.FunctionDeclaration(
                name="check_availability",
                description="Find free appointment times for a service on a date. "
                            "Always call this before offering any time to the caller.",
                parameters_json_schema={
                    "type": "object",
                    "properties": {
                        "date": date_param,
                        "service": {"type": "string", "enum": service_keys},
                        "preferred_time": {"type": "string",
                                           "description": "Optional HH:MM (24-hour) the caller wants."},
                    },
                    "required": ["date", "service"],
                },
            ),
            types.FunctionDeclaration(
                name="book_appointment",
                description="Book an appointment. ONLY call after reading all details back "
                            "to the caller and hearing a clear yes.",
                parameters_json_schema={
                    "type": "object",
                    "properties": {
                        "patient_name": {"type": "string"},
                        "phone": phone_param,
                        "service": {"type": "string", "enum": service_keys},
                        "date": date_param,
                        "time": {"type": "string", "description": "HH:MM (24-hour)."},
                    },
                    "required": ["patient_name", "phone", "service", "date", "time"],
                },
            ),
            types.FunctionDeclaration(
                name="find_appointments",
                description="List the caller's upcoming appointments by phone number.",
                parameters_json_schema={
                    "type": "object", "properties": {"phone": phone_param}, "required": ["phone"],
                },
            ),
            types.FunctionDeclaration(
                name="cancel_appointment",
                description="Cancel a booking. Needs the booking code and the phone number "
                            "it was made with. Confirm with the caller first.",
                parameters_json_schema={
                    "type": "object",
                    "properties": {
                        "booking_code": {"type": "string", "description": "Like SDC0007."},
                        "phone": phone_param,
                    },
                    "required": ["booking_code", "phone"],
                },
            ),
            types.FunctionDeclaration(
                name="clinic_faq",
                description="Answer common questions about the clinic.",
                parameters_json_schema={
                    "type": "object",
                    "properties": {"topic": {"type": "string", "enum": list(clinic.FAQ)}},
                    "required": ["topic"],
                },
            ),
        ])]


def describe_call(name: str, args: dict, result: dict) -> str:
    """One-line summary for the console, e.g. for debugging a call."""
    arg_text = ", ".join(f"{k}={v!r}" for k, v in (args or {}).items())
    if "error" in result:
        outcome = f"ERROR: {result['error']}"
    elif name == "check_availability":
        outcome = f"{len(result.get('available_times', []))} times"
    elif name == "book_appointment":
        outcome = f"booked {result.get('booking_code')}"
    else:
        outcome = "ok"
    return f"{name}({arg_text}) -> {outcome}"


def today_line(now: datetime | None = None) -> str:
    now = now or clinic.now_ist()
    return now.strftime("Today is %A, %d %B %Y (%Y-%m-%d). The time now is %H:%M IST.")
