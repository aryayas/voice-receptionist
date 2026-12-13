"""Tests for the receptionist brain with a FAKE Gemini client (no internet, no key)."""

from datetime import datetime

import pytest
from google.genai import types

from voice import brain, clinic
from voice.tools import Toolbox


# ------------------------------------------------------------------ fakes
def text_response(*texts):
    parts = [types.Part.from_text(text=t) for t in texts]
    return types.GenerateContentResponse(
        candidates=[types.Candidate(content=types.Content(role="model", parts=parts))])


def call_response(name, **args):
    part = types.Part.from_function_call(name=name, args=args)
    return types.GenerateContentResponse(
        candidates=[types.Candidate(content=types.Content(role="model", parts=[part]))])


EMPTY = types.GenerateContentResponse(candidates=[])


class FakeClient:
    """Each script item is one model round: a response (non-stream) or a list (stream chunks)."""

    def __init__(self, script):
        self.script = list(script)
        self.requests = []
        self.models = self

    def _next(self, model, contents, config):
        self.requests.append({"model": model, "contents": list(contents), "config": config})
        return self.script.pop(0)

    def generate_content(self, model, contents, config):
        item = self._next(model, contents, config)
        return item[0] if isinstance(item, list) else item

    def generate_content_stream(self, model, contents, config):
        item = self._next(model, contents, config)
        yield from (item if isinstance(item, list) else [item])


def roles_and_texts(contents):
    return [(c.role, c.parts[0].text) for c in contents]


# ------------------------------------------------------------------ B2 basics
def test_reply_sends_system_prompt_and_history():
    client = FakeClient([text_response("जी, कल शाम 5 बजे का slot note कर लिया है।")])
    r = brain.Receptionist(model="m", client=client)
    reply = r.reply("Kal shaam 5 baje appointment chahiye")
    req = client.requests[0]
    assert req["config"].system_instruction == brain.SYSTEM_PROMPT
    assert req["config"].tools is None  # no toolbox -> no tools
    assert roles_and_texts(req["contents"]) == [("user", "Kal shaam 5 baje appointment chahiye")]
    assert reply.text.startswith("जी")
    assert r.history[-1] == {"role": "model", "text": reply.text}


def test_memory_second_turn_includes_first():
    client = FakeClient([text_response("Sure, what's your name?"), text_response("Thanks Yash.")])
    r = brain.Receptionist(client=client)
    r.reply("I want a cleaning")
    r.reply("My name is Yash")
    assert roles_and_texts(client.requests[1]["contents"]) == [
        ("user", "I want a cleaning"), ("model", "Sure, what's your name?"),
        ("user", "My name is Yash")]


def test_greeting_is_kept_with_placeholder_user_turn():
    client = FakeClient([text_response("Hello!")])
    r = brain.Receptionist(client=client)
    assert r.greeting() == brain.GREETING
    r.reply("Hi")
    sent = roles_and_texts(client.requests[0]["contents"])
    assert sent[:3] == [("user", brain.CALL_CONNECTED), ("model", brain.GREETING), ("user", "Hi")]


def test_history_is_trimmed():
    client = FakeClient([text_response(f"reply {i}") for i in range(6)])
    r = brain.Receptionist(client=client, max_turns=2)
    for i in range(6):
        r.reply(f"msg {i}")
    sent = client.requests[-1]["contents"]
    # the last 4 messages start with an orphan model reply, which is dropped
    assert [c.parts[0].text for c in sent] == ["msg 4", "reply 4", "msg 5"]


def test_empty_or_blocked_reply_uses_fallback():
    assert brain.Receptionist(client=FakeClient([EMPTY])).reply("hello").text == brain.FALLBACK_REPLY


def test_empty_user_text_raises_without_calling_api():
    client = FakeClient([])
    with pytest.raises(ValueError):
        brain.Receptionist(client=client).reply("   ")
    assert client.requests == []


def test_markdown_is_removed_from_replies():
    r = brain.Receptionist(client=FakeClient([text_response("**Cleaning** costs\n- 1200 rupees")]))
    assert r.reply("price?").text == "Cleaning costs 1200 rupees"


def test_thought_parts_are_not_spoken():
    thought = types.Part(text="Let me reason about slots...", thought=True)
    response = types.GenerateContentResponse(candidates=[types.Candidate(
        content=types.Content(role="model", parts=[thought, types.Part.from_text(text="Hello!")]))])
    assert brain.Receptionist(client=FakeClient([response])).reply("hi").text == "Hello!"


@pytest.mark.parametrize("raw, clean", [
    ("Hello *there*", "Hello there"), ("- one\n- two", "one two"),
    ("  lots   of\n\nspace ", "lots of space"), (None, ""),
])
def test_clean_for_speech(raw, clean):
    assert brain.clean_for_speech(raw) == clean


def test_reset_clears_memory():
    r = brain.Receptionist(client=FakeClient([text_response("ok")]))
    r.reply("hi")
    r.reset()
    assert r.history == []


# ------------------------------------------------------------------ B3 streaming
def test_reply_stream_yields_chunks_and_saves_history():
    client = FakeClient([[text_response("Ji, "), text_response("**kal** 5 baje "),
                          text_response("note kar liya.")]])
    r = brain.Receptionist(client=client)
    assert list(r.reply_stream("Kal 5 baje")) == ["Ji, ", "**kal** 5 baje ", "note kar liya."]
    assert r.history[-1] == {"role": "model", "text": "Ji, kal 5 baje note kar liya."}


def test_reply_stream_empty_gives_fallback():
    r = brain.Receptionist(client=FakeClient([[]]))
    assert list(r.reply_stream("hello")) == [brain.FALLBACK_REPLY]


def test_reply_stream_saves_partial_reply_if_stopped_early():
    r = brain.Receptionist(client=FakeClient([[text_response("First part. "),
                                                text_response("Second part.")]]))
    stream = r.reply_stream("hi")
    next(stream)
    stream.close()  # e.g. the caller barged in
    assert r.history[-1] == {"role": "model", "text": "First part."}


def test_mark_interrupted_annotates_last_reply():
    r = brain.Receptionist(client=FakeClient([text_response("Root canal costs 6000 rupees.")]))
    r.reply("price?")
    r.mark_interrupted()
    assert r.history[-1]["text"].endswith("[caller interrupted me here]")
    r.history.append({"role": "user", "text": "ok"})
    r.mark_interrupted()
    assert r.history[-1]["text"] == "ok"


# ------------------------------------------------------------------ B4 tools
MONDAY_9AM = datetime(2026, 12, 14, 9, 0, tzinfo=clinic.IST)  # a Monday


@pytest.fixture
def toolbox():
    cal = clinic.ClinicCalendar(":memory:", now_fn=lambda: MONDAY_9AM)
    return Toolbox(cal)


def test_tool_prompt_has_todays_date_and_tools(toolbox):
    client = FakeClient([text_response("Hi!")])
    r = brain.Receptionist(client=client, toolbox=toolbox, now_fn=lambda: MONDAY_9AM)
    r.reply("hello")
    cfg = client.requests[0]["config"]
    assert "Monday, 14 December 2026 (2026-12-14)" in cfg.system_instruction
    assert "check_availability" in cfg.system_instruction
    names = [d.name for d in cfg.tools[0].function_declarations]
    assert names == ["check_availability", "book_appointment", "find_appointments",
                     "cancel_appointment", "clinic_faq"]


def test_tool_loop_runs_tool_and_sends_result_back(toolbox):
    client = FakeClient([
        call_response("check_availability", date="2026-12-15", service="cleaning",
                      preferred_time="17:00"),
        text_response("जी, कल शाम 5 बजे free है।"),
    ])
    logs = []
    r = brain.Receptionist(client=client, toolbox=toolbox, now_fn=lambda: MONDAY_9AM,
                           on_tool=logs.append)
    reply = r.reply("Kal shaam 5 baje cleaning?")

    assert reply.text == f"{brain.FILLER.strip()} जी, कल शाम 5 बजे free है।"
    assert r.tool_calls[0]["name"] == "check_availability"
    assert "17:00" in r.tool_calls[0]["result"]["available_times"]
    second = client.requests[1]["contents"]
    assert second[-2].role == "model" and second[-2].parts[0].function_call.name == "check_availability"
    assert second[-1].parts[0].function_response.response["preferred_time_available"] is True
    assert logs and logs[0].startswith("check_availability(")


def test_tool_errors_reach_the_model_not_the_caller(toolbox):
    client = FakeClient([
        call_response("check_availability", date="2026-12-20", service="cleaning"),  # Sunday
        text_response("Sunday ko clinic band rehta hai."),
    ])
    r = brain.Receptionist(client=client, toolbox=toolbox, now_fn=lambda: MONDAY_9AM)
    r.reply("Sunday ko cleaning?")
    result = client.requests[1]["contents"][-1].parts[0].function_response.response
    assert "closed on Sunday" in result["error"]


def test_filler_streams_before_tool_and_only_once(toolbox):
    client = FakeClient([
        [call_response("clinic_faq", topic="parking")],
        [call_response("clinic_faq", topic="payment")],
        [text_response("Parking front mein hai, aur UPI chalta hai.")],
    ])
    r = brain.Receptionist(client=client, toolbox=toolbox, now_fn=lambda: MONDAY_9AM)
    chunks = list(r.reply_stream("Parking aur payment?"))
    assert chunks == [brain.FILLER, "Parking front mein hai, aur UPI chalta hai."]


def test_no_filler_when_model_already_spoke(toolbox):
    both = types.GenerateContentResponse(candidates=[types.Candidate(content=types.Content(
        role="model", parts=[types.Part.from_text(text="Let me check. "),
                             types.Part.from_function_call(name="clinic_faq", args={"topic": "hours"})]))])
    client = FakeClient([both, text_response("We open at 10.")])
    r = brain.Receptionist(client=client, toolbox=toolbox, now_fn=lambda: MONDAY_9AM)
    assert brain.FILLER.strip() not in r.reply("Timings?").text


def test_tool_loop_stops_after_max_rounds(toolbox):
    loops = [call_response("clinic_faq", topic="hours")] * (brain.MAX_TOOL_ROUNDS + 1)
    client = FakeClient(loops)
    r = brain.Receptionist(client=client, toolbox=toolbox, now_fn=lambda: MONDAY_9AM)
    text = r.reply("hours?").text
    assert len(client.requests) == brain.MAX_TOOL_ROUNDS + 1
    assert brain.FALLBACK_REPLY in text


def test_booking_through_the_brain_writes_to_calendar(toolbox):
    client = FakeClient([
        call_response("book_appointment", patient_name="Yash Arya", phone="98290 12345",
                      service="checkup", date="2026-12-15", time="11:00"),
        text_response("Booked! Your code is S D C 0 0 0 1."),
    ])
    r = brain.Receptionist(client=client, toolbox=toolbox, now_fn=lambda: MONDAY_9AM)
    r.reply("Haan, book kar dijiye")
    rows = toolbox.calendar.all()
    assert len(rows) == 1 and rows[0]["patient_name"] == "Yash Arya"



# ------------------------------------------------------------------ B5 language
def test_caller_language_is_added_to_prompt():
    client = FakeClient([text_response("जी"), text_response("Sure")])
    r = brain.Receptionist(client=client)
    r.reply("hi")
    assert "caller has been speaking" not in client.requests[0]["config"].system_instruction
    r.set_caller_language("mixed")
    r.reply("kal ka slot chahiye")
    assert "speaking Hinglish" in client.requests[1]["config"].system_instruction


def test_prompt_forbids_romanized_hindi():
    assert "Never write Hindi in Latin letters" in brain.SYSTEM_PROMPT


# ------------------------------------------------------------------ B5.1 resilience
from google.genai import errors as genai_errors  # noqa: E402


class FailingClient(FakeClient):
    def __init__(self, error, script=()):
        super().__init__(script)
        self.error = error

    def generate_content_stream(self, model, contents, config):
        self.requests.append({"contents": list(contents)})
        raise self.error
        yield  # makes this a generator, like the real one

    def generate_content(self, model, contents, config):
        self.requests.append({"contents": list(contents)})
        raise self.error


def server_503():
    return genai_errors.ServerError(503, {"error": {"code": 503, "message": "high demand",
                                                    "status": "UNAVAILABLE"}})


def test_gemini_503_gives_apology_instead_of_crash():
    seen = []
    r = brain.Receptionist(client=FailingClient(server_503()), on_error=seen.append)
    assert list(r.reply_stream("hello")) == [brain.TECH_ISSUE_REPLY]
    assert r.reply("hello again").text == brain.TECH_ISSUE_REPLY
    assert len(r.errors) == 2 and "ServerError" in seen[0]
    assert r.history[-1] == {"role": "model", "text": brain.TECH_ISSUE_REPLY}


def test_timeout_is_also_survived():
    r = brain.Receptionist(client=FailingClient(TimeoutError("read timed out")))
    assert r.reply("hello").text == brain.TECH_ISSUE_REPLY


def test_bugs_in_our_code_are_not_hidden():
    r = brain.Receptionist(client=FailingClient(TypeError("our bug")))
    with pytest.raises(TypeError):
        r.reply("hello")


def test_missing_key_still_fails_loudly(monkeypatch):
    from voice import config
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    with pytest.raises(config.ConfigError):
        brain.Receptionist().reply("hello")


# ------------------------------------------------------------------ Finale: confirmations
class RecordingToolbox:
    """Fake toolbox: records every REAL execution."""

    def __init__(self):
        self.executed = []

    def declarations(self):
        return [types.Tool(function_declarations=[types.FunctionDeclaration(
            name=n, description=n, parameters_json_schema={"type": "object", "properties": {}})
            for n in ("read_thing", "approve_thing", "slow_search")])]

    def call(self, name, args):
        self.executed.append((name, args))
        return {"ok": True, "name": name}


def confirm_brain(script, **kw):
    box = RecordingToolbox()
    client = FakeClient(script)
    r = brain.Receptionist(client=client, toolbox=box, system_prompt="You are a test bot.",
                           confirm_tools={"approve_thing"}, **kw)
    return r, box, client


def test_write_tool_waits_for_yes_and_runs_only_then():
    r, box, client = confirm_brain([
        call_response("approve_thing", id=7),
        text_response("Should I approve it? Say yes."),
        text_response("Done, approved."),
    ])
    assert r.reply("approve it").text == "Should I approve it? Say yes."
    assert box.executed == []                                   # NOT run yet
    parked = client.requests[1]["contents"][-1].parts[0].function_response.response
    assert parked["status"] == "waiting_for_confirmation"

    assert r.reply("haan").text == "Done, approved."
    assert box.executed == [("approve_thing", {"id": 7})]       # run by CODE after yes
    assert "the user confirmed" in r.history[-2]["text"] and r.pending is None


@pytest.mark.parametrize("answer", ["nahi", "wait", "what was the salary?"])
def test_anything_but_yes_cancels(answer):
    r, box, _ = confirm_brain([call_response("approve_thing"), text_response("Confirm?"),
                               text_response("Okay, I won't.")])
    r.reply("approve it")
    r.reply(answer)
    assert box.executed == [] and r.pending is None
    assert "did NOT confirm" in r.history[-2]["text"]


def test_read_tools_run_immediately():
    r, box, _ = confirm_brain([call_response("read_thing"), text_response("Here it is.")])
    r.reply("read it")
    assert box.executed == [("read_thing", {})] and r.pending is None


def test_only_one_pending_action_at_a_time():
    both = types.GenerateContentResponse(candidates=[types.Candidate(content=types.Content(
        role="model", parts=[types.Part.from_function_call(name="approve_thing", args={"id": 1}),
                             types.Part.from_function_call(name="approve_thing", args={"id": 2})]))])
    r, box, client = confirm_brain([both, text_response("Confirm the first one?")])
    r.reply("approve both")
    responses = [p.function_response.response for p in client.requests[1]["contents"][-1].parts]
    assert responses[0]["status"] == "waiting_for_confirmation"
    assert "already waiting" in responses[1]["error"]
    assert r.pending == {"name": "approve_thing", "args": {"id": 1}}


def test_no_filler_before_a_confirmation_question():
    r, _, _ = confirm_brain([call_response("approve_thing"), text_response("Say yes to confirm.")])
    assert brain.FILLER.strip() not in r.reply("approve it").text


def test_slow_tool_gets_its_own_filler():
    r, _, _ = confirm_brain([[call_response("slow_search")], [text_response("Found one.")]],
                            tool_fillers={"slow_search": "This takes a minute. "})
    assert list(r.reply_stream("search")) == ["This takes a minute. ", "Found one."]


def test_persona_options():
    client = FakeClient([text_response("Hi"), text_response("Hello")])
    r = brain.Receptionist(client=client, system_prompt="Custom persona.", greeting="Hello Yash!",
                           max_output_tokens=600)
    assert r.greeting() == "Hello Yash!"
    r.reply("hi")
    cfg = client.requests[0]["config"]
    assert cfg.system_instruction == "Custom persona." and cfg.max_output_tokens == 600
    r.set_caller_language("hi")
    r.reply("नमस्ते")
    assert "speaking Hindi" in client.requests[1]["config"].system_instruction
