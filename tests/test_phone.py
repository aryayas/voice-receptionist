"""Tests for PhoneLine: the bridge between a call's WebSocket and the agent."""

import json
import threading
import time

import numpy as np

from voice import phone, telephony


def tone_mulaw(seconds, amp, rate=8000, freq=300):
    t = np.arange(int(seconds * rate)) / rate
    return telephony.mulaw_encode((amp * np.sin(2 * np.pi * freq * t)).astype(np.float32))


def make_line(is_web=False, auto_mark=True):
    """A line whose 'Twilio' instantly confirms every mark (audio 'played')."""
    sent = []
    line = None

    def send(text):
        sent.append(text)
        if auto_mark and text and '"mark"' in text:
            name = json.loads(text)["mark"]["name"]
            threading.Timer(0.01, lambda: line.receive_mark(name)).start()

    ended = []
    line = phone.PhoneLine(send, "MZtest", end_call=lambda: ended.append(True), is_web=is_web)
    return line, sent, ended


def feed(line, data):
    for frame in telephony.frames(data):
        line.receive_audio(frame)


# ------------------------------------------------------------ inbound audio
def test_read_samples_joins_and_keeps_leftovers():
    line, _, _ = make_line()
    feed(line, tone_mulaw(0.1, 0.3))          # 5 frames x 320 samples at 16 kHz
    a = line.read_samples(1000)
    b = line.read_samples(600)
    assert len(a) == 1000 and len(b) == 600


def test_read_returns_silence_after_hang_up():
    line, _, _ = make_line()
    line.hang_up()
    assert np.all(line.read_samples(500) == 0)


def test_record_until_silence_on_a_phone_line():
    line, _, _ = make_line()
    feed(line, tone_mulaw(0.5, 0.001))        # quiet line noise (calibration)
    feed(line, tone_mulaw(1.0, 0.4))          # the caller speaks
    feed(line, tone_mulaw(1.0, 0.001))        # and stops
    audio = line.record_until_silence()
    assert 0.9 < len(audio) / 16000 < 2.0
    assert line.threshold is not None


def test_record_gives_up_when_caller_hangs_up():
    line, _, _ = make_line()
    feed(line, tone_mulaw(0.5, 0.001))
    threading.Timer(0.2, line.hang_up).start()
    assert len(line.record_until_silence()) == 0


# ------------------------------------------------------------ outbound audio
def test_play_sends_media_then_mark_and_waits_for_it():
    line, sent, _ = make_line()
    interrupted = line.play(np.zeros(4800, np.float32), sample_rate=24000)  # 0.2 s
    kinds = [json.loads(m)["event"] for m in sent]
    assert interrupted is False
    assert kinds.count("media") == 10 and kinds[-1] == "mark"   # 0.2 s = 10 x 20 ms
    assert all(json.loads(m)["streamSid"] == "MZtest" for m in sent)


def test_play_stops_and_clears_on_barge_in():
    line, sent, _ = make_line(auto_mark=False)  # audio never finishes on its own
    stop = threading.Event()
    threading.Timer(0.1, stop.set).start()
    start = time.monotonic()
    assert line.play(np.zeros(48000, np.float32), sample_rate=24000, stop_event=stop) is True
    assert time.monotonic() - start < 1.0
    assert json.loads(sent[-1])["event"] == "clear"


def test_play_after_hang_up_sends_nothing():
    line, sent, _ = make_line()
    line.hang_up()
    assert line.play(np.zeros(100, np.float32), 24000) is True and sent == []


def test_hang_up_releases_a_waiting_play():
    line, _, _ = make_line(auto_mark=False)
    threading.Timer(0.1, line.hang_up).start()
    assert line.play(np.zeros(24000, np.float32), 24000) is True


# ------------------------------------------------------------ barge-in on the phone
def test_barge_in_monitor_hears_the_caller_on_the_line():
    line, _, _ = make_line()
    line.threshold = 0.01
    interrupted = threading.Event()
    monitor = line.barge_in_factory(factor=2.0)(interrupted.set).start()
    feed(line, tone_mulaw(0.8, 0.4))          # caller talks over Priya
    feed(line, tone_mulaw(1.0, 0.0005))
    assert interrupted.wait(2)
    audio = monitor.finish()
    assert audio is not None and len(audio) > 8000


# ------------------------------------------------------------ helpers
def test_locked_stt_passes_through():
    class Fake:
        name = "whisper"
        model = "M"

        def transcribe(self, audio, language=None):
            return ("ok", language)

    locked = phone.LockedSTT(Fake())
    assert locked.name == "whisper" and locked.model == "M"
    assert locked.transcribe(None, language="hi") == ("ok", "hi")


def test_call_logger_sends_transcript_only_to_browser():
    web, web_sent, _ = make_line(is_web=True)
    tw, tw_sent, _ = make_line(is_web=False)
    lines = []
    for line in (web, tw):
        log = phone.call_logger(line, "x", log=lines.append)
        log("  Caller: kal ka slot")
        log("  [tool] check_availability(...) -> 3 times")
    assert [json.loads(m)["event"] for m in web_sent] == ["transcript", "tool"]
    assert json.loads(web_sent[0]) == {"event": "transcript", "role": "caller", "text": "kal ka slot"}
    assert tw_sent == []                       # Twilio would reject unknown messages
    assert len(lines) == 4


# ------------------------------------------------------------ run_call
class FakeMouth:
    def __init__(self):
        self.said = []

    def say(self, text):
        self.said.append(text)
        return {}


class FakeAgent:
    def __init__(self, turns):
        self.script = list(turns)
        self.turns = []
        self.mouth = FakeMouth()

    def greet(self):
        self.mouth.say("hello")

    def run_turn(self):
        item = self.script.pop(0)
        if isinstance(item, Exception):
            raise item
        if item is None:
            return None
        self.turns.append(item)
        return item


def make_turn(ended=False):
    from voice.agent import Turn
    return Turn("hi", "hello", {"stt": 0.1, "first_audio": 0.5}, ended=ended)


def test_run_call_ends_after_goodbye_and_hangs_up():
    line, _, ended = make_line()
    agent = FakeAgent([make_turn(), make_turn(ended=True)])
    phone.run_call(agent, line, log=lambda m: None)
    assert len(agent.turns) == 2 and ended == [True]


def test_run_call_gives_up_on_silent_caller():
    line, _, ended = make_line()
    agent = FakeAgent([None, None, None])
    phone.run_call(agent, line, log=lambda m: None)
    assert "line पर कोई नहीं" in agent.mouth.said[-1] and ended == [True]


def test_run_call_survives_a_crash():
    line, _, ended = make_line()
    logs = []
    phone.run_call(FakeAgent([ValueError("boom")]), line, log=logs.append)
    assert any("call crashed: ValueError" in m for m in logs) and ended == [True]


def test_run_call_does_not_end_an_already_hung_up_call():
    line, _, ended = make_line()
    line.hang_up()
    phone.run_call(FakeAgent([]), line, log=lambda m: None)
    assert ended == []


def test_call_logger_uses_the_assistant_name():
    web, sent, _ = make_line(is_web=True)
    log = phone.call_logger(web, "x", log=lambda m: None, assistant="Disha")
    log("  Disha: नमस्ते Yash")
    assert json.loads(sent[0]) == {"event": "transcript", "role": "priya", "text": "नमस्ते Yash"}
