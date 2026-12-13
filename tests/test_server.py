"""Tests for the phone server, ending with a COMPLETE simulated Twilio call.

Only the AI models are fake. The server, WebSocket protocol, PhoneLine,
VoiceAgent, streaming pipeline and endpointing are all the real code.
"""

import base64
import json
import re
import threading
from types import SimpleNamespace

import numpy as np
import pytest
from fastapi.testclient import TestClient
from google.genai import types

from voice import server, telephony
from voice.agent import MicInput, SpeakerOutput, VoiceAgent
from voice.brain import GREETING, Receptionist
from voice.phone import run_call
from voice.stt import Transcript


def start_msg(sid, **params):
    return json.dumps({"event": "start", "streamSid": sid, "start": {
        "streamSid": sid, "callSid": "CA" + sid, "customParameters": params,
        "mediaFormat": {"encoding": "audio/x-mulaw", "sampleRate": 8000, "channels": 1}}})


def media_msgs(data):
    return [json.dumps({"event": "media", "media": {"track": "inbound",
                        "payload": base64.b64encode(f).decode()}}) for f in telephony.frames(data)]


def tone_mulaw(seconds, amp):
    t = np.arange(int(seconds * 8000)) / 8000
    return telephony.mulaw_encode((amp * np.sin(2 * np.pi * 300 * t)).astype(np.float32))


def make_client(run=lambda line: None, **settings):
    calls = []

    def recording_run(line):
        calls.append(line)
        run(line)

    defaults = dict(pin="1234", twilio_auth_token="", public_url="", max_calls=2)
    defaults.update(settings)
    app = server.create_app(recording_run, server.Settings(**defaults), log=lambda m: None)
    return TestClient(app), calls


def get_token(client):
    xml = client.post("/twilio/voice", data={"From": "+919829012345"}).text
    return re.search(r'name="token" value="([^"]+)"', xml).group(1)


# ------------------------------------------------------------ HTTP endpoints
def test_health_and_dialer_page():
    client, _ = make_client()
    assert client.get("/health").json()["pin_required"] is True
    page = client.get("/")
    assert page.status_code == 200 and "Call Priya" in page.text


def test_twiml_points_twilio_at_our_websocket():
    client, _ = make_client()
    r = client.post("/twilio/voice", data={"From": "+919829012345"},
                    headers={"x-forwarded-host": "abc.trycloudflare.com", "x-forwarded-proto": "https"})
    assert r.headers["content-type"].startswith("application/xml")
    assert '<Stream url="wss://abc.trycloudflare.com/media">' in r.text
    assert 'name="token"' in r.text and 'value="+919829012345"' in r.text


def test_twilio_signature_is_checked():
    client, _ = make_client(twilio_auth_token="secret")
    form = {"CallSid": "CA1", "From": "+919829012345"}
    url = "http://testserver/twilio/voice"
    good = server.twilio_signature("secret", url, form)
    assert client.post("/twilio/voice", data=form, headers={"x-twilio-signature": good}).status_code == 200
    assert client.post("/twilio/voice", data=form, headers={"x-twilio-signature": "fake"}).status_code == 403
    assert client.post("/twilio/voice", data=form).status_code == 403


def test_signature_algorithm_matches_twilio_docs_shape():
    sig = server.twilio_signature("token", "https://x.com/voice", {"b": "2", "a": "1"})
    same = server.twilio_signature("token", "https://x.com/voice", {"a": "1", "b": "2"})
    assert sig == same and len(base64.b64decode(sig)) == 20  # SHA-1 digest, order-independent


def test_tokens_are_single_use_and_expire():
    tokens = server.CallTokens(ttl=60)
    t = tokens.issue()
    assert tokens.redeem(t) is True and tokens.redeem(t) is False
    old = server.CallTokens(ttl=-1)
    assert old.redeem(old.issue()) is False
    assert tokens.redeem("") is False


# ------------------------------------------------------------ WebSocket access control
def test_browser_call_needs_the_right_pin():
    client, calls = make_client()
    with client.websocket_connect("/media") as ws:
        ws.send_text(start_msg("web-bad", pin="0000"))
        assert json.loads(ws.receive_text()) == {"event": "error", "message": "Wrong PIN"}
    assert calls == []


def test_phone_call_needs_a_real_token():
    client, calls = make_client()
    with client.websocket_connect("/media") as ws:
        ws.send_text(start_msg("MZfake", token="made-up"))
    assert calls == []


def test_valid_calls_start_the_agent():
    client, calls = make_client()
    with client.websocket_connect("/media") as ws:
        ws.send_text(start_msg("web-ok", pin="1234"))
        ws.send_text(json.dumps({"event": "stop"}))
    token = get_token(client)
    with client.websocket_connect("/media") as ws:
        ws.send_text(start_msg("MZreal", token=token))
        ws.send_text(json.dumps({"event": "stop"}))
    assert [c.stream_sid for c in calls] == ["web-ok", "MZreal"]
    assert calls[0].is_web and not calls[1].is_web
    assert all(c.hung_up.is_set() for c in calls)


def test_all_lines_busy():
    release = threading.Event()
    client, calls = make_client(run=lambda line: release.wait(5), max_calls=1)
    with client.websocket_connect("/media") as first:
        first.send_text(start_msg("web-1", pin="1234"))
        with client.websocket_connect("/media") as second:
            second.send_text(start_msg("web-2", pin="1234"))
            assert json.loads(second.receive_text())["message"] == "All lines busy"
        assert client.get("/health").json()["active_calls"] == 1
        release.set()
        first.send_text(json.dumps({"event": "stop"}))
    assert len(calls) == 1


# ------------------------------------------------------------ the full call
class ScriptedSTT:
    name = "fake"

    def __init__(self, lines):
        self.lines = list(lines)

    def transcribe(self, audio, language=None):
        return Transcript(self.lines.pop(0), "hi", "fake", 0.05, len(audio) / 16000)


class FakeTTS:
    name = "gemini"  # no Edge voice picking needed

    def synthesize(self, text, voice=None, **kw):
        return SimpleNamespace(audio=np.full(4800, 0.1, np.float32), sample_rate=24000,
                               seconds_taken=0.01)


class StreamingGemini:
    def __init__(self, replies):
        self.replies = list(replies)
        self.models = self

    def generate_content_stream(self, model, contents, config):
        for chunk in self.replies.pop(0):
            yield types.GenerateContentResponse(candidates=[types.Candidate(
                content=types.Content(role="model", parts=[types.Part.from_text(text=chunk)]))])


def test_complete_phone_call_end_to_end():
    stt = ScriptedSTT(["kal shaam cleaning ho sakti hai?", "theek hai, bye"])
    brain_client = StreamingGemini([["जी, कल शाम 5 बजे cleaning हो सकती है। ", "क्या मैं book करूँ?"]])
    finished = threading.Event()
    agents = []

    def run(line):
        brain = Receptionist(client=brain_client)
        agent = VoiceAgent(MicInput(stt, record_fn=line.record_until_silence), brain,
                           SpeakerOutput(FakeTTS(), play_fn=line.play, log=lambda m: None),
                           log=lambda m: None)
        agents.append(agent)
        run_call(agent, line, log=lambda m: None)
        finished.set()

    client, _ = make_client(run=run)
    token = get_token(client)
    received = []

    def listen_until_mark(ws):
        """Act like Twilio: collect Priya's audio, confirm the mark once 'played'."""
        while True:
            msg = json.loads(ws.receive_text())
            received.append(msg["event"])
            if msg["event"] == "mark":
                ws.send_text(json.dumps({"event": "mark", "mark": msg["mark"]}))
                return

    with client.websocket_connect("/media") as ws:
        ws.send_text(start_msg("MZcall", token=token))
        for m in media_msgs(tone_mulaw(0.6, 0.001)):     # line noise while Priya greets
            ws.send_text(m)
        listen_until_mark(ws)                             # 1. greeting

        for chunk in (tone_mulaw(1.0, 0.4), tone_mulaw(1.0, 0.001)):
            for m in media_msgs(chunk):                   # 2. caller asks a question
                ws.send_text(m)
        listen_until_mark(ws)                             # 3. Priya: sentence 1
        listen_until_mark(ws)                             #           sentence 2

        for chunk in (tone_mulaw(0.8, 0.4), tone_mulaw(1.0, 0.001)):
            for m in media_msgs(chunk):                   # 4. caller says bye
                ws.send_text(m)
        listen_until_mark(ws)                             # 5. goodbye
        assert finished.wait(5)

    agent = agents[0]
    assert agent.brain.history[0] == {"role": "model", "text": GREETING}
    assert agent.turns[0].user_text == "kal shaam cleaning ho sakti hai?"
    assert agent.turns[0].reply_text.startswith("जी, कल शाम 5 बजे cleaning")
    assert agent.turns[0].streamed and agent.turns[0].timings["sentences"] == 2
    assert agent.turns[1].ended
    assert received.count("mark") == 4 and received.count("media") >= 40


def test_dialer_page_branding():
    client, _ = make_client()
    page = client.get("/").text
    assert "Call Priya" in page and "Sharma Dental Clinic" in page and "{{" not in page
    app = server.create_app(lambda line: None, server.Settings(pin="1"), log=lambda m: None,
                            branding={"NAME": "Disha", "ORG": "JobHunt <Agent>", "TAGLINE": "Hi"})
    page = TestClient(app).get("/").text
    assert "Call Disha" in page and "JobHunt &lt;Agent&gt;" in page and "{{" not in page
