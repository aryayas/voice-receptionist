"""Tests for the voice loop with fake ears, brain and mouth."""

from types import SimpleNamespace

import numpy as np
import pytest

from voice import agent
from voice.brain import Reply
from voice.stt import EmptyAudioError, Transcript


class FakeEars:
    def __init__(self, texts):
        self.texts = list(texts)

    def warm_up(self):
        pass

    def hear(self):
        text = self.texts.pop(0)
        return agent.Heard(text, {"listen": 1.0, "stt": 0.5}) if text else None


class FakeBrain:
    def __init__(self):
        self.received = []

    def greeting(self):
        return "Hello from Priya"

    def reply(self, text):
        self.received.append(text)
        return Reply(text=f"echo: {text}", seconds_taken=0.7)


class FakeMouth:
    def __init__(self):
        self.said = []

    def say(self, text):
        self.said.append(text)
        return {"tts": 0.3, "playback": 2.0}


def make_agent(texts):
    return agent.VoiceAgent(FakeEars(texts), FakeBrain(), FakeMouth(), log=lambda *_: None)


# ------------------------------------------------------------ the loop
def test_greet_speaks_greeting():
    a = make_agent([])
    assert a.greet() == "Hello from Priya"
    assert a.mouth.said == ["Hello from Priya"]


def test_normal_turn_records_timings_and_latency():
    a = make_agent(["I need a check-up"])
    turn = a.run_turn()
    assert turn.reply_text == "echo: I need a check-up"
    assert turn.timings == {"listen": 1.0, "stt": 0.5, "llm": 0.7, "tts": 0.3, "playback": 2.0}
    assert turn.response_latency == pytest.approx(1.5)  # stt + llm + tts, not listen/playback
    assert not turn.ended


def test_goodbye_ends_without_calling_brain():
    a = make_agent(["ok thanks, bye"])
    turn = a.run_turn()
    assert turn.ended
    assert a.brain.received == []
    assert a.mouth.said == [agent.GOODBYE]


def test_nothing_heard_returns_none():
    a = make_agent([""])
    assert a.run_turn() is None
    assert a.turns == []


# ------------------------------------------------------------ helpers
@pytest.mark.parametrize("text, expected", [
    ("bye", True), ("Okay, goodbye!", True), ("अलविदा", True), ("Band karo please", True),
    ("I want to book", False), ("maybe tomorrow", False), ("", False), (None, False),
])
def test_wants_to_end(text, expected):
    assert agent.wants_to_end(text) is expected


@pytest.mark.parametrize("text, voice", [
    ("नमस्ते, कैसे हैं?", "hi-female"),
    ("आपका appointment confirm है", "hi-female"),
    ("Your appointment is noted.", "en-female"),
])
def test_pick_edge_voice(text, voice):
    assert agent.pick_edge_voice(text) == voice


# ------------------------------------------------------------ inputs
class FakeSTT:
    name = "fake"

    def __init__(self, text="hello", error=None):
        self.text, self.error = text, error

    def transcribe(self, audio):
        if self.error:
            raise self.error
        return Transcript(self.text, "en", "fake", 0.4, 1.0)


def test_mic_input_timeout_returns_none():
    ears = agent.MicInput(FakeSTT(), record_fn=lambda: np.zeros(0, np.float32))
    assert ears.hear() is None


def test_mic_input_transcribes():
    ears = agent.MicInput(FakeSTT("kal aana hai"), record_fn=lambda: np.ones(1600, np.float32))
    heard = ears.hear()
    assert heard.text == "kal aana hai"
    assert heard.timings["stt"] == 0.4


def test_mic_input_silent_audio_returns_none():
    ears = agent.MicInput(FakeSTT(error=EmptyAudioError("silent")),
                          record_fn=lambda: np.ones(1600, np.float32))
    assert ears.hear() is None


def test_keyboard_input():
    assert agent.KeyboardInput(input_fn=lambda _: "  hi  ").hear().text == "hi"
    assert agent.KeyboardInput(input_fn=lambda _: "   ").hear() is None


# ------------------------------------------------------------ outputs
class FakeTTS:
    def __init__(self, name):
        self.name = name
        self.voices = []

    def synthesize(self, text, voice=None):
        self.voices.append(voice)
        return SimpleNamespace(audio=np.zeros(10, np.float32), sample_rate=24000, seconds_taken=0.2)


def test_speaker_output_picks_voice_for_edge_only():
    edge = FakeTTS("edge")
    agent.SpeakerOutput(edge, play=False).say("नमस्ते")
    gemini = FakeTTS("gemini")
    timings = agent.SpeakerOutput(gemini, play=False).say("नमस्ते")
    assert edge.voices == ["hi-female"]
    assert gemini.voices == [None]
    assert timings["tts"] == 0.2


def test_print_output():
    assert agent.PrintOutput().say("hi") == {"tts": 0.0, "playback": 0.0}
