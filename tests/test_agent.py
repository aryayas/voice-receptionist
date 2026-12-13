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
        self.languages = []

    def transcribe(self, audio, language=None):
        self.languages.append(language)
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


# ------------------------------------------------------------ streaming (B3)
class FakeStreamingBrain(FakeBrain):
    def reply_stream(self, text):
        self.received.append(text)
        yield "Sure. "
        yield "Noted."


class FakeStreamingMouth(FakeMouth):
    def say_stream(self, chunks):
        text = "".join(chunks)
        self.said.append(text)
        return {"first_token": 0.4, "first_audio": 0.9, "llm_done": 1.2, "total": 3.0,
                "sentences": 2, "text": text}


def test_streaming_turn_uses_first_audio_for_latency():
    a = agent.VoiceAgent(FakeEars(["book a cleaning"]), FakeStreamingBrain(),
                         FakeStreamingMouth(), log=lambda *_: None)
    turn = a.run_turn()
    assert turn.streamed
    assert turn.reply_text == "Sure. Noted."
    assert turn.timings["llm"] == 0.4                     # time to first token
    assert turn.response_latency == pytest.approx(1.4)    # stt 0.5 + first_audio 0.9


def test_no_stream_flag_uses_old_path():
    a = agent.VoiceAgent(FakeEars(["hi"]), FakeStreamingBrain(), FakeStreamingMouth(),
                         log=lambda *_: None, stream=False)
    assert not a.run_turn().streamed


def test_falls_back_when_mouth_cannot_stream():
    a = agent.VoiceAgent(FakeEars(["hi"]), FakeStreamingBrain(), FakeMouth(), log=lambda *_: None)
    assert not a.can_stream


def test_print_output_streams_text():
    written = []
    result = agent.PrintOutput(write=written.append).say_stream(iter(["Hel", "lo"]))
    assert "".join(written) == "  Priya: Hello\n"
    assert result["text"] == "Hello"
    assert result["first_audio"] == result["first_token"]


def test_speaker_output_streams_with_one_voice():
    edge = FakeTTS("edge")
    result = agent.SpeakerOutput(edge, play=False, log=lambda *_: None).say_stream(
        iter(["नमस्ते, आपका स्वागत है। ", "Your appointment is noted."]))
    assert edge.voices == ["hi-female", "hi-female"]
    assert result["sentences"] == 2


# ------------------------------------------------------------ barge-in (B3.2)
class InterruptingMouth(FakeStreamingMouth):
    def say_stream(self, chunks):
        result = super().say_stream(chunks)
        result["interrupted"] = True
        result["barge_in_audio"] = np.ones(1600, np.float32)
        return result


class MarkingBrain(FakeStreamingBrain):
    def __init__(self):
        super().__init__()
        self.marked = 0

    def mark_interrupted(self):
        self.marked += 1


def test_barge_in_audio_becomes_next_turn():
    ears = agent.MicInput(FakeSTT("haan haan, bas time bataiye"),
                          record_fn=lambda: (_ for _ in ()).throw(AssertionError("should not record")))
    ears.use_audio(np.ones(1600, np.float32))  # first turn: pretend this was spoken
    brain_ = MarkingBrain()
    a = agent.VoiceAgent(ears, brain_, InterruptingMouth(), log=lambda *_: None)

    turn = a.run_turn()
    assert turn.interrupted
    assert brain_.marked == 1
    assert "barge_in_audio" not in turn.timings
    # The interruption was handed to the ears: the next hear() uses it without recording
    assert ears.hear().text == "haan haan, bas time bataiye"


def test_speaker_output_with_monitor_returns_caller_audio():
    class FakeMonitor:
        def __init__(self, on_interrupt):
            self.on_interrupt = on_interrupt

        def start(self):
            return self

        def finish(self):
            return np.ones(800, np.float32)

    def interrupting_play(audio, sample_rate, stop_event):
        stop_event.set()  # the caller talks over the first sentence

    mouth = agent.SpeakerOutput(FakeTTS("edge"), log=lambda *_: None,
                                barge_in_factory=FakeMonitor, play_fn=interrupting_play)
    result = mouth.say_stream(iter(["This will be interrupted soon. ", "Never said."]))
    assert result["interrupted"] is True
    assert len(result["barge_in_audio"]) == 800



# ------------------------------------------------------------ language tracking (B5)
class LanguageAwareBrain(FakeBrain):
    def __init__(self):
        super().__init__()
        self.languages = []

    def set_caller_language(self, language):
        self.languages.append(language)


def test_agent_tracks_language_and_informs_ears_and_brain():
    stt = FakeSTT("kal shaam 5 baje ka slot chahiye")
    ears = agent.MicInput(stt, record_fn=lambda: np.ones(1600, np.float32))
    brain_ = LanguageAwareBrain()
    a = agent.VoiceAgent(ears, brain_, FakeMouth(), log=lambda *_: None)

    turn = a.run_turn()
    assert turn.language == "mixed"         # Romanized Hindi + "slot" = Hinglish
    assert brain_.languages == ["mixed"]
    assert stt.languages == [None]          # first turn: Whisper auto-detects
    assert ears.language == "hi"            # Hinglish -> force Whisper to Hindi

    stt.name = "whisper"
    a.run_turn()
    assert stt.languages[-1] == "hi"


def test_gemini_stt_never_gets_a_forced_language():
    stt = FakeSTT("hello")
    stt.name = "gemini"
    ears = agent.MicInput(stt, record_fn=lambda: np.ones(1600, np.float32))
    ears.set_language("hi")
    ears.hear()
    assert stt.languages == [None]


def test_assistant_name_is_configurable():
    logs, written = [], []
    a = agent.VoiceAgent(FakeEars(["hi"]), FakeBrain(), FakeMouth(), log=logs.append, name="Disha")
    a.greet()
    a.run_turn()
    assert logs[0].startswith("  Disha:") and any(l.startswith("  Disha: echo") for l in logs)
    agent.PrintOutput(write=written.append, name="Disha").say_stream(iter(["ok"]))
    assert written[0] == "  Disha: "
