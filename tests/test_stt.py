"""Tests for voice.stt using FAKE models, so they run with no internet,
no model download and no API key. Real engines are tested by stt_demo.py."""

from types import SimpleNamespace

import numpy as np
import pytest

from voice import stt


def speech_like(seconds=1.0, rate=16000):
    t = np.linspace(0, seconds, int(seconds * rate), endpoint=False)
    return (0.3 * np.sin(2 * np.pi * 220 * t)).astype(np.float32)


SILENCE = np.zeros(16000, dtype=np.float32)


# ---------------------------------------------------------------- fakes
class FakeWhisperModel:
    def __init__(self, texts=(" Namaste, ", " mera naam Yash hai. ")):
        self.calls = []
        self.texts = texts

    def transcribe(self, audio, **kwargs):
        self.calls.append(kwargs)
        segments = (SimpleNamespace(text=t) for t in self.texts)
        return segments, SimpleNamespace(language="hi")


class FakeGeminiClient:
    def __init__(self, reply_text):
        self.reply_text = reply_text
        self.last_request = None
        self.models = self

    def generate_content(self, model, contents, config):
        self.last_request = {"model": model, "contents": contents, "config": config}
        return SimpleNamespace(text=self.reply_text)


# ---------------------------------------------------------------- Whisper
def test_whisper_joins_segments_and_reports_language():
    model = FakeWhisperModel()
    t = stt.WhisperSTT(model_size="small", model=model).transcribe(speech_like())
    assert t.text == "Namaste, mera naam Yash hai."
    assert t.language == "hi"
    assert t.engine == "whisper-small"
    assert t.audio_seconds == pytest.approx(1.0)


def test_whisper_passes_language_and_vad():
    model = FakeWhisperModel()
    stt.WhisperSTT(model=model).transcribe(speech_like(), language="en")
    assert model.calls[0]["language"] == "en"
    assert model.calls[0]["vad_filter"] is True


def test_whisper_rejects_silence():
    with pytest.raises(stt.EmptyAudioError):
        stt.WhisperSTT(model=FakeWhisperModel()).transcribe(SILENCE)


# ---------------------------------------------------------------- Gemini
def test_gemini_parses_json_reply():
    client = FakeGeminiClient('{"language": "mixed", "text": " Kal 5 baje appointment chahiye "}')
    t = stt.GeminiSTT(model="test-model", client=client).transcribe(speech_like())
    assert t.text == "Kal 5 baje appointment chahiye"
    assert t.language == "mixed"
    assert t.engine == "gemini-test-model"


def test_gemini_sends_wav_audio_and_json_config():
    client = FakeGeminiClient('{"language": "en", "text": "hello"}')
    stt.GeminiSTT(client=client).transcribe(speech_like(), language="en")
    audio_part, prompt = client.last_request["contents"]
    assert audio_part.inline_data.mime_type == "audio/wav"
    assert audio_part.inline_data.data[:4] == b"RIFF"
    assert "Do NOT translate" in prompt and "'en'" in prompt
    assert client.last_request["config"].response_mime_type == "application/json"


def test_gemini_rejects_silence_without_calling_api():
    client = FakeGeminiClient("should not be used")
    with pytest.raises(stt.EmptyAudioError):
        stt.GeminiSTT(client=client).transcribe(SILENCE)
    assert client.last_request is None


@pytest.mark.parametrize("raw, expected", [
    ('{"language": "hi", "text": "नमस्ते"}', "नमस्ते"),
    ('```json\n{"language": "en", "text": "hi"}\n```', "hi"),
    ('{"text": "no language field"}', "no language field"),
])
def test_parse_gemini_json_valid(raw, expected):
    assert stt.parse_gemini_json(raw)["text"] == expected


@pytest.mark.parametrize("raw", [None, "", "not json", '{"language": "en"}'])
def test_parse_gemini_json_invalid(raw):
    with pytest.raises(ValueError):
        stt.parse_gemini_json(raw)


# ---------------------------------------------------------------- misc
def test_get_engine_known_and_unknown():
    assert isinstance(stt.get_engine("whisper"), stt.WhisperSTT)
    assert isinstance(stt.get_engine("gemini"), stt.GeminiSTT)
    with pytest.raises(ValueError, match="Unknown engine"):
        stt.get_engine("alexa")


def test_speed_factor():
    t = stt.Transcript("x", "en", "e", seconds_taken=0.5, audio_seconds=2.0)
    assert t.speed_factor == pytest.approx(4.0)
    assert stt.Transcript("x", "en", "e", 0.0, 2.0).speed_factor == 0.0



# ---------------------------------------------------------------- B5 code-switching
def test_whisper_gets_vocab_prompt_and_normalizes():
    model = FakeWhisperModel(texts=[" मुझे अपॉइंटमेंट चाहिए "])
    t = stt.WhisperSTT(model=model).transcribe(speech_like(), language="hi")
    assert "appointment" in model.calls[0]["initial_prompt"]
    assert t.raw_text == "मुझे अपॉइंटमेंट चाहिए"
    assert t.text == "मुझे appointment चाहिए"


def test_whisper_plain_mode_for_comparison():
    model = FakeWhisperModel(texts=[" अपॉइंटमेंट "])
    t = stt.WhisperSTT(model=model, initial_prompt=None, normalize=False).transcribe(speech_like())
    assert model.calls[0]["initial_prompt"] is None
    assert t.text == "अपॉइंटमेंट"


def test_gemini_prompt_has_style_example_and_output_is_normalized():
    client = FakeGeminiClient('{"language": "mixed", "text": "रूट कैनाल का टाइम"}')
    t = stt.GeminiSTT(client=client).transcribe(speech_like())
    _, prompt = client.last_request["contents"]
    assert "Example of the style" in prompt and "Latin script" in prompt
    assert t.text == "root canal का time"
    assert t.raw_text == "रूट कैनाल का टाइम"
