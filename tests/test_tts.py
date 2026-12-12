"""Tests for voice.tts using FAKE engines: no internet, no API key needed."""

import base64
import io
from types import SimpleNamespace

import numpy as np
import pytest
import soundfile as sf

from voice import tts


def tone_bytes(fmt: str, seconds=1.0, rate=24000) -> bytes:
    t = np.linspace(0, seconds, int(seconds * rate), endpoint=False)
    buf = io.BytesIO()
    sf.write(buf, (0.3 * np.sin(2 * np.pi * 300 * t)).astype(np.float32), rate, format=fmt)
    return buf.getvalue()


# ----------------------------------------------------------------- fakes
class FakeCommunicate:
    """Mimics edge_tts.Communicate: yields audio chunks plus a timing chunk."""
    last = None

    def __init__(self, text, voice, rate="+0%"):
        self.text, self.voice, self.rate = text, voice, rate
        FakeCommunicate.last = self

    def stream_sync(self):
        mp3 = tone_bytes("MP3")
        half = len(mp3) // 2
        yield {"type": "audio", "data": mp3[:half]}
        yield {"type": "SentenceBoundary", "offset": 0, "text": self.text}
        yield {"type": "audio", "data": mp3[half:]}


class FakeGeminiClient:
    def __init__(self, data):
        self.data = data
        self.last_request = None
        self.interactions = self

    def create(self, api_version=None, **body):
        self.api_version = api_version
        self.last_request = body
        return SimpleNamespace(output_audio=SimpleNamespace(data=self.data))


# ----------------------------------------------------------------- Edge
def test_edge_joins_chunks_and_decodes_mp3():
    speech = tts.EdgeTTS(communicate_cls=FakeCommunicate).synthesize("नमस्ते", voice="hi-female")
    assert speech.sample_rate == 24000
    assert speech.duration == pytest.approx(1.0, abs=0.1)
    assert speech.voice == "hi-IN-SwaraNeural"
    assert FakeCommunicate.last.text == "नमस्ते"


def test_edge_voice_aliases_and_full_names():
    assert tts.EdgeTTS.resolve_voice("en-male") == "en-IN-PrabhatNeural"
    assert tts.EdgeTTS.resolve_voice("en-GB-SoniaNeural") == "en-GB-SoniaNeural"


def test_edge_passes_rate():
    tts.EdgeTTS(communicate_cls=FakeCommunicate).synthesize("hi", rate="-10%")
    assert FakeCommunicate.last.rate == "-10%"


# ----------------------------------------------------------------- Gemini
def test_gemini_decodes_base64_wav():
    client = FakeGeminiClient(base64.b64encode(tone_bytes("WAV")).decode())
    speech = tts.GeminiTTS(model="tts-test", client=client).synthesize("Hello", voice="Puck")
    assert speech.sample_rate == 24000
    assert speech.duration == pytest.approx(1.0, abs=0.01)
    assert speech.engine == "gemini-tts-test" and speech.voice == "Puck"


def test_gemini_request_keeps_style_out_of_spoken_text():
    client = FakeGeminiClient(base64.b64encode(tone_bytes("WAV")).decode())
    tts.GeminiTTS(client=client).synthesize("Your slot is booked.", style="calm")
    content = client.last_request["input"][0]["content"][0]
    assert content["text"] == "Your slot is booked."   # spoken exactly
    assert content["annotations"][0] == {"type": "speech_metadata", "style": "calm"}
    assert client.last_request["response_format"] == {"type": "audio"}


def test_gemini_uses_default_style_and_voice():
    client = FakeGeminiClient(base64.b64encode(tone_bytes("WAV")).decode())
    tts.GeminiTTS(voice="Kore", client=client).synthesize("Hi")
    req = client.last_request
    assert req["generation_config"]["speech_config"] == [{"voice": "Kore"}]
    assert req["input"][0]["content"][0]["annotations"][0]["style"] == tts.DEFAULT_STYLE


def test_gemini_calls_v1beta():
    client = FakeGeminiClient(base64.b64encode(tone_bytes("WAV")).decode())
    tts.GeminiTTS(client=client).synthesize("Hi")
    assert client.api_version == "v1beta"


def test_gemini_no_audio_raises():
    with pytest.raises(ValueError, match="no audio"):
        tts.GeminiTTS(client=FakeGeminiClient(None)).synthesize("Hi")


# ----------------------------------------------------------------- shared
@pytest.mark.parametrize("bad", ["", "   ", None, "x" * (tts.MAX_CHARS + 1)])
def test_bad_text_rejected_before_any_call(bad):
    client = FakeGeminiClient("unused")
    with pytest.raises(ValueError):
        tts.GeminiTTS(client=client).synthesize(bad)
    assert client.last_request is None


def test_decode_empty_bytes_raises():
    with pytest.raises(ValueError):
        tts.decode_audio_bytes(b"")


def test_speech_save_keeps_sample_rate(tmp_path):
    speech = tts.Speech(np.zeros(24000, np.float32), 24000, "e", "v", 0.5)
    path = speech.save(tmp_path / "out.wav")
    assert sf.info(path).samplerate == 24000
    assert speech.speed_factor == pytest.approx(2.0)


def test_get_engine():
    assert isinstance(tts.get_engine("edge"), tts.EdgeTTS)
    assert isinstance(tts.get_engine("gemini"), tts.GeminiTTS)
    with pytest.raises(ValueError):
        tts.get_engine("siri")
