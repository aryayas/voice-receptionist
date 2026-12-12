"""Text-to-speech with two engines behind one interface.

    EdgeTTS    - Microsoft's free neural voices (Hindi + Indian English accents)
    GeminiTTS  - Google's Gemini TTS (expressive; style set by a text instruction)

Both have the same method:  .synthesize(text, voice=None) -> Speech
"""

import base64
import io
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import soundfile as sf

from voice import audio as audio_utils
from voice import config

MAX_CHARS = 3000  # keep requests small; a receptionist speaks in short turns


@dataclass
class Speech:
    audio: np.ndarray    # float32 samples
    sample_rate: int     # TTS engines usually output 24 kHz, not our 16 kHz
    engine: str
    voice: str
    seconds_taken: float

    @property
    def duration(self) -> float:
        return len(self.audio) / self.sample_rate

    @property
    def speed_factor(self) -> float:
        """Audio length / generation time. >1 = generated faster than it plays."""
        return self.duration / self.seconds_taken if self.seconds_taken else 0.0

    def save(self, path: Path) -> Path:
        return audio_utils.save_wav(self.audio, path, sample_rate=self.sample_rate)

    def play(self) -> None:
        audio_utils.play(self.audio, sample_rate=self.sample_rate)


def _check_text(text: str) -> str:
    text = (text or "").strip()
    if not text:
        raise ValueError("Nothing to say: text is empty.")
    if len(text) > MAX_CHARS:
        raise ValueError(f"Text too long ({len(text)} chars). Max is {MAX_CHARS}.")
    return text


def decode_audio_bytes(data: bytes) -> tuple[np.ndarray, int]:
    """Decode MP3/WAV bytes (in memory) into (float32 mono samples, sample_rate)."""
    if not data:
        raise ValueError("Engine returned no audio.")
    samples, rate = sf.read(io.BytesIO(data), dtype="float32", always_2d=False)
    return audio_utils.to_mono_float32(samples), rate


# ------------------------------------------------------------------------ Edge
EDGE_VOICES = {
    "hi-female": "hi-IN-SwaraNeural",
    "hi-male": "hi-IN-MadhurNeural",
    "en-female": "en-IN-NeerjaNeural",
    "en-male": "en-IN-PrabhatNeural",
}


class EdgeTTS:
    """Free Microsoft neural voices via edge-tts (needs internet, no API key)."""

    name = "edge"

    def __init__(self, voice: str = config.EDGE_TTS_VOICE, communicate_cls=None):
        self.default_voice = voice
        self._communicate_cls = communicate_cls  # tests pass a fake here

    @staticmethod
    def resolve_voice(voice: str) -> str:
        """Accept a short alias ('hi-female') or a full Edge voice name."""
        return EDGE_VOICES.get(voice, voice)

    def synthesize(self, text: str, voice: str | None = None, rate: str = "+0%",
                   style: str | None = None) -> Speech:
        # style is accepted so both engines share one signature; Edge ignores it
        if self._communicate_cls is None:
            import edge_tts
            self._communicate_cls = edge_tts.Communicate

        text = _check_text(text)
        voice_name = self.resolve_voice(voice or self.default_voice)

        start = time.perf_counter()
        communicate = self._communicate_cls(text, voice_name, rate=rate)
        mp3 = bytearray()
        for chunk in communicate.stream_sync():  # chunks arrive as they're generated
            if chunk["type"] == "audio":
                mp3.extend(chunk["data"])
            # other chunk types are word/sentence timings — not needed yet
        samples, sr = decode_audio_bytes(bytes(mp3))
        return Speech(samples, sr, self.name, voice_name, time.perf_counter() - start)


# ---------------------------------------------------------------------- Gemini
GEMINI_VOICES = ["Kore", "Puck", "Charon", "Aoede", "Leda", "Orus", "Zephyr", "Fenrir"]
DEFAULT_STYLE = "warm, polite and professional receptionist with a natural Indian accent"


class GeminiTTS:
    """Gemini TTS via the Interactions API. Returns 24 kHz mono WAV."""

    name = "gemini"

    def __init__(self, model: str = config.GEMINI_TTS_MODEL,
                 voice: str = config.GEMINI_TTS_VOICE, client=None,
                 api_version: str = config.GEMINI_API_VERSION):
        self.model_name = model
        self.default_voice = voice
        self.api_version = api_version
        self._client = client  # tests pass a fake here

    @property
    def client(self):
        if self._client is None:
            from google import genai
            self._client = genai.Client(api_key=config.get_gemini_key())
        return self._client

    def build_request(self, text: str, voice: str, style: str) -> dict:
        """The exact request body. Kept separate so tests can check it."""
        return {
            "model": self.model_name,
            "input": [{
                "type": "user_input",
                "content": [{
                    "type": "text",
                    "text": text,  # spoken word-for-word: no instructions in here!
                    "annotations": [{"type": "speech_metadata", "style": style}],
                }],
            }],
            "response_format": {"type": "audio"},
            "generation_config": {"speech_config": [{"voice": voice}]},
        }

    def synthesize(self, text: str, voice: str | None = None, rate: str = "+0%",
                   style: str | None = None) -> Speech:
        # rate is accepted for a shared signature; Gemini controls pace via style
        text = _check_text(text)
        voice = voice or self.default_voice
        style = style or DEFAULT_STYLE

        start = time.perf_counter()
        interaction = self.client.interactions.create(
            api_version=self.api_version,  # TTS models are only on v1beta
            **self.build_request(text, voice, style),
        )
        output = getattr(interaction, "output_audio", None)
        if output is None or not output.data:
            raise ValueError("Gemini returned no audio (check the model name and quota).")
        samples, sr = decode_audio_bytes(base64.b64decode(output.data))
        return Speech(samples, sr, f"{self.name}-{self.model_name}", voice,
                      time.perf_counter() - start)


# --------------------------------------------------------------------- factory
ENGINES = {"edge": EdgeTTS, "gemini": GeminiTTS}


def get_engine(name: str):
    try:
        return ENGINES[name]()
    except KeyError:
        raise ValueError(f"Unknown engine '{name}'. Choose from: {', '.join(ENGINES)}")
