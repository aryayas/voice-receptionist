"""Speech-to-text with two engines behind one interface.

    WhisperSTT  - runs locally on your CPU (free, offline, private)
    GeminiSTT   - sends audio to Google's Gemini (cloud, needs internet + key)

Both have the same method:  .transcribe(audio) -> Transcript
so the rest of the project never cares which one is used.
"""

import json
import time
from dataclasses import dataclass

import numpy as np

from voice import audio as audio_utils
from voice import config


@dataclass
class Transcript:
    text: str
    language: str        # e.g. "hi", "en"
    engine: str          # which engine produced it
    seconds_taken: float # how long transcription took
    audio_seconds: float # how long the audio was

    @property
    def speed_factor(self) -> float:
        """Real-time factor: audio length / processing time. >1 = faster than real time."""
        return self.audio_seconds / self.seconds_taken if self.seconds_taken else 0.0


class EmptyAudioError(ValueError):
    """Raised when the audio is silent, so we don't send silence to a model."""


def _check_not_silent(audio: np.ndarray) -> None:
    if len(audio) == 0 or audio_utils.peak_level(audio) < 0.01:
        raise EmptyAudioError("Audio is silent. Is the mic muted or the wrong device?")


# --------------------------------------------------------------------- Whisper
class WhisperSTT:
    """Local Whisper via faster-whisper. The model downloads once, then works offline."""

    name = "whisper"

    def __init__(self, model_size: str = config.WHISPER_MODEL,
                 compute_type: str = config.WHISPER_COMPUTE_TYPE, model=None):
        self.model_size = model_size
        self.compute_type = compute_type
        self._model = model  # tests pass a fake model here

    @property
    def model(self):
        # Lazy loading: the (big) model is only loaded the first time it is needed
        if self._model is None:
            from faster_whisper import WhisperModel

            print(f"  Loading Whisper '{self.model_size}' (first time downloads it)...")
            self._model = WhisperModel(self.model_size, device="cpu",
                                       compute_type=self.compute_type)
        return self._model

    def transcribe(self, audio: np.ndarray, language: str | None = None) -> Transcript:
        _check_not_silent(audio)
        start = time.perf_counter()
        segments, info = self.model.transcribe(
            audio,
            language=language,   # None = auto-detect
            beam_size=5,
            vad_filter=True,     # skip silent parts -> fewer made-up words
        )
        # segments is a generator: transcription actually happens while we loop
        text = " ".join(seg.text.strip() for seg in segments).strip()
        return Transcript(
            text=text,
            language=info.language,
            engine=f"{self.name}-{self.model_size}",
            seconds_taken=time.perf_counter() - start,
            audio_seconds=audio_utils.duration(audio),
        )


# ---------------------------------------------------------------------- Gemini
GEMINI_PROMPT = """Transcribe this audio exactly as spoken.
Rules:
- Do NOT translate. Keep every word in the language it was spoken.
- Write Hindi words in Devanagari and English words in Latin script.
- If the speaker mixes Hindi and English (Hinglish), keep the mix as-is.
- If there is no speech, return an empty string for text.
Return JSON with:
  "language": "hi", "en", or "mixed"
  "text": the transcript"""

TRANSCRIPT_SCHEMA = {
    "type": "object",
    "properties": {
        "language": {"type": "string", "enum": ["hi", "en", "mixed"]},
        "text": {"type": "string"},
    },
    "required": ["language", "text"],
}


class GeminiSTT:
    """Cloud transcription by sending WAV bytes to Gemini."""

    name = "gemini"

    def __init__(self, model: str = config.GEMINI_MODEL, client=None):
        self.model_name = model
        self._client = client  # tests pass a fake client here

    @property
    def client(self):
        if self._client is None:
            from google import genai

            self._client = genai.Client(api_key=config.get_gemini_key())
        return self._client

    def transcribe(self, audio: np.ndarray, language: str | None = None) -> Transcript:
        from google.genai import types

        _check_not_silent(audio)
        prompt = GEMINI_PROMPT
        if language:
            prompt += f"\nThe expected language is '{language}'."

        start = time.perf_counter()
        response = self.client.models.generate_content(
            model=self.model_name,
            contents=[
                types.Part.from_bytes(data=audio_utils.to_wav_bytes(audio),
                                      mime_type="audio/wav"),
                prompt,
            ],
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                response_json_schema=TRANSCRIPT_SCHEMA,
                temperature=0,  # transcription should be deterministic
            ),
        )
        data = parse_gemini_json(response.text)
        return Transcript(
            text=data["text"].strip(),
            language=data["language"],
            engine=f"{self.name}-{self.model_name}",
            seconds_taken=time.perf_counter() - start,
            audio_seconds=audio_utils.duration(audio),
        )


def parse_gemini_json(raw: str | None) -> dict:
    """Turn Gemini's JSON reply into a dict, tolerating ```json fences."""
    if not raw:
        raise ValueError("Gemini returned an empty response.")
    cleaned = raw.strip()
    if cleaned.startswith("```"):
        cleaned = cleaned.strip("`").removeprefix("json").strip()
    try:
        data = json.loads(cleaned)
    except json.JSONDecodeError as e:
        raise ValueError(f"Gemini did not return valid JSON: {raw[:200]!r}") from e
    if "text" not in data:
        raise ValueError(f"Gemini JSON has no 'text' field: {data}")
    data.setdefault("language", "unknown")
    return data


# ---------------------------------------------------------------------- factory
ENGINES = {"whisper": WhisperSTT, "gemini": GeminiSTT}


def get_engine(name: str):
    """Create an engine by name: 'whisper' or 'gemini'."""
    try:
        return ENGINES[name]()
    except KeyError:
        raise ValueError(f"Unknown engine '{name}'. Choose from: {', '.join(ENGINES)}")
