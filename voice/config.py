"""Central settings for the project.

Every other module imports from here instead of reading .env itself,
so there is exactly one place that knows where settings come from.
"""

import os
from pathlib import Path

from dotenv import load_dotenv

# Project root = folder that contains this "voice" package
ROOT_DIR = Path(__file__).resolve().parent.parent
AUDIO_DIR = ROOT_DIR / "audio"
SAMPLES_DIR = AUDIO_DIR / "samples"   # your recordings (input)
OUTPUTS_DIR = AUDIO_DIR / "outputs"   # generated speech (output)

# Load .env from the project root (does nothing if the file is missing)
load_dotenv(ROOT_DIR / ".env")

GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
SAMPLE_RATE = int(os.getenv("SAMPLE_RATE", "16000"))
CHANNELS = int(os.getenv("CHANNELS", "1"))

# Speech-to-text (local Whisper). Sizes: tiny, base, small, medium, large-v3
WHISPER_MODEL = os.getenv("WHISPER_MODEL", "small")
WHISPER_COMPUTE_TYPE = os.getenv("WHISPER_COMPUTE_TYPE", "int8")  # int8 = fast on CPU

# Text-to-speech
GEMINI_TTS_MODEL = os.getenv("GEMINI_TTS_MODEL", "gemini-3.8-flash-lite-tts")
GEMINI_TTS_VOICE = os.getenv("GEMINI_TTS_VOICE", "Kore")
EDGE_TTS_VOICE = os.getenv("EDGE_TTS_VOICE", "hi-female")
# The Interactions API (used for Gemini TTS) is served on v1beta
GEMINI_API_VERSION = os.getenv("GEMINI_API_VERSION", "v1beta")


# Gemini network behaviour. On a phone call, a fast failure (then a fallback)
# beats a 40-second wait. B5 eval saw 503 "high demand" errors and ~47 s waits.
GEMINI_TIMEOUT_MS = int(os.getenv("GEMINI_TIMEOUT_MS", "10000"))
GEMINI_RETRY_ATTEMPTS = int(os.getenv("GEMINI_RETRY_ATTEMPTS", "2"))


def gemini_http_options():
    """Timeout + a short retry policy for every Gemini client we create."""
    from google.genai import types
    return types.HttpOptions(
        timeout=GEMINI_TIMEOUT_MS,
        retry_options=types.HttpRetryOptions(
            attempts=GEMINI_RETRY_ATTEMPTS, initial_delay=0.5, max_delay=2.0,
            http_status_codes=[429, 500, 502, 503, 504],
        ),
    )


class ConfigError(RuntimeError):
    """Raised when a required setting is missing."""


def get_gemini_key() -> str:
    """Return the Gemini API key, or fail with a clear message."""
    key = os.getenv("GEMINI_API_KEY", "").strip()
    if not key or key == "your-gemini-api-key-here":
        raise ConfigError(
            "GEMINI_API_KEY is missing. Copy .env.example to .env and paste your key."
        )
    return key


def mask(secret: str) -> str:
    """Show only the last 4 characters of a secret, for safe printing."""
    if len(secret) <= 4:
        return "****"
    return "*" * (len(secret) - 4) + secret[-4:]


def ensure_dirs() -> None:
    """Create the audio folders if they don't exist."""
    SAMPLES_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
