"""Tests for voice.config — no mic, speakers or internet needed."""

import pytest

from voice import config


def test_defaults_are_speech_friendly():
    # Speech models (Whisper etc.) are trained on 16 kHz mono audio
    assert config.SAMPLE_RATE == 16000
    assert config.CHANNELS == 1


def test_missing_key_raises_clear_error(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    with pytest.raises(config.ConfigError, match="GEMINI_API_KEY is missing"):
        config.get_gemini_key()


def test_placeholder_key_is_rejected(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "your-gemini-api-key-here")
    with pytest.raises(config.ConfigError):
        config.get_gemini_key()


def test_real_key_is_returned(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "  abc123xyz  ")
    assert config.get_gemini_key() == "abc123xyz"


def test_mask_hides_all_but_last_four():
    assert config.mask("abcdefgh") == "****efgh"
    assert config.mask("abc") == "****"


def test_ensure_dirs_creates_folders():
    config.ensure_dirs()
    assert config.SAMPLES_DIR.is_dir()
    assert config.OUTPUTS_DIR.is_dir()
