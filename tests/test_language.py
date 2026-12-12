"""Tests for Hindi-English code-switching helpers."""

import pytest

from voice import language as lang


# ------------------------------------------------------------ normalization
@pytest.mark.parametrize("raw, expected", [
    ("मुझे अपॉइंटमेंट चाहिए", "मुझे appointment चाहिए"),
    ("नमस्ते मुजे कल शाम पाजबजे का अपारन्मेंट", "नमस्ते मुजे कल शाम पाजबजे का appointment"),
    ("मेरा रूट कैनाल का टाइम कैंसल कर दीजिए", "मेरा root canal का time cancel कर दीजिए"),
    ("डॉक्टर शर्मा से चेकअप", "doctor Sharma से check-up"),
    ("already English appointment", "already English appointment"),
    ("", ""),
])
def test_normalize_transcript(raw, expected):
    assert lang.normalize_transcript(raw) == expected


def test_normalize_only_whole_words():
    # "बुक" inside "बुकिंग" must not become "bookिंग"
    assert lang.normalize_transcript("बुकिंग") == "booking"
    assert lang.normalize_transcript("किताबुक") == "किताबुक"


# ------------------------------------------------------------ detection
@pytest.mark.parametrize("text, expected", [
    ("कल आना है", "hi"),
    ("मेरे दाँत में बहुत दर्द हो रहा है", "hi"),
    ("I want to book a cleaning", "en"),
    ("Hello, kal shaam 5 baje ka appointment mil sakta hai kya?", "mixed"),
    ("मेरा रूट कैनाल का अपॉइंटमेंट कैंसल कर दीजिए", "mixed"),  # loanwords count as English
    ("kal aana hai", "hi"),                                     # Romanized Hindi
    ("12345", "unknown"),
    ("", "unknown"),
])
def test_detect_language(text, expected):
    assert lang.detect_language(text) == expected


def test_ambiguous_english_words_are_not_hindi():
    assert lang.detect_language("I want to talk to me") == "en"


def test_tracker_is_sticky_across_turns():
    t = lang.LanguageTracker()
    assert t.current == "unknown" and t.whisper_language is None
    t.update("kal shaam paanch baje dikhana hai mujhe")
    t.update("ok")  # one English word shouldn't flip a Hindi caller
    assert t.current == "hi" and t.whisper_language == "hi"


def test_tracker_english_caller():
    t = lang.LanguageTracker()
    t.update("I need a cleaning tomorrow evening please")
    assert t.current == "en" and t.whisper_language == "en"


def test_tracker_mixed_caller_forces_hindi_for_whisper():
    t = lang.LanguageTracker()
    t.update("mujhe kal ka appointment chahiye for cleaning")
    assert t.current == "mixed" and t.whisper_language == "hi"


# ------------------------------------------------------------ scoring
def test_score_tokens_ignores_spelling_only_differences():
    assert lang.score_tokens("पाँच बजे।") == lang.score_tokens("पांच बजे")
    assert lang.score_tokens("फ़ोन") == lang.score_tokens("फोन")
    assert lang.score_tokens("five") == ["5"]
    assert lang.score_tokens("98290 12345") == ["9829012345"]
    assert lang.score_tokens("SDC 0003.") == ["sdc0003"]


def test_wer_basics():
    assert lang.wer("कल पाँच बजे", "कल 5 बजे") == 0.0           # same meaning
    assert lang.wer("मुझे appointment चाहिए", "मुझे अपॉइंटमेंट चाहिए") == 0.0
    assert lang.wer("one two three four", "one two four") == 0.25  # 1 deletion
    assert lang.wer("one two", "one two three four") == 1.0        # 2 insertions / 2 words
    assert lang.wer("", "") == 0.0
    assert lang.wer("", "noise") == 1.0


def test_cer_is_gentler_than_wer_for_small_slips():
    ref, hyp = "मुझे कल आना है", "मुजे कल आना है"
    assert lang.wer(ref, hyp) == 0.25
    assert lang.cer(ref, hyp) < 0.25


def test_vocab_prompt_uses_our_convention():
    assert "appointment" in lang.VOCAB_PROMPT and "कल" in lang.VOCAB_PROMPT
    assert lang.normalize_transcript(lang.VOCAB_PROMPT) == lang.VOCAB_PROMPT


def test_vocab_prompt_for_language():
    assert lang.vocab_prompt_for("en") == lang.VOCAB_PROMPT_EN
    assert lang.vocab_prompt_for("hi") == lang.VOCAB_PROMPT
    assert lang.vocab_prompt_for(None) == lang.VOCAB_PROMPT
    assert lang.detect_language(lang.VOCAB_PROMPT_EN) == "en"


def test_new_root_canal_variant():
    assert lang.normalize_transcript("रूड केनाल का total") == "root canal का total"
