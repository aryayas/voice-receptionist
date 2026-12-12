"""Tests for the streaming pipeline: sentence splitting and concurrent TTS/playback."""

import threading
import time
from types import SimpleNamespace

import numpy as np
import pytest

from voice.streaming import SentenceSplitter, SpeechPipeline


# --------------------------------------------------------- SentenceSplitter
def split_all(chunks, **kw):
    s = SentenceSplitter(**kw)
    out = []
    for c in chunks:
        out += s.feed(c)
    return out, s.flush()


def test_releases_sentence_as_soon_as_it_ends():
    s = SentenceSplitter()
    assert s.feed("Our clinic opens at ten") == []
    assert s.feed(" in the morning. We ") == ["Our clinic opens at ten in the morning."]
    assert s.flush() == ["We"]


def test_hindi_danda_ends_a_sentence():
    out, rest = split_all(["आपका appointment note कर लिया है। ", "क्या और कुछ?"])
    assert out == ["आपका appointment note कर लिया है।"]
    assert rest == ["क्या और कुछ?"]


def test_decimal_split_across_chunks_is_not_a_sentence_end():
    out, rest = split_all(["Cleaning takes about 5.", "30 hours. Shall I book it?"])
    assert out == ["Cleaning takes about 5.30 hours."]
    assert rest == ["Shall I book it?"]


def test_abbreviation_is_not_a_sentence_end():
    out, _ = split_all(["You will meet Dr. Anjali Sharma tomorrow. ", "Okay"])
    assert out == ["You will meet Dr. Anjali Sharma tomorrow."]


def test_tiny_fragments_are_merged():
    out, _ = split_all(["Ji. Aapka naam kya hai? ", "x"])
    assert out == ["Ji. Aapka naam kya hai?"]


def test_question_and_exclamation():
    out, _ = split_all(["Thank you so much for calling! ", "How can I help you today? ", "ok"])
    assert out == ["Thank you so much for calling!", "How can I help you today?"]


def test_flush_empty():
    assert SentenceSplitter().flush() == []


# ------------------------------------------------------------ SpeechPipeline
class FakeTTS:
    def __init__(self, delay=0.0, fail_on=None):
        self.delay = delay
        self.fail_on = fail_on
        self.calls = []

    def synthesize(self, text, voice=None):
        if self.fail_on and self.fail_on in text:
            raise RuntimeError("tts exploded")
        time.sleep(self.delay)
        self.calls.append((text, voice))
        return SimpleNamespace(audio=np.zeros(10, np.float32), sample_rate=24000, text=text)


def slow_chunks(chunks, delay=0.0):
    for c in chunks:
        time.sleep(delay)
        yield c


def test_pipeline_speaks_every_sentence_in_order():
    tts, played = FakeTTS(), []
    pipe = SpeechPipeline(tts, play_fn=lambda audio, sample_rate: played.append(sample_rate))
    result = pipe.speak(["Hello and welcome. ", "Our clinic is open ", "until seven tonight."])
    assert [t for t, _ in tts.calls] == ["Hello and welcome.", "Our clinic is open until seven tonight."]
    assert played == [24000, 24000]
    assert result["sentences"] == 2
    assert result["text"] == "Hello and welcome. Our clinic is open until seven tonight."
    for key in ("first_token", "first_sentence", "first_tts", "first_audio", "llm_done", "total"):
        assert key in result


def test_first_audio_starts_before_llm_finishes():
    """The whole point of streaming: speaking starts while the LLM is still writing."""
    tts = FakeTTS(delay=0.01)
    chunks = slow_chunks(["The first sentence is ready. ", "Then a long ", "slow ",
                          "second ", "sentence arrives."], delay=0.05)
    result = SpeechPipeline(tts, play_fn=lambda a, sample_rate: None).speak(chunks)
    assert result["first_audio"] < result["llm_done"]


def test_tts_runs_while_previous_sentence_plays():
    """TTS of sentence 2 overlaps playback of sentence 1 (separate threads)."""
    overlap = threading.Event()
    playing = threading.Event()

    class WatchingTTS(FakeTTS):
        def synthesize(self, text, voice=None):
            if playing.is_set():
                overlap.set()
            return super().synthesize(text, voice)

    def play(audio, sample_rate):
        playing.set()
        time.sleep(0.1)
        playing.clear()

    chunks = slow_chunks(["Sentence number one is here. ", "Sentence number two is here."], 0.02)
    SpeechPipeline(WatchingTTS(), play_fn=play).speak(chunks)
    assert overlap.is_set()


def test_voice_is_chosen_once_per_reply():
    tts = FakeTTS()
    voices = iter(["hi-female", "en-female"])
    pipe = SpeechPipeline(tts, play_fn=lambda a, sample_rate: None, voice_fn=lambda s: next(voices))
    pipe.speak(["नमस्ते, आपका स्वागत है। ", "Your appointment is noted."])
    assert [v for _, v in tts.calls] == ["hi-female", "hi-female"]


def test_markdown_is_cleaned_per_sentence():
    tts = FakeTTS()
    SpeechPipeline(tts, play_fn=lambda a, sample_rate: None).speak(["**Cleaning** costs 1200 rupees."])
    assert tts.calls[0][0] == "Cleaning costs 1200 rupees."


def test_tts_error_is_raised_in_main_thread():
    pipe = SpeechPipeline(FakeTTS(fail_on="boom"), play_fn=lambda a, sample_rate: None)
    with pytest.raises(RuntimeError, match="tts exploded"):
        pipe.speak(["This sentence goes boom. ", "Never spoken."])


def test_empty_stream_speaks_nothing():
    tts = FakeTTS()
    result = SpeechPipeline(tts, play_fn=lambda a, sample_rate: None).speak([])
    assert tts.calls == [] and result["sentences"] == 0


# ------------------------------------------------------------ barge-in stop (B3.2)
def test_stop_event_cuts_reply_short():
    stop = threading.Event()
    played = []
    closed = []

    def chunks():
        try:
            for c in ["First sentence is spoken. ", "Second sentence ", "never ", "arrives. ", "Third."]:
                time.sleep(0.03)
                yield c
        finally:
            closed.append(True)  # Gemini's stream was closed

    def play(audio, sample_rate):
        played.append(1)
        stop.set()  # caller interrupts during the first sentence

    result = SpeechPipeline(FakeTTS(), play_fn=play).speak(chunks(), stop_event=stop)
    assert result["interrupted"] is True
    assert played == [1]                    # nothing played after the interruption
    assert result["sentences_played"] == 0  # the first sentence was cut mid-way
    assert closed == [True]


def test_no_stop_event_means_not_interrupted():
    result = SpeechPipeline(FakeTTS(), play_fn=lambda a, sample_rate: None).speak(
        ["All good here. "])
    assert result["interrupted"] is False and result["sentences_played"] == 1
