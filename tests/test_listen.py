"""Tests for the endpointer, fed with synthetic 30 ms blocks (no microphone)."""

import numpy as np
import pytest

from voice import listen

RATE = 16000
BLOCK = int(RATE * 0.03)  # 480 samples = 30 ms


def quiet():
    return np.full(BLOCK, 0.001, dtype=np.float32)


def loud():
    t = np.arange(BLOCK) / RATE
    return (0.3 * np.sin(2 * np.pi * 200 * t)).astype(np.float32)


def run(ep, blocks):
    states = [ep.feed(b) for b in blocks]
    return states[-1], states


def make_ep(**kw):
    defaults = dict(sample_rate=RATE, block_ms=30, threshold=0.02, silence_ms=300,
                    min_speech_ms=90, pre_roll_ms=90, max_seconds=3, wait_seconds=1.5)
    defaults.update(kw)
    return listen.Endpointer(**defaults)


def test_rms_and_threshold():
    assert listen.rms(np.zeros(10)) == 0.0
    assert listen.rms(np.array([], dtype=np.float32)) == 0.0
    noise = np.full(1000, 0.01, dtype=np.float32)
    assert listen.threshold_from_noise(noise) == pytest.approx(0.03)
    assert listen.threshold_from_noise(np.zeros(1000)) == 0.01  # never below minimum


def test_silence_only_times_out_with_no_audio():
    ep = make_ep()
    final, _ = run(ep, [quiet()] * 60)
    assert final == listen.TIMEOUT
    assert len(ep.audio) == 0


def test_speech_then_silence_ends_turn():
    ep = make_ep()
    final, states = run(ep, [quiet()] * 5 + [loud()] * 20 + [quiet()] * 10)
    assert final == listen.DONE
    assert listen.SPEAKING in states
    # pre-roll (3 blocks) + rest of speech + trailing quiet blocks that ended it
    assert len(ep.audio) >= 20 * BLOCK


def test_short_click_is_ignored():
    ep = make_ep()
    final, states = run(ep, [quiet()] * 3 + [loud()] * 1 + [quiet()] * 3)
    assert listen.SPEAKING not in states
    assert final == listen.WAITING


def test_short_pause_inside_sentence_does_not_end_turn():
    ep = make_ep()  # needs 10 quiet blocks (300 ms) to end
    _, states = run(ep, [loud()] * 5 + [quiet()] * 5 + [loud()] * 5)
    assert states[-1] == listen.SPEAKING


def test_max_length_forces_end():
    ep = make_ep(max_seconds=1)
    final, _ = run(ep, [loud()] * 100)
    assert final == listen.DONE
    assert len(ep.audio) <= int(RATE * 1.0) + BLOCK


def test_feed_after_done_is_harmless():
    ep = make_ep()
    run(ep, [loud()] * 5 + [quiet()] * 12)
    assert ep.feed(loud()) == listen.DONE
