"""Tests for barge-in detection, with synthetic audio and a fake microphone."""

import threading
import time

import numpy as np

from voice import bargein, listen

RATE = 16000
BLOCK = int(RATE * 0.03)


def block(level):
    t = np.arange(BLOCK) / RATE
    return (level * np.sin(2 * np.pi * 200 * t)).astype(np.float32)


ECHO = block(0.05)     # Priya's voice leaking from the speakers into the mic
CALLER = block(0.4)    # the caller speaking close to the mic
QUIET = block(0.001)


def make(threshold=0.1, **kw):
    calls = []
    m = bargein.BargeInMonitor(threshold, on_interrupt=lambda: calls.append(1),
                               sample_rate=RATE, silence_ms=300, **kw)
    return m, calls


def test_echo_does_not_trigger():
    m, calls = make()
    for _ in range(100):
        m.process_block(ECHO)
    assert not m.triggered and calls == []


def test_caller_speech_triggers_once():
    m, calls = make()
    for b in [ECHO] * 5 + [CALLER] * 30:
        m.process_block(b)
    assert m.triggered and calls == [1]  # fired exactly once


def test_short_cough_is_ignored():
    m, calls = make(min_speech_ms=300)  # needs 10 loud blocks
    for b in [CALLER] * 4 + [ECHO] * 20:
        m.process_block(b)
    assert not m.triggered


def test_captures_the_interruption_until_caller_stops():
    m, _ = make()
    states = [m.process_block(b) for b in [CALLER] * 20 + [QUIET] * 12]
    assert states[-1] == listen.DONE
    assert len(m.endpointer.audio) >= 20 * BLOCK


def test_factory_scales_last_threshold(monkeypatch):
    monkeypatch.setattr(listen, "last_threshold", 0.05)
    m = bargein.make_monitor_factory(factor=4)(on_interrupt=lambda: None)
    assert m.endpointer.threshold == 0.2
    monkeypatch.setattr(listen, "last_threshold", 0.001)  # very quiet room
    m = bargein.make_monitor_factory(factor=4)(on_interrupt=lambda: None)
    assert m.endpointer.threshold == 0.08  # never below 0.02 x factor


# ---------------------------------------------------------- with a fake mic
class FakeMic:
    """Context manager like sd.InputStream that plays back a script of blocks."""

    def __init__(self, blocks, delay=0.001):
        self.blocks = list(blocks)
        self.delay = delay

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def read(self, n):
        time.sleep(self.delay)
        b = self.blocks.pop(0) if self.blocks else QUIET
        return b.reshape(-1, 1), False


def test_thread_no_interruption_returns_none():
    m, calls = make(stream_factory=lambda: FakeMic([ECHO] * 1000))
    m.start()
    time.sleep(0.05)
    assert m.finish() is None
    assert calls == []


def test_thread_interruption_returns_caller_audio():
    interrupted = threading.Event()
    m = bargein.BargeInMonitor(0.1, on_interrupt=interrupted.set, sample_rate=RATE,
                               silence_ms=300,
                               stream_factory=lambda: FakeMic([ECHO] * 5 + [CALLER] * 20))
    m.start()
    assert interrupted.wait(2)
    audio = m.finish()
    assert audio is not None and len(audio) >= 20 * BLOCK


def test_mic_error_is_stored_not_raised():
    def broken():
        raise OSError("no microphone")
    m, _ = make(stream_factory=broken)
    m.start()
    assert m.finish() is None
    assert isinstance(m.error, OSError)
