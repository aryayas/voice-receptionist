"""Tests for voice.audio — pure numpy/soundfile, no mic or speaker needed."""

import numpy as np
import pytest

from voice import audio


def sine(seconds=1.0, freq=440, rate=16000, amp=0.5):
    t = np.linspace(0, seconds, int(seconds * rate), endpoint=False)
    return (amp * np.sin(2 * np.pi * freq * t)).astype(np.float32)


def test_stereo_becomes_mono():
    stereo = np.stack([np.ones(100), np.zeros(100)], axis=1)
    mono = audio.to_mono_float32(stereo)
    assert mono.shape == (100,)
    assert mono.dtype == np.float32
    assert np.allclose(mono, 0.5)


def test_resample_changes_length_not_duration():
    one_second_48k = sine(1.0, rate=48000)
    out = audio.resample(one_second_48k, 48000, 16000)
    assert len(out) == 16000


def test_resample_same_rate_is_noop():
    x = sine()
    assert audio.resample(x, 16000, 16000) is x


def test_save_and_load_roundtrip(tmp_path):
    original = sine(0.5)
    path = audio.save_wav(original, tmp_path / "sub" / "tone.wav")
    loaded = audio.load_audio(path)
    assert path.exists()
    assert len(loaded) == len(original)
    assert np.max(np.abs(loaded - original)) < 1e-3  # 16-bit rounding only


def test_load_resamples_other_rates(tmp_path):
    path = audio.save_wav(sine(1.0, rate=44100), tmp_path / "cd.wav", sample_rate=44100)
    assert len(audio.load_audio(path)) == 16000


def test_load_missing_file_raises():
    with pytest.raises(FileNotFoundError):
        audio.load_audio("does/not/exist.wav")


def test_wav_bytes_have_wav_header():
    data = audio.to_wav_bytes(sine(0.1))
    assert data[:4] == b"RIFF" and data[8:12] == b"WAVE"


def test_duration_and_peak():
    x = sine(2.0, amp=0.25)
    assert audio.duration(x) == pytest.approx(2.0)
    assert audio.peak_level(x) == pytest.approx(0.25, abs=1e-3)
    assert audio.peak_level(np.array([], dtype=np.float32)) == 0.0


# ------------------------------------------------------------ interruptible playback
class FakeSD:
    def __init__(self):
        self.calls = []

    def play(self, audio, rate):
        self.calls.append("play")

    def stop(self):
        self.calls.append("stop")

    def wait(self):
        self.calls.append("wait")


def test_play_interruptible_finishes_normally():
    import threading
    sd = FakeSD()
    stopped = audio.play_interruptible(sine(0.05), stop_event=threading.Event(), sd=sd)
    assert stopped is False and sd.calls == ["play", "wait"]


def test_play_interruptible_stops_when_event_set():
    import threading
    sd, ev = FakeSD(), threading.Event()
    ev.set()
    stopped = audio.play_interruptible(sine(2.0), stop_event=ev, sd=sd)
    assert stopped is True and sd.calls == ["play", "stop"]
