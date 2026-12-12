"""Audio helpers: record, play, save, load, and convert to bytes.

Inside this project, audio is ALWAYS a 1-D numpy float32 array at
config.SAMPLE_RATE (16 kHz), with values between -1.0 and 1.0.
Every function here either produces or accepts exactly that.
"""

import io
from pathlib import Path

import numpy as np
import soundfile as sf

from voice import config


def to_mono_float32(audio: np.ndarray) -> np.ndarray:
    """Make any array a 1-D float32 array (averages channels if stereo)."""
    audio = np.asarray(audio, dtype=np.float32)
    if audio.ndim == 2:
        audio = audio.mean(axis=1)
    return audio


def resample(audio: np.ndarray, from_rate: int, to_rate: int) -> np.ndarray:
    """Simple linear resampling. Good enough for speech recognition."""
    if from_rate == to_rate or len(audio) == 0:
        return audio
    duration = len(audio) / from_rate
    n_out = int(round(duration * to_rate))
    old_t = np.linspace(0, duration, num=len(audio), endpoint=False)
    new_t = np.linspace(0, duration, num=n_out, endpoint=False)
    return np.interp(new_t, old_t, audio).astype(np.float32)


def record(seconds: float, sample_rate: int = config.SAMPLE_RATE) -> np.ndarray:
    """Record from the default microphone. Blocks until done."""
    import sounddevice as sd  # imported here so tests run without audio hardware

    frames = int(seconds * sample_rate)
    audio = sd.rec(frames, samplerate=sample_rate, channels=1, dtype="float32")
    sd.wait()
    return to_mono_float32(audio)


def play(audio: np.ndarray, sample_rate: int = config.SAMPLE_RATE) -> None:
    """Play audio on the default speaker. Blocks until done."""
    import sounddevice as sd

    sd.play(audio, sample_rate)
    sd.wait()


def save_wav(audio: np.ndarray, path: Path, sample_rate: int = config.SAMPLE_RATE) -> Path:
    """Save audio as a 16-bit WAV file (the most widely supported format)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(path, audio, sample_rate, subtype="PCM_16")
    return path


def load_audio(path: Path, sample_rate: int = config.SAMPLE_RATE) -> np.ndarray:
    """Load WAV/FLAC/MP3 and convert it to our standard format."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Audio file not found: {path}")
    audio, file_rate = sf.read(path, dtype="float32", always_2d=False)
    return resample(to_mono_float32(audio), file_rate, sample_rate)


def to_wav_bytes(audio: np.ndarray, sample_rate: int = config.SAMPLE_RATE) -> bytes:
    """Encode audio as WAV in memory (no file on disk), e.g. to send to an API."""
    buf = io.BytesIO()
    sf.write(buf, audio, sample_rate, format="WAV", subtype="PCM_16")
    return buf.getvalue()


def duration(audio: np.ndarray, sample_rate: int = config.SAMPLE_RATE) -> float:
    """Length of the audio in seconds."""
    return len(audio) / sample_rate


def peak_level(audio: np.ndarray) -> float:
    """Loudest sample (0.0 = silence, 1.0 = maximum). Below ~0.01 means silence."""
    return float(np.max(np.abs(audio))) if len(audio) else 0.0


def play_interruptible(audio: np.ndarray, sample_rate: int = config.SAMPLE_RATE,
                       stop_event=None, poll_seconds: float = 0.02, sd=None) -> bool:
    """Play audio, but stop early if stop_event is set (used for barge-in).

    Returns True if playback was interrupted, False if it finished normally.
    """
    import time

    if sd is None:
        import sounddevice as sd  # tests pass a fake module here

    sd.play(audio, sample_rate)
    end_time = time.perf_counter() + len(audio) / sample_rate
    while time.perf_counter() < end_time:
        if stop_event is not None and stop_event.is_set():
            sd.stop()  # cut the sound immediately
            return True
        time.sleep(poll_seconds)
    sd.wait()
    return False
