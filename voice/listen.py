"""Turn-taking: record until the caller STOPS talking (instead of a fixed 6 s).

This is called "endpointing". We use the simplest method that works:
measure loudness (RMS energy) in short blocks of ~30 ms.

    waiting   -> loud blocks start       -> speaking
    speaking  -> enough quiet blocks     -> done
    waiting too long with no speech       -> timeout

The Endpointer class contains ONLY the decision logic (no microphone),
so it can be tested with fake audio. record_until_silence() connects it
to the real mic.
"""

from collections import deque

import numpy as np

from voice import config

WAITING, SPEAKING, DONE, TIMEOUT = "waiting", "speaking", "done", "timeout"

# The threshold measured by the most recent record_until_silence() call.
# Barge-in reuses it so it doesn't have to measure the room again.
last_threshold = 0.02


def rms(block: np.ndarray) -> float:
    """Root-mean-square loudness of a block (0.0 = silence)."""
    return float(np.sqrt(np.mean(np.square(block)))) if len(block) else 0.0


def threshold_from_noise(noise: np.ndarray, factor: float = 3.0, minimum: float = 0.01) -> float:
    """Speech must be `factor` x louder than the room's background noise."""
    return max(minimum, rms(noise) * factor)


class Endpointer:
    def __init__(self, sample_rate: int = config.SAMPLE_RATE, block_ms: int = 30,
                 threshold: float = 0.02, silence_ms: int = 800, min_speech_ms: int = 150,
                 pre_roll_ms: int = 300, max_seconds: float = 15, wait_seconds: float = 8):
        self.block_ms = block_ms
        self.block_size = int(sample_rate * block_ms / 1000)
        self.threshold = threshold
        self.silence_blocks = silence_ms // block_ms       # quiet blocks that end a turn
        self.min_speech_blocks = max(1, min_speech_ms // block_ms)  # ignore short clicks
        self.max_blocks = int(max_seconds * 1000 / block_ms)
        self.wait_blocks = int(wait_seconds * 1000 / block_ms)

        self.state = WAITING
        self._pre_roll = deque(maxlen=max(1, pre_roll_ms // block_ms))  # audio just before speech
        self._frames: list[np.ndarray] = []
        self._loud_run = 0    # consecutive loud blocks while waiting
        self._quiet_run = 0   # consecutive quiet blocks while speaking
        self._blocks_seen = 0

    def feed(self, block: np.ndarray) -> str:
        """Give the next ~30 ms of audio. Returns the new state."""
        if self.state in (DONE, TIMEOUT):
            return self.state
        self._blocks_seen += 1
        loud = rms(block) >= self.threshold

        if self.state == WAITING:
            self._pre_roll.append(block)
            self._loud_run = self._loud_run + 1 if loud else 0
            if self._loud_run >= self.min_speech_blocks:
                self.state = SPEAKING
                # keep the start of the first word (it began a few blocks ago)
                self._frames = list(self._pre_roll)
            elif self._blocks_seen >= self.wait_blocks:
                self.state = TIMEOUT
            return self.state

        # SPEAKING
        self._frames.append(block)
        self._quiet_run = 0 if loud else self._quiet_run + 1
        if self._quiet_run >= self.silence_blocks or len(self._frames) >= self.max_blocks:
            self.state = DONE
        return self.state

    @property
    def audio(self) -> np.ndarray:
        """The captured utterance (empty if nobody spoke)."""
        if not self._frames:
            return np.zeros(0, dtype=np.float32)
        return np.concatenate(self._frames).astype(np.float32)


def record_until_silence(sample_rate: int = config.SAMPLE_RATE, calibrate_seconds: float = 0.5,
                         verbose: bool = True, stream_factory=None, threshold: float | None = None,
                         should_stop=None, **endpointer_kwargs) -> np.ndarray:
    """Listen until the speaker finishes. Returns audio (empty on timeout).

    stream_factory: where audio comes from. Default = the microphone. B6 passes
                    a phone line instead; anything with .read(n) -> (array (n, 1), _)
                    used as a context manager works.
    threshold:      skip calibration and use this loudness threshold.
    should_stop:    optional callable; return True to give up early (e.g. caller hung up).
    """
    global last_threshold
    if stream_factory is None:
        import sounddevice as sd  # imported here so tests run without audio hardware

        def stream_factory():
            return sd.InputStream(samplerate=sample_rate, channels=1, dtype="float32")

    with stream_factory() as stream:
        # 1) Measure room noise so the threshold suits YOUR room
        if threshold is None:
            noise, _ = stream.read(int(sample_rate * calibrate_seconds))
            threshold = threshold_from_noise(noise[:, 0])
        last_threshold = threshold
        ep = Endpointer(sample_rate=sample_rate, threshold=threshold, **endpointer_kwargs)
        if verbose:
            print(f"  Listening... (speak now, threshold={threshold:.3f})")

        # 2) Feed ~30 ms blocks until the endpointer decides
        state = WAITING
        while state not in (DONE, TIMEOUT):
            if should_stop is not None and should_stop():
                return np.zeros(0, dtype=np.float32)
            block, _ = stream.read(ep.block_size)
            new_state = ep.feed(block[:, 0])
            if verbose and new_state == SPEAKING and state == WAITING:
                print("  ...hearing you")
            state = new_state

    return ep.audio
