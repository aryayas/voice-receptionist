"""Barge-in: let the caller interrupt Priya while she is speaking.

While Priya talks, a background thread keeps listening on the mic.
If it hears the caller start speaking, it:
  1. fires on_interrupt()  -> playback stops immediately
  2. keeps recording until the caller finishes, so their words aren't lost
     and become the next turn

THE BIG PROBLEM: ECHO.
The mic also hears Priya's own voice coming out of the speakers. A naive
detector would make Priya interrupt HERSELF. Our defences:
  - a higher loudness threshold while she speaks (threshold x factor)
  - the caller must speak for longer (300 ms) before it counts
  - best fix: use HEADPHONES, so the mic never hears Priya at all
Real products use acoustic echo cancellation (AEC), which subtracts the
known playback signal from the mic signal. That's beyond this phase.
"""

import threading

import numpy as np

from voice import config, listen


class BargeInMonitor:
    def __init__(self, threshold: float, on_interrupt, sample_rate: int = config.SAMPLE_RATE,
                 min_speech_ms: int = 300, silence_ms: int = 800, max_seconds: float = 15,
                 stream_factory=None):
        self.on_interrupt = on_interrupt
        self.sample_rate = sample_rate
        self.endpointer = listen.Endpointer(
            sample_rate=sample_rate, threshold=threshold, silence_ms=silence_ms,
            min_speech_ms=min_speech_ms, max_seconds=max_seconds,
            wait_seconds=3600,  # don't time out while Priya is still talking
        )
        self.triggered = False
        self._stream_factory = stream_factory  # tests pass a fake mic here
        self._stop = threading.Event()
        self._finished = threading.Event()
        self._thread: threading.Thread | None = None
        self.error: BaseException | None = None

    # ------------------------------------------------ decision logic (testable)
    def process_block(self, block: np.ndarray) -> str:
        state = self.endpointer.feed(block)
        if state == listen.SPEAKING and not self.triggered:
            self.triggered = True
            self.on_interrupt()
        if state in (listen.DONE, listen.TIMEOUT):
            self._finished.set()
        return state

    # ------------------------------------------------ mic thread
    def _open_stream(self):
        if self._stream_factory is not None:
            return self._stream_factory()
        import sounddevice as sd
        return sd.InputStream(samplerate=self.sample_rate, channels=1, dtype="float32")

    def _run(self) -> None:
        try:
            with self._open_stream() as stream:
                while not self._finished.is_set():
                    # Stop only if asked AND the caller isn't mid-interruption
                    if self._stop.is_set() and not self.triggered:
                        break
                    block, _ = stream.read(self.endpointer.block_size)
                    self.process_block(block[:, 0])
        except BaseException as e:
            self.error = e
        finally:
            self._finished.set()

    def start(self) -> "BargeInMonitor":
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()
        return self

    def finish(self, timeout: float = 20) -> np.ndarray | None:
        """Call when Priya is done speaking (or was cut off).

        Returns the caller's interrupting utterance, or None if nobody interrupted.
        """
        self._stop.set()
        if self.triggered:
            self._finished.wait(timeout)  # let the caller finish their sentence
        if self._thread is not None:
            self._thread.join(timeout=1)
        if self.triggered:
            return self.endpointer.audio
        return None


def make_monitor_factory(factor: float = 4.0, min_speech_ms: int = 300):
    """Build monitors using the room threshold measured during the last listen.

    factor: how much louder than normal the caller must be while Priya speaks.
            ~4 for laptop speakers (echo), ~1.5 with headphones.
    """
    def factory(on_interrupt):
        threshold = max(0.02, listen.last_threshold) * factor
        return BargeInMonitor(threshold, on_interrupt, min_speech_ms=min_speech_ms)
    return factory
