"""One phone call: connects a phone line to the SAME VoiceAgent you built in B2-B5.

    caller's phone  <->  Twilio (or the browser dialer)  <->  WebSocket  <->  PhoneLine
                                                                              |
                         VoiceAgent(ears=MicInput(record_fn=line...),  <------+
                                    mouth=SpeakerOutput(play_fn=line.play))

This is the payoff of the B2 design: the agent never knew it was using a
microphone and speakers. Here we hand it a phone line instead, and nothing
in agent.py, brain.py, stt.py or tts.py changes.

Threads: the WebSocket lives in the server's async event loop; each call's
agent runs in its own normal thread (it blocks while listening/thinking).
PhoneLine is the thread-safe meeting point between the two.
"""

import itertools
import queue
import threading
import time
from typing import Callable

import numpy as np

from voice import config, listen, telephony
from voice.bargein import BargeInMonitor

AGENT_RATE = config.SAMPLE_RATE  # 16 kHz: what our speech-to-text expects


class LineStream:
    """Looks like sd.InputStream (.read(n) -> (array (n, 1), False)) but reads phone audio."""

    def __init__(self, line: "PhoneLine"):
        self.line = line

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def read(self, n: int):
        return self.line.read_samples(n).reshape(-1, 1), False


class PhoneLine:
    def __init__(self, send: Callable[[str], None], stream_sid: str,
                 end_call: Callable[[], None] = lambda: None, is_web: bool = False):
        self.send = send              # thread-safe: queue text for the WebSocket
        self.stream_sid = stream_sid
        self._end_call = end_call
        self.is_web = is_web          # browser dialer (accepts extra "transcript" events)
        self.hung_up = threading.Event()
        self.threshold: float | None = None   # caller-side loudness threshold, set once
        self._inbound: queue.Queue = queue.Queue()
        self._leftover = np.zeros(0, dtype=np.float32)
        self._marks: dict[str, threading.Event] = {}
        self._mark_ids = itertools.count(1)
        self._lock = threading.Lock()

    # ----------------------------------------------- inbound (server -> agent)
    def receive_audio(self, mulaw: bytes) -> None:
        """Called by the server for every 20 ms of caller audio."""
        self._inbound.put(telephony.from_phone(mulaw, AGENT_RATE))

    def receive_mark(self, name: str) -> None:
        """Twilio says: the audio before this mark has finished playing."""
        with self._lock:
            event = self._marks.pop(name, None)
        if event:
            event.set()

    def hang_up(self) -> None:
        """The caller (or network) ended the call. Unblock everyone."""
        self.hung_up.set()
        with self._lock:
            for event in self._marks.values():
                event.set()
            self._marks.clear()

    def read_samples(self, n: int) -> np.ndarray:
        """Blocking read of n samples at 16 kHz. Returns silence once hung up."""
        out = [self._leftover]
        have = len(self._leftover)
        while have < n:
            if self.hung_up.is_set():
                out.append(np.zeros(n - have, dtype=np.float32))
                have = n
                break
            try:
                frame = self._inbound.get(timeout=0.1)
            except queue.Empty:
                continue
            out.append(frame)
            have += len(frame)
        data = np.concatenate(out)
        self._leftover = data[n:]
        return data[:n]

    def as_stream(self) -> LineStream:
        return LineStream(self)

    # ----------------------------------------------- ears
    def calibrate(self, seconds: float = 0.5) -> float:
        """Measure the line's background noise once per call."""
        if self.threshold is None:
            noise = self.read_samples(int(AGENT_RATE * seconds))
            self.threshold = listen.threshold_from_noise(noise)
        return self.threshold

    def record_until_silence(self) -> np.ndarray:
        """Drop-in replacement for the microphone version (MicInput's record_fn)."""
        if self.hung_up.is_set():
            return np.zeros(0, dtype=np.float32)
        return listen.record_until_silence(
            stream_factory=self.as_stream, threshold=self.calibrate(), verbose=False,
            should_stop=self.hung_up.is_set, wait_seconds=10)

    # ----------------------------------------------- mouth
    def play(self, audio: np.ndarray, sample_rate: int, stop_event=None) -> bool:
        """Send audio to the caller, then wait until it has actually PLAYED.

        Returns True if it was cut short (barge-in or hang-up).
        """
        if self.hung_up.is_set():
            return True
        data = telephony.to_phone(audio, sample_rate)
        for frame in telephony.frames(data):
            self.send(telephony.media_message(self.stream_sid, frame))

        # A mark comes back from Twilio only when everything before it has played
        name = f"say-{next(self._mark_ids)}"
        played = threading.Event()
        with self._lock:
            self._marks[name] = played
        self.send(telephony.mark_message(self.stream_sid, name))

        deadline = time.monotonic() + len(data) / telephony.PHONE_RATE + 3.0
        while not played.wait(0.02):
            if stop_event is not None and stop_event.is_set():
                self.send(telephony.clear_message(self.stream_sid))  # flush unplayed audio
                return True
            if time.monotonic() > deadline:  # mark lost: don't hang forever
                break
        return self.hung_up.is_set()

    def barge_in_factory(self, factor: float = 2.0, min_speech_ms: int = 300):
        """Barge-in monitors that listen to the phone line instead of the mic.

        Phones cancel their own echo, so a much lower factor works than on laptop speakers.
        """
        def factory(on_interrupt):
            threshold = (self.threshold or 0.02) * factor
            return BargeInMonitor(threshold, on_interrupt, sample_rate=AGENT_RATE,
                                  min_speech_ms=min_speech_ms, stream_factory=self.as_stream)
        return factory

    # ----------------------------------------------- extras
    def end_call(self) -> None:
        """We hang up (after goodbye). Closing the stream ends the Twilio call."""
        self._end_call()

    def send_event(self, event: dict) -> None:
        """Extra info for the browser dialer only. Twilio rejects unknown messages."""
        if self.is_web:
            import json
            self.send(json.dumps(event, ensure_ascii=False))


class LockedSTT:
    """Share one Whisper model between calls safely: one transcription at a time."""

    def __init__(self, stt):
        self.inner = stt
        self.name = stt.name
        self._lock = threading.Lock()

    @property
    def model(self):
        return self.inner.model

    def transcribe(self, audio, language=None):
        with self._lock:
            return self.inner.transcribe(audio, language=language)


def call_logger(line: PhoneLine, call_id: str, log=print,
                assistant: str = "Priya") -> Callable[[str], None]:
    """Agent log lines -> server console, plus live transcript for the browser dialer."""
    def write(message: str) -> None:
        log(f"[{call_id}] {message.strip()}")
        text = message.strip()
        for prefix, role in (("Caller:", "caller"), (f"{assistant}:", "priya")):
            if text.startswith(prefix):
                line.send_event({"event": "transcript", "role": role,
                                 "text": text[len(prefix):].strip()})
                return
        if text.startswith("[tool]"):
            line.send_event({"event": "tool", "text": text[6:].strip()})
    return write


def run_call(agent, line: PhoneLine, max_turns: int = 30, log=print) -> None:
    """The phone version of voice_chat.py's main loop."""
    try:
        agent.greet()
        misses = 0
        while not line.hung_up.is_set() and len(agent.turns) < max_turns:
            turn = agent.run_turn()
            if line.hung_up.is_set():
                break
            if turn is None:
                misses += 1
                if misses >= 3:
                    agent.mouth.say("लगता है line पर कोई नहीं है। Thank you, bye!")
                    break
                continue
            misses = 0
            log(f"turn {len(agent.turns)}: waited {turn.response_latency:.2f}s, lang={turn.language}")
            if turn.ended:
                break
    except Exception as e:  # never let one call's bug crash the server
        log(f"call crashed: {type(e).__name__}: {e}")
    finally:
        if not line.hung_up.is_set():
            line.end_call()
