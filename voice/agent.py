"""The voice loop: hear -> think -> speak, with timing for every stage.

The agent doesn't care HOW it hears or speaks. It talks to two small
"ports" with one method each:

    input.hear()  -> Heard(text, timings)   (mic + STT, or keyboard)
    output.say(t) -> timings dict           (TTS + speaker, or print)

Swapping mic<->keyboard or speaker<->print needs no change to the agent.
This makes it testable with fakes, and B6 will plug in a PHONE as the port.

B3 adds streaming: output.say_stream(chunks) starts speaking the first
sentence while the LLM is still writing the rest.

B3 part 2 adds barge-in: if the caller talks over Priya, she stops, and
what the caller said becomes the next turn.

B5 adds a LanguageTracker: after each turn the agent tells the ears which
language to expect (Whisper) and the brain which language to reply in.
"""

import re
import threading
import time
from dataclasses import dataclass, field
from typing import Iterable

from voice import audio as audio_utils
from voice import listen
from voice.language import LanguageTracker
from voice.streaming import SpeechPipeline
from voice.stt import EmptyAudioError

END_PHRASES = ["bye", "goodbye", "exit", "quit", "alvida", "अलविदा", "बाय", "band karo", "बंद करो"]
GOODBYE = "धन्यवाद! आपका दिन शुभ हो। Bye!"
DEVANAGARI = re.compile(r"[\u0900-\u097F]")


def wants_to_end(text: str) -> bool:
    """True if the caller said a goodbye phrase (as whole words)."""
    t = (text or "").lower()
    return any(re.search(rf"(?<!\w){re.escape(p)}(?!\w)", t) for p in END_PHRASES)


def pick_edge_voice(text: str) -> str:
    """Hindi voice if the reply contains Devanagari, otherwise Indian English."""
    return "hi-female" if DEVANAGARI.search(text or "") else "en-female"


@dataclass
class Heard:
    text: str
    timings: dict = field(default_factory=dict)


# ------------------------------------------------------------------ inputs
class MicInput:
    """Real ears: record until silence, then transcribe."""

    def __init__(self, stt, record_fn=listen.record_until_silence):
        self.stt = stt
        self.record_fn = record_fn
        self._pending = None  # audio already captured by barge-in
        self.language: str | None = None  # None = let Whisper auto-detect

    def set_language(self, language: str | None) -> None:
        """Called by the agent once it knows how the caller speaks (B5)."""
        self.language = language

    def use_audio(self, audio) -> None:
        """Next hear() uses this audio instead of recording (barge-in hand-over)."""
        self._pending = audio

    def warm_up(self) -> None:
        if getattr(self.stt, "name", "") == "whisper":
            _ = self.stt.model  # load Whisper now, not during the first turn

    def hear(self) -> Heard | None:
        t0 = time.perf_counter()
        if self._pending is not None:
            audio, self._pending = self._pending, None
        else:
            audio = self.record_fn()
        t1 = time.perf_counter()
        if len(audio) == 0:
            return None  # timeout: nobody spoke
        # Only Whisper gets a forced language. Gemini handles mixing better on its own.
        language = self.language if getattr(self.stt, "name", "") == "whisper" else None
        try:
            transcript = self.stt.transcribe(audio, language=language)
        except EmptyAudioError:
            return None
        text = transcript.text.strip()
        if not text:
            return None
        return Heard(text, {"listen": t1 - t0, "stt": transcript.seconds_taken})


class KeyboardInput:
    """Type instead of speaking: test the brain without a mic."""

    def __init__(self, input_fn=input):
        self.input_fn = input_fn

    def warm_up(self) -> None:
        pass

    def hear(self) -> Heard | None:
        text = self.input_fn("  You: ").strip()
        return Heard(text, {"listen": 0.0, "stt": 0.0}) if text else None


# ----------------------------------------------------------------- outputs
class SpeakerOutput:
    """Real mouth: synthesize, then play."""

    def __init__(self, tts, play: bool = True, log=print, barge_in_factory=None,
                 play_fn=audio_utils.play_interruptible, name: str = "Priya"):
        self.tts = tts
        self.name = name  # how the assistant is labelled in logs
        self.play = play
        self.log = log
        self.barge_in_factory = barge_in_factory  # None = barge-in off
        self.play_fn = play_fn
        self._stop = threading.Event()

    def _voice_for(self, text: str) -> str | None:
        return pick_edge_voice(text) if self.tts.name == "edge" else None

    def _play(self, audio, sample_rate):
        if self.play:
            self.play_fn(audio, sample_rate=sample_rate, stop_event=self._stop)

    def say(self, text: str) -> dict:
        speech = self.tts.synthesize(text, voice=self._voice_for(text))
        t0 = time.perf_counter()
        self._play(speech.audio, speech.sample_rate)
        return {"tts": speech.seconds_taken, "playback": time.perf_counter() - t0}

    def say_stream(self, chunks: Iterable[str]) -> dict:
        self._stop = threading.Event()
        monitor = None
        if self.barge_in_factory is not None:
            monitor = self.barge_in_factory(on_interrupt=self._stop.set).start()

        pipeline = SpeechPipeline(
            self.tts, play_fn=self._play, voice_fn=self._voice_for,
            on_sentence=lambda sentence: self.log(f"  {self.name}: {sentence}"),
        )
        try:
            result = pipeline.speak(chunks, stop_event=self._stop)
        finally:
            caller_audio = monitor.finish() if monitor is not None else None

        if caller_audio is not None:
            self.log(f"  (caller interrupted - {self.name} stopped)")
            result["barge_in_audio"] = caller_audio
        return result


class PrintOutput:
    """Mute mode: just print the reply."""

    def __init__(self, write=None, name: str = "Priya"):
        self.write = write or (lambda text: print(text, end="", flush=True))
        self.name = name

    def say(self, text: str) -> dict:
        return {"tts": 0.0, "playback": 0.0}

    def say_stream(self, chunks: Iterable[str]) -> dict:
        """Print text as it arrives (like a typing effect)."""
        start = time.perf_counter()
        marks: dict = {}
        parts: list[str] = []
        self.write(f"  {self.name}: ")
        for chunk in chunks:
            if chunk:
                marks.setdefault("first_token", time.perf_counter() - start)
                parts.append(chunk)
                self.write(chunk)
        self.write("\n")
        done = time.perf_counter() - start
        first = marks.get("first_token", done)
        return {"first_token": first, "first_audio": first, "llm_done": done,
                "total": done, "text": "".join(parts).strip()}


# ------------------------------------------------------------------- agent
@dataclass
class Turn:
    user_text: str
    reply_text: str
    timings: dict
    ended: bool = False
    streamed: bool = False
    interrupted: bool = False
    language: str = "unknown"

    @property
    def response_latency(self) -> float:
        """Silence the caller hears: from 'caller stopped talking' to 'Priya starts'."""
        if "first_audio" in self.timings:  # streaming: only the first sentence matters
            return self.timings.get("stt", 0.0) + self.timings["first_audio"]
        return sum(self.timings.get(k, 0.0) for k in ("stt", "llm", "tts"))


class VoiceAgent:
    def __init__(self, ears, brain, mouth, log=print, stream: bool = True,
                 tracker: LanguageTracker | None = None, name: str = "Priya"):
        self.name = name  # how the assistant is labelled in logs
        self.ears = ears
        self.brain = brain
        self.mouth = mouth
        self.log = log
        self.stream = stream
        self.tracker = tracker or LanguageTracker()
        self.turns: list[Turn] = []

    def _update_language(self, text: str) -> str:
        """Learn how the caller speaks, and pass it on to ears and brain."""
        language = self.tracker.update(text)
        if hasattr(self.ears, "set_language"):
            self.ears.set_language(self.tracker.whisper_language)
        if hasattr(self.brain, "set_caller_language"):
            self.brain.set_caller_language(language)
        return language

    @property
    def can_stream(self) -> bool:
        return (self.stream and hasattr(self.brain, "reply_stream")
                and hasattr(self.mouth, "say_stream"))

    def greet(self) -> str:
        text = self.brain.greeting()
        self.log(f"  {self.name}: {text}")
        self.mouth.say(text)
        return text

    def run_turn(self) -> Turn | None:
        heard = self.ears.hear()
        if heard is None:
            return None
        self.log(f"  Caller: {heard.text}")
        language = self._update_language(heard.text)

        if wants_to_end(heard.text):
            self.log(f"  {self.name}: {GOODBYE}")
            timings = {**heard.timings, "llm": 0.0, **self.mouth.say(GOODBYE)}
            turn = Turn(heard.text, GOODBYE, timings, ended=True)
        elif self.can_stream:
            result = self.mouth.say_stream(self.brain.reply_stream(heard.text))
            caller_audio = result.pop("barge_in_audio", None)
            interrupted = result.get("interrupted", False)
            if interrupted and hasattr(self.brain, "mark_interrupted"):
                self.brain.mark_interrupted()
            if caller_audio is not None and hasattr(self.ears, "use_audio"):
                self.ears.use_audio(caller_audio)  # their interruption is the next turn
            timings = {**heard.timings, "llm": result.get("first_token", 0.0),
                       **{k: v for k, v in result.items() if k not in ("text", "interrupted")}}
            turn = Turn(heard.text, result.get("text", ""), timings, streamed=True,
                        interrupted=interrupted)
        else:
            reply = self.brain.reply(heard.text)
            self.log(f"  {self.name}: {reply.text}")
            timings = {**heard.timings, "llm": reply.seconds_taken, **self.mouth.say(reply.text)}
            turn = Turn(heard.text, reply.text, timings)

        turn.language = language
        self.turns.append(turn)
        return turn
