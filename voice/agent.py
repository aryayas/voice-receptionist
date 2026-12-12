"""The voice loop: hear -> think -> speak, with timing for every stage.

The agent doesn't care HOW it hears or speaks. It talks to two small
"ports" with one method each:

    input.hear()  -> Heard(text, timings)   (mic + STT, or keyboard)
    output.say(t) -> timings dict           (TTS + speaker, or print)

Swapping mic<->keyboard or speaker<->print needs no change to the agent.
This makes it testable with fakes, and B6 will plug in a PHONE as the port.
"""

import re
import time
from dataclasses import dataclass, field

from voice import audio as audio_utils
from voice import listen
from voice.stt import EmptyAudioError

END_PHRASES = ["bye", "goodbye", "exit", "quit", "alvida", "अलविदा", "बाय", "band karo", "बंद करो"]
GOODBYE = "धन्यवाद! आपका दिन शुभ हो। Bye!"
DEVANAGARI = re.compile(r"[ऀ-ॿ]")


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

    def warm_up(self) -> None:
        if getattr(self.stt, "name", "") == "whisper":
            _ = self.stt.model  # load Whisper now, not during the first turn

    def hear(self) -> Heard | None:
        t0 = time.perf_counter()
        audio = self.record_fn()
        t1 = time.perf_counter()
        if len(audio) == 0:
            return None  # timeout: nobody spoke
        try:
            transcript = self.stt.transcribe(audio)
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

    def __init__(self, tts, play: bool = True):
        self.tts = tts
        self.play = play

    def say(self, text: str) -> dict:
        voice = pick_edge_voice(text) if self.tts.name == "edge" else None
        speech = self.tts.synthesize(text, voice=voice)
        t0 = time.perf_counter()
        if self.play:
            audio_utils.play(speech.audio, sample_rate=speech.sample_rate)
        return {"tts": speech.seconds_taken, "playback": time.perf_counter() - t0}


class PrintOutput:
    """Mute mode: just print the reply."""

    def say(self, text: str) -> dict:
        return {"tts": 0.0, "playback": 0.0}


# ------------------------------------------------------------------- agent
@dataclass
class Turn:
    user_text: str
    reply_text: str
    timings: dict
    ended: bool = False

    @property
    def response_latency(self) -> float:
        """Time from 'caller stopped talking' to 'audio is ready to play'."""
        return sum(self.timings.get(k, 0.0) for k in ("stt", "llm", "tts"))


class VoiceAgent:
    def __init__(self, ears, brain, mouth, log=print):
        self.ears = ears
        self.brain = brain
        self.mouth = mouth
        self.log = log
        self.turns: list[Turn] = []

    def greet(self) -> str:
        text = self.brain.greeting()
        self.log(f"  Priya: {text}")
        self.mouth.say(text)
        return text

    def run_turn(self) -> Turn | None:
        heard = self.ears.hear()
        if heard is None:
            return None
        self.log(f"  Caller: {heard.text}")

        if wants_to_end(heard.text):
            self.log(f"  Priya: {GOODBYE}")
            timings = {**heard.timings, "llm": 0.0, **self.mouth.say(GOODBYE)}
            turn = Turn(heard.text, GOODBYE, timings, ended=True)
        else:
            reply = self.brain.reply(heard.text)
            self.log(f"  Priya: {reply.text}")
            timings = {**heard.timings, "llm": reply.seconds_taken, **self.mouth.say(reply.text)}
            turn = Turn(heard.text, reply.text, timings)

        self.turns.append(turn)
        return turn
