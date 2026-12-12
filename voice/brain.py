"""The receptionist's 'brain': Gemini with a persona and conversation memory.

An LLM has no memory between calls. "Memory" is just us re-sending the
whole conversation (history) every time, plus a system prompt that sets
the persona. We trim old turns so requests stay small and fast.
"""

import re
import time
from dataclasses import dataclass
from typing import Iterator

from voice import config

CLINIC_NAME = "Sharma Dental Clinic"

SYSTEM_PROMPT = f"""You are Priya, the friendly front-desk receptionist at {CLINIC_NAME}, Malviya Nagar, Jaipur.
You are talking to a caller on the PHONE. Everything you write will be spoken aloud.

Clinic facts (only use these, never invent others):
- Open Monday to Saturday, 10 AM to 7 PM. Closed on Sunday.
- Doctor: Dr. Anjali Sharma (dentist).
- Services and fees: check-up 500 rupees, cleaning 1200 rupees, filling from 1500 rupees,
  root canal from 6000 rupees, tooth extraction from 1000 rupees.
- Address: 14, Gaurav Nagar, Malviya Nagar, Jaipur, near the Gaurav Tower.

How to speak:
- Keep every reply to 1 or 2 short sentences (under 30 words). Callers can't skim audio.
- No markdown, bullet points, emojis, or symbols. Write numbers the way you'd say them.
- Reply in the caller's language:
  Hindi -> Hindi in Devanagari script.
  English -> English.
  Hinglish (mixed) -> mix the same way, Hindi words in Devanagari, English words in Latin script.
- Ask only one question at a time.

Appointments:
- To book, collect the caller's name, the problem, and a preferred day and time.
- You cannot check the real calendar yet: say you have noted the request and the clinic
  will call back to confirm. Never claim a slot is confirmed.

Safety:
- Never give medical diagnoses or medicine advice; offer an appointment instead.
- For severe pain with swelling, fever, or heavy bleeding, tell them to come in today or
  go to the nearest hospital emergency.
"""

GREETING = f"नमस्ते! {CLINIC_NAME} से Priya बोल रही हूँ। मैं आपकी क्या मदद कर सकती हूँ?"
CALL_CONNECTED = "(The phone call has connected.)"
FALLBACK_REPLY ="Sorry, मुझे ठीक से समझ नहीं आया। क्या आप फिर से बोल सकते हैं?"


def clean_for_speech(text: str) -> str:
    """Remove markdown and symbols the TTS would read aloud or stumble on."""
    text = re.sub(r"[*_#`>|~]", "", text or "")
    text = re.sub(r"^\s*[-•]\s*", "", text, flags=re.MULTILINE)  # bullet points
    return re.sub(r"\s+", " ", text).strip()


@dataclass
class Reply:
    text: str
    seconds_taken: float


class Receptionist:
    def __init__(self, model: str = config.GEMINI_MODEL, client=None,
                 system_prompt: str = SYSTEM_PROMPT, max_turns: int = 10):
        self.model_name = model
        self.system_prompt = system_prompt
        self.max_turns = max_turns           # 1 turn = caller message + our reply
        self.history: list[dict] = []        # [{"role": "user"|"model", "text": ...}]
        self._client = client                # tests pass a fake here

    @property
    def client(self):
        if self._client is None:
            from google import genai
            self._client = genai.Client(api_key=config.get_gemini_key())
        return self._client

    def greeting(self) -> str:
        """Fixed greeting: instant, and no LLM call needed."""
        self.history.append({"role": "model", "text": GREETING})
        return GREETING

    def reset(self) -> None:
        self.history.clear()

    def mark_interrupted(self) -> None:
        """Tell the model its last reply was cut off, so it doesn't assume
        the caller heard all of it."""
        if self.history and self.history[-1]["role"] == "model":
            self.history[-1]["text"] += " [caller interrupted me here]"

    def _trimmed_history(self) -> list[dict]:
        keep = self.history[-self.max_turns * 2:]
        # Gemini expects the conversation to start with the user.
        if keep and keep[0]["role"] != "user":
            if len(keep) == len(self.history):
                # Nothing was trimmed, so this is our greeting: keep it in context
                # by adding a placeholder user turn before it.
                keep = [{"role": "user", "text": CALL_CONNECTED}] + keep
            else:
                # Trimming cut in the middle of a turn: drop the orphan reply
                keep = keep[1:]
        return keep

    def build_contents(self) -> list:
        from google.genai import types
        return [
            types.Content(role=m["role"], parts=[types.Part.from_text(text=m["text"])])
            for m in self._trimmed_history()
        ]

    def _config(self):
        from google.genai import types
        return types.GenerateContentConfig(
            system_instruction=self.system_prompt,
            temperature=0.4,          # friendly but consistent
            max_output_tokens=150,    # short spoken replies
        )

    def _add_user(self, user_text: str) -> None:
        user_text = (user_text or "").strip()
        if not user_text:
            raise ValueError("Caller said nothing.")
        self.history.append({"role": "user", "text": user_text})

    def reply(self, user_text: str) -> Reply:
        """Wait for the whole reply, then return it (B2 behaviour)."""
        self._add_user(user_text)
        start = time.perf_counter()
        response = self.client.models.generate_content(
            model=self.model_name, contents=self.build_contents(), config=self._config(),
        )
        text = clean_for_speech(getattr(response, "text", "") or "") or FALLBACK_REPLY
        self.history.append({"role": "model", "text": text})
        return Reply(text=text, seconds_taken=time.perf_counter() - start)

    def reply_stream(self, user_text: str) -> Iterator[str]:
        """Yield the reply in small text chunks AS GEMINI WRITES THEM (B3).

        The full reply is saved to history once the stream finishes.
        """
        self._add_user(user_text)
        stream = self.client.models.generate_content_stream(
            model=self.model_name, contents=self.build_contents(), config=self._config(),
        )
        parts: list[str] = []
        try:
            for chunk in stream:
                text = getattr(chunk, "text", "") or ""
                if text:
                    parts.append(text)
                    yield text
            if not parts:
                parts.append(FALLBACK_REPLY)
                yield FALLBACK_REPLY
        finally:
            # Runs even if the caller stops listening early: memory stays consistent
            full = clean_for_speech("".join(parts)) or FALLBACK_REPLY
            self.history.append({"role": "model", "text": full})
