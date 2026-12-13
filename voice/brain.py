"""The receptionist's 'brain': Gemini with a persona, memory, and (B4) tools.

An LLM has no memory between calls. "Memory" is just us re-sending the
whole conversation (history) every time, plus a system prompt that sets
the persona. We trim old turns so requests stay small and fast.

B4 adds a tool loop. In one caller turn, Gemini may ask us to run tools
several times before it is ready to speak:

    caller: "kal shaam cleaning ho sakti hai?"
    Gemini -> call check_availability(date=..., service="cleaning")
    us     -> run it, send back {"available_times": ["16:00", "17:00"]}
    Gemini -> "जी, कल शाम 4 या 5 बजे free है। कौन सा time ठीक रहेगा?"
"""

import json
import re
import time
from dataclasses import dataclass
from typing import Callable, Iterator

from voice import config
from voice.confirm import classify_confirmation
from voice.language import LANGUAGE_NAMES
from voice.tools import describe_call, today_line

CLINIC_NAME = "Sharma Dental Clinic"
MAX_TOOL_ROUNDS = 4  # safety limit: stop if the model keeps calling tools

BASE_PROMPT = f"""You are Priya, the friendly front-desk receptionist at {CLINIC_NAME}, Malviya Nagar, Jaipur.
You are talking to a caller on the PHONE. Everything you write will be spoken aloud.

Clinic facts (only use these, never invent others):
- Open Monday to Saturday, 10 AM to 7 PM, lunch 1 to 2 PM. Closed on Sunday.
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
  Never write Hindi in Latin letters (write "कल आइए", not "kal aaiye"): the Hindi voice
  can't pronounce Romanized Hindi. English words like appointment stay in Latin script.
- Ask only one question at a time.

Safety:
- Never give medical diagnoses or medicine advice; offer an appointment instead.
- For severe pain with swelling, fever, or heavy bleeding, tell them to come in today or
  go to the nearest hospital emergency.
"""

NO_TOOLS_RULES = """
Appointments:
- To book, collect the caller's name, the problem, and a preferred day and time.
- You cannot check the real calendar: say you have noted the request and the clinic
  will call back to confirm. Never claim a slot is confirmed.
"""

TOOL_RULES = """
Appointments (you have tools for the real calendar):
- Work out the exact date yourself from words like kal, parso, Monday, using today's date below.
- ALWAYS call check_availability before offering times. Never invent or guess times.
- Offer at most 2 or 3 times. Tools use 24-hour HH:MM, but say times naturally,
  like "शाम 5 बजे" or "11 AM".
- Collect the patient's name and 10-digit mobile number. Read the number back in groups
  (98290 12345) to confirm it.
- Before booking, read back service, day, date, time and name, and wait for a clear yes.
  Only then call book_appointment.
- After booking, give the booking code, spelling out its letters and digits: S D C 0 0 0 7.
- To cancel or check a booking, use the phone number (and the booking code to cancel).
- If a tool returns an error, explain it simply and offer an alternative.
- For parking, payment, insurance and similar questions, use clinic_faq.
"""

# Kept for B2/B3 code and tests: the prompt without tools
SYSTEM_PROMPT = BASE_PROMPT + NO_TOOLS_RULES

GREETING = f"नमस्ते! {CLINIC_NAME} से Priya बोल रही हूँ। मैं आपकी क्या मदद कर सकती हूँ?"
CALL_CONNECTED = "(The phone call has connected.)"
FALLBACK_REPLY = "Sorry, मुझे ठीक से समझ नहीं आया। क्या आप फिर से बोल सकते हैं?"
# Said while a tool runs, so the caller doesn't hear dead air
FILLER = "एक second, मैं check करती हूँ। "
# Said if Gemini fails (timeout, 503 high demand...), instead of dropping the call
TECH_ISSUE_REPLY = "Sorry, मेरे system में थोड़ी दिक्कत आ रही है। क्या आप एक बार फिर से बोल सकते हैं?"


def _network_errors() -> tuple:
    """Exception types that mean 'Gemini or the network failed', not 'our code is wrong'."""
    from google.genai import errors
    found = [errors.APIError, TimeoutError, ConnectionError]  # ConnectionError covers resets
    # Whichever HTTP library this google-genai version uses, if it's installed
    for module, name in [("httpx2", "HTTPError"), ("httpx", "HTTPError"),
                         ("requests", "RequestException"),
                         ("aiohttp", "ClientError")]:
        try:
            found.append(getattr(__import__(module), name))
        except (ImportError, AttributeError):
            pass
    return tuple(found)


NETWORK_ERRORS = _network_errors()


def clean_for_speech(text: str) -> str:
    """Remove markdown and symbols the TTS would read aloud or stumble on."""
    text = re.sub(r"[*_#`>|~]", "", text or "")
    text = re.sub(r"^\s*[-•]\s*", "", text, flags=re.MULTILINE)  # bullet points
    return re.sub(r"\s+", " ", text).strip()


def response_parts(response) -> list:
    """All parts of the first candidate (text, function calls...). [] if blocked/empty."""
    candidates = getattr(response, "candidates", None) or []
    content = getattr(candidates[0], "content", None) if candidates else None
    return list(getattr(content, "parts", None) or [])


@dataclass
class Reply:
    text: str
    seconds_taken: float


class Receptionist:
    def __init__(self, model: str = config.GEMINI_MODEL, client=None,
                 system_prompt: str | None = None, max_turns: int = 10,
                 toolbox=None, now_fn: Callable | None = None,
                 on_tool: Callable[[str], None] | None = None, filler: str | None = FILLER,
                 on_error: Callable[[str], None] | None = None, greeting: str = GREETING,
                 confirm_tools: set[str] | None = None,
                 tool_fillers: dict[str, str] | None = None, max_output_tokens: int = 300):
        self.model_name = model
        self._fixed_prompt = system_prompt
        self.max_turns = max_turns           # 1 turn = caller message + our reply
        self.history: list[dict] = []        # [{"role": "user"|"model", "text": ...}]
        self.toolbox = toolbox               # None = no tools (B2/B3 behaviour)
        self.now_fn = now_fn
        self.on_tool = on_tool or (lambda line: None)
        self.on_error = on_error or (lambda line: None)
        self.errors: list[str] = []
        self.filler = filler
        self.tool_calls: list[dict] = []     # everything the model asked us to run
        self.caller_language = "unknown"     # set by the agent each turn (B5)
        self.greeting_text = greeting
        self.max_output_tokens = max_output_tokens
        # Finale: tools that CHANGE data only run after the user says yes (checked in code)
        self.confirm_tools = set(confirm_tools or ())
        self.pending: dict | None = None     # an action waiting for the user's yes
        # Finale: a custom "please wait" line for slow tools (e.g. a 1-minute job search)
        self.tool_fillers = dict(tool_fillers or {})
        self._client = client                # tests pass a fake here

    @property
    def client(self):
        if self._client is None:
            from google import genai
            self._client = genai.Client(api_key=config.get_gemini_key(),
                                        http_options=config.gemini_http_options())
        return self._client

    def set_caller_language(self, language: str) -> None:
        self.caller_language = language

    def _language_line(self) -> str:
        name = LANGUAGE_NAMES.get(self.caller_language)
        if not name:
            return ""
        return (f"\nSo far the caller has been speaking {name}. Reply in the same style, "
                "following the script rules above.\n")

    @property
    def system_prompt(self) -> str:
        if self._fixed_prompt is not None:
            return self._fixed_prompt + self._language_line()
        if self.toolbox is None:
            return SYSTEM_PROMPT + self._language_line()
        now = self.now_fn() if self.now_fn else None
        return (BASE_PROMPT + TOOL_RULES + "\n" + today_line(now) + "\n"
                + self._language_line())

    def greeting(self) -> str:
        """Fixed greeting: instant, and no LLM call needed."""
        self.history.append({"role": "model", "text": self.greeting_text})
        return self.greeting_text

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
        kwargs = dict(
            system_instruction=self.system_prompt,
            temperature=0.4,          # friendly but consistent
            max_output_tokens=self.max_output_tokens,  # short spoken replies (+ tool calls)
        )
        if self.toolbox is not None:
            kwargs["tools"] = self.toolbox.declarations()
        return types.GenerateContentConfig(**kwargs)

    def _add_user(self, user_text: str) -> None:
        user_text = (user_text or "").strip()
        if not user_text:
            raise ValueError("Caller said nothing.")
        if self.pending is not None:
            user_text += "\n" + self._resolve_pending(user_text)
        self.history.append({"role": "user", "text": user_text})

    # ------------------------------------------------------------ confirmations (Finale)
    def _resolve_pending(self, user_text: str) -> str:
        """The user just answered "shall I do X?". CODE checks the answer, not the model."""
        action, self.pending = self.pending, None
        name, args = action["name"], action["args"]
        if classify_confirmation(user_text) != "yes":
            self.on_tool(f"{name} NOT run: the user did not clearly say yes")
            return (f"[System note: the user did NOT confirm, so {name} was NOT run. "
                    "Do not run it unless they ask again.]")
        result = self.toolbox.call(name, args)
        self.tool_calls.append({"name": name, "args": args, "result": result})
        self.on_tool("confirmed -> " + describe_call(name, args, result))
        return (f"[System note: the user confirmed. {name} was run. "
                f"Result: {json.dumps(result, ensure_ascii=False, default=str)}. "
                "Tell the user the outcome in one sentence.]")

    def _run_tool(self, name: str, args: dict) -> dict:
        """Run a tool, unless it changes data: then park it until the user says yes."""
        if name in self.confirm_tools:
            if self.pending is not None:
                return {"error": "Another action is already waiting for confirmation. "
                                 "Handle that one first."}
            self.pending = {"name": name, "args": args}
            self.on_tool(f"{name}({args}) is waiting for the user's yes")
            return {"status": "waiting_for_confirmation",
                    "instruction": "This action has NOT been done yet. Ask the user to confirm "
                                   "this exact action by saying yes. Do not call the tool again."}
        result = self.toolbox.call(name, args)
        self.tool_calls.append({"name": name, "args": args, "result": result})
        self.on_tool(describe_call(name, args, result))
        return result

    # ------------------------------------------------------------ the core loop
    def _generate(self, stream: bool) -> Iterator[str]:
        """Yield spoken text. Runs tools in between whenever Gemini asks for them."""
        from google.genai import types

        client = self.client               # a missing API key should fail loudly, here
        contents = self.build_contents()   # history + this turn's tool exchanges
        config_ = self._config()
        spoken: list[str] = []
        filler_said = False
        try:
            for _ in range(MAX_TOOL_ROUNDS + 1):
                if stream:
                    responses = client.models.generate_content_stream(
                        model=self.model_name, contents=contents, config=config_)
                else:
                    # A list-of-one, created lazily so errors land in the try below
                    responses = (client.models.generate_content(
                        model=self.model_name, contents=contents, config=config_) for _ in [0])

                model_parts, calls, text_this_round = [], [], False
                try:
                    for response in responses:
                        for part in response_parts(response):
                            model_parts.append(part)  # keep everything, incl. thought signatures
                            if getattr(part, "function_call", None):
                                calls.append(part.function_call)
                            elif getattr(part, "text", None) and not getattr(part, "thought", False):
                                text_this_round = True
                                spoken.append(part.text)
                                yield part.text
                except NETWORK_ERRORS as e:
                    # Network/API failure (timeout, 503...). Keep the call alive.
                    # Bugs in OUR code (TypeError etc.) are not caught: they must surface.
                    message = f"{type(e).__name__}: {str(e)[:120]}"
                    self.errors.append(message)
                    self.on_error(message)
                    if not text_this_round:
                        spoken.append(TECH_ISSUE_REPLY)
                        yield TECH_ISSUE_REPLY
                    return

                if not calls or self.toolbox is None:
                    break

                # Fill the silence while the tools run (only once per turn).
                # Slow tools get their own line ("this takes about a minute").
                filler = next((self.tool_fillers[c.name] for c in calls
                               if c.name in self.tool_fillers), self.filler)
                only_confirmations = all(c.name in self.confirm_tools for c in calls)
                if filler and not filler_said and not text_this_round and not only_confirmations:
                    filler_said = True
                    spoken.append(filler)
                    yield filler

                # Send back: the model's request + our results, then ask again
                contents.append(types.Content(role="model", parts=model_parts))
                results = []
                for call in calls:
                    result = self._run_tool(call.name, dict(call.args or {}))
                    results.append(types.Part.from_function_response(name=call.name, response=result))
                contents.append(types.Content(role="user", parts=results))

            fillers = {self.filler, *self.tool_fillers.values()}
            if not any(s.strip() for s in spoken if s not in fillers):
                spoken.append(FALLBACK_REPLY)
                yield FALLBACK_REPLY
        finally:
            # Runs even if the caller interrupts: memory stays consistent
            full = clean_for_speech("".join(spoken)) or FALLBACK_REPLY
            self.history.append({"role": "model", "text": full})

    def reply(self, user_text: str) -> Reply:
        """Wait for the whole reply, then return it (B2 behaviour)."""
        self._add_user(user_text)
        start = time.perf_counter()
        text = clean_for_speech("".join(self._generate(stream=False))) or FALLBACK_REPLY
        return Reply(text=text, seconds_taken=time.perf_counter() - start)

    def reply_stream(self, user_text: str) -> Iterator[str]:
        """Yield the reply in small text chunks AS GEMINI WRITES THEM (B3)."""
        self._add_user(user_text)
        yield from self._generate(stream=True)
