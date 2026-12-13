# AI Voice Receptionist (Hindi + English)

**Priya** is a voice AI receptionist for a dental clinic. She listens, understands
and replies in **Hindi, English and Hinglish**, checks real appointment slots,
books and cancels appointments, and answers clinic questions by voice.

Built from scratch in Python: speech-to-text, an LLM with tools, text-to-speech,
streaming, barge-in, a measured approach to Hindi-English code-switching, and a
phone server anyone can call from a browser.

The same voice stack also powers **Disha**, a voice interface for my
[JobHunt Agent](https://github.com/aryayas/jobhunt-agent): she runs its multi-agent team over
**MCP**, reads the draft email aloud, and approves it only after a spoken "yes".

## Architecture

```mermaid
flowchart LR
    C((Caller)) -->|mic, browser or phone| E
    subgraph Agent["Voice agent (same code for every channel)"]
        E["👂 Ears<br/>endpointing + speech-to-text<br/>Whisper / Gemini"] --> B["🧠 Brain<br/>Gemini: persona, memory,<br/>tool loop, language tracking"]
        B -->|sentences, streamed| M["🗣️ Mouth<br/>text-to-speech<br/>Edge / Gemini"]
    end
    M -->|audio| C
    B <-->|function calling| K[("🦷 Clinic calendar<br/>SQLite")]
    B <-->|MCP over stdio| J["🤖 JobHunt Agent<br/>(its own venv)"]
```

The agent only talks to "ears" and "mouth" objects. The microphone, the keyboard,
test fakes and a phone line are all just different ears and mouths, so the phone
server (B6) and Disha (Finale) needed **no changes** to the agent, brain or speech code.

## Roadmap

| Phase | What gets built | Status |
|-------|-----------------|--------|
| B1 | Speech-to-text + text-to-speech basics (2 engines each) | ✅ Done |
| B2 | Voice loop: listen → think → speak, turn-taking, memory | ✅ Done |
| B3 | Real-time streaming (time-to-first-audio) + barge-in | ✅ Done |
| B4 | Receptionist tools: slots, booking, cancel, FAQ (function calling + SQLite) | ✅ Done |
| B5 | Hindi–English code-switching + WER evaluation harness | ✅ Done |
| B6 | Phone server (Twilio Media Streams protocol) + browser dialer + public link | ✅ Done |
| Finale | Disha: voice interface for [JobHunt Agent](https://github.com/aryayas/jobhunt-agent) over MCP | ✅ Done |

## Results: Hinglish speech recognition

Same 10 recordings (Hindi, English and Hinglish clinic phrases), scored with
Word Error Rate (lower is better). Spelling-only differences (पाँच = पांच = 5)
are not counted as errors.

| Setup | WER | Hindi | English | Hinglish |
|---|---|---|---|---|
| Whisper base, plain (B1) | 93.9% | 100% | 10.8% | 123.6% |
| Whisper base + vocabulary prompt (B5) | 32.1% | 54.2% | 15.3% | 25.6% |
| Whisper small, plain | 59.1% | 41.7% | 10.8% | 88.8% |
| Whisper small + Hindi vocabulary prompt (B5) | 9.5% | 4.2% | 15.3% | 10.4% |
| **Whisper small + language-matched prompt (B5.1)** | **6.5%** | **4.2%** | **0.0%** | **10.4%** |

What the evaluation showed:
- Plain Whisper often wrote Hindi in **Urdu script** or **Romanized** letters. A short
  example sentence in Devanagari (passed as Whisper's `initial_prompt`) fixed the script.
- Forcing `language="hi"` alone did nothing on `base`, but helped on `small`.
- The Hindi example hurt English ("Hi" → "है"), so English callers now get an English example.
- Gemini was very accurate on Hindi when it responded, but timed out or returned
  503 errors under load, so Gemini speech-to-text falls back to local Whisper.

## Features

- **Two engines per stage:** local Whisper or Gemini (speech-to-text), Edge or Gemini
  voices (text-to-speech), with automatic fallback
- **Turn-taking:** energy-based endpointing that adapts to room noise
- **Streaming:** Priya starts speaking her first sentence while the rest is generated
- **Barge-in:** interrupt Priya mid-sentence; your words become the next turn
- **Function calling:** Gemini checks slots, books, finds and cancels appointments
  through validated tools; the calendar's rules live in code, not the prompt
- **Code-switching:** one script convention (Hindi in Devanagari, English in Latin),
  loanword normalization, Romanized-Hindi detection, per-call language tracking
- **Resilience:** Gemini timeouts and 503s produce an apology instead of a dropped call
- **Phone server:** Twilio's Media Streams protocol (8 kHz mu-law over WebSocket), with
  Twilio signature checks, one-time call tokens, a PIN, and a limit on calls at once
- **Browser dialer:** call Priya from any phone's browser through a free Cloudflare tunnel;
  it speaks the same protocol as Twilio, so it tests the real phone path
- **MCP client:** discovers and calls tools from another program in another venv
- **Spoken confirmation in code:** actions that change data wait for an explicit "yes",
  checked by code, not by the LLM
- **330 tests** that run without a mic, speakers, internet or API key, including a complete
  simulated phone call and a real MCP round trip

## Phone line (B6)

```bash
python serve.py                               # http://localhost:8000, prints a PIN
cloudflared tunnel --url http://localhost:8000  # public https link for any phone browser
```

- Phone audio is **8 kHz G.711 mu-law**, 20 ms per WebSocket message. The codec is
  implemented with numpy (Python 3.13 removed `audioop`) and matches the browser's
  JavaScript codec byte for byte.
- Text-to-speech audio is **low-pass filtered before downsampling** 24 kHz → 8 kHz, to avoid aliasing.
- Twilio `mark` messages tell Priya when her audio has actually played; `clear` cuts it
  off instantly on barge-in. Phones cancel their own echo, so barge-in works better than
  on laptop speakers.
- Each call's agent runs in its own thread; the WebSocket stays in the async event loop.

## Disha: voice interface for JobHunt Agent (Finale)

```bash
python jobhunt_voice.py                   # mic + speakers
python jobhunt_voice.py --keyboard --mute # text only
python serve.py --persona jobhunt         # call her from your phone (PIN required)
```

> "Koi naya AI engineer job dhoondo aur email draft karo" → *(about a minute)* →
> "FullStack mein AI Machine Learning Engineer ka role mila hai…" →
> "Approve kar do" → "हाँ" → saved to the outbox, tracker updated.

- JobHunt needs LangGraph and Tavily; this project needs Whisper and Edge. Instead of mixing
  dependencies, Disha starts JobHunt's **MCP server with JobHunt's own Python** and talks
  to it over stdin/stdout. Tools are **discovered at runtime**, not hard-coded.
- The MCP client library is async and the agent is blocking code, so the session runs in
  its own thread and event loop (`run_coroutine_threadsafe`).
- `review_draft` and `update_application_status` change real data, so the brain **parks**
  them and only runs them when code hears an explicit yes. "Haan, abhi mat karo" counts as no.

## Problems I hit and fixed

- **Whisper wrote Hindi in Urdu script.** Hindi and Urdu sound almost identical. Forcing
  `language="hi"` didn't help on `base`; a Devanagari example sentence as the prompt did.
- **The Hindi example broke English.** "Hi" became "है". Fixed by matching the example to
  the caller's language. English WER went from 15.3% to 0%.
- **Gemini timed out on every call during one evaluation run.** Waiting 47 s is useless on
  a phone call, so Gemini now has a 10 s timeout, and speech-to-text falls back to local Whisper.
- **Priya interrupted herself.** On laptop speakers the mic hears her voice. Barge-in now
  needs louder, longer speech while she talks; headphones remove the echo completely.
- **Gemini TTS returned 404 "model not found".** The model only exists on the `v1beta`
  API version, as the error message suggested.
- **Tests passed on my machine but failed on a fresh setup.** FastAPI's form parsing needs
  `python-multipart`, which wasn't a dependency. Twilio's webhook form is now parsed with
  the standard library instead.
- **JobHunt's search crashed with `[Errno 9] Bad file descriptor`.** Over MCP, stdout is
  the protocol channel, so the agents' progress prints were redirected to stderr, and on
  Windows that stderr handle was unusable. Fixed on both sides: the server logs to a file
  and treats stderr as optional; the client gives the server a log file and shows it live.
- **JobHunt's web search crashed on a bad query.** Tavily rejected a query made only of
  `site:` operators. `web_search` now returns the error to the agent so it rewrites the query.

## Setup (Windows, Git Bash)

```bash
git clone https://github.com/aryayas/voice-receptionist.git
cd voice-receptionist
py -3.14 -m venv .venv
source .venv/Scripts/activate
pip install -r requirements.txt
cp .env.example .env        # then paste your GEMINI_API_KEY
python check_setup.py       # checks Python, packages, mic, speakers, Gemini
python -m pytest -v
```

## Try it

```bash
python voice_chat.py                    # talk to Priya (mic + speakers)
python voice_chat.py --keyboard --mute  # text-only chat
python voice_chat.py --barge-in         # interrupt her mid-sentence
python clinic_admin.py seed             # sample bookings
python clinic_admin.py list             # see the appointment book
python eval_stt.py record               # record the evaluation set once
python eval_stt.py run --show           # score every speech-to-text setup
python serve.py                         # phone server + browser dialer
python jobhunt_voice.py                 # Disha, voice interface for JobHunt Agent
```

## Project layout

```
voice/
├── config.py      settings from .env
├── audio.py       record, play, save, resample
├── stt.py         Whisper / Gemini / fallback speech-to-text
├── tts.py         Edge / Gemini text-to-speech
├── listen.py      endpointing (when has the caller finished?)
├── brain.py       Gemini persona, memory, tool loop
├── tools.py       function-calling tools for Gemini
├── clinic.py      services, opening hours, SQLite appointment book
├── streaming.py   LLM -> TTS -> speaker pipeline (threads + queues)
├── bargein.py     interruption detection while Priya speaks
├── agent.py       the voice loop (ears / brain / mouth)
├── language.py    Hinglish normalization, language detection, WER
├── evaluation.py  speech-to-text evaluation harness
├── telephony.py   G.711 mu-law, resampling, Twilio Media Streams messages
├── phone.py       a phone call as ears + mouth (PhoneLine)
├── server.py      FastAPI: Twilio webhook, call WebSocket, browser dialer
├── confirm.py     did the user clearly say yes?
├── mcp_tools.py   use another program's tools over MCP
├── jobhunt.py     Disha: persona + JobHunt MCP connection
└── static/phone.html  the browser dialer
tests/             pytest suite (fakes for every external service)
eval/              evaluation sentences (recordings are git-ignored)
```

## How I built it

I built this as a learning project, phase by phase, using Claude as a pair programmer
and tutor. I ran, debugged, measured and reviewed every step myself on my own machine.
