# AI Voice Receptionist (Hindi + English)

**Priya** is a voice AI receptionist for a dental clinic. She listens, understands
and replies in **Hindi, English and Hinglish**, checks real appointment slots,
books and cancels appointments, and answers clinic questions by voice.

Built from scratch in Python: speech-to-text, an LLM with tools, text-to-speech,
streaming, barge-in, and a measured approach to Hindi-English code-switching.

## Roadmap

| Phase | What gets built | Status |
|-------|-----------------|--------|
| B1 | Speech-to-text + text-to-speech basics (2 engines each) | ✅ Done |
| B2 | Voice loop: listen → think → speak, turn-taking, memory | ✅ Done |
| B3 | Real-time streaming (time-to-first-audio) + barge-in | ✅ Done |
| B4 | Receptionist tools: slots, booking, cancel, FAQ (function calling + SQLite) | ✅ Done |
| B5 | Hindi–English code-switching + WER evaluation harness | ✅ Done |
| B6 | Phone line (Twilio) + deploy | 🚧 In progress |
| Finale | Voice interface on [JobHunt Agent](https://github.com/aryayas/jobhunt-agent) | — |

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
- **217 tests** that run without a mic, speakers, internet or API key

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
└── evaluation.py  speech-to-text evaluation harness
tests/             pytest suite (fakes for every external service)
eval/              evaluation sentences (recordings are git-ignored)
```
