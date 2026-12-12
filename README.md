# AI Voice Receptionist (Hindi + English)

A voice AI receptionist that can listen, understand, and reply in Hindi, English,
and the Hinglish mix people actually speak. It handles appointment slots, bookings
and FAQs, and answers a real phone line.

## Roadmap

| Phase | What gets built | Status |
|-------|-----------------|--------|
| B1 | Speech-to-text + text-to-speech basics | In progress |
| B2 | Voice loop (listen → think → speak) | — |
| B3 | Real-time streaming (low latency) | — |
| B4 | Receptionist tools: slots, booking, FAQs | — |
| B5 | Hindi–English code-switching | — |
| B6 | Phone line (Twilio) + deploy | — |
| Finale | Voice interface on [JobHunt Agent](https://github.com/aryayas/jobhunt-agent) | — |

## Tech stack

- **LLM:** Google Gemini (`google-genai`)
- **Speech-to-text:** faster-whisper (local) and Gemini audio (cloud)
- **Text-to-speech:** edge-tts (Hindi + Indian English neural voices) and Gemini TTS
- **Audio I/O:** sounddevice, soundfile, numpy

## Setup (Windows, Git Bash)

```bash
git clone https://github.com/aryayas/voice-receptionist.git
cd voice-receptionist
py -3.14 -m venv .venv
source .venv/Scripts/activate
pip install -r requirements.txt
cp .env.example .env        # then paste your GEMINI_API_KEY into .env
python check_setup.py       # checks Python, packages, mic, speakers, Gemini
pytest -v
```

## Project layout

```
voice-receptionist/
├── voice/            # the package (all real code lives here)
│   └── config.py     # settings loaded from .env
├── tests/            # pytest tests (no hardware or internet needed)
├── audio/
│   ├── samples/      # your recordings (git-ignored)
│   └── outputs/      # generated speech (git-ignored)
└── check_setup.py    # one-shot environment check
```
