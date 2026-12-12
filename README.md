# AI Voice Receptionist (Hindi + English)

A voice AI receptionist that listens, understands, and replies in Hindi, English,
and Hinglish — handles appointment slots, bookings and FAQs over a real phone line.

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
- **Text-to-speech:** edge-tts (Hindi + Indian English voices) and Gemini TTS
- **Audio I/O:** sounddevice, soundfile, numpy

## Setup (Windows, Git Bash)

~~~bash
git clone https://github.com/aryayas/voice-receptionist.git
cd voice-receptionist
py -3.14 -m venv .venv
source .venv/Scripts/activate
pip install -r requirements.txt
cp .env.example .env        # then paste your GEMINI_API_KEY
python check_setup.py
python -m pytest -v
~~~
