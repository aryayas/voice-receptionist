"""B6: run Priya as a phone server.

    python serve.py                    # http://localhost:8000  (browser dialer)
    python serve.py --stt fallback     # Gemini transcription, Whisper if it fails
    python serve.py --port 8080

To let OTHER people call (from their phone's browser, or a Twilio number):
    cloudflared tunnel --url http://localhost:8000
and share the https://....trycloudflare.com link it prints, plus the PIN.

Twilio (optional, B6 part 2): point your number's "A call comes in" webhook to
    https://<your-tunnel>/twilio/voice   (HTTP POST)
and put TWILIO_AUTH_TOKEN in .env so fake webhooks are rejected.
"""

import argparse
import os
import secrets
import sys

from voice import stt as stt_module
from voice import tts as tts_module
from voice.agent import MicInput, SpeakerOutput, VoiceAgent
from voice.brain import Receptionist
from voice.clinic import ClinicCalendar
from voice.phone import LockedSTT, PhoneLine, call_logger, run_call
from voice.server import Settings, create_app
from voice.tools import Toolbox


def build_call_runner(stt_name: str, tts_name: str, barge_factor: float):
    """Load the heavy things ONCE; give every call its own brain and memory."""
    stt = LockedSTT(stt_module.get_engine(stt_name))  # one Whisper model, shared safely
    if hasattr(stt.inner, "on_fallback"):
        stt.inner.on_fallback = lambda message: print(f"[fallback] {message}")
    if stt.name in ("whisper", "gemini+whisper"):
        print("Loading Whisper (first time can take a minute)...")
        _ = stt.model
    tts = tts_module.get_engine(tts_name)
    toolbox = Toolbox(ClinicCalendar())  # one appointment book for all callers

    def run(line: PhoneLine) -> None:
        log = call_logger(line, line.stream_sid[-6:])
        brain = Receptionist(toolbox=toolbox, on_tool=lambda m: log(f"[tool] {m}"),
                             on_error=lambda m: log(f"[error] {m}"))
        ears = MicInput(stt, record_fn=line.record_until_silence)
        mouth = SpeakerOutput(tts, play_fn=line.play, log=log,
                              barge_in_factory=line.barge_in_factory(factor=barge_factor))
        agent = VoiceAgent(ears, brain, mouth, log=log)
        run_call(agent, line, log=log)

    return run


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Priya as a phone server.")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--host", default="127.0.0.1", help="127.0.0.1 = only via tunnel/localhost")
    parser.add_argument("--stt", choices=list(stt_module.ENGINES), default="whisper")
    parser.add_argument("--tts", choices=list(tts_module.ENGINES), default="edge")
    parser.add_argument("--barge-factor", type=float, default=2.0,
                        help="how much louder than line noise an interruption must be")
    args = parser.parse_args()

    import uvicorn

    settings = Settings()
    if not settings.pin:
        settings.pin = f"{secrets.randbelow(10000):04d}"
        print(f"\n  No PHONE_PIN in .env, so this session's PIN is: {settings.pin}\n")
    if not settings.twilio_auth_token:
        print("  (Twilio webhook signatures OFF: set TWILIO_AUTH_TOKEN before using a real number)")

    app = create_app(build_call_runner(args.stt, args.tts, args.barge_factor), settings)
    print(f"\n  Priya is answering at http://localhost:{args.port}")
    print(f"  Public link:  cloudflared tunnel --url http://localhost:{args.port}\n")
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning",
                proxy_headers=True, forwarded_allow_ips="*")
    return 0


if __name__ == "__main__":
    os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
    sys.exit(main())
