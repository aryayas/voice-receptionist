"""Talk to Priya, the clinic receptionist. Hear -> think -> speak, in a loop.

B3: replies are STREAMED by default - Priya starts speaking her first sentence
while Gemini is still writing the rest. Use --no-stream to compare with B2.
--barge-in lets you interrupt her mid-sentence (use headphones for best results).
B4: Priya uses tools to check real slots and book appointments (data/clinic.db).
B5: tracks the caller's language (Hindi / English / Hinglish) and adapts to it.

Examples:
    python voice_chat.py                       # mic + Whisper + Edge, streaming
    python voice_chat.py --no-stream           # B2 behaviour, for comparison
    python voice_chat.py --stt gemini          # Gemini transcribes instead
    python voice_chat.py --stt fallback        # Gemini, with Whisper if Gemini fails
    python voice_chat.py --tts gemini          # Gemini speaks instead
    python voice_chat.py --keyboard            # type, Priya speaks
    python voice_chat.py --keyboard --mute     # pure text chat (watch the text stream in)
    python voice_chat.py --barge-in            # interrupt Priya (laptop speakers)
    python voice_chat.py --barge-in --barge-factor 1.5   # with headphones: more sensitive
    python voice_chat.py --no-tools            # B3 behaviour: no calendar access
    python clinic_admin.py list                # see what Priya booked

Say "bye" (or "alvida") to end the call. Ctrl+C also stops it.
"""

import argparse
import sys

from voice import bargein
from voice.clinic import ClinicCalendar
from voice.tools import Toolbox
from voice import stt as stt_module
from voice import tts as tts_module
from voice.agent import (KeyboardInput, MicInput, PrintOutput, SpeakerOutput,
                         VoiceAgent)
from voice.brain import Receptionist


def print_turn_timing(turn) -> None:
    t = turn.timings
    if turn.streamed:
        line = (f"stt={t.get('stt', 0):.2f}s  first_token={t.get('first_token', 0):.2f}s  "
                f"first_audio={t.get('first_audio', 0):.2f}s  llm_done={t.get('llm_done', 0):.2f}s  "
                f"sentences={t.get('sentences', '-')}")
    else:
        line = "  ".join(f"{k}={t.get(k, 0):.2f}s" for k in ["listen", "stt", "llm", "tts", "playback"])
    if turn.interrupted:
        line += "  INTERRUPTED"
    line += f"  lang={turn.language}"
    print(f"  [timing] {line}")
    print(f"  [wait]   caller waited {turn.response_latency:.2f}s in silence\n")


def print_summary(turns) -> None:
    talk = [t for t in turns if not t.ended]  # goodbye turns skip the LLM
    if not talk:
        return
    lat = [t.response_latency for t in talk]
    stt = [t.timings.get("stt", 0.0) for t in talk]
    print("\n" + "=" * 60)
    mode = "streaming" if talk[0].streamed else "non-streaming"
    print(f" Latency summary: {len(talk)} turn(s), {mode}")
    print("-" * 60)
    print(f"  speech-to-text       avg {sum(stt) / len(stt):.2f}s   max {max(stt):.2f}s")
    if talk[0].streamed:
        ft = [t.timings.get("first_token", 0.0) for t in talk]
        fa = [t.timings.get("first_audio", 0.0) for t in talk]
        print(f"  LLM first token      avg {sum(ft) / len(ft):.2f}s   max {max(ft):.2f}s")
        print(f"  first audio (TTFA)   avg {sum(fa) / len(fa):.2f}s   max {max(fa):.2f}s")
    else:
        for stage, label in [("llm", "LLM full reply"), ("tts", "TTS full reply")]:
            v = [t.timings.get(stage, 0.0) for t in talk]
            print(f"  {label:<20} avg {sum(v) / len(v):.2f}s   max {max(v):.2f}s")
    print(f"  CALLER WAITED        avg {sum(lat) / len(lat):.2f}s   max {max(lat):.2f}s")
    print("=" * 60)
    print(" Target for a natural phone call: under ~1s.")


def main() -> int:
    parser = argparse.ArgumentParser(description="Voice chat with the clinic receptionist.")
    parser.add_argument("--stt", choices=list(stt_module.ENGINES), default="whisper")
    parser.add_argument("--tts", choices=list(tts_module.ENGINES), default="edge")
    parser.add_argument("--keyboard", action="store_true", help="type instead of speaking")
    parser.add_argument("--mute", action="store_true", help="print replies instead of speaking")
    parser.add_argument("--no-stream", action="store_true", help="wait for full replies (B2 mode)")
    parser.add_argument("--barge-in", action="store_true", help="let the caller interrupt Priya")
    parser.add_argument("--barge-factor", type=float, default=4.0,
                        help="how much louder you must be while Priya talks (4 speakers, 1.5 headphones)")
    parser.add_argument("--no-tools", action="store_true", help="no calendar access (B3 mode)")
    parser.add_argument("--quiet-tools", action="store_true", help="don't print tool calls")
    parser.add_argument("--max-turns", type=int, default=20)
    args = parser.parse_args()

    barge_in = args.barge_in
    if barge_in and (args.keyboard or args.mute or args.no_stream):
        print("NOTE: --barge-in needs the mic, the speaker and streaming. Turning it off.")
        barge_in = False

    stt_engine = None if args.keyboard else stt_module.get_engine(args.stt)
    if hasattr(stt_engine, "on_fallback"):
        stt_engine.on_fallback = lambda message: print(f"  [fallback] {message}")
    ears = KeyboardInput() if args.keyboard else MicInput(stt_engine)
    factory = bargein.make_monitor_factory(factor=args.barge_factor) if barge_in else None
    mouth = (PrintOutput() if args.mute
             else SpeakerOutput(tts_module.get_engine(args.tts), barge_in_factory=factory))
    toolbox = None if args.no_tools else Toolbox(ClinicCalendar())
    on_tool = (lambda line: None) if args.quiet_tools else (lambda line: print(f"  [tool] {line}"))
    brain = Receptionist(toolbox=toolbox, on_tool=on_tool,
                         on_error=lambda message: print(f"  [error] {message}"))
    agent = VoiceAgent(ears, brain, mouth, stream=not args.no_stream)

    print("=" * 60)
    print(f" Priya @ Sharma Dental Clinic  |  ears: {'keyboard' if args.keyboard else args.stt}"
          f"  |  voice: {'muted' if args.mute else args.tts}"
          f"  |  {'non-streaming' if args.no_stream else 'streaming'}"
          f"{'  |  barge-in ON' if barge_in else ''}"
          f"  |  tools {'OFF' if args.no_tools else 'ON'}")
    print(" Say 'bye' to end.  Ctrl+C to quit.")
    print("=" * 60)

    try:
        ears.warm_up()
        agent.greet()
        misses = 0
        while len(agent.turns) < args.max_turns:
            turn = agent.run_turn()
            if turn is None:
                misses += 1
                print("  (didn't catch anything)")
                if misses >= 3:
                    print("  No speech 3 times in a row - ending the call.")
                    break
                continue
            misses = 0
            print_turn_timing(turn)
            if turn.ended:
                break
    except KeyboardInterrupt:
        print("\n  Call ended (Ctrl+C).")
    except Exception as e:
        print(f"\n  ERROR: {type(e).__name__}: {e}")
        print_summary(agent.turns)
        return 1

    print_summary(agent.turns)
    return 0


if __name__ == "__main__":
    sys.exit(main())
