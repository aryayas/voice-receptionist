"""B2: talk to Priya, the clinic receptionist. Hear -> think -> speak, in a loop.

Examples:
    python voice_chat.py                       # mic + Whisper + Edge voices
    python voice_chat.py --stt gemini          # Gemini transcribes instead
    python voice_chat.py --tts gemini          # Gemini speaks instead
    python voice_chat.py --keyboard            # type, Priya speaks
    python voice_chat.py --keyboard --mute     # pure text chat (fastest way to test the brain)

Say "bye" (or "alvida") to end the call. Ctrl+C also stops it.
"""

import argparse
import sys

from voice import stt as stt_module
from voice import tts as tts_module
from voice.agent import (KeyboardInput, MicInput, PrintOutput, SpeakerOutput,
                         VoiceAgent)
from voice.brain import Receptionist

STAGES = ["listen", "stt", "llm", "tts", "playback"]


def print_turn_timing(turn) -> None:
    parts = "  ".join(f"{k}={turn.timings.get(k, 0):.2f}s" for k in STAGES)
    print(f"  [timing] {parts}  |  response latency = {turn.response_latency:.2f}s\n")


def print_summary(turns) -> None:
    if not turns:
        return
    print("\n" + "=" * 60)
    print(f" Latency summary over {len(turns)} turn(s)")
    print("-" * 60)
    for stage in ["stt", "llm", "tts"]:
        values = [t.timings.get(stage, 0.0) for t in turns]
        print(f"  {stage:<6} avg {sum(values) / len(values):.2f}s   max {max(values):.2f}s")
    lat = [t.response_latency for t in turns]
    print(f"  {'TOTAL':<6} avg {sum(lat) / len(lat):.2f}s   max {max(lat):.2f}s")
    print("=" * 60)
    print(" (A natural phone conversation needs under ~1s. That's B3's job.)")


def main() -> int:
    parser = argparse.ArgumentParser(description="Voice chat with the clinic receptionist.")
    parser.add_argument("--stt", choices=list(stt_module.ENGINES), default="whisper")
    parser.add_argument("--tts", choices=list(tts_module.ENGINES), default="edge")
    parser.add_argument("--keyboard", action="store_true", help="type instead of speaking")
    parser.add_argument("--mute", action="store_true", help="print replies instead of speaking")
    parser.add_argument("--max-turns", type=int, default=20)
    args = parser.parse_args()

    ears = KeyboardInput() if args.keyboard else MicInput(stt_module.get_engine(args.stt))
    mouth = PrintOutput() if args.mute else SpeakerOutput(tts_module.get_engine(args.tts))
    agent = VoiceAgent(ears, Receptionist(), mouth)

    print("=" * 60)
    print(f" Priya @ Sharma Dental Clinic  |  ears: {'keyboard' if args.keyboard else args.stt}"
          f"  |  voice: {'muted' if args.mute else args.tts}")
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
