"""Finale: talk to your JobHunt Agent by voice.

Disha uses JobHunt's tools over MCP. JobHunt runs in its OWN venv, started
automatically from your jobhunt-agent folder (set JOBHUNT_DIR in .env if it
isn't at ~/jobhunt-agent).

Examples:
    python jobhunt_voice.py                      # mic + speaker
    python jobhunt_voice.py --keyboard --mute    # type, read replies (fastest test)
    python jobhunt_voice.py --stt fallback       # Gemini transcription, Whisper backup

Try: "Mere tracker mein kitni jobs hain?"
     "Koi naya AI engineer job dhoondo aur email draft karo"
     "Email padh ke sunao"  ->  "Approve kar do"  ->  "haan"
"""

import argparse
import sys

from voice import jobhunt
from voice import stt as stt_module
from voice import tts as tts_module
from voice.agent import KeyboardInput, MicInput, PrintOutput, SpeakerOutput, VoiceAgent
from voice_chat import print_summary, print_turn_timing


def main() -> int:
    parser = argparse.ArgumentParser(description="Voice interface for JobHunt Agent.")
    parser.add_argument("--stt", choices=list(stt_module.ENGINES), default="whisper")
    parser.add_argument("--tts", choices=list(tts_module.ENGINES), default="edge")
    parser.add_argument("--keyboard", action="store_true", help="type instead of speaking")
    parser.add_argument("--mute", action="store_true", help="print replies instead of speaking")
    parser.add_argument("--no-stream", action="store_true")
    parser.add_argument("--jobhunt-dir", default=jobhunt.DEFAULT_JOBHUNT_DIR)
    parser.add_argument("--max-turns", type=int, default=30)
    args = parser.parse_args()

    print("Connecting to JobHunt over MCP...")
    try:
        toolbox = jobhunt.jobhunt_toolbox(args.jobhunt_dir, log=lambda m: print(f"  [mcp] {m}"),
                                          on_server_log=lambda m: print(f"  [jobhunt] {m}"))
        toolbox.start()
    except (FileNotFoundError, RuntimeError, TimeoutError) as e:
        print(f"  ERROR: {e}")
        return 1

    try:
        stt_engine = None if args.keyboard else stt_module.get_engine(args.stt)
        if hasattr(stt_engine, "on_fallback"):
            stt_engine.on_fallback = lambda message: print(f"  [fallback] {message}")
        ears = KeyboardInput() if args.keyboard else MicInput(stt_engine)
        mouth = (PrintOutput(name="Disha") if args.mute
                 else SpeakerOutput(tts_module.get_engine(args.tts), name="Disha"))
        brain = jobhunt.build_brain(toolbox, on_tool=lambda m: print(f"  [tool] {m}"),
                                    on_error=lambda m: print(f"  [error] {m}"))
        agent = VoiceAgent(ears, brain, mouth, stream=not args.no_stream, name="Disha")

        print("=" * 60)
        print(" Disha · voice interface for JobHunt Agent · say 'bye' to end")
        print("=" * 60)
        ears.warm_up()
        agent.greet()
        misses = 0
        while len(agent.turns) < args.max_turns:
            turn = agent.run_turn()
            if turn is None:
                misses += 1
                if misses >= 3:
                    break
                continue
            misses = 0
            print_turn_timing(turn)
            if turn.ended:
                break
    except KeyboardInterrupt:
        print("\n  Ended (Ctrl+C).")
    finally:
        toolbox.close()  # stops JobHunt's MCP server process
    print_summary(agent.turns if "agent" in locals() else [])
    return 0


if __name__ == "__main__":
    sys.exit(main())
