"""B1 step 3: make the receptionist speak, with Edge TTS and/or Gemini TTS.

Examples:
    python tts_demo.py                           # Hindi greeting, both engines
    python tts_demo.py --preset en               # English greeting
    python tts_demo.py --preset hinglish         # mixed Hindi + English
    python tts_demo.py --text "Your slot is booked." --engine edge --edge-voice en-male
    python tts_demo.py --engine gemini --gemini-voice Puck --style "cheerful and fast"
    python tts_demo.py --list-voices
"""

import argparse
import sys

from voice import config
from voice.tts import EDGE_VOICES, GEMINI_VOICES, get_engine

PRESETS = {
    "en": "Good evening! Thank you for calling Sharma Dental Clinic. How may I help you today?",
    "hi": "नमस्ते! शर्मा डेंटल क्लिनिक में आपका स्वागत है। मैं आपकी क्या मदद कर सकती हूँ?",
    # Hinglish written the way B5 will generate it: Hindi in Devanagari, English in Latin
    "hinglish": "आपका appointment कल शाम 5 बजे confirm हो गया है। क्या मैं और कुछ help कर सकती हूँ?",
}


def main() -> int:
    parser = argparse.ArgumentParser(description="Compare text-to-speech engines.")
    parser.add_argument("--engine", choices=["edge", "gemini", "both"], default="both")
    parser.add_argument("--preset", choices=list(PRESETS), default="hi")
    parser.add_argument("--text", help="custom text (overrides --preset)")
    parser.add_argument("--edge-voice", help=f"alias ({', '.join(EDGE_VOICES)}) or full name")
    parser.add_argument("--gemini-voice", default=config.GEMINI_TTS_VOICE)
    parser.add_argument("--style", help="Gemini only: how to speak, e.g. 'calm and slow'")
    parser.add_argument("--rate", default="+0%", help="Edge only: speed, e.g. -10%% or +15%%")
    parser.add_argument("--no-play", action="store_true", help="save files without playing")
    parser.add_argument("--list-voices", action="store_true")
    args = parser.parse_args()

    if args.list_voices:
        print("Edge voices:")
        for alias, name in EDGE_VOICES.items():
            print(f"  {alias:<10} -> {name}")
        print("Gemini voices (some of 30):", ", ".join(GEMINI_VOICES))
        return 0

    text = args.text or PRESETS[args.preset]
    name = "custom" if args.text else args.preset
    # Pick a matching Edge voice for the language unless the user chose one
    edge_voice = args.edge_voice or ("en-female" if name == "en" else "hi-female")

    config.ensure_dirs()
    print(f"\nText: {text}")
    engines = ["edge", "gemini"] if args.engine == "both" else [args.engine]

    results, failed = [], 0
    for engine_name in engines:
        voice = edge_voice if engine_name == "edge" else args.gemini_voice
        print(f"\n[{engine_name}] speaking with voice '{voice}'...")
        try:
            speech = get_engine(engine_name).synthesize(
                text, voice=voice, rate=args.rate, style=args.style
            )
            path = speech.save(config.OUTPUTS_DIR / f"{engine_name}_{name}.wav")
            results.append(speech)
            print(f"  Generated {speech.duration:.1f} s of audio in "
                  f"{speech.seconds_taken:.2f} s ({speech.speed_factor:.1f}x real time)")
            print(f"  Saved: {path}")
            if not args.no_play:
                speech.play()
        except ValueError as e:
            print(f"  ERROR: {e}")
            failed += 1
        except Exception as e:  # network, quota, wrong voice name...
            print(f"  FAILED: {type(e).__name__}: {e}")
            failed += 1

    if len(results) > 1:
        print("\n" + "=" * 70)
        print(f"{'Engine':<34}{'Voice':<20}{'Gen (s)':<9}{'Audio (s)':<10}")
        print("-" * 70)
        for s in results:
            print(f"{s.engine:<34}{s.voice:<20}{s.seconds_taken:<9.2f}{s.duration:<10.1f}")
        print("=" * 70)

    return 1 if failed == len(engines) else 0


if __name__ == "__main__":
    sys.exit(main())
