"""B1 step 2: record (or load) speech and transcribe it with Whisper and/or Gemini.

Examples:
    python stt_demo.py                              # record 5 s, both engines
    python stt_demo.py --seconds 8 --name hinglish  # record 8 s, save as hinglish.wav
    python stt_demo.py --file audio/samples/hinglish.wav --engine whisper
    python stt_demo.py --file audio/samples/hindi.wav --language hi
"""

import argparse
import sys
from datetime import datetime

from voice import audio as audio_utils
from voice import config
from voice.stt import EmptyAudioError, get_engine


def get_audio(args):
    """Return (audio, source_description) from a file or a fresh recording."""
    if args.file:
        audio = audio_utils.load_audio(args.file)
        return audio, args.file

    config.ensure_dirs()
    input(f"\nPress Enter, then speak for {args.seconds} seconds...")
    print("  Recording...")
    audio = audio_utils.record(args.seconds)
    print(f"  Done. Peak level: {audio_utils.peak_level(audio):.2f}")

    name = args.name or datetime.now().strftime("rec_%Y%m%d_%H%M%S")
    path = audio_utils.save_wav(audio, config.SAMPLES_DIR / f"{name}.wav")
    return audio, str(path)


def main() -> int:
    parser = argparse.ArgumentParser(description="Compare speech-to-text engines.")
    parser.add_argument("--engine", choices=["whisper", "gemini", "both"], default="both")
    parser.add_argument("--file", help="transcribe this audio file instead of recording")
    parser.add_argument("--seconds", type=float, default=5, help="recording length")
    parser.add_argument("--name", help="file name for the recording (no extension)")
    parser.add_argument("--language", choices=["hi", "en"], help="force a language")
    args = parser.parse_args()

    try:
        audio, source = get_audio(args)
    except FileNotFoundError as e:
        print(f"ERROR: {e}")
        return 1

    print(f"\nAudio: {source} ({audio_utils.duration(audio):.1f} s)")
    engines = ["whisper", "gemini"] if args.engine == "both" else [args.engine]

    results, failed = [], 0
    for name in engines:
        print(f"\n[{name}] transcribing...")
        try:
            t = get_engine(name).transcribe(audio, language=args.language)
            results.append(t)
            print(f"  Text:     {t.text or '(nothing heard)'}")
            print(f"  Language: {t.language}")
            print(f"  Time:     {t.seconds_taken:.2f} s ({t.speed_factor:.1f}x real time)")
        except EmptyAudioError as e:
            print(f"  SKIPPED: {e}")
            failed += 1
        except Exception as e:  # one engine failing must not stop the other
            print(f"  FAILED: {type(e).__name__}: {e}")
            failed += 1

    if len(results) > 1:
        print("\n" + "=" * 70)
        print(f"{'Engine':<32}{'Lang':<8}{'Time (s)':<10}Text")
        print("-" * 70)
        for t in results:
            print(f"{t.engine:<32}{t.language:<8}{t.seconds_taken:<10.2f}{t.text[:40]}")
        print("=" * 70)

    if audio_utils.peak_level(audio) >= 0.01 and not args.file:
        if input("\nPlay the recording back? [y/N]: ").strip().lower().startswith("y"):
            audio_utils.play(audio)

    return 1 if failed == len(engines) else 0


if __name__ == "__main__":
    sys.exit(main())
