"""B5: measure speech-to-text accuracy on Hindi, English and Hinglish.

Step 1 - record the test sentences once (saved in eval/audio/, git-ignored):
    python eval_stt.py record
    python eval_stt.py record --only mix3      # re-record one sentence

Step 2 - score every setup on the same recordings:
    python eval_stt.py run                     # all setups
    python eval_stt.py run --setups whisper    # only the Whisper setups
    python eval_stt.py run --show              # also print every transcript
    WHISPER_MODEL=small python eval_stt.py run # try another Whisper size

Other:
    python eval_stt.py list                    # sentences + which are recorded

WER = Word Error Rate (lower is better). 0% = perfect, 20% = 1 word in 5 wrong.
"""

import argparse
import sys
from datetime import datetime

from voice import audio as audio_utils
from voice import evaluation as ev
from voice import listen
from voice.language import VOCAB_PROMPT
from voice.stt import FallbackSTT, GeminiSTT, WhisperSTT


def load_or_none(item):
    path = ev.audio_path(item)
    return audio_utils.load_audio(path) if path.exists() else None


def cmd_list(items) -> None:
    for item in items:
        mark = "recorded" if ev.audio_path(item).exists() else "  -     "
        print(f"  {item['id']:<6}{item['language']:<7}{mark}  {item['text']}")


def cmd_record(items, only=None, redo=False) -> int:
    ev.EVAL_AUDIO_DIR.mkdir(parents=True, exist_ok=True)
    todo = [i for i in items if (only is None or i["id"] == only)]
    if not todo:
        print(f"  No sentence with id '{only}'. Run: python eval_stt.py list")
        return 1
    print("  Read each sentence naturally, as you would on a phone call.")
    print("  Recording stops by itself when you finish speaking.\n")
    for item in todo:
        path = ev.audio_path(item)
        if path.exists() and not redo and only is None:
            print(f"  {item['id']}: already recorded (use --redo to record again)")
            continue
        print(f"\n  [{item['id']}] {item['text']}")
        input("  Press Enter, then read it aloud...")
        audio = listen.record_until_silence()
        if len(audio) == 0:
            print("  Didn't hear anything - skipped. Run the command again to retry.")
            continue
        audio_utils.save_wav(audio, path)
        print(f"  Saved {audio_utils.duration(audio):.1f}s -> {path.name}")
    return 0


def build_setups(which: str) -> list[ev.EvalConfig]:
    setups = []
    if which in ("all", "whisper"):
        shared = WhisperSTT()          # load the model ONCE, share it between setups
        model = shared.model
        plain = WhisperSTT(model=model, initial_prompt=None, normalize=False)
        vocab = WhisperSTT(model=model, initial_prompt=VOCAB_PROMPT)     # Hindi example for all
        auto = WhisperSTT(model=model)                                   # example matches language

        # B1 behaviour: Whisper guesses the language itself
        setups.append(ev.EvalConfig(
            "whisper (B1 plain)", lambda a, item: plain.transcribe(a).text))
        # B5 tracker behaviour: Hindi/Hinglish callers -> force 'hi'
        force = lambda item: "en" if item["language"] == "en" else "hi"  # noqa: E731
        setups.append(ev.EvalConfig(
            "whisper + force hi", lambda a, item: plain.transcribe(a, language=force(item)).text))
        setups.append(ev.EvalConfig(
            "whisper + hi + vocab (B5)", lambda a, item: vocab.transcribe(a, language=force(item)).text))
        setups.append(ev.EvalConfig(
            "whisper + lang vocab (B5.1)", lambda a, item: auto.transcribe(a, language=force(item)).text))
    if which in ("all", "gemini"):
        gemini = GeminiSTT()
        setups.append(ev.EvalConfig("gemini (B5 prompt)", lambda a, item: gemini.transcribe(a).text))
    if which == "all":
        fallback = FallbackSTT(primary=gemini, backup=auto)
        setups.append(ev.EvalConfig(
            "gemini -> whisper fallback", lambda a, item: fallback.transcribe(a, language=force(item)).text))
    return setups


def cmd_run(items, which: str, show: bool) -> int:
    recorded = [i for i in items if ev.audio_path(i).exists()]
    if not recorded:
        print("  Nothing recorded yet. Run: python eval_stt.py record")
        return 1
    print(f"  Scoring {len(recorded)} of {len(items)} sentences...\n")
    rows = ev.evaluate(items, load_or_none, build_setups(which), progress=print)

    if show:
        print("\n  Transcripts:")
        for item in recorded:
            print(f"\n  [{item['id']}] truth: {item['text']}")
            for r in (r for r in rows if r["id"] == item["id"]):
                print(f"    {r['config']:<26} {r['wer'] * 100:5.1f}%  {r['hypothesis'] or r['error']}")

    print("\n" + ev.format_summary(ev.summarize(rows)))
    out = ev.save_csv(rows, ev.RESULTS_DIR / f"stt_{datetime.now():%Y%m%d_%H%M%S}.csv")
    print(f"\n  Full results: {out}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate speech-to-text on Hinglish.")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("list")
    p_rec = sub.add_parser("record")
    p_rec.add_argument("--only", help="record just this sentence id")
    p_rec.add_argument("--redo", action="store_true", help="re-record existing sentences")
    p_run = sub.add_parser("run")
    p_run.add_argument("--setups", choices=["all", "whisper", "gemini"], default="all")
    p_run.add_argument("--show", action="store_true", help="print every transcript")
    args = parser.parse_args()

    items = ev.load_dataset()
    try:
        if args.command == "list":
            cmd_list(items)
            return 0
        if args.command == "record":
            return cmd_record(items, only=args.only, redo=args.redo)
        return cmd_run(items, args.setups, args.show)
    except KeyboardInterrupt:
        print("\n  Stopped.")
        return 1


if __name__ == "__main__":
    sys.exit(main())
