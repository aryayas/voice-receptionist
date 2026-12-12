"""Speech-to-text evaluation: score several setups on the same recordings.

The idea: record a fixed set of sentences ONCE, then run every STT setup on
exactly those files and compare Word Error Rate. Same input, different
setup, so any difference in the score comes from the setup. This is how
real teams decide whether a change helped.
"""

import csv
import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from voice import config
from voice.language import cer, wer

EVAL_DIR = config.ROOT_DIR / "eval"
DATASET_PATH = EVAL_DIR / "hinglish_set.json"
EVAL_AUDIO_DIR = EVAL_DIR / "audio"      # your voice: git-ignored
RESULTS_DIR = EVAL_DIR / "results"       # git-ignored


@dataclass
class EvalConfig:
    """One STT setup to test. transcribe(audio, item) -> text."""
    name: str
    transcribe: Callable


def load_dataset(path: Path = DATASET_PATH) -> list[dict]:
    items = json.loads(Path(path).read_text(encoding="utf-8"))
    ids = [i["id"] for i in items]
    if len(ids) != len(set(ids)):
        raise ValueError("Dataset ids must be unique.")
    return items


def audio_path(item: dict, audio_dir: Path = EVAL_AUDIO_DIR) -> Path:
    return Path(audio_dir) / f"{item['id']}.wav"


def evaluate(items: list[dict], load_audio: Callable, configs: list[EvalConfig],
             progress: Callable[[str], None] = lambda msg: None) -> list[dict]:
    """Run every config on every item. One row per (item, config).

    load_audio(item) returns the audio, or None if it was never recorded.
    A failing config scores WER 1.0 for that item and the run continues.
    """
    rows = []
    for item in items:
        audio = load_audio(item)
        if audio is None:
            progress(f"  skip {item['id']}: not recorded")
            continue
        for cfg in configs:
            start = time.perf_counter()
            error = ""
            try:
                hypothesis = cfg.transcribe(audio, item) or ""
            except Exception as e:
                hypothesis, error = "", f"{type(e).__name__}: {e}"
            rows.append({
                "id": item["id"], "language": item["language"], "config": cfg.name,
                "reference": item["text"], "hypothesis": hypothesis,
                "wer": wer(item["text"], hypothesis) if not error else 1.0,
                "cer": cer(item["text"], hypothesis) if not error else 1.0,
                "seconds": time.perf_counter() - start, "error": error,
            })
            progress(f"  {item['id']:<6}{cfg.name:<24}WER {rows[-1]['wer']:.2f}"
                     + (f"  ERROR {error}" if error else ""))
    return rows


def summarize(rows: list[dict]) -> list[dict]:
    """Average scores per config, overall and per language. Order = first seen."""
    out = []
    for name in dict.fromkeys(r["config"] for r in rows):
        mine = [r for r in rows if r["config"] == name]
        avg = lambda key, rs: sum(r[key] for r in rs) / len(rs) if rs else None  # noqa: E731
        summary = {"config": name, "items": len(mine), "wer": avg("wer", mine),
                   "cer": avg("cer", mine), "seconds": avg("seconds", mine),
                   "errors": sum(1 for r in mine if r["error"])}
        for lang in ("hi", "en", "mixed"):
            summary[f"wer_{lang}"] = avg("wer", [r for r in mine if r["language"] == lang])
        out.append(summary)
    return out


def format_summary(summary: list[dict]) -> str:
    pct = lambda v: "   -  " if v is None else f"{v * 100:5.1f}%"  # noqa: E731
    lines = [f"  {'Setup':<26}{'WER':>7}{'CER':>8}{'Hindi':>8}{'English':>9}{'Mixed':>8}"
             f"{'Time':>8}",
             "  " + "-" * 74]
    for s in summary:
        lines.append(f"  {s['config']:<26}{pct(s['wer']):>7}{pct(s['cer']):>8}"
                     f"{pct(s['wer_hi']):>8}{pct(s['wer_en']):>9}{pct(s['wer_mixed']):>8}"
                     f"{s['seconds']:>7.2f}s" + (f"  ({s['errors']} errors)" if s["errors"] else ""))
    return "\n".join(lines)


def save_csv(rows: list[dict], path: Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8-sig") as f:  # -sig: Excel shows Hindi
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    return path
