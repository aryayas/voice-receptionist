"""Tests for the STT evaluation harness, with fake setups (no audio, no models)."""

import csv
import json

import pytest

from voice import evaluation as ev

ITEMS = [
    {"id": "hi1", "language": "hi", "text": "कल पाँच बजे आना है"},
    {"id": "en1", "language": "en", "text": "book a cleaning please"},
    {"id": "mix1", "language": "mixed", "text": "कल का appointment चाहिए"},
    {"id": "gone", "language": "en", "text": "never recorded"},
]


def fake_audio(item):
    return None if item["id"] == "gone" else b"audio"


PERFECT = ev.EvalConfig("perfect", lambda audio, item: item["text"])
SLOPPY = ev.EvalConfig("sloppy", lambda audio, item: " ".join(item["text"].split()[:-1]))


def broken(audio, item):
    raise RuntimeError("model crashed")


BROKEN = ev.EvalConfig("broken", broken)


def test_evaluate_scores_every_recorded_item_for_every_setup():
    messages = []
    rows = ev.evaluate(ITEMS, fake_audio, [PERFECT, SLOPPY], progress=messages.append)
    assert len(rows) == 6                                   # 3 recorded x 2 setups
    assert any("skip gone" in m for m in messages)
    assert all(r["wer"] == 0.0 for r in rows if r["config"] == "perfect")
    assert all(r["wer"] > 0 for r in rows if r["config"] == "sloppy")


def test_a_crashing_setup_scores_worst_but_run_continues():
    rows = ev.evaluate(ITEMS, fake_audio, [BROKEN, PERFECT])
    broken_rows = [r for r in rows if r["config"] == "broken"]
    assert all(r["wer"] == 1.0 and "model crashed" in r["error"] for r in broken_rows)
    assert len([r for r in rows if r["config"] == "perfect"]) == 3


def test_summarize_per_setup_and_language():
    summary = ev.summarize(ev.evaluate(ITEMS, fake_audio, [PERFECT, SLOPPY]))
    assert [s["config"] for s in summary] == ["perfect", "sloppy"]
    perfect, sloppy = summary
    assert perfect["wer"] == 0.0 and perfect["items"] == 3
    assert sloppy["wer_en"] == pytest.approx(0.25)          # 1 of 4 words dropped
    assert sloppy["wer_hi"] == pytest.approx(0.2)           # 1 of 5
    text = ev.format_summary(summary)
    assert "perfect" in text and "0.0%" in text


def test_summarize_missing_language_is_none():
    rows = ev.evaluate(ITEMS[:1], fake_audio, [PERFECT])
    s = ev.summarize(rows)[0]
    assert s["wer_hi"] == 0.0 and s["wer_en"] is None and s["wer_mixed"] is None
    assert "-" in ev.format_summary([s])


def test_save_csv_keeps_hindi(tmp_path):
    rows = ev.evaluate(ITEMS, fake_audio, [PERFECT])
    path = ev.save_csv(rows, tmp_path / "out" / "r.csv")
    with path.open(encoding="utf-8-sig") as f:
        loaded = list(csv.DictReader(f))
    assert loaded[0]["reference"] == "कल पाँच बजे आना है"


def test_real_dataset_is_valid():
    items = ev.load_dataset()
    assert len(items) >= 10
    assert {i["language"] for i in items} == {"hi", "en", "mixed"}


def test_duplicate_ids_rejected(tmp_path):
    path = tmp_path / "bad.json"
    path.write_text(json.dumps([{"id": "a", "language": "en", "text": "x"}] * 2))
    with pytest.raises(ValueError, match="unique"):
        ev.load_dataset(path)
