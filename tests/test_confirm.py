"""Tests for spoken-confirmation detection."""

import pytest

from voice.confirm import classify_confirmation


@pytest.mark.parametrize("text", [
    "yes", "Yes please", "haan", "haan kar do", "ji", "हाँ जी", "हां", "theek hai",
    "ok", "okay go ahead", "sure", "approve kar do", "bilkul", "जरूर", "confirm",
])
def test_clear_yes(text):
    assert classify_confirmation(text) == "yes"


@pytest.mark.parametrize("text", [
    "no", "nahi", "नहीं", "mat karo", "wait", "ruko", "cancel it", "don't approve",
    "haan, abhi mat karo",          # "no" words win over "yes" words
    "yes... actually no",
    "not now",
])
def test_no_wins(text):
    assert classify_confirmation(text) == "no"


@pytest.mark.parametrize("text", ["", "what is the salary?", "kaun si company thi?", "hmm"])
def test_anything_else_is_unclear(text):
    assert classify_confirmation(text) == "unclear"
