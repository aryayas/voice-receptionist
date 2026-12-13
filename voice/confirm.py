"""Spoken confirmations: did the user clearly say YES?

Used before any action that changes data (approving an email, changing a
job's status). The LLM is never trusted to decide that the user agreed:
code checks the user's actual words. Prompts are requests; code is a guarantee.

Rules, deliberately strict:
- any "no" word wins, even next to a "yes" ("haan, abhi mat karo" -> no)
- otherwise a clear "yes" word -> yes
- anything else (a new question, silence, "hmm") -> unclear, treated as NOT confirmed
"""

import re

from voice.language import normalize_transcript

NO_WORDS = {
    "no", "nope", "nah", "don't", "dont", "not", "cancel", "stop", "wait", "never",
    "nahi", "nahin", "nai", "mat", "ruko", "rukiye", "rukko", "galat",
    "नहीं", "नही", "मत", "रुको", "रुकिए", "गलत",
}
YES_WORDS = {
    "yes", "yeah", "yep", "yup", "sure", "ok", "okay", "confirm", "confirmed", "correct",
    "approve", "approved", "go", "haan", "han", "haa", "ha", "ji", "jee", "theek", "thik",
    "bilkul", "zaroor", "kardo", "karo",
    "हाँ", "हां", "हा", "जी", "ठीक", "बिल्कुल", "ज़रूर", "जरूर", "करो",
}


def words(text: str) -> list[str]:
    return re.findall(r"[\w\u0900-\u097F'’]+", normalize_transcript(text or "").lower())


def classify_confirmation(text: str) -> str:
    """'yes', 'no' or 'unclear'."""
    tokens = [w.replace("’", "'") for w in words(text)]
    if any(w in NO_WORDS for w in tokens):
        return "no"
    if any(w in YES_WORDS for w in tokens) or "kar do" in " ".join(tokens):
        return "yes"
    return "unclear"
