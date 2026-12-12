"""Hindi-English code-switching helpers.

Indian callers mix languages ("kal shaam ka appointment mil sakta hai?").
That causes four problems, and this module has a tool for each:

1. SCRIPT CHAOS: the same word comes out as "appointment", "अपॉइंटमेंट" or
   "अपारन्मेंट". We pick ONE convention (Hindi words in Devanagari, English
   words in Latin script) and normalize_transcript() enforces it.
2. RECOGNITION: speech models don't know our clinic words. VOCAB_PROMPT is a
   short Hinglish sample that biases Whisper/Gemini toward them.
3. KNOWING THE LANGUAGE: detect_language() tells Hindi / English / mixed apart,
   including Romanized Hindi ("kal aana hai" is Hindi in Latin letters!).
4. MEASURING: wer() / cer() score a transcript against the truth, so we can
   PROVE whether a change helped instead of guessing.
"""

import re
import unicodedata

DEVANAGARI = re.compile(r"[\u0900-\u097F]")
LATIN = re.compile(r"[A-Za-z]")

# ----------------------------------------------------------------- 1. loanwords
# English words that Hindi speakers use, as speech models tend to write them
# in Devanagari (including common mis-hearings). Each maps to the Latin form.
LOANWORDS = {
    "appointment": ["अपॉइंटमेंट", "अपॉइंटमेन्ट", "अपोइंटमेंट", "अपाइंटमेंट", "अपारन्मेंट",
                    "अपॉयंटमेंट", "अपॉइन्टमेंट", "अप्वाइंटमेंट"],
    "booking": ["बुकिंग"],
    "book": ["बुक"],
    "cancel": ["कैंसल", "कैन्सल", "कैंसिल"],
    "confirm": ["कन्फर्म", "कंफर्म", "कनफर्म"],
    "slot": ["स्लॉट", "स्लोट"],
    "time": ["टाइम", "टाईम"],
    "doctor": ["डॉक्टर", "डाक्टर", "डॉक्टर्स"],
    "clinic": ["क्लिनिक", "क्लीनिक"],
    "cleaning": ["क्लीनिंग", "क्लिनिंग"],
    "check-up": ["चेकअप", "चेक-अप", "चेक अप"],
    "check": ["चेक"],
    "filling": ["फिलिंग"],
    "root canal": ["रूट कैनाल", "रुट कैनाल", "रूट केनाल", "रूड केनाल", "रूड कैनाल", "रुड केनाल"],
    "extraction": ["एक्सट्रैक्शन"],
    "dental": ["डेंटल", "डेन्टल"],
    "teeth": ["टीथ"],
    "number": ["नंबर", "नम्बर"],
    "mobile": ["मोबाइल", "मोबाईल"],
    "phone": ["फ़ोन", "फोन"],
    "sorry": ["सॉरी", "सोरी"],
    "please": ["प्लीज़", "प्लीज"],
    "okay": ["ओके", "ओ के"],
    "thank you": ["थैंक यू", "थैंक्यू"],
    "free": ["फ्री"],
    "available": ["अवेलेबल", "अवेलबल"],
    "Monday": ["मंडे"], "Tuesday": ["ट्यूज़डे", "ट्यूसडे"], "Wednesday": ["वेडनेसडे", "वेनसडे"],
    "Thursday": ["थर्सडे"], "Friday": ["फ्राइडे"], "Saturday": ["सैटरडे"], "Sunday": ["संडे"],
    "Sharma": ["शर्मा"],
}

# Longest variants first, so "रूट कैनाल" is replaced before "कैनाल"-like pieces
_LOAN_PATTERNS = sorted(
    ((variant, english) for english, variants in LOANWORDS.items() for variant in variants),
    key=lambda pair: len(pair[0]), reverse=True,
)
# Devanagari has no \b word boundary in Python's regex, so we build our own
_BOUNDARY = r"(?<![\u0900-\u097F\w]){}(?![\u0900-\u097F\w])"


def normalize_transcript(text: str) -> str:
    """Rewrite English loanwords from Devanagari to Latin script (our convention)."""
    if not text:
        return ""
    out = unicodedata.normalize("NFC", text)
    for variant, english in _LOAN_PATTERNS:
        out = re.sub(_BOUNDARY.format(re.escape(variant)), english, out)
    return re.sub(r"\s+", " ", out).strip()


# ------------------------------------------------------------- 2. vocabulary
# A sample of how our callers talk, in the script convention we want back.
# Whisper treats it as "the previous sentence", so it copies its style and words.
VOCAB_PROMPT = (
    "नमस्ते, मुझे Sharma Dental Clinic में कल शाम 5 बजे का appointment चाहिए। "
    "Cleaning, check-up, filling या root canal के लिए slot available है? "
    "मेरा mobile number 98290 12345 है, booking confirm कर दीजिए।"
)
# For English callers: a Hindi example would bias Whisper toward Hindi
# (B5 eval: "Hi" came out as "है"), so they get an English example instead.
VOCAB_PROMPT_EN = (
    "Hello, I'd like to book an appointment at Sharma Dental Clinic tomorrow at 5 PM. "
    "Is a slot available for a cleaning, check-up, filling or root canal? "
    "My mobile number is 98290 12345."
)


def vocab_prompt_for(language: str | None) -> str:
    """Pick the vocabulary example that matches how the caller speaks."""
    return VOCAB_PROMPT_EN if language == "en" else VOCAB_PROMPT

# ---------------------------------------------------- 3. language detection
# Very common Hindi words written in Latin letters (Romanized Hindi).
# Words that are ALSO English ("to", "me", "main", "par", "band") are left out on purpose.
ROMAN_HINDI = {
    "hai", "hain", "ho", "hoon", "hu", "tha", "thi", "kya", "kyu", "kyun", "kab", "kaise",
    "kitna", "kitne", "kaun", "kahan", "mujhe", "mera", "meri", "mere", "main", "mai", "aap",
    "aapka", "aapki", "aapke", "hum", "humein", "kal", "parso", "aaj", "subah", "shaam",
    "raat", "dopahar", "baje", "chahiye", "karna", "karwana", "karwani", "kar", "kariye",
    "dijiye", "dijie", "batao", "bataiye", "bata", "nahi", "nahin", "haan", "ji", "theek",
    "thik", "acha", "achha", "accha", "sakta", "sakti", "sakte", "milega", "mil", "liye",
    "ke", "ka", "ki", "ko", "se", "mein", "aur", "ya", "bhi", "toh",
    "lekin", "abhi", "dard", "daant", "dant", "naam", "wala", "wali", "khulta",
    "aana", "aaiye", "aaunga", "aaungi", "jaana", "jana", "dikhana", "dikhane", "dena",
    "lena", "boliye", "chalega", "hoga", "hogi", "kitni", "pehle", "baad", "kuch", "koi",
    "bahut", "zyada", "din", "ghante", "paanch", "panch", "saat", "aath", "gyarah", "barah",
}


def word_counts(text: str) -> dict:
    """Count Devanagari words, Romanized-Hindi words and English words.

    Loanwords are normalized first, so "अपॉइंटमेंट" counts as English.
    """
    counts = {"devanagari": 0, "roman_hindi": 0, "english": 0}
    for word in re.findall(r"[\w\u0900-\u097F'-]+", normalize_transcript(text or "")):
        if DEVANAGARI.search(word):
            counts["devanagari"] += 1
        elif LATIN.search(word):
            key = "roman_hindi" if word.lower().strip("'-") in ROMAN_HINDI else "english"
            counts[key] += 1
    return counts


def detect_language(text: str) -> str:
    """'hi', 'en', 'mixed', or 'unknown' (no words at all)."""
    c = word_counts(text)
    hindi = c["devanagari"] + c["roman_hindi"]
    english = c["english"]
    total = hindi + english
    if total == 0:
        return "unknown"
    share = hindi / total
    if share >= 0.85:
        return "hi"
    if share <= 0.15:
        return "en"
    return "mixed"


LANGUAGE_NAMES = {"hi": "Hindi", "en": "English", "mixed": "Hinglish (Hindi-English mix)"}


class LanguageTracker:
    """Remembers how the caller has been speaking across the whole call.

    One short reply ("ok") shouldn't flip the language, so we count all turns.
    """

    def __init__(self):
        self.totals = {"devanagari": 0, "roman_hindi": 0, "english": 0}
        self.turns = 0

    def update(self, text: str) -> str:
        for key, value in word_counts(text).items():
            self.totals[key] += value
        self.turns += 1
        return self.current

    @property
    def current(self) -> str:
        hindi = self.totals["devanagari"] + self.totals["roman_hindi"]
        total = hindi + self.totals["english"]
        if total == 0:
            return "unknown"
        share = hindi / total
        return "hi" if share >= 0.85 else "en" if share <= 0.15 else "mixed"

    @property
    def whisper_language(self) -> str | None:
        """Language code to force on Whisper, or None to auto-detect.

        For Hindi AND Hinglish we force 'hi': otherwise Whisper often hears
        Hinglish as English and translates the Hindi parts away.
        """
        if self.turns == 0:
            return None
        return "en" if self.current == "en" else "hi"


# ------------------------------------------------------------- 4. evaluation
HINDI_NUMBERS = {
    "एक": "1", "दो": "2", "तीन": "3", "चार": "4", "पांच": "5", "छह": "6", "छः": "6",
    "सात": "7", "आठ": "8", "नौ": "9", "दस": "10", "ग्यारह": "11", "बारह": "12",
    "one": "1", "two": "2", "three": "3", "four": "4", "five": "5", "six": "6",
    "seven": "7", "eight": "8", "nine": "9", "ten": "10", "eleven": "11", "twelve": "12",
}


def score_tokens(text: str) -> list[str]:
    """Normalize text before scoring, so spelling-only differences don't count as errors.

    - loanwords to one script ("अपॉइंटमेंट" == "appointment")
    - lower-case, no punctuation (incl. the Hindi danda ।)
    - chandrabindu -> anusvara and nukta removed (पाँच == पांच, फ़ोन == फोन)
    - number words -> digits (पांच == five == 5), digit groups joined
    """
    t = normalize_transcript(text or "").lower()
    t = unicodedata.normalize("NFD", t).replace("\u093c", "")    # nukta
    t = unicodedata.normalize("NFC", t).replace("\u0901", "\u0902")  # ँ -> ं
    t = t.replace("check-up", "checkup")
    t = re.sub(r"[^\w\u0900-\u097F\s]", " ", t)                 # punctuation
    t = re.sub(r"[\u0964\u0965]", " ", t)  # danda । and ॥ are INSIDE the Devanagari range
    # Join WRITTEN digit groups: "98290 12345" == "9829012345", "sdc 0003" == "sdc0003".
    # Only groups of 2+ digits, so spoken numbers ("one two" -> 1 2) stay separate.
    merged: list[str] = []
    for w in t.split():
        group = w.isdigit() and len(w) >= 2
        prev_group = bool(merged) and (merged[-1] == "sdc" or
                                       (merged[-1].isdigit() and len(merged[-1]) >= 2))
        if group and prev_group:
            merged[-1] += w
        else:
            merged.append(w)
    return [HINDI_NUMBERS.get(w, w) for w in merged]


def _edit_distance(a: list, b: list) -> int:
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i]
        for j, y in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (x != y)))
        prev = cur
    return prev[-1]


def wer(reference: str, hypothesis: str) -> float:
    """Word Error Rate: (substitutions + deletions + insertions) / reference words.

    0.0 is perfect. It can exceed 1.0 if the hypothesis adds many extra words.
    """
    ref, hyp = score_tokens(reference), score_tokens(hypothesis)
    if not ref:
        return 0.0 if not hyp else 1.0
    return _edit_distance(ref, hyp) / len(ref)


def cer(reference: str, hypothesis: str) -> float:
    """Character Error Rate: kinder to small spelling slips like मुझे vs मुजे."""
    ref = list("".join(score_tokens(reference)))
    hyp = list("".join(score_tokens(hypothesis)))
    if not ref:
        return 0.0 if not hyp else 1.0
    return _edit_distance(ref, hyp) / len(ref)
