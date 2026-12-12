"""Streaming pipeline: start speaking BEFORE the full reply exists.

Without streaming (B2), the caller waits for ALL of this in silence:
    [ LLM writes whole reply ] -> [ TTS makes whole audio ] -> play

With streaming, three workers run at the same time, like an assembly line:

    main thread : LLM text chunks -> SentenceSplitter -> tts_queue
    TTS thread  : tts_queue -> synthesize one sentence -> play_queue
    play thread : play_queue -> speaker

Sentence 1 is already playing while sentence 2 is being synthesized and
sentence 3 is still being written. The caller only waits for the FIRST
sentence. That wait is "time to first audio" (TTFA), the number to beat.

B3 part 2 (barge-in): if stop_event is set, everything stops - the LLM
stream is closed, queued sentences are skipped, playback is cut.
"""

import queue
import re
import threading
import time
from typing import Callable, Iterable

from voice import audio as audio_utils
from voice.brain import clean_for_speech

# Sentence end: . ! ? or the Hindi danda । (and ॥), followed by a SPACE.
# We need the space: a chunk ending in "5." might continue as "5.30" in the next chunk.
# Text left at the very end is released by flush().
SENTENCE_END = re.compile(r"[.!?।॥]+(?=\s)")
ABBREVIATIONS = ("dr.", "mr.", "mrs.", "ms.", "st.", "no.", "approx.")
_STOP = object()  # tells a worker thread "no more items"


class SentenceSplitter:
    """Collects streamed text and releases complete sentences as soon as they end."""

    def __init__(self, min_chars: int = 15):
        self.min_chars = min_chars  # avoid tiny fragments like "Ji." as separate audio
        self.buffer = ""

    def feed(self, chunk: str) -> list[str]:
        self.buffer += chunk
        sentences = []
        search_from = 0
        while True:
            match = SENTENCE_END.search(self.buffer, search_from)
            if not match:
                break
            end = match.end()
            candidate = self.buffer[:end].strip()
            if len(candidate) < self.min_chars or candidate.lower().endswith(ABBREVIATIONS):
                search_from = end  # too short or "Dr." - keep collecting
                continue
            sentences.append(candidate)
            self.buffer = self.buffer[end:]
            search_from = 0
        return sentences

    def flush(self) -> list[str]:
        """Return whatever is left when the stream ends."""
        rest, self.buffer = self.buffer.strip(), ""
        return [rest] if rest else []


class SpeechPipeline:
    """Runs LLM -> TTS -> speaker concurrently and measures each milestone."""

    def __init__(self, tts, play_fn: Callable = audio_utils.play,
                 voice_fn: Callable[[str], str | None] | None = None,
                 on_sentence: Callable[[str], None] | None = None):
        self.tts = tts
        self.play_fn = play_fn
        self.voice_fn = voice_fn or (lambda text: None)
        self.on_sentence = on_sentence or (lambda s: None)

    def speak(self, chunks: Iterable[str], stop_event: threading.Event | None = None) -> dict:
        stop = stop_event or threading.Event()
        start = time.perf_counter()
        marks: dict[str, float] = {}
        errors: list[BaseException] = []
        tts_queue: queue.Queue = queue.Queue()
        play_queue: queue.Queue = queue.Queue()
        voice_holder: dict = {}

        def mark(name: str) -> None:
            marks.setdefault(name, time.perf_counter() - start)  # only the FIRST time counts

        def tts_worker():
            try:
                while (sentence := tts_queue.get()) is not _STOP:
                    if stop.is_set():
                        continue  # interrupted: skip remaining sentences
                    # Pick the voice ONCE per reply, so it doesn't switch mid-answer
                    if "voice" not in voice_holder:
                        voice_holder["voice"] = self.voice_fn(sentence)
                    speech = self.tts.synthesize(sentence, voice=voice_holder["voice"])
                    mark("first_tts")
                    play_queue.put(speech)
            except BaseException as e:
                errors.append(e)
            finally:
                play_queue.put(_STOP)

        played = []

        def play_worker():
            try:
                while (speech := play_queue.get()) is not _STOP:
                    if stop.is_set():
                        continue
                    mark("first_audio")  # the moment the caller starts hearing Priya
                    self.play_fn(speech.audio, sample_rate=speech.sample_rate)
                    if not stop.is_set():
                        played.append(speech)
            except BaseException as e:
                errors.append(e)

        tts_thread = threading.Thread(target=tts_worker, daemon=True)
        play_thread = threading.Thread(target=play_worker, daemon=True)
        tts_thread.start()
        play_thread.start()

        splitter = SentenceSplitter()
        parts: list[str] = []
        n_sentences = 0

        def send(sentence: str) -> None:
            nonlocal n_sentences
            sentence = clean_for_speech(sentence)
            if sentence:
                n_sentences += 1
                mark("first_sentence")
                self.on_sentence(sentence)
                tts_queue.put(sentence)

        try:
            for chunk in chunks:  # this loop runs while the LLM is still writing
                if stop.is_set():
                    break  # caller interrupted: stop reading the LLM
                if not chunk:
                    continue
                mark("first_token")
                parts.append(chunk)
                for sentence in splitter.feed(chunk):
                    send(sentence)
            marks["llm_done"] = time.perf_counter() - start
            if not stop.is_set():
                for sentence in splitter.flush():
                    send(sentence)
        finally:
            close = getattr(chunks, "close", None)
            if stop.is_set() and close:
                close()  # ends Gemini's stream; brain saves the partial reply
            tts_queue.put(_STOP)
            tts_thread.join()
            play_thread.join()

        if errors:
            raise errors[0]

        return {
            **marks,
            "total": time.perf_counter() - start,
            "sentences": n_sentences,
            "sentences_played": len(played),
            "interrupted": stop.is_set(),
            "text": clean_for_speech("".join(parts)),
        }
