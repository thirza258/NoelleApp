"""Voice helpers: sentence chunking for progressive TTS, the speech pipeline and silence detection."""

from __future__ import annotations

import logging
import queue
import re
import threading
import time
from typing import Any, Callable, Iterable

log = logging.getLogger("noelle.voice")
#: Longest wait for the overlapping synthesis thread at the end of a turn. A synthesis that hangs longer
#: is abandoned (the helper is a daemon thread) so the GPU lane is never blocked forever.
JOIN_TIMEOUT_S = 120.0

_ABBREVIATIONS = {
    "dr", "mr", "mrs", "ms", "prof", "sr", "jr", "st", "vs", "etc", "e.g", "i.e", "no", "fig", "al",
    "jl", "dll", "dst", "dsb", "sdr", "ny", "tn", "thn", "hal", "hlm",
}
_ENDERS = ".!?…"
_BOUNDARY = re.compile(r"(?<=[.!?…])\s+")


def _is_abbreviation(prefix: str) -> bool:
    """``prefix`` ends with sentence punctuation; True when the word before it is a known abbreviation."""
    words = prefix.rstrip(_ENDERS).rsplit(None, 1)
    if not words:
        return False
    return words[-1].lower().strip("([{\"'") in _ABBREVIATIONS


def _split_long(chunk: str, max_chars: int) -> list[str]:
    """Hard-split ``chunk`` at the last comma/space before ``max_chars``."""
    chunks: list[str] = []
    while len(chunk) > max_chars:
        cut = _cut_position(chunk, max_chars)
        chunks.append(chunk[:cut].strip())
        chunk = chunk[cut:].lstrip(" ,")
    if chunk:
        chunks.append(chunk)
    return chunks


def _cut_position(chunk: str, max_chars: int) -> int:
    cut = max(chunk.rfind(", ", 0, max_chars), chunk.rfind(" ", 0, max_chars))
    return cut if cut > 0 else max_chars


def split_sentences(text: str, *, min_chars: int = 40, max_chars: int = 400) -> list[str]:
    """Split generated text into TTS chunks.

    Keeps decimals (``3.5``), common abbreviations (``Dr.``, ``dst.``) and ellipses inside
    a sentence; merges short fragments until ``min_chars``; hard-splits very long ones at
    the last comma/space before ``max_chars``. :class:`SentenceChunker` produces the same
    chunks from streamed text.
    """
    text = " ".join(str(text).split())
    if not text:
        return []
    pieces: list[str] = []
    start = 0
    for match in _BOUNDARY.finditer(text):
        if _is_abbreviation(text[start:match.start()]):
            continue
        pieces.append(text[start:match.end()].strip())
        start = match.end()
    if start < len(text):
        pieces.append(text[start:].strip())

    merged: list[str] = []
    buffer = ""
    for piece in pieces:
        if not piece:
            continue
        buffer = f"{buffer} {piece}".strip()
        if len(buffer) >= min_chars:
            merged.append(buffer)
            buffer = ""
    if buffer:
        merged.append(buffer)

    chunks: list[str] = []
    for chunk in merged:
        chunks.extend(_split_long(chunk, max_chars))
    return chunks


class SentenceChunker:
    """Incremental :func:`split_sentences`: feed text deltas as they stream, get completed chunks.

    A sentence is complete once whitespace follows its final punctuation (so ``3.5`` and ``Dr.``
    are never cut early); short sentences are merged until ``min_chars``; a sentence that grows
    past ``max_chars`` is hard-split as soon as the cut position is known. :meth:`flush` returns
    the rest at the end of the stream. Feeding a text in any number of pieces and flushing yields
    exactly ``split_sentences(text)``.
    """

    def __init__(self, *, min_chars: int = 40, max_chars: int = 400) -> None:
        self.min_chars = min_chars
        self.max_chars = max_chars
        self._chunk = ""  # merged text not yet emitted (short finished sentences + the current one)
        self._piece = ""  # the whole current sentence, for the abbreviation check
        self._space = False  # whitespace seen inside the current sentence, not yet written
        self._cut = False  # the current merged chunk was already partly emitted by a hard split
        self._strip_lead = False  # after a hard split: drop leading spaces/commas, as split_sentences does

    def feed(self, delta: str) -> list[str]:
        out: list[str] = []
        for char in str(delta):
            if char.isspace():
                if self._piece:
                    if self._piece[-1] in _ENDERS and not _is_abbreviation(self._piece):
                        out.extend(self._end_sentence())
                    else:
                        self._space = True
                continue
            if self._piece and self._space:
                self._piece += " "
                if self._chunk and not self._strip_lead:
                    self._chunk += " "
            elif not self._piece and self._chunk and not self._strip_lead:
                self._chunk += " "  # a new sentence after short ones still waiting in the buffer
            self._space = False
            self._piece += char
            if self._strip_lead:
                if char == ",":
                    continue
                self._strip_lead = False
            self._chunk += char
            if len(self._chunk) > self.max_chars:
                out.extend(self._hard_split())
        return out

    def flush(self) -> list[str]:
        chunk = self._chunk
        self._reset()
        return _split_long(chunk, self.max_chars) if chunk else []

    def _reset(self) -> None:
        self._chunk = ""
        self._piece = ""
        self._space = False
        self._cut = False
        self._strip_lead = False

    def _end_sentence(self) -> list[str]:
        self._piece = ""
        self._space = False
        if self._cut or len(self._chunk) >= self.min_chars:
            chunk = self._chunk
            self._reset()
            return _split_long(chunk, self.max_chars) if chunk else []
        return []  # too short: merged with the next sentence

    def _hard_split(self) -> list[str]:
        out: list[str] = []
        while len(self._chunk) > self.max_chars:
            cut = _cut_position(self._chunk, self.max_chars)
            out.append(self._chunk[:cut].strip())
            self._chunk = self._chunk[cut:].lstrip(" ,")
            self._strip_lead = not self._chunk
            self._cut = True
        return out


def speakable(text: str) -> bool:
    """A chunk worth synthesizing (punctuation-only fragments are skipped)."""
    return any(char.isalnum() for char in text)


class SpeechPipeline:
    """Synthesizes an answer sentence by sentence while it is still being generated.

    ``overlap=False`` (default): each completed chunk is synthesized inside :meth:`feed`, on the
    caller's thread — the worker's GPU lane — so the chat model and the TTS model never run at the
    same time (safe on MPS, CUDA and CPU). ``overlap=True``: a helper thread synthesizes while the
    caller keeps generating; meant for chat engines whose compute is out of process (llama-server)
    or in llama.cpp, never torch/MLX state shared with the TTS model.

    Chunks are handed to ``emit`` on the caller's thread (in :meth:`feed` and :meth:`finish`) with
    consecutive ``seq`` numbers. Once ``stop_event`` is set nothing more is synthesized or emitted.
    A synthesis error stops speech but not generation; :meth:`finish` raises it afterwards.
    """

    def __init__(self, synthesize: Callable[[str], dict[str, Any]], emit: Callable[[dict[str, Any]], None], *,
                 stop_event: threading.Event, overlap: bool = False, min_chars: int = 40, max_chars: int = 400,
                 clock: Callable[[], float] = time.perf_counter) -> None:
        self._synthesize = synthesize
        self._emit = emit
        self._stop = stop_event
        self.overlap = overlap
        self._chunker = SentenceChunker(min_chars=min_chars, max_chars=max_chars)
        self._clock = clock
        self.chunks: list[dict[str, Any]] = []
        self.first_audio_at: float | None = None
        self.error: BaseException | None = None
        self._aborted = False
        self._todo: queue.Queue[str | None] = queue.Queue()
        self._done: queue.Queue[tuple[str, dict[str, Any]]] = queue.Queue()
        self._thread: threading.Thread | None = None

    # -- caller side -------------------------------------------------------
    def feed(self, delta: str) -> None:
        if self._stop.is_set() or self._aborted:
            return
        for text in self._chunker.feed(delta):
            self._submit(text)
        self._drain()

    def finish(self) -> list[dict[str, Any]]:
        """Synthesize the rest of the text, wait for pending chunks and emit them; returns every chunk."""
        if not self._stop.is_set() and not self._aborted:
            for text in self._chunker.flush():
                self._submit(text)
        self._join(deliver=True)
        if self.error is not None and not self._stop.is_set():
            raise self.error
        return self.chunks

    def cancel(self) -> None:
        """Drop pending chunks and wait for a synthesis in flight (the GPU lane must be free afterwards)."""
        self._aborted = True
        self._join(deliver=False)

    # -- internals ---------------------------------------------------------
    def _halted(self) -> bool:
        return self._stop.is_set() or self._aborted or self.error is not None

    def _submit(self, text: str) -> None:
        if not speakable(text) or self._halted():
            return
        if not self.overlap:
            audio = self._run_one(text)
            if audio is not None:
                self._deliver(text, audio)
            return
        if self._thread is None:
            self._thread = threading.Thread(target=self._helper, name="noelle-tts-overlap", daemon=True)
            self._thread.start()
        self._todo.put(text)

    def _run_one(self, text: str) -> dict[str, Any] | None:
        try:
            return self._synthesize(text)
        except Exception as exc:  # noqa: BLE001 - reported by finish(), after generation
            self.error = exc
            return None

    def _helper(self) -> None:
        while True:
            text = self._todo.get()
            if text is None:
                return
            if self._halted():
                continue  # stopped: skip what is queued
            audio = self._run_one(text)
            if audio is not None:
                self._done.put((text, audio))

    def _drain(self) -> None:
        while True:
            try:
                text, audio = self._done.get_nowait()
            except queue.Empty:
                return
            self._deliver(text, audio)

    def _join(self, *, deliver: bool, timeout: float | None = None) -> None:
        thread = self._thread
        if thread is None:
            return
        self._todo.put(None)
        limit = JOIN_TIMEOUT_S if timeout is None else timeout
        deadline = time.monotonic() + limit
        while thread.is_alive():
            if time.monotonic() >= deadline:
                log.warning("speech synthesis did not finish within %.0f s; abandoning it", limit)
                self._aborted = True  # the helper skips what is still queued; late audio is never delivered
                break
            try:
                text, audio = self._done.get(timeout=0.1)
            except queue.Empty:
                continue
            if deliver:
                self._deliver(text, audio)
        thread.join(timeout=1.0)
        self._thread = None
        if deliver:
            self._drain()

    def _deliver(self, text: str, audio: dict[str, Any]) -> None:
        if self._stop.is_set() or self._aborted:
            return
        chunk = {"seq": len(self.chunks), "text": text, "audio_path": audio.get("audio_path"),
                 "sampling_rate": audio.get("sampling_rate")}
        self.chunks.append(chunk)
        if self.first_audio_at is None:
            self.first_audio_at = self._clock()
        self._emit(chunk)


def is_silence(levels: Iterable[float], *, threshold: float = 0.015, quiet_frames: int = 12) -> bool:
    """True when the most recent ``quiet_frames`` microphone levels stay below ``threshold``."""
    recent = list(levels)[-quiet_frames:]
    return len(recent) >= quiet_frames and all(level < threshold for level in recent)


def estimate_tokens(text: str) -> int:
    return max(len(str(text)) // 4, 0)
