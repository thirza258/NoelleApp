"""Progressive voice: incremental sentence chunking, the speech pipeline and the streaming VOICE_TURN."""

from __future__ import annotations

import os
import random
import threading
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Iterator

import pytest

from noelle.runtime import voice, worker_service
from noelle.runtime.errors import Cancelled
from noelle.runtime.protocol import Event

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

FIRST = "Hello there, this is the first sentence of the answer. "  # longer than min_chars: spoken at once
SECOND = "And here comes the second sentence of the answer. "
THIRD = "Done."


# --------------------------------------------------------------------- chunker
def test_split_sentences_keeps_abbreviations_together() -> None:
    assert voice.split_sentences("I met Dr. Smith at the market. He said hi.", min_chars=1) == \
        ["I met Dr. Smith at the market.", "He said hi."]
    assert voice.split_sentences("Lihat hal. 5 dan dst. semuanya ok. Baik!", min_chars=1) == \
        ["Lihat hal. 5 dan dst. semuanya ok.", "Baik!"]
    assert voice.split_sentences("Harga 3.5 juta. Oke.", min_chars=1) == ["Harga 3.5 juta.", "Oke."]
    assert voice.split_sentences("Wait... ... what?", min_chars=1) == ["Wait...", "...", "what?"]


def test_incremental_chunker_matches_split_sentences_for_any_split() -> None:
    rng = random.Random(1234)
    words = ["Dr.", "dst.", "hal.", "3.5", "Rp", "12.500,00!", "halo", "dunia", "coba…", "e.g.", "yes.", "no.",
             "what?", "wow!", ",", ",,", "...", "a", "bb", "c" * 23, "\n", "  ", "\t", "St.", "(e.g.", '"Hi."', "x" * 30]
    for _ in range(1500):
        text = "".join(rng.choice(words) + rng.choice([" ", " ", "", "\n", "  "]) for _ in range(rng.randint(0, 50)))
        min_chars = rng.choice([1, 5, 10, 40])
        max_chars = max(rng.choice([8, 20, 50, 400]), min_chars + 5)
        chunker = voice.SentenceChunker(min_chars=min_chars, max_chars=max_chars)
        produced: list[str] = []
        position = 0
        while position < len(text):
            step = rng.randint(1, 7)
            produced += chunker.feed(text[position:position + step])
            position += step
        produced += chunker.flush()
        assert produced == voice.split_sentences(text, min_chars=min_chars, max_chars=max_chars), text


def test_chunker_emits_a_sentence_once_whitespace_follows_it() -> None:
    chunker = voice.SentenceChunker(min_chars=10, max_chars=400)
    assert chunker.feed("This is long enough.") == []  # could still be "enough.5" or an abbreviation
    assert chunker.feed(" ") == ["This is long enough."]
    assert chunker.feed("Costs 3.") == [] and chunker.feed("5 dollars, Dr.") == []
    assert chunker.feed(" Smith") == []  # "Dr." is an abbreviation: the sentence goes on
    assert chunker.flush() == ["Costs 3.5 dollars, Dr. Smith"]


def test_long_sentence_is_hard_split_while_streaming() -> None:
    chunker = voice.SentenceChunker(min_chars=10, max_chars=30)
    out: list[str] = []
    for word in ("word " * 20).split(" "):
        out += chunker.feed(word + " ")
    assert out and all(len(chunk) <= 30 for chunk in out)  # spoken before the sentence ever ends


# --------------------------------------------------------------------- pipeline
def test_pipeline_inline_synthesizes_on_the_callers_thread_and_skips_punctuation() -> None:
    caller = threading.current_thread()
    seen: list[tuple[str, Any]] = []
    emitted: list[dict[str, Any]] = []
    speech = voice.SpeechPipeline(lambda text: seen.append((text, threading.current_thread())) or {"audio_path": text},
                                  emitted.append, stop_event=threading.Event(), min_chars=1)
    speech.feed("Hi there. ... ")
    assert [chunk["text"] for chunk in emitted] == ["Hi there."]  # "..." has nothing to say
    speech.feed("Bye")
    chunks = speech.finish()
    assert [chunk["seq"] for chunk in chunks] == [0, 1] and chunks[1]["text"] == "Bye"
    assert all(thread is caller for _text, thread in seen) and speech.first_audio_at is not None


def test_pipeline_synthesis_error_stops_speech_not_generation() -> None:
    calls: list[str] = []

    def synthesize(text: str) -> dict[str, Any]:
        calls.append(text)
        raise RuntimeError("tts broke")

    speech = voice.SpeechPipeline(synthesize, lambda _chunk: None, stop_event=threading.Event(), min_chars=1)
    speech.feed("One. Two. Three. ")  # must not raise inside the generation callback
    assert calls == ["One."]
    with pytest.raises(RuntimeError, match="tts broke"):
        speech.finish()


# --------------------------------------------------------------------- worker
class FakeSpec(dict):
    def key(self, device: str) -> str:
        return f"{self['task']}@{device}"


class FakeTts:
    engine_name = "kokoro"

    def __init__(self, folder: Path, gate: threading.Event | None = None) -> None:
        self.folder = folder
        self.gate = gate
        self.started = threading.Event()
        self.threads: list[threading.Thread] = []
        self.texts: list[str] = []

    def synthesize(self, text: str, *, voice: Any = 0, speed: float = 1.0, pitch: float = 0.0) -> dict[str, Any]:
        self.threads.append(threading.current_thread())
        self.texts.append(text)
        self.started.set()
        if self.gate is not None:
            assert self.gate.wait(10), "the test never released the TTS engine"
        path = self.folder / "kokoro-20260101-000000.wav"  # the same name every time, like Kokoro within a second
        path.write_bytes(b"RIFF\x00\x00\x00\x00WAVEfmt " + text.encode())
        return {"audio_path": str(path), "sampling_rate": 24000}


class StepLlm:
    def __init__(self, steps: list[str], *, engine_name: str = "transformers", on_step: Any = None,
                 honor_stop: bool = True) -> None:
        self.steps = steps
        self.engine_name = engine_name
        self.on_step = on_step
        self.honor_stop = honor_stop
        self.thread: threading.Thread | None = None
        self.finished = False

    def stream_chat(self, messages: Any, params: Any, *, stop_event: threading.Event, on_text: Any,
                    system_prompt: str | None = None) -> Any:
        self.thread = threading.current_thread()
        sent: list[str] = []
        for index, step in enumerate(self.steps):
            if self.honor_stop and stop_event.is_set():
                break
            on_text(step)
            sent.append(step)
            if self.on_step is not None:
                self.on_step(index)
        self.finished = True
        return SimpleNamespace(text="".join(sent), metrics=lambda: {"tokens_per_second": 9.0, "ttft_ms": 1.0})


class Asr:
    engine_name = "fake-asr"

    def transcribe(self, *_args: Any, **_kwargs: Any) -> dict[str, Any]:
        return {"text": "halo noelle", "chunks": [], "metrics": {"real_time_factor": 0.1}}


class Models:
    def __init__(self, llm: Any, tts: Any, *, fits: bool | None = None) -> None:
        self.engines = {"automatic-speech-recognition": Asr(), "text-generation": llm, "text-to-speech": tts}
        self.ensured: list[str] = []
        self.pins: list[tuple[str, ...]] = []
        if fits is not None:  # memory accounting like the real ModelManager
            self.device = "cpu"
            self.resolve_device = lambda spec: "cpu"
            self.get = lambda key: None
            self.resolve_source = lambda spec: "/models/tts"
            self.estimate_bytes = lambda spec, source, device: 1 if fits else 10**12
            self.resident_bytes = lambda: 0
            self.budget = lambda: SimpleNamespace(usable_bytes=10**9)

    def ensure(self, spec: FakeSpec, on_status: Any = None) -> Any:
        self.ensured.append(spec["task"])
        engine = self.engines[spec["task"]]
        return SimpleNamespace(engine=engine, engine_name=engine.engine_name, device="cpu", key=spec.key("cpu"))

    @contextmanager
    def pinned(self, *keys: str) -> Iterator[None]:
        self.pins.append(keys)
        yield


class Worker:
    def __init__(self, models: Models) -> None:
        self.models = models

    @staticmethod
    def spec(payload: dict[str, Any], default: str) -> FakeSpec:
        return FakeSpec({**payload, "task": payload.get("task") or default})


class Ctx:
    def __init__(self, audio: Path) -> None:
        self.payload = {"audio_path": str(audio), "messages": [], "asr": {"model_id": "org/asr"},
                        "tts": {"model_id": "org/tts"}, "llm": {"model_id": "org/llm"}, "voice": "af_heart",
                        "speed": 1.0}
        self.stop_event = threading.Event()
        self.job = SimpleNamespace(request_id="abcdef0123456789")
        self.events: list[tuple[str, dict[str, Any]]] = []
        self.lock = threading.Lock()

    def status(self, *_args: Any, **_kwargs: Any) -> None:
        pass

    def emit(self, event: Any, payload: dict[str, Any] | None = None) -> None:
        with self.lock:
            self.events.append((str(event), dict(payload or {})))

    def kinds(self) -> list[str]:
        return [kind for kind, _payload in self.events]


@pytest.fixture
def audio(tmp_path: Path) -> Path:
    path = tmp_path / "in.wav"
    path.write_bytes(b"RIFF")
    return path


def test_inline_turn_speaks_while_the_answer_is_still_generating(tmp_path: Path, audio: Path) -> None:
    ctx = Ctx(audio)
    audio_during: list[bool] = []
    llm = StepLlm([FIRST, SECOND, THIRD],
                  on_step=lambda index: audio_during.append(Event.AUDIO_CHUNK in ctx.kinds()))
    tts = FakeTts(tmp_path)
    models = Models(llm, tts)
    worker_service._cmd_voice_turn(Worker(models), ctx)  # type: ignore[arg-type]

    assert audio_during[0] is True  # the first sentence was spoken before the second one was generated
    kinds = ctx.kinds()
    assert kinds.index(Event.AUDIO_CHUNK) < max(i for i, kind in enumerate(kinds) if kind == Event.TOKEN_STREAM)
    assert models.ensured == ["automatic-speech-recognition", "text-generation", "text-to-speech"]
    assert all(thread is llm.thread for thread in tts.threads)  # inline: synthesized on the GPU lane
    chunks = [payload for kind, payload in ctx.events if kind == Event.AUDIO_CHUNK]
    assert [chunk["seq"] for chunk in chunks] == [0, 1, 2]
    paths = [chunk["audio_path"] for chunk in chunks]
    assert len(set(paths)) == 3 and all(Path(path).is_file() for path in paths)  # same engine file name, kept apart
    assert Path(paths[0]).read_bytes().endswith(FIRST.strip().encode())
    result = next(payload for kind, payload in ctx.events if kind == Event.RESULT)
    assert result["metrics"]["voice_mode"] == "streaming-inline"
    assert isinstance(result["metrics"]["time_to_first_audio_ms"], float)
    assert result["metrics"]["time_to_first_audio_ms"] >= 0 and result["metrics"]["tts_chunks"] == 3
    assert result["audio_chunks"] == chunks and result["transcript"] == "halo noelle"
    assert ("text-generation@cpu", "text-to-speech@cpu") in models.pins  # neither evicted mid-turn
    assert tts.texts == [FIRST.strip(), SECOND.strip(), THIRD]


def test_llama_server_turn_overlaps_synthesis_with_generation(tmp_path: Path, audio: Path) -> None:
    ctx = Ctx(audio)
    tts = FakeTts(tmp_path)
    overlapped: list[bool] = []

    def on_step(index: int) -> None:
        if index == 0:  # generation waits here until the helper thread is already synthesizing sentence one
            overlapped.append(tts.started.wait(10))

    llm = StepLlm([FIRST, SECOND, THIRD], engine_name="llama_server", on_step=on_step)
    worker_service._cmd_voice_turn(Worker(Models(llm, tts)), ctx)  # type: ignore[arg-type]

    assert overlapped == [True]
    assert tts.threads and all(thread is not llm.thread for thread in tts.threads)
    assert all(thread.name == "noelle-tts-overlap" for thread in tts.threads)
    assert not any(t.name == "noelle-tts-overlap" and t.is_alive() for t in threading.enumerate())
    kinds = ctx.kinds()
    chunks = [payload for kind, payload in ctx.events if kind == Event.AUDIO_CHUNK]
    assert [chunk["seq"] for chunk in chunks] == [0, 1, 2]
    assert max(i for i, kind in enumerate(kinds) if kind == Event.AUDIO_CHUNK) < kinds.index(Event.RESULT)
    metrics = next(payload for kind, payload in ctx.events if kind == Event.RESULT)["metrics"]
    assert metrics["voice_mode"] == "streaming-overlap" and metrics["time_to_first_audio_ms"] is not None


@pytest.mark.parametrize("engine", ["llama_server", "llama_cpp"])
def test_voice_mode_selection(engine: str) -> None:
    assert worker_service.voice_mode_for(engine) == "streaming-overlap"
    assert worker_service.voice_mode_for("transformers") == "streaming-inline"
    assert worker_service.voice_mode_for("mlx") == "streaming-inline"
    assert worker_service.voice_mode_for(engine, progressive=False) == "after-generation"


def test_barge_in_stops_generation_and_speech(tmp_path: Path, audio: Path) -> None:
    ctx = Ctx(audio)
    stopped_at: list[int] = []

    def on_step(index: int) -> None:
        if index == 0:
            stopped_at.append(len(ctx.events))
            ctx.stop_event.set()  # STOP_GENERATION from the I/O thread

    # Tokens may still arrive after the stop (a slow engine): they must not be spoken.
    llm = StepLlm([FIRST, SECOND, SECOND, THIRD], on_step=on_step, honor_stop=False)
    tts = FakeTts(tmp_path)
    with pytest.raises(Cancelled):
        worker_service._cmd_voice_turn(Worker(Models(llm, tts)), ctx)  # type: ignore[arg-type]
    after = ctx.events[stopped_at[0]:]
    assert Event.AUDIO_CHUNK not in [kind for kind, _payload in after]
    assert [kind for kind, _payload in ctx.events].count(Event.AUDIO_CHUNK) == 1
    assert tts.texts == [FIRST.strip()] and Event.RESULT not in ctx.kinds()


def test_barge_in_drops_a_chunk_still_being_synthesized_in_overlap_mode(tmp_path: Path, audio: Path) -> None:
    ctx = Ctx(audio)
    gate = threading.Event()
    tts = FakeTts(tmp_path, gate=gate)

    def on_step(index: int) -> None:
        if index == 0:
            assert tts.started.wait(10)
            ctx.stop_event.set()
            gate.set()  # the synthesis in flight completes after the stop

    llm = StepLlm([FIRST, SECOND], engine_name="llama_server", on_step=on_step)
    with pytest.raises(Cancelled):
        worker_service._cmd_voice_turn(Worker(Models(llm, tts)), ctx)  # type: ignore[arg-type]
    assert Event.AUDIO_CHUNK not in ctx.kinds()
    assert not any(t.name == "noelle-tts-overlap" and t.is_alive() for t in threading.enumerate())


def test_turn_speaks_after_generation_when_tts_does_not_fit(tmp_path: Path, audio: Path) -> None:
    ctx = Ctx(audio)
    audio_during: list[bool] = []
    llm = StepLlm([FIRST, SECOND], on_step=lambda _i: audio_during.append(Event.AUDIO_CHUNK in ctx.kinds()))
    models = Models(llm, FakeTts(tmp_path), fits=False)
    worker_service._cmd_voice_turn(Worker(models), ctx)  # type: ignore[arg-type]
    assert audio_during == [False, False]
    assert models.ensured[-1] == "text-to-speech"  # loaded after generation, like before
    metrics = next(payload for kind, payload in ctx.events if kind == Event.RESULT)["metrics"]
    assert metrics["voice_mode"] == "after-generation" and metrics["tts_chunks"] == 2


def test_voice_argument_mapping() -> None:
    assert worker_service.voice_argument(3, "transformers-tts") == 3
    assert worker_service.voice_argument("2", "transformers-tts") == 2
    assert worker_service.voice_argument("af_heart", "kokoro") == "af_heart"
    assert worker_service.voice_argument("alloy", "kokoro") == 0  # OpenAI names: the engine's default voice
    assert worker_service.voice_argument("af_heart", "transformers-tts") == 0
    assert worker_service.voice_argument(True, "kokoro") == 0


# --------------------------------------------------------------------- shell
def _session(tmp_path: Path) -> tuple[Any, list[Any]]:
    from PySide6.QtCore import QObject, Signal

    from noelle.app.services.voice_session import VoiceSession

    class Handle(QObject):
        event = Signal(str, dict)
        token = Signal(str)
        finished = Signal(dict)
        failed = Signal(dict)

        def __init__(self) -> None:
            super().__init__()
            self.cancelled = False

        def cancel(self) -> None:
            self.cancelled = True

    handles: list[Any] = []

    class Runtime:
        def request(self, _cmd: Any, _payload: dict[str, Any]) -> Any:
            handles.append(Handle())
            return handles[-1]

    class Settings(dict):
        def get(self, key: str, default: Any = None) -> Any:
            return {"voice.asr_model": "org/asr", "voice.tts_model": "org/tts"}.get(key, default)

    session = VoiceSession(SimpleNamespace(settings=Settings(), registry=None, runtime=Runtime()))
    session._play_next = lambda: None  # no audio device in tests: inspect the queue instead
    return session, handles


def _chunk(tmp_path: Path, seq: int) -> dict[str, Any]:
    path = tmp_path / f"chunk-{seq}.wav"
    path.write_bytes(b"RIFF")
    return {"seq": seq, "text": f"sentence {seq}", "audio_path": str(path), "sampling_rate": 24000}


def test_voice_session_plays_chunks_in_seq_order_as_they_arrive(qtbot: Any, tmp_path: Path) -> None:
    session, handles = _session(tmp_path)
    assert session.start_turn(str(tmp_path / "rec.wav"), [], llm_payload={"model_id": "org/llm"})
    ready: list[str] = []
    session.audio_ready.connect(ready.append)
    handle = handles[-1]
    handle.event.emit(Event.AUDIO_CHUNK, _chunk(tmp_path, 1))
    assert session._pending_audio == []  # waits for seq 0
    handle.event.emit(Event.AUDIO_CHUNK, _chunk(tmp_path, 0))
    assert [Path(p).name for p in session._pending_audio] == ["chunk-0.wav", "chunk-1.wav"]
    handle.event.emit(Event.AUDIO_CHUNK, _chunk(tmp_path, 1))  # duplicate: ignored
    assert len(session._pending_audio) == 2 and len(ready) == 2  # queued before RESULT
    handle.finished.emit({"text": "done"})
    assert session.state == "speaking"


def test_voice_session_ignores_a_stopped_turn(qtbot: Any, tmp_path: Path) -> None:
    session, handles = _session(tmp_path)
    assert session.start_turn(str(tmp_path / "rec.wav"), [], llm_payload={"model_id": "org/llm"})
    old = handles[-1]
    session.stop()
    assert old.cancelled and session.state == "idle"
    old.event.emit(Event.AUDIO_CHUNK, _chunk(tmp_path, 0))
    old.finished.emit({"text": "late"})
    assert session._pending_audio == [] and session.state == "idle"
