"""KPI: zero memory leaks on unload — once a model is unloaded nothing in the model manager keeps its
engine (or the weights the engine holds) alive, and the device cache flush runs.

Fake engines stand in for real ones; weak references prove the objects are gone. Engines with a
reference cycle need a garbage-collection pass; ``devices.empty_cache`` starts with one.
"""

from __future__ import annotations

import gc
import logging
import weakref
from pathlib import Path
from typing import Any

import pytest

from noelle.runtime import devices
from noelle.runtime import model_manager as mm
from noelle.runtime.generation import TransformersTextEngine
from noelle.runtime.model_manager import ModelManager, ModelSpec


class Weights:
    """Stands in for a tensor; weak-referenceable so the test can tell when it is freed."""

    def __init__(self, size: int) -> None:
        self.data = bytearray(size)


class FakeEngine:
    def __init__(self, *, fail_release: bool = False, cycle: bool = False) -> None:
        self.weights = Weights(4 * 1024 * 1024)
        self.cycle = self if cycle else None  # a cycle can only be freed by a gc pass
        self.fail_release = fail_release
        self.released = False

    def release(self) -> None:
        self.released = True
        if self.fail_release:
            raise RuntimeError("release failed")
        self.weights = None  # type: ignore[assignment]


@pytest.fixture()
def flushes(monkeypatch: pytest.MonkeyPatch) -> list[str | None]:
    """Record device cache flushes; like the real one, each flush starts with gc.collect()."""
    calls: list[str | None] = []

    def empty_cache(device: str | None = None) -> None:
        calls.append(device)
        gc.collect()

    monkeypatch.setattr(devices, "empty_cache", empty_cache)
    # pytest's log capture keeps every record, and a record with exc_info keeps its traceback and so
    # the frames (and engines) it passes through. The app's file handlers format records and drop
    # them, so the manager logs to an unregistered logger here, which pytest cannot attach to.
    quiet = logging.Logger("kpi-memory")
    quiet.addHandler(logging.NullHandler())
    quiet.propagate = False
    monkeypatch.setattr(mm, "log", quiet)
    return calls


def load(manager: ModelManager, tmp_path: Path, model_id: str, engine: Any, name: str = "fake") -> str:
    folder = tmp_path / model_id.replace("/", "_")
    folder.mkdir(exist_ok=True)
    original = manager._load_engine

    def fake_load(spec: ModelSpec, source: str, device: str) -> tuple[Any, str]:
        return engine, name

    manager._load_engine = fake_load  # type: ignore[method-assign]
    try:
        loaded = manager.ensure(ModelSpec(model_id=model_id, local_path=str(folder)))
    finally:
        manager._load_engine = original  # type: ignore[method-assign]
    return loaded.key


def test_unload_drops_every_reference_and_flushes(tmp_path: Path, flushes: list[str | None]) -> None:
    manager = ModelManager("cpu")
    engine = FakeEngine()
    engine_ref, weights_ref = weakref.ref(engine), weakref.ref(engine.weights)
    key = load(manager, tmp_path, "org/model", engine)
    loaded = manager.get(key)
    assert loaded is not None and loaded.engine is engine and manager.snapshot()[0]["model_id"] == "org/model"
    del engine
    assert engine_ref() is not None  # still loaded: the manager holds it

    assert manager.unload(key) is True
    assert engine_ref() is None and weights_ref() is None
    assert loaded.engine is None  # a LoadedModel kept by a caller no longer pins the engine
    assert flushes == ["cpu"] and manager.snapshot() == [] and manager.get(key) is None
    assert manager.unload(key) is False and flushes == ["cpu"]


def test_a_failing_release_still_frees_the_engine(tmp_path: Path, flushes: list[str | None]) -> None:
    manager = ModelManager("cpu")
    engine = FakeEngine(fail_release=True)
    engine_ref = weakref.ref(engine)
    key = load(manager, tmp_path, "org/broken", engine)
    del engine
    assert manager.unload(key) is True
    assert engine_ref() is None and flushes == ["cpu"]


def test_eviction_and_unload_matching_free_every_engine(tmp_path: Path, flushes: list[str | None]) -> None:
    manager = ModelManager("cpu", keep_loaded=False)  # one model at a time: loading B evicts A
    first, second, third = FakeEngine(), FakeEngine(), FakeEngine()
    refs = [weakref.ref(first), weakref.ref(second), weakref.ref(third)]
    load(manager, tmp_path, "org/a", first)
    del first
    load(manager, tmp_path, "org/b", second)
    assert refs[0]() is None and flushes == ["cpu"]
    assert [m["model_id"] for m in manager.snapshot()] == ["org/b"]

    manager.keep_loaded = True
    load(manager, tmp_path, "org/c", third)
    del second, third
    assert sorted(manager.unload_matching()) == ["org/b|auto|cpu|" + _path_hash(tmp_path, "org/b"),
                                                 "org/c|auto|cpu|" + _path_hash(tmp_path, "org/c")]
    assert all(ref() is None for ref in refs) and manager.snapshot() == []
    assert flushes == ["cpu", "cpu", "cpu"]


def _path_hash(tmp_path: Path, model_id: str) -> str:
    import hashlib

    return hashlib.sha1(str(tmp_path / model_id.replace("/", "_")).encode()).hexdigest()[:8]


def test_the_manager_lets_go_before_the_flush(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                              flushes: list[str | None]) -> None:
    manager = ModelManager("cpu")
    key = load(manager, tmp_path, "org/order", FakeEngine())
    seen: list[Any] = []
    monkeypatch.setattr(devices, "empty_cache", lambda device=None: seen.append((device, manager.get(key),
                                                                                manager.resident_bytes())))
    manager.unload(key)
    assert seen == [("cpu", None, 0)]


def test_cyclic_engines_hold_no_references_after_unload(tmp_path: Path, flushes: list[str | None]) -> None:
    manager = ModelManager("cpu")
    engine = FakeEngine(cycle=True)
    engine_ref = weakref.ref(engine)
    key = load(manager, tmp_path, "org/cyclic", engine)
    del engine
    manager.unload(key)
    gc.collect()  # only garbage is left: nothing in the manager references the engine
    assert engine_ref() is None and flushes == ["cpu"]


def test_the_flush_itself_reclaims_cyclic_engines(tmp_path: Path, flushes: list[str | None]) -> None:
    manager = ModelManager("cpu")
    engine = FakeEngine(cycle=True)
    engine_ref = weakref.ref(engine)
    key = load(manager, tmp_path, "org/cyclic", engine)
    del engine
    gc.disable()  # no automatic gc pass may help between unload and the assertion
    try:
        manager.unload(key)
        assert engine_ref() is None
    finally:
        gc.enable()


def test_transformers_engine_release_frees_model_tokenizer_and_draft(tmp_path: Path,
                                                                     flushes: list[str | None]) -> None:
    class HFModel:
        def __init__(self) -> None:
            self.weights = Weights(1024)

    class Tokenizer:
        model_max_length = 2048
        pad_token_id = 0

    model, tokenizer, draft = HFModel(), Tokenizer(), HFModel()
    refs = [weakref.ref(model), weakref.ref(tokenizer), weakref.ref(draft), weakref.ref(model.weights)]
    manager = ModelManager("cpu")
    engine = TransformersTextEngine(model, tokenizer, "cpu", {}, assistant_model=draft)
    key = load(manager, tmp_path, "org/hf", engine, name="transformers")
    del model, tokenizer, draft, engine
    assert all(ref() is not None for ref in refs)
    manager.unload(key)
    assert [ref() for ref in refs] == [None, None, None, None]
    assert flushes == ["cpu"]


def test_model_change_callback_failure_does_not_keep_the_engine(tmp_path: Path, flushes: list[str | None]) -> None:
    def broken_callback() -> None:
        raise RuntimeError("telemetry down")

    manager = ModelManager("cpu", on_change=broken_callback)
    engine = FakeEngine()
    engine_ref = weakref.ref(engine)
    key = load(manager, tmp_path, "org/telemetry", engine)
    del engine
    assert manager.unload(key)
    assert engine_ref() is None and flushes == ["cpu"]
