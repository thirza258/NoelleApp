"""ProviderStream registers each request in the task registry and reports its terminal outcome."""

from __future__ import annotations

import threading
from typing import Any, Iterator

import httpx
import pytest

from noelle.app.services.provider_stream import ProviderStream
from noelle.providers.provider import ProviderError
from noelle.tasks import TaskRegistry, TaskState, set_registry


@pytest.fixture
def registry() -> Iterator[TaskRegistry]:
    registry = TaskRegistry()
    set_registry(registry)
    yield registry
    set_registry(None)


class _Provider:
    id = "openai"
    name = "OpenAI"
    is_local = False

    def __init__(self, *, error: BaseException | None = None, block: bool = False) -> None:
        self.error = error
        self.block = block
        self.stopped = threading.Event()
        self.last_metrics = {"route": "cloud", "provider_id": "openai", "model_id": "gpt-4o-mini",
                             "substituted_from": "org/local", "substituted_to": "gpt-4o-mini", "reason": "test"}

    def stream_chat(self, messages: list[dict[str, Any]], **kwargs: Any) -> Iterator[str]:
        yield "Hel"
        if self.block:
            # Like a closed HTTP response: the blocked read ends with an error once cancelled.
            self.stopped.wait(5)
            raise ProviderError("NETWORK_ERROR", "connection closed", category="network")
        if self.error is not None:
            raise self.error
        yield "lo"

    def cancel(self) -> None:
        self.stopped.set()


def test_a_finished_stream_completes_its_task(qtbot: Any, registry: TaskRegistry) -> None:
    stream = ProviderStream()
    with qtbot.waitSignal(stream.finished, timeout=5000) as blocker:
        stream.start(_Provider(), [{"role": "user", "content": "hi"}], task="chat")
        task_id = stream.task_id
    assert blocker.args[0] == "Hello" and blocker.args[1]["substituted_to"] == "gpt-4o-mini"
    record = registry.get(task_id)
    assert record is not None and record.state == TaskState.COMPLETED
    assert record.kind == "provider.chat" and record.category == "network"
    assert record.correlation_id == stream.stream_id
    assert record.metadata["provider_id"] == "openai" and record.metadata["substituted_from"] == "org/local"


def test_a_provider_error_fails_its_task(qtbot: Any, registry: TaskRegistry) -> None:
    stream = ProviderStream()
    error = ProviderError("RATE_LIMITED", "slow down", category="cloud", recoverable=True)
    with qtbot.waitSignal(stream.failed, timeout=5000) as blocker:
        stream.start(_Provider(error=error), [], task="vision")
        task_id = stream.task_id
    payload = blocker.args[0]
    assert payload["code"] == "RATE_LIMITED" and payload["noelle_code"].startswith("NOELLE-PROVIDER")
    record = registry.get(task_id)
    assert record is not None and record.state == TaskState.FAILED and record.kind == "provider.vision"
    assert record.error["code"] == "RATE_LIMITED"


def test_unmapped_transport_errors_are_network_errors(qtbot: Any, registry: TaskRegistry) -> None:
    stream = ProviderStream()
    with qtbot.waitSignal(stream.failed, timeout=5000) as blocker:
        stream.start(_Provider(error=httpx.ConnectError("refused sk-test-SECRET0123456789abcdef")), [])
    payload = blocker.args[0]
    assert payload["code"] == "NETWORK_ERROR" and "SECRET0123456789" not in payload["message"]
    assert payload["noelle_code"]


def test_cancelling_the_task_stops_the_stream(qtbot: Any, registry: TaskRegistry) -> None:
    stream = ProviderStream()
    provider = _Provider(block=True)
    with qtbot.waitSignal(stream.token, timeout=5000):
        stream.start(provider, [])
    task_id = stream.task_id
    with qtbot.waitSignal(stream.failed, timeout=3000) as blocker:
        assert registry.cancel(task_id)  # e.g. from the task panel
    assert blocker.args[0]["code"] == "CANCELLED" and provider.stopped.is_set()
    record = registry.get(task_id)
    assert record is not None and record.state == TaskState.CANCELLED


def test_a_task_cancelled_before_it_runs_sends_nothing(registry: TaskRegistry) -> None:
    from noelle.app.services.provider_stream import _Task

    class _Never(_Provider):
        def stream_chat(self, messages: list[dict[str, Any]], **kwargs: Any) -> Iterator[str]:
            raise AssertionError("a cancelled request must not reach the provider")

    task = _Task(_Never(), [], {})
    failed: list[dict] = []
    task.signals.failed.connect(failed.append)
    task.cancel()
    task.run()
    assert failed and failed[0]["code"] == "CANCELLED"


def test_stream_cancel_marks_the_task_cancelled(qtbot: Any, registry: TaskRegistry) -> None:
    stream = ProviderStream()
    provider = _Provider(block=True)
    with qtbot.waitSignal(stream.token, timeout=5000):
        stream.start(provider, [])
    task_id = stream.task_id
    stream.cancel()
    assert provider.stopped.is_set() and not stream.running
    record = registry.get(task_id)
    assert record is not None and record.state == TaskState.CANCELLED
    qtbot.wait(100)  # the worker thread finishes quietly
