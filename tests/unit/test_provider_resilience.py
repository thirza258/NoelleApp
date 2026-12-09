"""Cloud provider resilience: retries, circuit breaker, credentials, cancellation, no silent switching."""

from __future__ import annotations

import json
import re
import socket
import threading
import time
from typing import Any, Callable, Iterator

import httpx
import pytest

from noelle.app.services.model_router import ModelRouter
from noelle.providers import credentials
from noelle.providers import hybrid as hybrid_module
from noelle.providers.anthropic_provider import AnthropicProvider
from noelle.providers.gemini_provider import GeminiProvider
from noelle.providers.hybrid import CloudProvider, HybridProvider
from noelle.providers.openai_provider import OpenAIProvider
from noelle.providers.openrouter_provider import OpenRouterProvider
from noelle.providers.provider import ProviderError
from noelle.providers.resilience import (
    CallHandle,
    ProviderHealth,
    RetryPolicy,
    reset_shared_health,
    shared_health,
)

KEY = "sk-test-RESILIENCE0123456789abcdef"
OTHER_KEY = "sk-test-OTHERKEY0123456789abcdefgh"
MESSAGES = [{"role": "user", "content": "hi"}]
Handler = Callable[[httpx.Request], httpx.Response]
FAST = RetryPolicy(max_attempts=3, base_delay_s=0.5, factor=2.0, max_delay_s=5.0, budget_s=60.0, jitter=0.0)


@pytest.fixture(autouse=True)
def _isolated(monkeypatch: pytest.MonkeyPatch) -> Iterator[list[float]]:
    """No real keys, fresh shared health, and recorded (not slept) backoff waits."""
    for provider in ("openai", "openrouter", "anthropic", "gemini"):
        for name in credentials.env_var_names(provider):
            monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(credentials, "_memory_keys", {})
    monkeypatch.setattr(credentials, "_unsaved", set())
    waits: list[float] = []

    def fake_wait(self: CallHandle, seconds: float) -> bool:
        waits.append(round(seconds, 3))
        return self.cancelled

    monkeypatch.setattr(CallHandle, "wait", fake_wait)
    reset_shared_health()
    yield waits
    reset_shared_health()


class _Server:
    """``httpx.MockTransport`` that answers from a script and counts requests."""

    def __init__(self, *responses: httpx.Response | Handler | BaseException) -> None:
        self.script = list(responses)
        self.requests: list[httpx.Request] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        item = self.script.pop(0) if len(self.script) > 1 else self.script[0]
        if isinstance(item, BaseException):
            raise item
        if callable(item):
            return item(request)
        return item

    def client(self) -> httpx.Client:
        return httpx.Client(transport=httpx.MockTransport(self))


def _ok(text: str = "hello") -> httpx.Response:
    return httpx.Response(200, json={"model": "gpt-4o-mini", "choices": [{"message": {"content": text}}],
                                     "usage": {"prompt_tokens": 3, "completion_tokens": 2}})


def _sse(*pieces: str) -> bytes:
    lines = [f"data: {json.dumps({'choices': [{'delta': {'content': piece}}]})}\n\n" for piece in pieces]
    return ("".join(lines) + "data: [DONE]\n\n").encode()


def _openai(server: _Server, *, key: str | None = KEY, **kwargs: Any) -> OpenAIProvider:
    kwargs.setdefault("retry", FAST)
    return OpenAIProvider(api_key=key, client=server.client(), **kwargs)


def _code(call: Callable[[], Any]) -> ProviderError:
    with pytest.raises(ProviderError) as info:
        call()
    return info.value


# ------------------------------------------------------------------ retry policy
def test_rate_limit_retry_honours_retry_after(_isolated: list[float]) -> None:
    server = _Server(httpx.Response(429, headers={"Retry-After": "2"}, json={"error": {"message": "slow down"}}),
                     _ok("done"))
    assert _openai(server).chat(MESSAGES) == "done"
    assert len(server.requests) == 2 and _isolated == [2.0]


def test_retry_after_beyond_the_budget_fails_at_once(_isolated: list[float]) -> None:
    server = _Server(httpx.Response(429, headers={"Retry-After": "30"}, json={"error": {"message": "slow"}}))
    policy = RetryPolicy(max_attempts=3, budget_s=10.0, jitter=0.0)
    error = _code(lambda: _openai(server, retry=policy).chat(MESSAGES))
    assert error.code == "RATE_LIMITED" and error.retry_after == 30
    assert "Retry after 30 s" in error.info.message
    assert len(server.requests) == 1 and _isolated == []


def test_backoff_grows_and_stops_after_max_attempts(_isolated: list[float]) -> None:
    server = _Server(httpx.Response(502, text="bad gateway"))
    error = _code(lambda: _openai(server).chat(MESSAGES))
    assert error.code == "CLOUD_ERROR" and len(server.requests) == 3
    assert _isolated == [0.5, 1.0]
    policy = RetryPolicy(base_delay_s=1.0, factor=2.0, max_delay_s=20.0, jitter=0.5)
    assert policy.backoff(1, lambda: 0.0) == 1.0 and policy.backoff(6, lambda: 0.0) == 20.0
    assert policy.backoff(2, lambda: 1.0) == 1.0  # jitter takes off up to half


@pytest.mark.parametrize("status,code", [(401, "UNAUTHORIZED"), (402, "QUOTA_EXCEEDED"), (400, "BAD_REQUEST"),
                                         (404, "MODEL_NOT_FOUND")])
def test_client_errors_are_never_retried(status: int, code: str, _isolated: list[float]) -> None:
    server = _Server(httpx.Response(status, headers={"Retry-After": "1"}, json={"error": {"message": "no"}}))
    error = _code(lambda: _openai(server).chat(MESSAGES))
    assert error.code == code and len(server.requests) == 1 and _isolated == []
    assert error.to_dict()["noelle_code"].startswith("NOELLE-")


class _FailAfterFirstChunk(httpx.SyncByteStream):
    def __iter__(self) -> Iterator[bytes]:
        yield _sse("Hel")[: -len(b"data: [DONE]\n\n")]
        raise httpx.ReadError("connection reset")


def test_stream_is_not_retried_after_the_first_token(_isolated: list[float]) -> None:
    server = _Server(httpx.Response(200, stream=_FailAfterFirstChunk()))
    received: list[str] = []
    with pytest.raises(ProviderError) as info:
        for token in _openai(server).stream_chat(MESSAGES):
            received.append(token)
    assert info.value.code == "NETWORK_ERROR"
    assert received == ["Hel"] and len(server.requests) == 1 and _isolated == []


def test_stream_start_is_retried_before_any_token(_isolated: list[float]) -> None:
    server = _Server(httpx.Response(503, json={"error": {"message": "overloaded"}}),
                     httpx.Response(200, content=_sse("Hi", "!")))
    assert list(_openai(server).stream_chat(MESSAGES)) == ["Hi", "!"]
    assert len(server.requests) == 2 and _isolated == [0.5]


# ------------------------------------------------------------------ OpenAI / OpenRouter error mapping
def _openrouter(server: _Server, **kwargs: Any) -> OpenRouterProvider:
    kwargs.setdefault("retry", RetryPolicy.disabled())
    return OpenRouterProvider(api_key=KEY, client=server.client(), **kwargs)


@pytest.mark.parametrize("factory", [lambda s: _openai(s, retry=RetryPolicy.disabled()), _openrouter],
                         ids=["openai", "openrouter"])
@pytest.mark.parametrize("exc,code", [(httpx.ConnectError("refused"), "NETWORK_ERROR"),
                                      (httpx.ReadTimeout("slow"), "TIMEOUT")])
def test_transport_errors_are_mapped(factory: Callable[[_Server], Any], exc: Exception, code: str) -> None:
    server = _Server(exc)
    provider = factory(server)
    assert _code(lambda: provider.chat(MESSAGES)).code == code
    with pytest.raises(ProviderError) as info:
        list(provider.stream_chat(MESSAGES))
    assert info.value.code == code and info.value.info.recoverable


@pytest.mark.parametrize("factory", [lambda s: _openai(s, retry=RetryPolicy.disabled()), _openrouter],
                         ids=["openai", "openrouter"])
def test_error_bodies_are_redacted(factory: Callable[[_Server], Any]) -> None:
    leaked = "sk-proj-LEAKEDleakedLEAKED0123456789"
    body = {"error": {"message": f"Incorrect API key provided: {KEY}. Also saw {leaked}."}}
    server = _Server(httpx.Response(400, json=body))
    error = _code(lambda: factory(server).chat(MESSAGES))
    text = json.dumps(error.to_dict())
    assert KEY not in text and leaked not in text and "Incorrect API key" in error.info.message


def test_openrouter_retries_429_with_retry_after(_isolated: list[float]) -> None:
    server = _Server(httpx.Response(429, headers={"Retry-After": "3"}, json={"error": {"message": "rate"}}),
                     _ok("fine"))
    assert _openrouter(server, retry=FAST).chat(MESSAGES) == "fine"
    assert _isolated == [3.0] and len(server.requests) == 2


# ------------------------------------------------------------------ circuit breaker
class _Clock:
    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now


def _error(code: str, status: int | None = None) -> ProviderError:
    from noelle.providers.cloud_common import CloudProviderError

    return CloudProviderError(code, code, category="cloud", recoverable=True, http_status=status)


def test_breaker_opens_half_opens_and_closes() -> None:
    clock = _Clock()
    health = ProviderHealth("openai", "OpenAI", failure_threshold=3, cooldown_s=60, clock=clock)
    for _ in range(3):
        assert health.before_call() is False
        health.record(_error("OVERLOADED", 503))
    assert health.state == "open"
    with pytest.raises(ProviderError) as info:
        health.before_call()
    data = info.value.to_dict()
    assert data["code"] == "CIRCUIT_OPEN" and data["category"] == "cloud" and data["recoverable"]
    assert "until" in data["message"] and data["noelle_code"].startswith("NOELLE-PROVIDER")
    snapshot = health.snapshot()
    assert snapshot["state"] == "open" and snapshot["consecutive_failures"] == 3
    assert snapshot["last_error_code"] == "OVERLOADED" and snapshot["opened_at"]
    clock.now += 61
    assert health.state == "half_open"
    assert health.before_call() is True  # the probe
    with pytest.raises(ProviderError):
        health.before_call()  # only one probe at a time
    health.record(_error("TIMEOUT"), probe=True)
    assert health.state == "open"  # a failed probe re-opens
    clock.now += 61
    assert health.before_call() is True
    health.record(None, probe=True)
    assert health.state == "closed" and health.snapshot()["consecutive_failures"] == 0


def test_auth_and_quota_errors_do_not_count() -> None:
    health = ProviderHealth("openai", failure_threshold=2)
    for code, status in (("UNAUTHORIZED", 401), ("QUOTA_EXCEEDED", 402), ("BAD_REQUEST", 400),
                         ("CLOUD_ERROR", 501)) * 3:
        health.record(_error(code, status))
    assert health.state == "closed" and health.snapshot()["consecutive_failures"] == 0


def test_open_circuit_fails_fast_without_a_request() -> None:
    server = _Server(httpx.Response(503, json={"error": {"message": "down"}}))
    health = ProviderHealth("openai", "OpenAI", failure_threshold=2, cooldown_s=60)
    provider = _openai(server, retry=RetryPolicy.disabled(), health=health)
    for _ in range(2):
        assert _code(lambda: provider.chat(MESSAGES)).code == "OVERLOADED"
    assert _code(lambda: provider.chat(MESSAGES)).code == "CIRCUIT_OPEN"
    with pytest.raises(ProviderError) as info:
        list(provider.stream_chat(MESSAGES))
    assert info.value.code == "CIRCUIT_OPEN" and len(server.requests) == 2
    assert provider.circuit_health()["state"] == "open"


# ------------------------------------------------------------------ credentials
@pytest.mark.parametrize("make", [
    lambda c, k: OpenAIProvider(api_key=k, client=c),
    lambda c, k: OpenRouterProvider(api_key=k, client=c),
    lambda c, k: AnthropicProvider(api_key=k, client=c, local_only=lambda: False),
    lambda c, k: GeminiProvider(api_key=k, client=c, local_only=lambda: False),
], ids=["openai", "openrouter", "anthropic", "gemini"])
@pytest.mark.parametrize("key", [None, "", "   "], ids=["none", "empty", "blank"])
def test_missing_key_fails_before_any_request(make: Callable[[httpx.Client, str | None], Any],
                                              key: str | None) -> None:
    server = _Server(_ok())
    provider = make(server.client(), key)
    assert _code(lambda: provider.chat(MESSAGES)).code == "MISSING_API_KEY"
    with pytest.raises(ProviderError) as info:
        list(provider.stream_chat(MESSAGES))
    assert info.value.code == "MISSING_API_KEY" and server.requests == []


def test_rejected_key_fails_fast_until_it_changes_or_the_connection_test_passes(
        monkeypatch: pytest.MonkeyPatch) -> None:
    from noelle.app.services.provider_manager import check_connection

    server = _Server(httpx.Response(401, json={"error": {"message": f"bad key {KEY}"}}))
    provider = _openai(server, health=shared_health("openai", "OpenAI"))
    assert _code(lambda: provider.chat(MESSAGES)).code == "UNAUTHORIZED"
    again = _code(lambda: provider.chat(MESSAGES))
    assert again.code == "UNAUTHORIZED" and "Test connection" in again.info.message
    assert len(server.requests) == 1 and shared_health("openai").snapshot()["key_rejected"]
    # The key itself is never stored, only a fingerprint.
    assert KEY not in repr(shared_health("openai").__dict__)
    # Another key is tried at once.
    other = _openai(server, key=OTHER_KEY, health=shared_health("openai"))
    assert _code(lambda: other.chat(MESSAGES)).code == "UNAUTHORIZED" and len(server.requests) == 2
    # A passing connection test clears the memory.
    monkeypatch.setattr(credentials, "_memory_keys", {"openai": KEY})
    ok, _message = check_connection("openai", client=_Server(httpx.Response(200, json={"data": []})).client())
    assert ok
    server.script = [_ok("back")]
    assert provider.chat(MESSAGES) == "back" and len(server.requests) == 3


def test_failed_connection_test_remembers_the_rejected_key(monkeypatch: pytest.MonkeyPatch) -> None:
    from noelle.app.services.provider_manager import ProviderManager

    monkeypatch.setattr(credentials, "_memory_keys", {"openrouter": KEY})
    ok, message = ProviderManager().test_connection(
        "openrouter", client=_Server(httpx.Response(401, text=f"invalid {KEY}")).client())
    assert not ok and KEY not in message
    status = ProviderManager().status("openrouter")
    assert status["circuit"]["key_rejected"] and status["storage"] == "keyring"
    server = _Server(_ok())
    provider = OpenRouterProvider(client=server.client(), health=shared_health("openrouter"))
    assert _code(lambda: provider.chat(MESSAGES)).code == "UNAUTHORIZED" and server.requests == []


def test_keyring_failure_keeps_the_key_for_the_session_and_says_so(
        monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture) -> None:
    import keyring

    from noelle.app.services.provider_manager import ProviderManager

    def broken(*_args: Any) -> None:
        raise RuntimeError("no backend")

    monkeypatch.setattr(keyring, "set_password", broken)
    manager = ProviderManager()
    statuses: list[tuple[str, str]] = []
    manager.provider_status_changed.connect(lambda pid, status: statuses.append((pid, status)))
    with caplog.at_level("WARNING", logger="noelle.providers.credentials"):
        assert manager.set_api_key("openai", f"  {KEY}  ") is False
    assert credentials.get_api_key("openai") == KEY and credentials.key_storage("openai") == "session"
    assert statuses == [("openai", "session_only")]
    assert "session only" in caplog.text and KEY not in caplog.text


def test_credentials_lookup_order_is_memory_env_keyring(monkeypatch: pytest.MonkeyPatch) -> None:
    env = credentials.env_var_names("openai")[0]
    monkeypatch.setenv(env, "sk-env-0123456789abcdefghij")
    assert credentials.get_api_key("openai") == "sk-env-0123456789abcdefghij"
    assert credentials.key_storage("openai") == "environment"
    monkeypatch.setattr(credentials, "_memory_keys", {"openai": "   "})
    assert credentials.get_api_key("openai") is None and not credentials.has_api_key("openai")


# ------------------------------------------------------------------ cancellation
class _BlockingBody(httpx.SyncByteStream):
    """Sends one token, then blocks like a stalled server until the response is closed."""

    def __init__(self) -> None:
        self.closed = threading.Event()

    def __iter__(self) -> Iterator[bytes]:
        yield _sse("Hel")[: -len(b"data: [DONE]\n\n")]
        if not self.closed.wait(10):
            raise AssertionError("the stream was never closed")
        raise httpx.ReadError("closed")

    def close(self) -> None:
        self.closed.set()


def _consume_in_thread(iterator: Iterator[str]) -> tuple[threading.Thread, threading.Event, dict[str, Any]]:
    first = threading.Event()
    box: dict[str, Any] = {"tokens": []}

    def run() -> None:
        try:
            for token in iterator:
                box["tokens"].append(token)
                first.set()
        except ProviderError as exc:
            box["error"] = exc.code
        finally:
            first.set()

    thread = threading.Thread(target=run, daemon=True)
    thread.start()
    return thread, first, box


def test_cancel_closes_a_blocked_stream_promptly() -> None:
    body = _BlockingBody()
    provider = _openai(_Server(httpx.Response(200, stream=body)))
    thread, first, box = _consume_in_thread(provider.stream_chat(MESSAGES))
    assert first.wait(5) and box["tokens"] == ["Hel"]
    started = time.monotonic()
    provider.cancel()
    thread.join(3)
    assert not thread.is_alive() and time.monotonic() - started < 2
    assert body.closed.is_set() and box.get("error") == "CANCELLED"


@pytest.fixture
def stalled_sse_server(monkeypatch: pytest.MonkeyPatch) -> Iterator[int]:
    """A loopback HTTP server that sends one SSE token and then stalls without closing."""
    for name in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "http_proxy", "https_proxy", "all_proxy"):
        monkeypatch.delenv(name, raising=False)
    listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    listener.bind(("127.0.0.1", 0))
    listener.listen(1)
    release = threading.Event()

    def serve() -> None:
        try:
            conn, _addr = listener.accept()
        except OSError:
            return
        with conn:
            data = b""
            while b"\r\n\r\n" not in data:
                data += conn.recv(65536)
            head, _sep, body = data.partition(b"\r\n\r\n")
            match = re.search(rb"content-length:\s*(\d+)", head, re.IGNORECASE)
            while match and len(body) < int(match.group(1)):
                body += conn.recv(65536)
            chunk = _sse("Hel")[: -len(b"data: [DONE]\n\n")]
            conn.sendall(b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nTransfer-Encoding: chunked\r\n\r\n"
                         + f"{len(chunk):x}\r\n".encode() + chunk + b"\r\n")
            release.wait(15)

    thread = threading.Thread(target=serve, daemon=True)
    thread.start()
    yield listener.getsockname()[1]
    release.set()
    listener.close()
    thread.join(5)


def test_cancel_interrupts_a_blocked_socket_read(stalled_sse_server: int) -> None:
    provider = OpenAIProvider(api_key=KEY, base_url=f"http://127.0.0.1:{stalled_sse_server}/v1",
                              retry=RetryPolicy.disabled())
    thread, first, box = _consume_in_thread(provider.stream_chat(MESSAGES))
    assert first.wait(5) and box["tokens"] == ["Hel"]
    started = time.monotonic()
    provider.cancel()  # the read is blocked inside the socket; the socket is shut down
    thread.join(3)
    assert not thread.is_alive() and time.monotonic() - started < 2
    assert box.get("error") == "CANCELLED"


def test_cancel_interrupts_the_backoff_wait(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(CallHandle, "wait", lambda self, seconds: self._event.wait(seconds))
    server = _Server(httpx.Response(503, json={"error": {"message": "down"}}))
    provider = _openai(server, retry=RetryPolicy(max_attempts=3, base_delay_s=30, jitter=0.0, budget_s=120))
    thread, first, box = _consume_in_thread(provider.stream_chat(MESSAGES))
    deadline = time.monotonic() + 5
    while not server.requests and time.monotonic() < deadline:
        time.sleep(0.01)
    time.sleep(0.05)
    provider.cancel()
    thread.join(3)
    assert not thread.is_alive() and box.get("error") == "CANCELLED" and len(server.requests) == 1


class _Adapter:
    """Cloud adapter stand-in whose stream blocks until cancelled."""

    def __init__(self, provider_id: str, default_model: str = "") -> None:
        self.id = provider_id
        self.default_model = default_model
        self.calls: list[str | None] = []
        self.cancelled = threading.Event()
        self.last_metrics = {"provider_id": provider_id, "output_tokens": 1}

    def chat(self, messages: list[dict[str, Any]], *, model: str | None = None, **params: Any) -> str:
        self.calls.append(model)
        return f"{self.id}:{model}"

    def stream_chat(self, messages: list[dict[str, Any]], *, model: str | None = None, **params: Any) -> Any:
        self.calls.append(model)
        yield f"{self.id}:{model}"
        self.cancelled.wait(5)

    def cancel(self) -> None:
        self.cancelled.set()


def _cloud() -> tuple[CloudProvider, dict[str, _Adapter]]:
    fakes = {"openai": _Adapter("openai"), "openrouter": _Adapter("openrouter"),
             "anthropic": _Adapter("anthropic", "claude-opus-5-5"), "gemini": _Adapter("gemini", "gemini-4-hydrogen")}
    return CloudProvider(**fakes), fakes


def _keys(monkeypatch: pytest.MonkeyPatch, *providers: str) -> None:
    monkeypatch.setattr(hybrid_module, "has_api_key", lambda provider: provider in providers)


class _Local:
    is_local = True

    def __init__(self, error: str | None = None) -> None:
        self.error = error

    def chat(self, messages: list[dict[str, Any]], **params: Any) -> str:
        if self.error:
            raise ProviderError(self.error, "local failed", category="runtime")
        return "local"

    def stream_chat(self, messages: list[dict[str, Any]], **params: Any) -> Any:
        if self.error:
            raise ProviderError(self.error, "local failed", category="runtime")
        yield "local"


def test_hybrid_cancel_reaches_the_cloud_stream(monkeypatch: pytest.MonkeyPatch) -> None:
    _keys(monkeypatch, "anthropic")
    cloud, fakes = _cloud()
    hybrid = HybridProvider(_Local(), cloud, policy={"chat": "cloud"})
    stream = hybrid.stream_chat(MESSAGES, model="claude-opus-5-5")
    assert next(stream) == "anthropic:claude-opus-5-5"
    hybrid.cancel()
    assert fakes["anthropic"].cancelled.is_set() and not fakes["openai"].cancelled.is_set()


# ------------------------------------------------------------------ no silent switching
def test_direct_cloud_substitution_needs_consent(monkeypatch: pytest.MonkeyPatch) -> None:
    _keys(monkeypatch, "anthropic")
    cloud, fakes = _cloud()
    asked: list[str] = []
    hybrid = HybridProvider(_Local(), cloud, policy={"chat": "cloud"},
                            consent=lambda _reason, destination: asked.append(destination) or False)
    error = _code(lambda: hybrid.chat(MESSAGES, model="Qwen/Qwen2.5-7B-Instruct"))
    assert error.code == "CONSENT_DENIED" and asked == ["Anthropic (claude-opus-5-5)"]
    assert error.to_dict()["noelle_code"].startswith("NOELLE-PROVIDER")
    with pytest.raises(ProviderError) as info:
        list(hybrid.stream_chat(MESSAGES, model="Qwen/Qwen2.5-7B-Instruct"))
    assert info.value.code == "CONSENT_DENIED"
    assert not any(fake.calls for fake in fakes.values())  # nothing was sent
    hybrid.consent = None
    assert _code(lambda: hybrid.chat(MESSAGES, model="Qwen/Qwen2.5-7B-Instruct")).code == "MODEL_NOT_FOUND"
    assert not any(fake.calls for fake in fakes.values())
    hybrid.consent = lambda _reason, _destination: True
    assert hybrid.chat(MESSAGES, model="Qwen/Qwen2.5-7B-Instruct") == "anthropic:claude-opus-5-5"
    metrics = hybrid.last_metrics
    assert metrics["provider_id"] == "anthropic" and metrics["model_id"] == "claude-opus-5-5"
    assert metrics["substituted_from"] == "Qwen/Qwen2.5-7B-Instruct"
    assert metrics["substituted_to"] == "claude-opus-5-5" and metrics["reason"]


def test_direct_cloud_route_without_substitution_does_not_ask(monkeypatch: pytest.MonkeyPatch) -> None:
    _keys(monkeypatch, "anthropic")
    cloud, _fakes = _cloud()
    hybrid = HybridProvider(_Local(), cloud, policy={"chat": "cloud"})
    assert hybrid.chat(MESSAGES, model="claude-opus-5-5") == "anthropic:claude-opus-5-5"
    metrics = hybrid.last_metrics
    assert metrics["route"] == "cloud" and metrics["provider_id"] == "anthropic"
    assert "substituted_from" not in metrics and metrics["output_tokens"] == 1


def test_local_repo_ids_reach_openrouter_only_when_listed(monkeypatch: pytest.MonkeyPatch) -> None:
    _keys(monkeypatch, "openrouter")
    cloud, fakes = _cloud()
    fakes["openrouter"]._cached_models = ["qwen/qwen2.5-7b-instruct"]  # type: ignore[attr-defined]
    asked: list[str] = []
    hybrid = HybridProvider(_Local("LOAD_FAILED"), cloud, policy={"fallback": "cloud"},
                            consent=lambda _reason, destination: asked.append(destination) or True)
    assert hybrid.chat(MESSAGES, model="Qwen/Qwen2.5-7B-Instruct") == "openrouter:qwen/qwen2.5-7b-instruct"
    assert asked == ["OpenRouter (qwen/qwen2.5-7b-instruct)"]
    metrics = hybrid.last_metrics
    assert metrics["fallback_from"] == "local" and metrics["fallback_reason"] == "LOAD_FAILED"
    assert "substituted_from" not in metrics
    # Not listed: the single consent prompt names the substitute; the repo id is never sent.
    asked.clear()
    assert hybrid.chat(MESSAGES, model="someone/private-finetune") == "openrouter:anthropic/claude-opus-5.5"
    assert asked == ["OpenRouter (anthropic/claude-opus-5.5)"]
    assert ("someone/private-finetune" not in fakes["openrouter"].calls)
    assert hybrid.last_metrics["substituted_from"] == "someone/private-finetune"


def test_fallback_denied_sends_nothing(monkeypatch: pytest.MonkeyPatch) -> None:
    _keys(monkeypatch, "openrouter")
    cloud, fakes = _cloud()
    hybrid = HybridProvider(_Local("LOAD_FAILED"), cloud, policy={"fallback": "cloud"},
                            consent=lambda _reason, _destination: False)
    assert _code(lambda: hybrid.chat(MESSAGES, model="org/model")).code == "LOAD_FAILED"
    assert not any(fake.calls for fake in fakes.values())


def test_model_router_fallback_is_opt_in() -> None:
    router = ModelRouter(available_providers={"openrouter"}, local_model="local/qwen", local_ready=True)
    route = router.resolve("frontier-fast", [])
    assert route.fallbacks == () and router.next_fallback(route, route.chain()[0]) is None
    calls: list[tuple[str, str]] = []

    def failing(provider: str, model: str) -> str:
        calls.append((provider, model))
        raise ProviderError("OVERLOADED", "busy", category="cloud")

    with pytest.raises(ProviderError):
        router.execute(route, failing)
    assert len(calls) == 1


def test_model_router_records_every_substitution() -> None:
    router = ModelRouter(available_providers={"openrouter"}, local_model="local/qwen", local_ready=True,
                         allow_fallback=True)
    route = router.resolve("frontier-fast", [])
    chain = route.chain()
    assert len(chain) >= 2

    def flaky(provider: str, model: str) -> str:
        if (provider, model) == chain[0]:
            raise ProviderError("OVERLOADED", "busy", category="cloud")
        return f"{provider}:{model}"

    result = router.execute(route, flaky)
    assert result.value == f"{chain[1][0]}:{chain[1][1]}"
    assert result.metrics["substituted_from"] == f"{chain[0][0]}/{chain[0][1]}"
    assert result.metrics["substituted_to"] == f"{chain[1][0]}/{chain[1][1]}"
    assert result.metrics["reason"] == "OVERLOADED" and len(result.metrics["substitutions"]) == 1

    def refused(provider: str, model: str) -> str:
        raise ProviderError("CONSENT_DENIED", "no", category="privacy")

    with pytest.raises(ProviderError):
        router.execute(route, refused)  # a refusal never moves to another provider
