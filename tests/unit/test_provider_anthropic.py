"""Anthropic Messages API adapter: request shape, parsing, streaming, errors, cost, privacy."""

from __future__ import annotations

import json
import logging
from typing import Any, Callable

import httpx
import pytest

from noelle.providers.anthropic_provider import (
    ANTHROPIC_VERSION,
    FALLBACK_BETA,
    AnthropicProvider,
    anthropic_messages,
)
from noelle.providers.base import Modality, NodeRequest
from noelle.providers.provider import Provider, ProviderError
from noelle.providers.resilience import CallHandle

KEY = "sk-ant-api03-" + "k" * 40
PNG = b"\x89PNG\r\n\x1a\n" + b"\x00" * 16

Handler = Callable[[httpx.Request], httpx.Response]


@pytest.fixture(autouse=True)
def _no_retry_sleep(monkeypatch: pytest.MonkeyPatch) -> None:
    """Transient errors are retried (noelle.providers.resilience); skip the real backoff waits here."""
    monkeypatch.setattr(CallHandle, "wait", lambda self, seconds: self.cancelled)


def _provider(handler: Handler, **kwargs: Any) -> AnthropicProvider:
    kwargs.setdefault("local_only", lambda: False)
    return AnthropicProvider(api_key=KEY, client=httpx.Client(transport=httpx.MockTransport(handler)), **kwargs)


def _message(text: str = "Halo dari Claude", **overrides: Any) -> dict[str, Any]:
    body = {
        "id": "msg_1", "type": "message", "role": "assistant", "model": "claude-opus-5-5",
        "content": [{"type": "thinking", "thinking": "", "signature": "sig"}, {"type": "text", "text": text}],
        "stop_reason": "end_turn",
        "usage": {"input_tokens": 1000, "output_tokens": 500, "cache_read_input_tokens": 2000,
                  "cache_creation_input_tokens": 400},
    }
    body.update(overrides)
    return body


def _sse(*events: tuple[str, dict[str, Any]]) -> bytes:
    return "".join(f"event: {name}\ndata: {json.dumps(payload)}\n\n" for name, payload in events).encode()


def _error(status: int, error_type: str, message: str, headers: dict[str, str] | None = None,
           **extra: Any) -> httpx.Response:
    return httpx.Response(status, headers=headers or {},
                          json={"type": "error", "error": {"type": error_type, "message": message, **extra},
                                "request_id": "req_123"})


# ------------------------------------------------------------------ request shape
def test_chat_request_headers_body_and_system_handling() -> None:
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(200, json=_message())

    provider = _provider(handler)
    text = provider.chat([{"role": "system", "content": "Be brief."},
                          {"role": "user", "content": "Halo"},
                          {"role": "assistant", "content": "Hai!"},
                          {"role": "user", "content": "Apa kabar?"}],
                         model="claude-opus-5-5", system_prompt="You are Noelle.", temperature=0.2, top_p=0.9,
                         top_k=5, params={"max_new_tokens": 321, "temperature": 0.1}, task="text-generation",
                         speculative={"mode": "off"})
    assert text == "Halo dari Claude"  # the thinking block is not part of the answer
    request = seen[0]
    assert str(request.url) == "https://api.anthropic.com/v1/messages"
    assert request.headers["x-api-key"] == KEY
    assert request.headers["anthropic-version"] == ANTHROPIC_VERSION == "2026-10-21"
    assert request.headers["content-type"] == "application/json"
    assert "authorization" not in request.headers
    body = json.loads(request.content)
    assert body["model"] == "claude-opus-5-5"
    assert body["max_tokens"] == 16_000  # nested worker params (max_new_tokens=321) are local knobs
    assert body["system"] == "You are Noelle.\n\nBe brief."
    assert [m["role"] for m in body["messages"]] == ["user", "assistant", "user"]
    assert all(m["role"] != "system" for m in body["messages"])
    for forbidden in ("temperature", "top_p", "top_k", "stream", "tools"):
        assert forbidden not in body
    # Opus 5.5 opts into server-side refusal fallbacks.
    assert body["fallbacks"] == "default" and request.headers["anthropic-beta"] == FALLBACK_BETA


def test_fallbacks_only_for_supported_models_and_effort_passthrough() -> None:
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(200, json=_message(model="claude-haiku-5-5"))

    provider = _provider(handler)
    provider.chat([{"role": "user", "content": "hi"}], model="claude-haiku-5-5", effort="low")
    body = json.loads(seen[0].content)
    assert "fallbacks" not in body and "anthropic-beta" not in seen[0].headers
    assert body["output_config"] == {"effort": "low"}
    assert body["max_tokens"] == 16_000  # non-streaming default when the caller sets none

    _provider(handler, refusal_fallbacks=False).chat([{"role": "user", "content": "hi"}], model="claude-opus-5-5")
    assert "fallbacks" not in json.loads(seen[1].content)


def test_openrouter_spelling_is_translated_and_foreign_ids_are_refused() -> None:
    seen: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(json.loads(request.content))
        return httpx.Response(200, json=_message())

    provider = _provider(handler)
    provider.chat([{"role": "user", "content": "hi"}], model="anthropic/claude-opus-5.5")
    assert seen[0]["model"] == "claude-opus-5-5"
    for foreign in ("gpt-4o-mini", "Qwen/Qwen2.5-7B-Instruct", "google/gemini-4-hydrogen"):
        with pytest.raises(ProviderError) as info:
            provider.chat([{"role": "user", "content": "hi"}], model=foreign)
        assert info.value.code == "MODEL_NOT_FOUND"
    assert len(seen) == 1  # refused ids never reach the network


def test_image_parts_are_converted_to_base64_blocks() -> None:
    converted = anthropic_messages([{"role": "user", "content": [
        {"type": "text", "text": "What is this?"},
        {"type": "image_url", "image_url": {"url": "data:image/png;base64,iVBORw0KGgo="}},
        {"type": "image_url", "image_url": {"url": "https://example.com/cat.jpg"}},
    ]}])
    blocks = converted[0]["content"]
    assert blocks[0] == {"type": "text", "text": "What is this?"}
    assert blocks[1] == {"type": "image", "source": {"type": "base64", "media_type": "image/png",
                                                     "data": "iVBORw0KGgo="}}
    assert blocks[2] == {"type": "image", "source": {"type": "url", "url": "https://example.com/cat.jpg"}}


def test_execute_vision_puts_the_image_first(tmp_path: Any) -> None:
    seen: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(json.loads(request.content))
        return httpx.Response(200, json=_message("A cat."))

    provider = _provider(handler)
    response = provider.execute(NodeRequest(modality=Modality.VISION, image_bytes=PNG, prompt="",
                                            model="claude-sonnet-5-5", system_prompt="Short answers."))
    assert response.is_success and response.output == "A cat."
    content = seen[0]["messages"][0]["content"]
    assert content[0]["type"] == "image" and content[0]["source"]["media_type"] == "image/png"
    assert content[1] == {"type": "text", "text": "Describe this image."}
    assert seen[0]["system"] == "Short answers."

    image = tmp_path / "photo.png"
    image.write_bytes(PNG)
    assert provider.vision(str(image), "Caption?", model="claude-opus-5-5") == "A cat."
    assert seen[1]["messages"][0]["content"][1]["text"] == "Caption?"


# ----------------------------------------------------------- parsing & accounting
def test_execute_reports_tokens_and_published_cost() -> None:
    provider = _provider(lambda request: httpx.Response(200, json=_message()))
    response = provider.execute(NodeRequest(modality=Modality.LLM, prompt="Halo", model="claude-opus-5-5"))
    assert response.is_success and response.output == "Halo dari Claude"
    tel = response.telemetry
    assert tel.input_tokens == 1000 + 2000 + 400 and tel.output_tokens == 500
    # $4 in / $20 out / $0.20 cache read / 1.25x input for 5-minute cache writes (per 1M tokens)
    assert tel.cost_usd == pytest.approx((1000 * 4 + 500 * 20 + 2000 * 0.20 + 400 * 4 * 1.25) / 1e6)
    assert response.raw_payload["cost_known"] is True and response.raw_payload["pricing"] == "published"
    assert response.model_id == "claude-opus-5-5"
    assert provider.estimate_cost(NodeRequest(modality=Modality.LLM, prompt="a b c", model="claude-opus-5-5")) > 0


def test_unknown_price_is_reported_as_unknown_not_guessed() -> None:
    provider = _provider(lambda request: httpx.Response(200, json=_message(model="claude-future-9")))
    response = provider.execute(NodeRequest(modality=Modality.LLM, prompt="hi", model="claude-future-9"))
    assert response.is_success
    assert response.telemetry.cost_usd == 0.0
    assert response.raw_payload["cost_known"] is False and response.raw_payload["cost_usd"] is None
    assert provider.estimate_cost(NodeRequest(modality=Modality.LLM, prompt="hi", model="claude-future-9")) == 0.0


def test_refusal_and_exhausted_budget_are_structured_errors() -> None:
    refused = _provider(lambda request: httpx.Response(200, json=_message(
        "", content=[], stop_reason="refusal", stop_details={"type": "refusal", "category": "cyber"})))
    with pytest.raises(ProviderError) as info:
        refused.chat([{"role": "user", "content": "x"}])
    assert info.value.code == "REFUSED" and "cyber" in info.value.info.message
    failed = refused.execute(NodeRequest(modality=Modality.LLM, prompt="x"))
    assert failed.is_error and failed.raw_payload["error"]["code"] == "REFUSED"

    truncated = _provider(lambda request: httpx.Response(200, json=_message(
        "", content=[{"type": "thinking", "thinking": "", "signature": "s"}], stop_reason="max_tokens")))
    with pytest.raises(ProviderError) as info:
        truncated.chat([{"role": "user", "content": "x"}], max_tokens=64)
    assert info.value.code == "MAX_TOKENS_REACHED" and "64" in info.value.info.message


# ------------------------------------------------------------------- streaming
STREAM = (
    ("message_start", {"type": "message_start", "message": {"id": "msg_1", "type": "message", "role": "assistant",
                                                            "model": "claude-opus-5-5", "content": [],
                                                            "usage": {"input_tokens": 25, "output_tokens": 1}}}),
    ("content_block_start", {"type": "content_block_start", "index": 0,
                             "content_block": {"type": "thinking", "thinking": ""}}),
    ("content_block_delta", {"type": "content_block_delta", "index": 0,
                             "delta": {"type": "thinking_delta", "thinking": "secret plan"}}),
    ("content_block_delta", {"type": "content_block_delta", "index": 0,
                             "delta": {"type": "signature_delta", "signature": "abc"}}),
    ("content_block_stop", {"type": "content_block_stop", "index": 0}),
    ("ping", {"type": "ping"}),
    ("content_block_start", {"type": "content_block_start", "index": 1,
                             "content_block": {"type": "text", "text": ""}}),
    ("content_block_delta", {"type": "content_block_delta", "index": 1,
                             "delta": {"type": "text_delta", "text": "Halo "}}),
    ("content_block_delta", {"type": "content_block_delta", "index": 1,
                             "delta": {"type": "text_delta", "text": "Noelle"}}),
    ("content_block_stop", {"type": "content_block_stop", "index": 1}),
    ("message_delta", {"type": "message_delta", "delta": {"stop_reason": "end_turn"},
                       "usage": {"output_tokens": 15}}),
    ("message_stop", {"type": "message_stop"}),
)


def test_stream_chat_yields_text_only_and_accounts_usage() -> None:
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(200, headers={"content-type": "text/event-stream"}, content=_sse(*STREAM))

    provider = _provider(handler)
    tokens = list(provider.stream_chat([{"role": "user", "content": "Halo"}], model="claude-opus-5-5",
                                       system_prompt="Noelle persona"))
    assert tokens == ["Halo ", "Noelle"]
    body = json.loads(seen[0].content)
    assert body["stream"] is True and body["system"] == "Noelle persona" and body["max_tokens"] == 64_000
    metrics = provider.last_metrics
    assert metrics["input_tokens"] == 25 and metrics["output_tokens"] == 15  # message_delta usage is cumulative
    assert metrics["cost_usd"] == pytest.approx((25 * 4 + 15 * 20) / 1e6)
    assert metrics["stop_reason"] == "end_turn" and metrics["model"] == "claude-opus-5-5"


def test_stream_error_event_and_refusal_raise() -> None:
    overloaded = STREAM[:2] + (("error", {"type": "error", "error": {"type": "overloaded_error",
                                                                     "message": "Overloaded"}}),)
    provider = _provider(lambda request: httpx.Response(200, content=_sse(*overloaded)))
    with pytest.raises(ProviderError) as info:
        list(provider.stream_chat([{"role": "user", "content": "x"}]))
    assert info.value.code == "OVERLOADED" and info.value.info.recoverable

    refusal = STREAM[:-2] + (("message_delta", {"type": "message_delta", "delta": {"stop_reason": "refusal"},
                                                "usage": {"output_tokens": 3}}),
                             ("message_stop", {"type": "message_stop"}))
    provider = _provider(lambda request: httpx.Response(200, content=_sse(*refusal)))
    received: list[str] = []
    with pytest.raises(ProviderError) as info:
        for token in provider.stream_chat([{"role": "user", "content": "x"}]):
            received.append(token)
    assert info.value.code == "REFUSED" and received == ["Halo ", "Noelle"]


def test_stream_http_error_maps_before_any_token() -> None:
    provider = _provider(lambda request: _error(529, "overloaded_error", "Overloaded"))
    with pytest.raises(ProviderError) as info:
        list(provider.stream_chat([{"role": "user", "content": "x"}]))
    assert info.value.code == "OVERLOADED"


def test_rejected_fallback_beta_is_retried_once_without_it() -> None:
    bodies: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        bodies.append(body)
        if "fallbacks" in body:
            return _error(400, "invalid_request_error",
                          f"Unexpected value(s) `{FALLBACK_BETA}` for the `anthropic-beta` header.")
        return httpx.Response(200, json=_message("ok"))

    provider = _provider(handler)
    assert provider.chat([{"role": "user", "content": "x"}], model="claude-opus-5-5") == "ok"
    assert provider.chat([{"role": "user", "content": "y"}], model="claude-opus-5-5") == "ok"
    assert ["fallbacks" in body for body in bodies] == [True, False, False]  # remembered on the instance

    streamed: list[dict[str, Any]] = []

    def stream_handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        streamed.append(body)
        if "fallbacks" in body:
            return _error(400, "invalid_request_error", "fallbacks: Extra inputs are not permitted")
        return httpx.Response(200, content=_sse(*STREAM))

    assert list(_provider(stream_handler).stream_chat([{"role": "user", "content": "x"}])) == ["Halo ", "Noelle"]
    assert ["fallbacks" in body for body in streamed] == [True, False]


# ---------------------------------------------------------------------- errors
@pytest.mark.parametrize(("response", "code", "recoverable"), [
    (_error(401, "authentication_error", f"invalid x-api-key {KEY}"), "UNAUTHORIZED", False),
    (_error(403, "permission_error", "not allowed"), "FORBIDDEN", False),
    (_error(404, "not_found_error", "model: claude-nope"), "MODEL_NOT_FOUND", False),
    (_error(402, "billing_error", "credit balance too low"), "QUOTA_EXCEEDED", False),
    (_error(413, "request_too_large", "too big"), "REQUEST_TOO_LARGE", False),
    (_error(400, "invalid_request_error", "messages: field required"), "BAD_REQUEST", False),
    (_error(529, "overloaded_error", "Overloaded"), "OVERLOADED", True),
    (_error(500, "api_error", "Internal server error"), "CLOUD_ERROR", True),
    (httpx.Response(502, text="<html>bad gateway</html>"), "CLOUD_ERROR", True),
])
def test_http_errors_map_to_structured_codes(response: httpx.Response, code: str, recoverable: bool) -> None:
    provider = _provider(lambda request: response)
    with pytest.raises(ProviderError) as info:
        provider.chat([{"role": "user", "content": "x"}], model="claude-sonnet-5-5")
    assert info.value.code == code
    assert info.value.info.recoverable is recoverable
    assert info.value.provider_id == "anthropic"
    assert KEY not in info.value.info.message and KEY not in json.dumps(info.value.to_dict())


def test_rate_limit_carries_retry_after_and_spend_cap_is_quota() -> None:
    limited = _provider(lambda request: _error(429, "rate_limit_error", "slow down", {"retry-after": "12"}))
    with pytest.raises(ProviderError) as info:
        limited.chat([{"role": "user", "content": "x"}])
    err = info.value
    assert err.code == "RATE_LIMITED" and err.info.recoverable
    assert getattr(err, "retry_after") == 12.0 and err.to_dict()["retry_after"] == 12.0
    assert "Retry after 12 s" in err.info.message

    capped = _provider(lambda request: _error(429, "rate_limit_error", "spend limit",
                                               details={"error_code": "enforced_spend_limit_reached"}))
    with pytest.raises(ProviderError) as info:
        capped.chat([{"role": "user", "content": "x"}])
    assert info.value.code == "QUOTA_EXCEEDED" and not info.value.info.recoverable
    assert getattr(info.value, "retry_after") is None


@pytest.mark.parametrize(("exc", "code"), [(httpx.ConnectError, "NETWORK_ERROR"), (httpx.ReadTimeout, "TIMEOUT")])
def test_transport_failures_are_network_errors(exc: type[Exception], code: str) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise exc("boom", request=request)

    provider = _provider(handler)
    with pytest.raises(ProviderError) as info:
        provider.chat([{"role": "user", "content": "x"}])
    assert info.value.code == code and info.value.info.recoverable
    with pytest.raises(ProviderError) as info:
        list(provider.stream_chat([{"role": "user", "content": "x"}]))
    assert info.value.code == code
    response = provider.execute(NodeRequest(modality=Modality.LLM, prompt="x"))
    assert response.is_error and response.raw_payload["error"]["code"] == code


def test_key_never_appears_in_urls_or_logs(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.DEBUG)
    caplog.set_level(logging.DEBUG, logger="httpx")  # the app's logging setup mutes it to WARNING
    urls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        urls.append(str(request.url))
        if request.url.path.endswith("/models"):
            return httpx.Response(200, json={"data": [{"id": "claude-opus-5-5"}], "has_more": False})
        if json.loads(request.content).get("stream"):
            return httpx.Response(200, content=_sse(*STREAM))
        if json.loads(request.content)["messages"][0]["content"] == "fail":
            return _error(401, "authentication_error", f"bad key {KEY}")
        return httpx.Response(200, json=_message())

    provider = _provider(handler)
    provider.chat([{"role": "user", "content": "ok"}])
    list(provider.stream_chat([{"role": "user", "content": "ok"}]))
    provider.execute(NodeRequest(modality=Modality.LLM, prompt="fail"))
    assert provider.list_models() == ["claude-opus-5-5"]
    assert urls and all(KEY not in url for url in urls)
    assert "HTTP Request" in caplog.text  # httpx request logging was captured...
    assert KEY not in caplog.text  # ...and never contains the key


# ------------------------------------------------------------ contract & privacy
def test_unsupported_modalities_raise_structured_errors() -> None:
    provider = _provider(lambda request: httpx.Response(500))
    for call in (lambda: provider.embed(["a"]), lambda: provider.transcribe("a.wav"),
                 lambda: provider.synthesize("hi"), lambda: provider.generate_image("cat")):
        with pytest.raises(ProviderError) as info:
            call()
        assert info.value.code == "UNSUPPORTED_TASK" and info.value.provider_id == "anthropic"
    response = provider.execute(NodeRequest(modality=Modality.EMBEDDING, texts=["a"]))
    assert response.is_error and "Unsupported modality" in (response.error_message or "")


def test_capabilities_and_protocol() -> None:
    provider = AnthropicProvider(api_key=KEY, local_only=lambda: False)
    assert isinstance(provider, Provider)
    caps = provider.get_capabilities()
    assert caps.provider_id == "anthropic" and not caps.is_local
    assert caps.supports_modality(Modality.LLM) and caps.supports_modality(Modality.VISION)
    assert not caps.supports_modality(Modality.EMBEDDING) and not caps.supports_modality(Modality.STT)
    assert "claude-opus-5-5" in caps.supported_models and provider.default_model == "claude-opus-5-5"
    strict = provider.capabilities()
    assert strict.chat and strict.streaming and strict.vision and not strict.embedding and not strict.is_local
    assert provider.health() == {"provider_id": "anthropic", "configured": True, "reachable": True,
                                 "is_local": False}


def test_local_only_blocks_every_call(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        return httpx.Response(200, json=_message())

    provider = _provider(handler, local_only=lambda: True)
    for call in (lambda: provider.chat([{"role": "user", "content": "x"}]),
                 lambda: list(provider.stream_chat([{"role": "user", "content": "x"}])),
                 lambda: provider.list_models()):
        with pytest.raises(ProviderError) as info:
            call()
        assert info.value.code == "LOCAL_ONLY"
    response = provider.execute(NodeRequest(modality=Modality.LLM, prompt="x"))
    assert response.is_error and response.raw_payload["error"]["code"] == "LOCAL_ONLY"

    # The default guard reads the real ``privacy.local_only`` setting.
    from noelle.config.settings import get_settings

    get_settings().set("privacy.local_only", True)
    try:
        default_guard = AnthropicProvider(api_key=KEY, client=httpx.Client(transport=httpx.MockTransport(handler)))
        with pytest.raises(ProviderError) as info:
            default_guard.chat([{"role": "user", "content": "x"}])
        assert info.value.code == "LOCAL_ONLY"
    finally:
        get_settings().set("privacy.local_only", False)
    assert calls == []


def test_missing_key_is_reported_without_network(monkeypatch: pytest.MonkeyPatch) -> None:
    from noelle.providers import credentials

    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.setattr(credentials, "_memory_keys", {})
    provider = AnthropicProvider(client=httpx.Client(transport=httpx.MockTransport(
        lambda request: pytest.fail("no request expected"))), local_only=lambda: False)
    with pytest.raises(ProviderError) as info:
        provider.chat([{"role": "user", "content": "x"}])
    assert info.value.code == "MISSING_API_KEY"
    response = provider.execute(NodeRequest(modality=Modality.LLM, prompt="x"))
    assert response.is_error and "ANTHROPIC_API_KEY" in (response.error_message or "")
