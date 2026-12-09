"""Gemini REST adapter: request shape, parsing, SSE streaming, embeddings, errors, cost, privacy."""

from __future__ import annotations

import json
import logging
from typing import Any, Callable

import httpx
import pytest

from noelle.providers.base import Modality, NodeRequest
from noelle.providers.gemini_provider import GeminiProvider, gemini_contents
from noelle.providers.provider import Provider, ProviderError
from noelle.providers.resilience import CallHandle

KEY = "AIzaSy" + "D" * 33  # Google API key shape: "AIza" + 35 characters
PNG = b"\x89PNG\r\n\x1a\n" + b"\x00" * 16
BASE = "https://generativelanguage.googleapis.com/v1beta"

Handler = Callable[[httpx.Request], httpx.Response]


@pytest.fixture(autouse=True)
def _no_retry_sleep(monkeypatch: pytest.MonkeyPatch) -> None:
    """Transient errors are retried (noelle.providers.resilience); skip the real backoff waits here."""
    monkeypatch.setattr(CallHandle, "wait", lambda self, seconds: self.cancelled)


def _provider(handler: Handler, **kwargs: Any) -> GeminiProvider:
    kwargs.setdefault("local_only", lambda: False)
    return GeminiProvider(api_key=KEY, client=httpx.Client(transport=httpx.MockTransport(handler)), **kwargs)


def _reply(text: str = "Halo dari Gemini", **overrides: Any) -> dict[str, Any]:
    body = {
        "candidates": [{"content": {"role": "model", "parts": [{"text": "pondering…", "thought": True},
                                                               {"text": text}]},
                        "finishReason": "STOP", "index": 0}],
        "usageMetadata": {"promptTokenCount": 1200, "cachedContentTokenCount": 200, "candidatesTokenCount": 300,
                          "thoughtsTokenCount": 100, "totalTokenCount": 1600},
        "modelVersion": "gemini-4-hydrogen",
    }
    body.update(overrides)
    return body


def _error(status: int, message: str, rpc: str | None = None, *, code: Any = None,
           details: list[dict[str, Any]] | None = None, headers: dict[str, str] | None = None) -> httpx.Response:
    error: dict[str, Any] = {"code": status if code is None else code, "message": message}
    if rpc:
        error["status"] = rpc
    if details:
        error["details"] = details
    return httpx.Response(status, headers=headers or {}, json={"error": error})


# ------------------------------------------------------------------ request shape
def test_generate_request_uses_header_key_and_gemini_shapes() -> None:
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(200, json=_reply())

    provider = _provider(handler)
    text = provider.chat([{"role": "system", "content": "Be brief."},
                          {"role": "user", "content": "Halo"},
                          {"role": "assistant", "content": "Hai!"},
                          {"role": "user", "content": "Apa kabar?"}],
                         model="gemini-4-hydrogen", system_prompt="You are Noelle.", temperature=0.3,
                         params={"max_new_tokens": 200, "top_p": 0.5}, task="text-generation")
    assert text == "Halo dari Gemini"  # the thought part is not part of the answer
    request = seen[0]
    assert str(request.url) == f"{BASE}/models/gemini-4-hydrogen:generateContent"
    assert request.headers["x-goog-api-key"] == KEY
    assert "key" not in request.url.params and "authorization" not in request.headers
    body = json.loads(request.content)
    assert body["systemInstruction"] == {"parts": [{"text": "You are Noelle.\n\nBe brief."}]}
    assert [c["role"] for c in body["contents"]] == ["user", "model", "user"]
    assert body["contents"][0]["parts"] == [{"text": "Halo"}]
    # Worker-style nested params are local knobs: the cloud default budget applies instead.
    assert body["generationConfig"] == {"maxOutputTokens": 16_000}
    assert "temperature" not in json.dumps(body) and "topP" not in json.dumps(body)


def test_image_parts_become_inline_data_and_remote_urls_are_refused() -> None:
    contents = gemini_contents([{"role": "user", "content": [
        {"type": "text", "text": "What is this?"},
        {"type": "image_url", "image_url": {"url": "data:image/png;base64,iVBORw0KGgo="}},
        {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": "/9j/"}},
    ]}])
    assert contents[0]["parts"] == [{"text": "What is this?"},
                                    {"inlineData": {"mimeType": "image/png", "data": "iVBORw0KGgo="}},
                                    {"inlineData": {"mimeType": "image/jpeg", "data": "/9j/"}}]
    with pytest.raises(ProviderError) as info:
        gemini_contents([{"role": "user", "content": [{"type": "image_url",
                                                        "image_url": {"url": "https://example.com/a.png"}}]}])
    assert info.value.code == "BAD_REQUEST"


def test_execute_vision_sends_inline_image(tmp_path: Any) -> None:
    seen: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(json.loads(request.content))
        return httpx.Response(200, json=_reply("A cat."))

    provider = _provider(handler)
    response = provider.execute(NodeRequest(modality=Modality.VISION, image_bytes=PNG, model="gemini-3.5-flash-lite"))
    assert response.is_success and response.output == "A cat."
    parts = seen[0]["contents"][0]["parts"]
    assert parts[0]["inlineData"]["mimeType"] == "image/png" and parts[1] == {"text": "Describe this image."}

    image = tmp_path / "photo.png"
    image.write_bytes(PNG)
    assert provider.vision(str(image), "Caption?") == "A cat."
    assert seen[1]["contents"][0]["parts"][1] == {"text": "Caption?"}


def test_model_ids_are_translated_and_validated_before_use() -> None:
    urls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        urls.append(str(request.url))
        return httpx.Response(200, json=_reply())

    provider = _provider(handler)
    provider.chat([{"role": "user", "content": "hi"}], model="google/gemini-4-hydrogen")
    provider.chat([{"role": "user", "content": "hi"}], model="models/gemini-3.5-flash-lite")
    assert urls == [f"{BASE}/models/gemini-4-hydrogen:generateContent",
                    f"{BASE}/models/gemini-3.5-flash-lite:generateContent"]
    for bad, code in (("gemini-4-hydrogen?key=leak", "BAD_REQUEST"), ("gemini-..%2fv1", "BAD_REQUEST"),
                      ("gemini-x:streamGenerateContent", "BAD_REQUEST"), ("gemini-../../v1/files", "MODEL_NOT_FOUND"),
                      ("claude-opus-5-5", "MODEL_NOT_FOUND"),
                      ("gpt-4o", "MODEL_NOT_FOUND"), ("Qwen/Qwen2.5-7B-Instruct", "MODEL_NOT_FOUND")):
        with pytest.raises(ProviderError) as info:
            provider.chat([{"role": "user", "content": "hi"}], model=bad)
        assert info.value.code == code, bad
    assert len(urls) == 2


# ----------------------------------------------------------- parsing & accounting
def test_execute_reports_tokens_and_published_cost() -> None:
    provider = _provider(lambda request: httpx.Response(200, json=_reply()))
    response = provider.execute(NodeRequest(modality=Modality.LLM, prompt="Halo", model="gemini-4-hydrogen"))
    assert response.is_success and response.output == "Halo dari Gemini"
    tel = response.telemetry
    assert tel.input_tokens == 1200 and tel.output_tokens == 300 + 100  # thinking tokens bill as output
    # $1.50 in / $7.50 out / $0.075 cached input (per 1M tokens); cached tokens are a subset of the prompt.
    assert tel.cost_usd == pytest.approx(((1200 - 200) * 1.50 + 400 * 7.50 + 200 * 0.075) / 1e6)
    assert response.raw_payload["cost_known"] is True
    assert provider.estimate_cost(NodeRequest(modality=Modality.LLM, prompt="a b", model="gemini-4-hydrogen")) > 0


def test_unknown_model_price_stays_unknown() -> None:
    provider = _provider(lambda request: httpx.Response(200, json=_reply(modelVersion="gemini-9-ultra")))
    response = provider.execute(NodeRequest(modality=Modality.LLM, prompt="hi", model="gemini-9-ultra"))
    assert response.is_success and response.telemetry.cost_usd == 0.0
    assert response.raw_payload["cost_known"] is False and response.raw_payload["pricing"] == "unknown"


def test_versioned_model_spelling_is_priced_as_the_requested_model() -> None:
    provider = _provider(lambda request: httpx.Response(200, json=_reply(modelVersion="gemini-4-hydrogen-002")))
    response = provider.execute(NodeRequest(modality=Modality.LLM, prompt="hi", model="gemini-4-hydrogen"))
    assert response.raw_payload["cost_known"] is True and response.telemetry.cost_usd > 0


def test_blocked_prompt_safety_stop_and_empty_budget() -> None:
    blocked = _provider(lambda request: httpx.Response(200, json={"promptFeedback": {"blockReason": "SAFETY"}}))
    with pytest.raises(ProviderError) as info:
        blocked.chat([{"role": "user", "content": "x"}])
    assert info.value.code == "REFUSED" and "SAFETY" in info.value.info.message

    safety = _provider(lambda request: httpx.Response(200, json=_reply(candidates=[
        {"content": {"parts": [{"text": "partial"}]}, "finishReason": "PROHIBITED_CONTENT"}])))
    response = safety.execute(NodeRequest(modality=Modality.LLM, prompt="x"))
    assert response.is_error and response.raw_payload["error"]["code"] == "REFUSED"

    empty = _provider(lambda request: httpx.Response(200, json=_reply(candidates=[
        {"content": {"parts": [{"text": "…", "thought": True}]}, "finishReason": "MAX_TOKENS"}])))
    with pytest.raises(ProviderError) as info:
        empty.chat([{"role": "user", "content": "x"}], max_tokens=32)
    assert info.value.code == "MAX_TOKENS_REACHED" and "32 tokens" in info.value.info.message


# ------------------------------------------------------------------- streaming
def _sse_chunks(*chunks: dict[str, Any]) -> bytes:
    lines = [": keep-alive\r\n\r\n"]
    lines += [f"data: {json.dumps(chunk)}\r\n\r\n" for chunk in chunks]
    return "".join(lines).encode()


STREAM = (
    {"candidates": [{"content": {"role": "model", "parts": [{"text": "hmm", "thought": True}]}}],
     "modelVersion": "gemini-4-hydrogen"},
    {"candidates": [{"content": {"role": "model", "parts": [{"text": "Halo "}]}}],
     "usageMetadata": {"promptTokenCount": 40}, "modelVersion": "gemini-4-hydrogen"},
    {"candidates": [{"content": {"role": "model", "parts": [{"text": "Noelle"}]}, "finishReason": "STOP"}],
     "usageMetadata": {"promptTokenCount": 40, "candidatesTokenCount": 12, "thoughtsTokenCount": 8,
                       "totalTokenCount": 60},
     "modelVersion": "gemini-4-hydrogen"},
)


def test_stream_uses_alt_sse_and_yields_text_only() -> None:
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(200, headers={"content-type": "text/event-stream"}, content=_sse_chunks(*STREAM))

    provider = _provider(handler)
    tokens = list(provider.stream_chat([{"role": "user", "content": "Halo"}], system_prompt="Persona"))
    assert tokens == ["Halo ", "Noelle"]
    request = seen[0]
    assert request.url.path == "/v1beta/models/gemini-4-hydrogen:streamGenerateContent"
    assert dict(request.url.params) == {"alt": "sse"} and request.headers["x-goog-api-key"] == KEY
    assert json.loads(request.content)["generationConfig"] == {"maxOutputTokens": 64_000}
    metrics = provider.last_metrics
    assert metrics["input_tokens"] == 40 and metrics["output_tokens"] == 20
    assert metrics["cost_usd"] == pytest.approx((40 * 1.50 + 20 * 7.50) / 1e6)
    assert metrics["finish_reason"] == "STOP"


def test_stream_errors_are_structured() -> None:
    provider = _provider(lambda request: _error(503, "The model is overloaded. Please try again later.",
                                                 "UNAVAILABLE"))
    with pytest.raises(ProviderError) as info:
        list(provider.stream_chat([{"role": "user", "content": "x"}]))
    assert info.value.code == "OVERLOADED" and info.value.info.recoverable

    mid = _sse_chunks(STREAM[1], {"error": {"code": 500, "message": "Internal error", "status": "INTERNAL"}})
    provider = _provider(lambda request: httpx.Response(200, content=mid))
    received: list[str] = []
    with pytest.raises(ProviderError) as info:
        for token in provider.stream_chat([{"role": "user", "content": "x"}]):
            received.append(token)
    assert info.value.code == "CLOUD_ERROR" and received == ["Halo "]

    blocked = _sse_chunks({"promptFeedback": {"blockReason": "BLOCKLIST"}})
    provider = _provider(lambda request: httpx.Response(200, content=blocked))
    with pytest.raises(ProviderError) as info:
        list(provider.stream_chat([{"role": "user", "content": "x"}]))
    assert info.value.code == "REFUSED"


# ------------------------------------------------------------------ embeddings
def test_embeddings_single_and_batch() -> None:
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        body = json.loads(request.content)
        if request.url.path.endswith(":embedContent"):
            return httpx.Response(200, json={"embedding": {"values": [0.1, 0.2, 0.3]},
                                             "usageMetadata": {"promptTokenCount": 4}})
        return httpx.Response(200, json={"embeddings": [{"values": [float(i)] * 3}
                                                        for i, _ in enumerate(body["requests"])]})

    provider = _provider(handler)
    assert provider.embed(["satu"]) == [[0.1, 0.2, 0.3]]
    single = seen[0]
    assert single.url.path == "/v1beta/models/gemini-embedding-2:embedContent"
    assert json.loads(single.content) == {"model": "models/gemini-embedding-2",
                                          "content": {"parts": [{"text": "satu"}]}}
    assert provider.last_metrics["cost_usd"] == pytest.approx(4 * 0.20 / 1e6)

    vectors = provider.embed(["a", "b", "c"], model="gemini-embedding-001")
    assert vectors == [[0.0] * 3, [1.0] * 3, [2.0] * 3]
    batch = seen[1]
    assert batch.url.path == "/v1beta/models/gemini-embedding-001:batchEmbedContents"
    requests = json.loads(batch.content)["requests"]
    assert [r["model"] for r in requests] == ["models/gemini-embedding-001"] * 3
    assert [r["content"]["parts"][0]["text"] for r in requests] == ["a", "b", "c"]
    assert all("taskType" not in r for r in requests)
    assert provider.last_metrics["cost_usd"] is None  # no usage metadata returned: unknown, not guessed

    response = provider.execute(NodeRequest(modality=Modality.EMBEDDING, texts=["x", "y"]))
    assert response.is_success and len(response.output) == 2


def test_embedding_batches_are_split_at_the_api_limit() -> None:
    sizes: list[int] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests = json.loads(request.content)["requests"]
        sizes.append(len(requests))
        return httpx.Response(200, json={"embeddings": [{"values": [1.0]} for _ in requests]})

    assert len(_provider(handler).embed([f"t{i}" for i in range(205)])) == 205
    assert sizes == [100, 100, 5]


# ---------------------------------------------------------------------- errors
@pytest.mark.parametrize(("response", "code", "recoverable"), [
    (_error(400, f"API key not valid. Please pass a valid API key. {KEY}", "INVALID_ARGUMENT",
            details=[{"@type": "type.googleapis.com/google.rpc.ErrorInfo", "reason": "API_KEY_INVALID"}]),
     "UNAUTHORIZED", False),
    (_error(401, "API key is missing, invalid, or expired", code="authentication"), "UNAUTHORIZED", False),
    (_error(403, "Your project has been denied access.", "PERMISSION_DENIED"), "FORBIDDEN", False),
    (_error(404, "models/gemini-nope is not found", "NOT_FOUND"), "MODEL_NOT_FOUND", False),
    (_error(404, "Model not found", code="model_not_found"), "MODEL_NOT_FOUND", False),
    (_error(400, "User location is not supported; enable billing", "FAILED_PRECONDITION"), "QUOTA_EXCEEDED", False),
    (_error(402, "Prepay credits depleted", code="payment_required"), "QUOTA_EXCEEDED", False),
    (_error(429, "Daily quota exceeded", code="quota_exceeded"), "QUOTA_EXCEEDED", False),
    (_error(429, "You exceeded your current quota", "RESOURCE_EXHAUSTED",
            details=[{"@type": "type.googleapis.com/google.rpc.QuotaFailure",
                      "violations": [{"quotaId": "GenerateRequestsPerDayPerProjectPerModel-FreeTier"}]}]),
     "QUOTA_EXCEEDED", False),
    (_error(400, "Invalid JSON payload received.", "INVALID_ARGUMENT"), "BAD_REQUEST", False),
    (_error(503, "The model is overloaded.", "UNAVAILABLE"), "OVERLOADED", True),
    (_error(500, "Internal error encountered.", "INTERNAL"), "CLOUD_ERROR", True),
    (_error(504, "Deadline exceeded", "DEADLINE_EXCEEDED"), "TIMEOUT", True),
])
def test_http_errors_map_to_structured_codes(response: httpx.Response, code: str, recoverable: bool) -> None:
    provider = _provider(lambda request: response)
    with pytest.raises(ProviderError) as info:
        provider.chat([{"role": "user", "content": "x"}])
    assert info.value.code == code
    assert info.value.info.recoverable is recoverable
    assert info.value.provider_id == "gemini"
    assert KEY not in json.dumps(info.value.to_dict())


def test_rate_limits_carry_retry_hints() -> None:
    retry_info = _error(429, "Resource has been exhausted (e.g. check quota).", "RESOURCE_EXHAUSTED",
                        details=[{"@type": "type.googleapis.com/google.rpc.RetryInfo", "retryDelay": "17s"}])
    with pytest.raises(ProviderError) as info:
        _provider(lambda request: retry_info).chat([{"role": "user", "content": "x"}])
    assert info.value.code == "RATE_LIMITED" and getattr(info.value, "retry_after") == 17.0

    header = _error(429, "Too many requests", code="rate_limit_exceeded", headers={"retry-after": "3"})
    with pytest.raises(ProviderError) as info:
        _provider(lambda request: header).chat([{"role": "user", "content": "x"}])
    assert info.value.code == "RATE_LIMITED" and info.value.to_dict()["retry_after"] == 3.0


@pytest.mark.parametrize(("exc", "code"), [(httpx.ConnectError, "NETWORK_ERROR"), (httpx.ReadTimeout, "TIMEOUT")])
def test_transport_failures_are_network_errors(exc: type[Exception], code: str) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise exc("boom", request=request)

    provider = _provider(handler)
    with pytest.raises(ProviderError) as info:
        provider.embed(["x"])
    assert info.value.code == code
    with pytest.raises(ProviderError) as info:
        list(provider.stream_chat([{"role": "user", "content": "x"}]))
    assert info.value.code == code


def test_key_never_appears_in_urls_or_logs(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.DEBUG)
    caplog.set_level(logging.DEBUG, logger="httpx")  # the app's logging setup mutes it to WARNING
    urls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        urls.append(str(request.url))
        path = request.url.path
        if path.endswith("/models"):
            return httpx.Response(200, json={"models": [{"name": "models/gemini-4-hydrogen"}]})
        if path.endswith(":streamGenerateContent"):
            return httpx.Response(200, content=_sse_chunks(*STREAM))
        if path.endswith(":embedContent"):
            return _error(400, f"API key not valid {KEY}", "INVALID_ARGUMENT")
        return httpx.Response(200, json=_reply())

    provider = _provider(handler)
    provider.chat([{"role": "user", "content": "ok"}])
    list(provider.stream_chat([{"role": "user", "content": "ok"}]))
    failed = provider.execute(NodeRequest(modality=Modality.EMBEDDING, texts=["x"]))
    assert failed.is_error and KEY not in (failed.error_message or "")
    assert provider.list_models() == ["gemini-4-hydrogen"]
    assert urls and all(KEY not in url and "key=" not in url for url in urls)
    assert "HTTP Request" in caplog.text  # httpx request logging was captured...
    assert KEY not in caplog.text  # ...and never contains the key


# ------------------------------------------------------------ contract & privacy
def test_unsupported_modalities_raise_structured_errors() -> None:
    provider = _provider(lambda request: httpx.Response(500))
    for call in (lambda: provider.transcribe("a.wav"), lambda: provider.synthesize("hi"),
                 lambda: provider.generate_image("cat")):
        with pytest.raises(ProviderError) as info:
            call()
        assert info.value.code == "UNSUPPORTED_TASK" and info.value.provider_id == "gemini"
    response = provider.execute(NodeRequest(modality=Modality.TTS, prompt="hi"))
    assert response.is_error and "Unsupported modality" in (response.error_message or "")


def test_capabilities_and_protocol() -> None:
    provider = GeminiProvider(api_key=KEY, local_only=lambda: False)
    assert isinstance(provider, Provider)
    caps = provider.get_capabilities()
    assert caps.provider_id == "gemini" and not caps.is_local
    for modality in (Modality.LLM, Modality.VISION, Modality.EMBEDDING):
        assert caps.supports_modality(modality)
    assert not caps.supports_modality(Modality.STT) and not caps.supports_modality(Modality.TTS)
    strict = provider.capabilities()
    assert strict.chat and strict.streaming and strict.vision and strict.embedding and not strict.is_local
    assert provider.default_model == "gemini-4-hydrogen" and provider.embedding_model == "gemini-embedding-2"


def test_local_only_blocks_every_call() -> None:
    calls: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        return httpx.Response(200, json=_reply())

    provider = _provider(handler, local_only=lambda: True)
    for call in (lambda: provider.chat([{"role": "user", "content": "x"}]),
                 lambda: list(provider.stream_chat([{"role": "user", "content": "x"}])),
                 lambda: provider.embed(["x"]), lambda: provider.list_models()):
        with pytest.raises(ProviderError) as info:
            call()
        assert info.value.code == "LOCAL_ONLY"
    for modality in (Modality.LLM, Modality.EMBEDDING):
        response = provider.execute(NodeRequest(modality=modality, prompt="x"))
        assert response.is_error and response.raw_payload["error"]["code"] == "LOCAL_ONLY"
    assert calls == []


def test_missing_key_checks_both_env_names(monkeypatch: pytest.MonkeyPatch) -> None:
    from noelle.providers import credentials

    for name in ("GEMINI_API_KEY", "GOOGLE_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(credentials, "_memory_keys", {})
    provider = GeminiProvider(client=httpx.Client(transport=httpx.MockTransport(
        lambda request: httpx.Response(200, json=_reply()))), local_only=lambda: False)
    with pytest.raises(ProviderError) as info:
        provider.chat([{"role": "user", "content": "x"}])
    assert info.value.code == "MISSING_API_KEY"

    monkeypatch.setenv("GOOGLE_API_KEY", "AIza-google-fallback")
    assert provider.api_key == "AIza-google-fallback"
    monkeypatch.setenv("GEMINI_API_KEY", "AIza-gemini-primary")
    assert provider.api_key == "AIza-gemini-primary"


def test_redact_secrets_masks_google_api_keys() -> None:
    from noelle.runtime.errors import redact_secrets

    key = "AIza" + "B" * 35
    assert key not in redact_secrets(f"request failed with key {key} attached")
    assert "AIza****" in redact_secrets(key)
