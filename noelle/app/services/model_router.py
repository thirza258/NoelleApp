"""Heuristic virtual-model resolver with fallback chaining.

Resolves ``auto`` / ``frontier-fast`` / ``frontier-quality`` to a concrete
(provider, model) pair in pure Python (well under the 2 ms budget). No network calls;
availability is injected.

Fallback is opt-in: only a router built with ``allow_fallback=True`` has a fallback chain
(primary cloud model -> alternate cloud model -> local model when the local runtime is
ready). Otherwise a failure is reported as is and never answered by another
provider/model. :meth:`ModelRouter.execute` records every substitution in the result
metrics (``substituted_from``, ``substituted_to``, ``reason``).

Candidates are written in the vendors' direct spelling. Claude and Gemini models go to
the Anthropic / Gemini provider when that provider is available, otherwise to the same
model on OpenRouter (``claude-opus-5-5`` -> ``anthropic/claude-opus-5.5``).
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from typing import Any, Callable, Iterable, Mapping

from noelle.providers.anthropic_provider import SUPPORTED_MODELS as ANTHROPIC_MODELS
from noelle.providers.gemini_provider import SUPPORTED_MODELS as GEMINI_MODELS
from noelle.providers.model_ids import (
    direct_model_id,
    is_openai_model,
    is_openrouter_spelling,
    model_family,
    openrouter_model_id,
)

FAST_MODELS = ("claude-haiku-5-5", "gemini-3.5-flash-lite", "gpt-4o-mini")
REASONING_MODELS = ("deepseek/deepseek-r1", "o3-mini", "claude-opus-5-5")
QUALITY_MODELS = ("claude-opus-5-5", "gpt-4o")
LONG_CONTEXT_MODELS = ("gemini-4-hydrogen", "claude-opus-5-5")
CODE_MODELS = ("qwen/qwen-2.5-coder-32b-instruct", "deepseek/deepseek-chat", "claude-opus-5-5")
CHEAP_MODELS = ("deepseek/deepseek-chat", "gpt-4o-mini", "gemini-3.5-flash-lite")
MULTIMODAL_MODELS = ("claude-opus-5-5", "gpt-4o")
CLOUD_PROVIDERS = ("openai", "openrouter", "anthropic", "gemini")
_DIRECT_CATALOGUE = {"anthropic": frozenset(ANTHROPIC_MODELS), "gemini": frozenset(GEMINI_MODELS)}

_CODE_RE = re.compile(r"\b(code|python|javascript|typescript|sql|function|debug|traceback|refactor|regex|api)\b",
                      re.IGNORECASE)
_MATH_RE = re.compile(r"\b(solve|prove|derive|integral|equation|calculate|math|reason|logic|step by step)\b",
                      re.IGNORECASE)
_REASONING_PREFIXES = ("o1", "o3", "deepseek/deepseek-r1")
#: Failures that must not move a request to another provider/model.
NO_FALLBACK_CODES = frozenset({"CANCELLED", "CONSENT_DENIED", "LOCAL_ONLY", "REFUSED"})

log = logging.getLogger("noelle.services.model_router")

Message = Mapping[str, Any]


@dataclass(frozen=True)
class Route:
    provider_id: str
    model_id: str
    alias: str
    reason: str
    fallbacks: tuple[tuple[str, str], ...] = ()  # (provider_id, model_id)

    def chain(self) -> list[tuple[str, str]]:
        return [(self.provider_id, self.model_id), *self.fallbacks]

    def to_dict(self) -> dict[str, Any]:
        return {"provider_id": self.provider_id, "model_id": self.model_id, "alias": self.alias,
                "reason": self.reason, "fallbacks": list(self.fallbacks)}


@dataclass
class RoutedResult:
    """Outcome of :meth:`ModelRouter.execute`: the value plus who actually answered."""

    value: Any
    metrics: dict[str, Any] = field(default_factory=dict)


def _text(messages: Iterable[Message]) -> str:
    parts: list[str] = []
    for message in messages:
        content = message.get("content") if isinstance(message, Mapping) else None
        if isinstance(content, str):
            parts.append(content)
        elif isinstance(content, list):
            parts.extend(str(part.get("text", "")) for part in content if isinstance(part, Mapping))
    return "\n".join(parts)


def _has_image(messages: Iterable[Message]) -> bool:
    for message in messages:
        content = message.get("content") if isinstance(message, Mapping) else None
        if isinstance(content, list) and any(isinstance(part, Mapping) and part.get("type") in
                                              ("image_url", "image", "input_image") for part in content):
            return True
    return False


def estimate_tokens(messages: Iterable[Message]) -> int:
    """Cheap token estimate (~4 chars/token); the router only needs a magnitude."""
    return max(len(_text(messages)) // 4, 0)


def _provider_for(model_id: str) -> str:
    """The provider that serves ``model_id`` exactly as spelled (OpenRouter for ``vendor/model`` ids)."""
    if is_openai_model(model_id):
        return "openai"
    if model_id.startswith("claude-"):
        return "anthropic"
    if model_id.startswith("gemini-"):
        return "gemini"
    return "openrouter"


class ModelRouter:
    def __init__(self, available_providers: Iterable[str] | None = None,
                 local_model: str | None = None, local_ready: bool = False, *, allow_fallback: bool = False) -> None:
        self.available = (set(available_providers) if available_providers is not None
                          else {"openai", "openrouter"})
        self.local_model = local_model
        self.local_ready = local_ready
        #: Without it routes have no fallback chain: no provider/model is ever switched silently.
        self.allow_fallback = bool(allow_fallback)

    @classmethod
    def from_credentials(cls, local_model: str | None = None, local_ready: bool = False, *,
                         allow_fallback: bool = False) -> ModelRouter:
        """A router whose cloud availability is the set of providers with a stored or exported key."""
        from noelle.providers.credentials import has_api_key

        return cls({provider for provider in CLOUD_PROVIDERS if has_api_key(provider)}, local_model, local_ready,
                   allow_fallback=allow_fallback)

    def _concrete(self, model_id: str) -> tuple[str, str] | None:
        """``(provider, model id as that provider spells it)``, or ``None`` when nothing available serves it."""
        if self.local_model and model_id == self.local_model:
            return ("local", model_id) if self.local_ready else None
        family = model_family(model_id)
        if family in ("anthropic", "gemini"):
            direct = direct_model_id(model_id)
            # An OpenRouter spelling goes direct only when the vendor still serves that model.
            if family in self.available and (not is_openrouter_spelling(model_id)
                                              or direct in _DIRECT_CATALOGUE[family]):
                return family, direct
            if "openrouter" in self.available:
                return "openrouter", openrouter_model_id(model_id)
            return None
        provider = _provider_for(model_id)
        return (provider, model_id) if provider in self.available else None

    def _usable(self, model_id: str) -> bool:
        return self._concrete(model_id) is not None

    def _first(self, candidates: Iterable[str]) -> str | None:
        return next((model for model in candidates if self._usable(model)), None)

    def resolve(self, model: str | None, messages: Iterable[Message] = (), *,
                modality: str = "llm") -> Route:
        messages = list(messages)
        alias = (model or "auto").strip()
        text = _text(messages)
        tokens = estimate_tokens(messages)
        image = _has_image(messages)

        if alias == "auto":
            if modality in ("embedding", "stt", "tts"):
                chosen = {"embedding": "text-embedding-3-large", "stt": "whisper-1", "tts": "tts-1-hd"}[modality]
                return self._route(chosen, alias, f"{modality} requests use OpenAI by default", local=False)
            if image:
                chosen = self._first(MULTIMODAL_MODELS) or "gpt-4o"
                return self._route(chosen, alias, "image input needs a multimodal model")
            if tokens > 64_000:
                chosen = self._first(LONG_CONTEXT_MODELS) or "gpt-4o"
                return self._route(chosen, alias, "long context (> 64k tokens)")
            if _MATH_RE.search(text):
                chosen = self._first(REASONING_MODELS) or "o3-mini"
                return self._route(chosen, alias, "reasoning/maths intent")
            if _CODE_RE.search(text):
                chosen = self._first(CODE_MODELS) or "deepseek/deepseek-chat"
                return self._route(chosen, alias, "code intent")
            chosen = self._first(CHEAP_MODELS) or "gpt-4o-mini"
            return self._route(chosen, alias, "general chat routes to a cost-efficient model")
        if alias == "frontier-fast":
            chosen = self._first(FAST_MODELS) or "gpt-4o-mini"
            return self._route(chosen, alias, "lowest latency tier")
        if alias == "frontier-quality":
            chosen = self._first(QUALITY_MODELS) or "gpt-4o"
            return self._route(chosen, alias, "maximum capability tier")
        return self._route(alias, alias, "explicit model")

    def _route(self, model_id: str, alias: str, reason: str, *, provider: str | None = None,
               local: bool = False) -> Route:
        concrete = self._concrete(model_id)
        if concrete is not None:
            provider, model_id = concrete
        else:
            provider = provider or _provider_for(model_id)
        primary = (provider, model_id)
        fallbacks: list[tuple[str, str]] = []
        if not self.allow_fallback:
            return Route(provider, model_id, alias, reason, ())
        # 1) alternate cloud model, 2) the other provider, 3) local when ready
        for candidate in (*QUALITY_MODELS, *CHEAP_MODELS):
            pair = self._concrete(candidate)
            if pair is not None and pair != primary and pair[0] != "local":
                fallbacks.append(pair)
                break
        other = "openai" if provider != "openai" else "openrouter"
        if other in self.available:
            pair = (other, "gpt-4o-mini" if other == "openai" else "deepseek/deepseek-chat")
            if pair != primary and pair not in fallbacks:
                fallbacks.append(pair)
        if self.local_ready and self.local_model:
            fallbacks.append(("local", self.local_model))
        return Route(provider, model_id, alias, reason, tuple(fallbacks))

    def next_fallback(self, route: Route, failed: tuple[str, str]) -> tuple[str, str] | None:
        """The next ``(provider, model)`` after ``failed``; always ``None`` unless ``allow_fallback``."""
        if not self.allow_fallback:
            return None
        chain = route.chain()
        try:
            index = chain.index(failed)
        except ValueError:
            return chain[0] if chain else None
        return chain[index + 1] if index + 1 < len(chain) else None

    def execute(self, route: Route, call: Callable[[str, str], Any]) -> RoutedResult:
        """Run ``call(provider_id, model_id)`` on the route; on failure walk the fallback chain.

        Only routers built with ``allow_fallback=True`` move on, and only for failures other
        than cancellation, refused consent, Local-only mode or a content refusal. Every
        substitution is recorded in ``metrics["substitutions"]``; the top-level
        ``substituted_from`` (the route's primary), ``substituted_to`` (who answered) and
        ``reason`` describe the net effect. The last error is raised when the chain runs out.
        """
        current = (route.provider_id, route.model_id)
        substitutions: list[dict[str, str]] = []
        while True:
            try:
                value = call(*current)
            except Exception as exc:  # noqa: BLE001 - a structured code decides whether to move on
                code = str(getattr(exc, "code", "") or type(exc).__name__)
                following = self.next_fallback(route, current) if code not in NO_FALLBACK_CODES else None
                if following is None or following == current:
                    raise
                step = {"substituted_from": f"{current[0]}/{current[1]}",
                        "substituted_to": f"{following[0]}/{following[1]}", "reason": code}
                log.info("router fallback %s -> %s (%s)", step["substituted_from"], step["substituted_to"], code)
                substitutions.append(step)
                current = following
                continue
            metrics: dict[str, Any] = {"provider_id": current[0], "model_id": current[1], "alias": route.alias,
                                       "route_reason": route.reason, "substitutions": substitutions}
            if substitutions:
                metrics.update({"substituted_from": substitutions[0]["substituted_from"],
                                "substituted_to": substitutions[-1]["substituted_to"],
                                "reason": "; ".join(step["reason"] for step in substitutions)})
            return RoutedResult(value, metrics)
