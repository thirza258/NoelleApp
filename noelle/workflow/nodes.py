"""Multi-modal workflow nodes for the Noelle Hybrid Lab.

Encapsulates computation, parameterization, and provider dispatch across
LLM, Embedding, STT, TTS, Vision, RAG, and Comparison nodes.
"""

from __future__ import annotations

import base64
import logging
import time
from dataclasses import dataclass, field
from typing import Any, Protocol

from noelle.providers.base import Modality, NodeRequest, NodeResponse, TelemetryRecord
from noelle.providers.registry import get_provider

log = logging.getLogger("noelle.workflow.nodes")

LOCAL_PROVIDER_ID = "local"
_BYTES_KEY = "$bytes"

#: Node parameters owned by the privacy/consent system. Dataset rows may override ordinary
#: node parameters, but never these: a row must not be able to pre-approve cloud dispatch
#: or clear a node's Local-only flag.
RESERVED_PARAMETERS = frozenset({"cloud_approved", "cloud_approved_provider", "local_only"})


def without_reserved_parameters(params: dict[str, Any]) -> dict[str, Any]:
    """``params`` minus the consent/privacy keys (key matching is case-insensitive)."""
    return {key: value for key, value in params.items()
            if str(key).strip().lower() not in RESERVED_PARAMETERS}


def provider_is_cloud(provider_id: str) -> bool:
    """Every provider except the on-device engine is treated as cloud egress (fails closed)."""
    return provider_id != LOCAL_PROVIDER_ID


def _encode_value(value: Any) -> Any:
    """Make parameter values JSON/YAML-safe: bytes become ``{"$bytes": "<base64>"}``."""
    if isinstance(value, (bytes, bytearray, memoryview)):
        return {_BYTES_KEY: base64.b64encode(bytes(value)).decode("ascii")}
    if isinstance(value, dict):
        return {str(k): _encode_value(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_encode_value(v) for v in value]
    return value


def _decode_value(value: Any) -> Any:
    if isinstance(value, dict):
        if set(value) == {_BYTES_KEY} and isinstance(value[_BYTES_KEY], str):
            try:
                return base64.b64decode(value[_BYTES_KEY].encode("ascii"), validate=True)
            except (ValueError, TypeError):
                return value
        return {k: _decode_value(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_decode_value(v) for v in value]
    return value


def _position(value: Any) -> tuple[float, float]:
    try:
        x, y = value
        return float(x), float(y)
    except (TypeError, ValueError):
        return 0.0, 0.0


class ExecutionContext(Protocol):
    """Execution context passed through workflow execution."""
    privacy_mode: str
    node_outputs: dict[str, dict[str, Any]]
    telemetry_records: dict[str, TelemetryRecord]


@dataclass
class BaseNode:
    """Base class for all executable workflow nodes."""
    id: str
    title: str
    node_type: str
    provider_id: str = "local"
    model_id: str = ""
    parameters: dict[str, Any] = field(default_factory=dict)
    ui_pos: tuple[float, float] = (0.0, 0.0)

    @property
    def is_cloud(self) -> bool:
        return provider_is_cloud(self.provider_id)

    @property
    def local_only(self) -> bool:
        """Sensitive node: its data must never be dispatched to a cloud provider.

        Any truthy value counts (fails closed); only explicit "off" strings read as false.
        """
        value = self.parameters.get("local_only", False)
        if isinstance(value, str):
            return value.strip().lower() not in ("", "0", "false", "no", "off")
        return bool(value)

    def set_local_only(self, enabled: bool) -> None:
        if enabled:
            self.parameters["local_only"] = True
        else:
            self.parameters.pop("local_only", None)

    @property
    def cloud_approved(self) -> bool:
        """Standing approval to send this node's payload to its *current* provider without asking.

        Only a literal ``True`` counts, and an approval recorded for another provider does not
        carry over when the node is retargeted.
        """
        if self.parameters.get("cloud_approved") is not True:
            return False
        bound = self.parameters.get("cloud_approved_provider")
        return not bound or bound == self.provider_id

    def set_cloud_approval(self, approved: bool) -> None:
        if approved:
            self.parameters["cloud_approved"] = True
            self.parameters["cloud_approved_provider"] = self.provider_id
        else:
            self.parameters.pop("cloud_approved", None)
            self.parameters.pop("cloud_approved_provider", None)

    def input_ports(self) -> list[str]:
        return ["input"]

    def output_ports(self) -> list[str]:
        return ["output"]

    def build_request(self, inputs: dict[str, Any]) -> NodeRequest | None:
        """The provider request this node sends for ``inputs`` (``None`` if it sends none).

        ``execute`` dispatches exactly this request, so the runner can show it to the user
        before a cloud node runs.
        """
        return None

    def _provider(self) -> Any:
        provider = get_provider(self.provider_id)
        if provider is None:
            raise RuntimeError(f"Unknown provider: {self.provider_id}")
        return provider

    def execute(self, inputs: dict[str, Any], ctx: Any) -> dict[str, Any]:
        """Execute node with resolved input port values."""
        raise NotImplementedError

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "title": self.title,
            "node_type": self.node_type,
            "provider_id": self.provider_id,
            "model_id": self.model_id,
            "parameters": _encode_value(self.parameters),
            "ui_pos": list(_position(self.ui_pos)),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> BaseNode:
        return cls(
            id=data["id"],
            title=data.get("title", data["id"]),
            node_type=data.get("node_type", "base"),
            provider_id=data.get("provider_id", "local"),
            model_id=data.get("model_id", ""),
            parameters=_decode_value(dict(data.get("parameters") or {})),
            ui_pos=_position(data.get("ui_pos", [0.0, 0.0])),
        )


@dataclass
class InputNode(BaseNode):
    """Ingests raw text, audio, image, or structured data."""
    node_type: str = "input"

    def input_ports(self) -> list[str]:
        return []

    def output_ports(self) -> list[str]:
        return ["output", "text", "audio", "image"]

    def execute(self, inputs: dict[str, Any], ctx: Any) -> dict[str, Any]:
        val = inputs["value"] if "value" in inputs else self.parameters.get("value", "")
        return {
            "output": val,
            "text": str(val),
            "audio": self.parameters.get("audio_bytes"),
            "image": self.parameters.get("image_bytes"),
        }


@dataclass
class LLMNode(BaseNode):
    """Causal language model node for chat, reasoning, and JSON emission."""
    node_type: str = "llm"

    def input_ports(self) -> list[str]:
        return ["prompt", "context", "system"]

    def output_ports(self) -> list[str]:
        return ["text", "response"]

    def build_request(self, inputs: dict[str, Any]) -> NodeRequest:
        prompt = inputs.get("prompt") or inputs.get("input") or self.parameters.get("prompt", "")
        context = inputs.get("context", "")
        system = inputs.get("system") or self.parameters.get("system_prompt", "")

        if context:
            prompt = f"Context:\n{context}\n\nQuery:\n{prompt}"

        return NodeRequest(
            modality=Modality.LLM,
            prompt=str(prompt),
            system_prompt=str(system),
            model=self.model_id or self.parameters.get("model", ""),
            temperature=float(self.parameters.get("temperature", 0.7)),
            max_tokens=int(self.parameters.get("max_tokens", 1024)),
        )

    def execute(self, inputs: dict[str, Any], ctx: Any) -> dict[str, Any]:
        provider = self._provider()
        req = self.build_request(inputs)

        resp: NodeResponse = provider.execute(req)
        if resp.is_error:
            raise RuntimeError(f"Node '{self.id}' failed: {resp.error_message}")

        if hasattr(ctx, "record_telemetry"):
            ctx.record_telemetry(self.id, resp.telemetry)

        return {"text": resp.output, "response": resp}


@dataclass
class EmbeddingNode(BaseNode):
    """Converts texts into dense semantic vectors."""
    node_type: str = "embedding"

    def input_ports(self) -> list[str]:
        return ["text", "texts"]

    def output_ports(self) -> list[str]:
        return ["embedding", "embeddings"]

    def build_request(self, inputs: dict[str, Any]) -> NodeRequest:
        texts_input = inputs.get("texts")
        single_text = (inputs.get("text") or inputs.get("input") or self.parameters.get("text")
                       or self.parameters.get("prompt", ""))

        texts = texts_input if isinstance(texts_input, list) else [str(single_text)]
        return NodeRequest(
            modality=Modality.EMBEDDING,
            texts=texts,
            prompt=texts[0] if texts else "",
            model=self.model_id or self.parameters.get("model", ""),
        )

    def execute(self, inputs: dict[str, Any], ctx: Any) -> dict[str, Any]:
        provider = self._provider()
        req = self.build_request(inputs)
        resp = provider.execute(req)
        if resp.is_error:
            raise RuntimeError(f"Embedding node '{self.id}' failed: {resp.error_message}")

        if hasattr(ctx, "record_telemetry"):
            ctx.record_telemetry(self.id, resp.telemetry)

        return {
            "embedding": resp.output if not isinstance(resp.output, list) or not resp.output or not isinstance(resp.output[0], list) else resp.output[0],
            "embeddings": resp.output if isinstance(resp.output, list) and resp.output and isinstance(resp.output[0], list) else [resp.output],
        }


@dataclass
class STTNode(BaseNode):
    """Speech-to-text recognition node (Whisper local vs cloud)."""
    node_type: str = "stt"

    def input_ports(self) -> list[str]:
        return ["audio", "audio_path"]

    def output_ports(self) -> list[str]:
        return ["transcript", "text"]

    def build_request(self, inputs: dict[str, Any]) -> NodeRequest:
        audio_bytes = inputs.get("audio") or self.parameters.get("audio_bytes")
        audio_path = inputs.get("audio_path") or self.parameters.get("audio_path", "")

        return NodeRequest(
            modality=Modality.STT,
            audio_bytes=audio_bytes,
            audio_path=str(audio_path),
            model=self.model_id or self.parameters.get("model", "whisper-1"),
            language=self.parameters.get("language", "id"),
        )

    def execute(self, inputs: dict[str, Any], ctx: Any) -> dict[str, Any]:
        provider = self._provider()
        req = self.build_request(inputs)
        resp = provider.execute(req)
        if resp.is_error:
            raise RuntimeError(f"STT node '{self.id}' failed: {resp.error_message}")

        if hasattr(ctx, "record_telemetry"):
            ctx.record_telemetry(self.id, resp.telemetry)

        transcript = str(resp.output)
        return {"transcript": transcript, "text": transcript}


@dataclass
class TTSNode(BaseNode):
    """Text-to-speech acoustic synthesis node."""
    node_type: str = "tts"

    def input_ports(self) -> list[str]:
        return ["text"]

    def output_ports(self) -> list[str]:
        return ["audio", "audio_bytes"]

    def build_request(self, inputs: dict[str, Any]) -> NodeRequest:
        text = (inputs.get("text") or inputs.get("input") or self.parameters.get("text")
                or self.parameters.get("prompt", ""))
        return NodeRequest(
            modality=Modality.TTS,
            prompt=str(text),
            model=self.model_id or self.parameters.get("model", "tts-1"),
            voice=self.parameters.get("voice", "alloy"),
        )

    def execute(self, inputs: dict[str, Any], ctx: Any) -> dict[str, Any]:
        provider = self._provider()
        req = self.build_request(inputs)
        resp = provider.execute(req)
        if resp.is_error:
            raise RuntimeError(f"TTS node '{self.id}' failed: {resp.error_message}")

        if hasattr(ctx, "record_telemetry"):
            ctx.record_telemetry(self.id, resp.telemetry)

        return {"audio": resp.output, "audio_bytes": resp.output}


@dataclass
class VisionNode(BaseNode):
    """Computer vision and document extraction node."""
    node_type: str = "vision"

    def input_ports(self) -> list[str]:
        return ["image", "image_path", "prompt"]

    def output_ports(self) -> list[str]:
        return ["text", "analysis"]

    def build_request(self, inputs: dict[str, Any]) -> NodeRequest:
        image_bytes = inputs.get("image") or self.parameters.get("image_bytes")
        image_path = inputs.get("image_path") or self.parameters.get("image_path", "")
        prompt = inputs.get("prompt") or self.parameters.get("prompt", "Analyze this image.")

        return NodeRequest(
            modality=Modality.VISION,
            prompt=str(prompt),
            image_bytes=image_bytes,
            image_path=str(image_path),
            model=self.model_id or self.parameters.get("model", "gpt-4o"),
        )

    def execute(self, inputs: dict[str, Any], ctx: Any) -> dict[str, Any]:
        provider = self._provider()
        req = self.build_request(inputs)
        resp = provider.execute(req)
        if resp.is_error:
            raise RuntimeError(f"Vision node '{self.id}' failed: {resp.error_message}")

        if hasattr(ctx, "record_telemetry"):
            ctx.record_telemetry(self.id, resp.telemetry)

        return {"text": resp.output, "analysis": resp.output}


@dataclass
class RAGNode(BaseNode):
    """Retrieval-Augmented Generation composite node (chunk -> embed -> query)."""
    node_type: str = "rag"

    def input_ports(self) -> list[str]:
        return ["query", "documents"]

    def output_ports(self) -> list[str]:
        return ["context", "passages"]

    def execute(self, inputs: dict[str, Any], ctx: Any) -> dict[str, Any]:
        query = str(inputs.get("query") or inputs.get("input") or self.parameters.get("query")
                or self.parameters.get("prompt") or "")
        docs = inputs.get("documents") or self.parameters.get("documents", [])
        top_k = int(self.parameters.get("top_k", 3))

        start_time = time.perf_counter()
        passages: list[str] = []
        if isinstance(docs, list):
            # Simple keyword / token overlap ranking over documents
            query_words = set(query.lower().split())
            scored: list[tuple[float, str]] = []
            for doc in docs:
                text = str(doc)
                score = sum(1.0 for w in query_words if w in text.lower())
                scored.append((score, text))
            scored.sort(key=lambda x: x[0], reverse=True)
            passages = [text for _, text in scored[:top_k]]
        elif isinstance(docs, str) and docs.strip():
            passages = [docs.strip()]

        latency_ms = (time.perf_counter() - start_time) * 1000.0
        context_str = "\n---\n".join(passages)

        if hasattr(ctx, "record_telemetry"):
            ctx.record_telemetry(self.id, TelemetryRecord(latency_ms=latency_ms, cost_usd=0.0))

        return {"context": context_str, "passages": passages}


NODE_REGISTRY: dict[str, type[BaseNode]] = {
    "input": InputNode,
    "llm": LLMNode,
    "embedding": EmbeddingNode,
    "stt": STTNode,
    "tts": TTSNode,
    "vision": VisionNode,
    "rag": RAGNode,
}


NODE_TYPE_LABELS: dict[str, str] = {
    "input": "Input",
    "llm": "LLM",
    "embedding": "Embedding",
    "stt": "Speech to text",
    "tts": "Text to speech",
    "vision": "Vision",
    "rag": "RAG",
}


def create_node(node_type: str, node_id: str, **kwargs: Any) -> BaseNode:
    """Instantiate a node by its type identifier."""
    cls = NODE_REGISTRY.get(node_type, BaseNode)
    return cls(id=node_id, title=kwargs.pop("title", node_id), **kwargs)
