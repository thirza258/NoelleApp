"""Synthetic instruction data from your own documents (``noelle train synth``).

Documents (TXT/Markdown, plus PDF/DOCX through the RAG readers) are chunked. A generator writes
question/answer pairs grounded in each chunk; the pairs are parsed, quality-filtered and
deduplicated, then written as ChatML JSONL that ``noelle train prepare`` accepts. Optionally a
second file gets DPO preference pairs: the grounded answer as ``chosen`` and a deliberately weaker
answer as ``rejected``.

Generation is local by default (the inference worker over ``GENERATE_STREAM``). A cloud provider is
used only after an explicit opt-in, never by default, and never while ``privacy.local_only`` is on.
Samples are never logged: progress callbacks and reports carry counts only.
"""

from __future__ import annotations

import json
import logging
import os
import re
import tempfile
import threading
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Protocol

log = logging.getLogger("noelle.training.synth")

DOCUMENT_SUFFIXES = (".txt", ".md", ".markdown", ".pdf", ".docx")
REFUSAL_PATTERNS = (
    "as an ai", "as a language model", "i cannot", "i can't", "i can not", "i'm sorry", "i am sorry",
    "i'm unable", "i am unable", "i won't", "cannot assist", "can't help with", "cannot help with",
    "not able to provide", "the excerpt does not", "the text does not", "the document does not",
    "the passage does not", "is not mentioned in", "no information about", "i do not have access",
    "i don't have access",
)
LANGUAGE_NAMES = {"en": "English", "id": "Indonesian", "es": "Spanish", "fr": "French", "de": "German",
                  "pt": "Portuguese", "it": "Italian", "nl": "Dutch"}
_STOPWORDS = {
    "en": {"the", "and", "is", "are", "of", "to", "in", "that", "it", "for", "with", "as", "on", "this", "was",
           "be", "by", "not", "or", "what", "how", "which", "can", "does"},
    "id": {"yang", "dan", "di", "ini", "itu", "dengan", "untuk", "dari", "adalah", "tidak", "ke", "dalam", "pada",
           "akan", "apa", "bagaimana", "juga", "atau", "dapat", "oleh"},
    "es": {"el", "la", "los", "las", "de", "que", "y", "en", "un", "una", "es", "por", "con", "para", "no", "del",
           "se", "como", "qué", "cómo"},
    "fr": {"le", "la", "les", "de", "des", "et", "est", "un", "une", "que", "en", "du", "pour", "pas", "dans",
           "qui", "sur", "au", "quel", "comment"},
    "de": {"der", "die", "das", "und", "ist", "nicht", "ein", "eine", "zu", "den", "mit", "von", "sich", "des",
           "auf", "für", "im", "was", "wie", "werden"},
    "pt": {"o", "os", "as", "de", "que", "e", "do", "da", "em", "um", "uma", "para", "com", "não", "por", "é",
           "como", "qual", "são", "uma"},
    "it": {"il", "lo", "gli", "le", "di", "che", "e", "un", "una", "per", "non", "con", "del", "della", "è",
           "sono", "come", "cosa", "nel", "alla"},
    "nl": {"de", "het", "een", "en", "van", "is", "niet", "dat", "op", "te", "in", "met", "voor", "zijn", "wat",
           "ook", "als", "er", "hoe", "wordt"},
}
QA_SYSTEM = ("You write training data for a helpful assistant. Use only facts stated in the excerpt. "
             "Reply with a JSON array and nothing else.")
QA_TEMPLATE = ('Excerpt:\n"""\n{chunk}\n"""\n\n'
               "Write {count} diverse question-answer pairs that a user might ask about this excerpt. Each answer "
               "must be complete, correct and self-contained: never mention \"the excerpt\" or \"the text\". "
               'Reply with a JSON array of objects with the keys "question" and "answer".{language}')
REJECTED_SYSTEM = "You help build preference data by writing deliberately weaker answers."
REJECTED_TEMPLATE = ("Question: {question}\n\nWrite a plausible but clearly worse answer: vague, generic, missing "
                     "the key facts or partly wrong. Do not refuse and do not say that it is a weak answer. "
                     "Reply with the answer text only.{language}")


class SynthError(RuntimeError):
    """A user-facing generation failure (no documents, runtime unavailable, ...)."""


class SynthCancelled(SynthError):
    """Generation was cancelled by the user."""


class CloudConsentError(SynthError):
    """Cloud generation was requested without explicit consent (or Local only is on)."""


@dataclass
class SynthOptions:
    pairs_per_chunk: int = 3
    chunk_tokens: int = 512
    chunk_overlap: int = 32
    min_chunk_chars: int = 200
    max_chunks: int = 0  # 0 = every chunk
    max_new_tokens: int = 768
    temperature: float = 0.7
    preference_pairs: bool = False  # also write DPO pairs to <output>.dpo.jsonl
    min_question_chars: int = 12
    max_question_chars: int = 600
    min_answer_chars: int = 20
    max_answer_chars: int = 4000
    language: str | None = None  # optional ISO code; samples detected as another language are dropped
    system_prompt: str | None = None  # optional system message for every sample

    def validate(self) -> None:
        problems: list[str] = []
        if not 1 <= self.pairs_per_chunk <= 20:
            problems.append("Pairs per chunk must be between 1 and 20.")
        if not 64 <= self.chunk_tokens <= 8192:
            problems.append("Chunk size must be between 64 and 8192 tokens.")
        if self.max_chunks < 0:
            problems.append("Max chunks cannot be negative.")
        if self.min_answer_chars > self.max_answer_chars or self.min_question_chars > self.max_question_chars:
            problems.append("Minimum lengths must not exceed maximum lengths.")
        if self.language and self.language not in LANGUAGE_NAMES:
            problems.append(f"Language check supports: {', '.join(sorted(LANGUAGE_NAMES))}.")
        if problems:
            raise SynthError(" ".join(problems))


@dataclass
class SynthReport:
    documents: int = 0
    chunks: int = 0
    processed_chunks: int = 0
    generated: int = 0
    accepted: int = 0
    pairs: int = 0
    failed_chunks: int = 0
    rejected: dict[str, int] = field(default_factory=dict)
    errors: list[str] = field(default_factory=list)
    output_path: str | None = None
    pairs_path: str | None = None
    cancelled: bool = False
    generator: str = ""

    def reject(self, reason: str) -> None:
        self.rejected[reason] = self.rejected.get(reason, 0) + 1

    def to_dict(self) -> dict[str, Any]:
        return {"documents": self.documents, "chunks": self.chunks, "processed_chunks": self.processed_chunks,
                "generated": self.generated, "accepted": self.accepted, "pairs": self.pairs,
                "failed_chunks": self.failed_chunks, "rejected": dict(self.rejected), "errors": list(self.errors),
                "output_path": self.output_path, "pairs_path": self.pairs_path, "cancelled": self.cancelled,
                "generator": self.generator}


@dataclass(frozen=True)
class Document:
    name: str
    text: str


@dataclass(frozen=True)
class Chunk:
    document: str
    index: int
    text: str


class Generator(Protocol):
    name: str
    is_local: bool

    def generate(self, messages: list[dict[str, str]], *, max_new_tokens: int, temperature: float) -> str: ...

    def cancel(self) -> None: ...


# ------------------------------------------------------------------ generators


class WorkerGenerator:
    """Local generation through the inference worker (``WorkerClient`` + ``GENERATE_STREAM``)."""

    is_local = True

    def __init__(self, model_payload: Mapping[str, Any], *, endpoint: str | None = None, token: str | None = None,
                 client: Any = None, timeout: float = 900.0) -> None:
        if not model_payload.get("model_id"):
            raise SynthError("Choose a local text model to generate with.")
        if client is None:
            if not endpoint:
                raise SynthError("The local model runtime is not running. Start it, then try again.")
            from noelle.runtime.client import WorkerClient

            client = WorkerClient(endpoint, token)
        self.model_payload = dict(model_payload)
        self.name = f"local:{model_payload['model_id']}"
        self.timeout = timeout
        self._client = client
        self._request_id: str | None = None

    def generate(self, messages: list[dict[str, str]], *, max_new_tokens: int, temperature: float) -> str:
        from noelle.runtime.protocol import Command, Event

        request_id = uuid.uuid4().hex
        self._request_id = request_id
        payload = {**self.model_payload, "messages": messages,
                   "params": {"max_new_tokens": int(max_new_tokens), "temperature": float(temperature)}}
        parts: list[str] = []
        final: Any = None
        try:
            for message in self._client.stream(Command.GENERATE_STREAM, payload, timeout=self.timeout,
                                               request_id=request_id):
                event = message.get("event")
                body = message.get("payload") or {}
                if event == Event.TOKEN_STREAM:
                    parts.append(str(body.get("text") or ""))
                elif event == Event.ERROR:
                    if body.get("code") == "CANCELLED":
                        raise SynthCancelled("Generation was cancelled.")
                    raise SynthError(str(body.get("message") or "The local runtime could not generate."))
                elif event in (Event.GENERATION_COMPLETE, Event.RESULT):
                    final = body.get("text")
        except TimeoutError as exc:
            raise SynthError("The local runtime did not answer in time.") from exc
        except (ConnectionError, OSError) as exc:
            raise SynthError("Lost the connection to the local model runtime.") from exc
        finally:
            self._request_id = None
        return final if isinstance(final, str) and final else "".join(parts)

    def cancel(self) -> None:
        request_id = self._request_id
        if request_id:
            try:
                self._client.stop(request_id)
            except Exception:  # noqa: BLE001 - cancellation is best effort
                pass


class CloudGenerator:
    """Opt-in cloud generation through ``noelle.providers``; refuses before contacting anything."""

    is_local = False

    def __init__(self, provider_id: str, model: str | None = None, *, allow_cloud: bool = False,
                 local_only: bool = False, provider: Any = None,
                 key_check: Callable[[str], bool] | None = None) -> None:
        if local_only:
            raise CloudConsentError("Cloud generation is off because Local only is enabled in Settings › Privacy.")
        if not allow_cloud:
            raise CloudConsentError(f"Cloud generation sends document excerpts to {provider_id}. Opt in explicitly "
                                    "(--allow-cloud, or the consent checkbox) to use it.")
        if provider is None:
            from noelle.providers.registry import get_provider

            provider = get_provider(provider_id)
        if provider is None or getattr(provider, "is_local", False) or not hasattr(provider, "chat"):
            raise SynthError(f"'{provider_id}' is not a configured cloud provider.")
        if key_check is None:
            from noelle.providers.credentials import has_api_key

            key_check = has_api_key
        if not key_check(provider_id):
            raise SynthError(f"No API key is stored for {provider_id}. Add one in Settings › AI Providers.")
        self.provider = provider
        self.model = model
        self.name = f"cloud:{provider_id}"

    def generate(self, messages: list[dict[str, str]], *, max_new_tokens: int, temperature: float) -> str:
        try:
            return str(self.provider.chat(messages, model=self.model, max_tokens=int(max_new_tokens),
                                          temperature=float(temperature)) or "")
        except Exception as exc:  # noqa: BLE001 - provider errors become user-facing messages
            raise SynthError(f"The cloud provider failed: {exc}") from exc

    def cancel(self) -> None:  # an HTTP request in flight finishes; the loop stops after it
        return None


# ------------------------------------------------------------------ documents


def _expand(paths: Iterable[str | Path]) -> list[Path]:
    files: list[Path] = []
    for item in paths:
        path = Path(item).expanduser()
        if path.is_dir():
            files.extend(sorted(p for p in path.rglob("*") if p.is_file() and p.suffix.lower() in DOCUMENT_SUFFIXES))
        else:
            files.append(path)
    return files


def load_documents(paths: Iterable[str | Path]) -> tuple[list[Document], list[str]]:
    """Read TXT/Markdown/PDF/DOCX files with the RAG extractors; returns ``(documents, errors)``."""
    from noelle.runtime.rag_engine import ExtractionError, extract_segments

    documents: list[Document] = []
    errors: list[str] = []
    for path in _expand(paths):
        if path.suffix.lower() not in DOCUMENT_SUFFIXES:
            errors.append(f"{path.name}: unsupported file type (use TXT, Markdown, PDF or DOCX)")
            continue
        if not path.is_file():
            errors.append(f"{path.name}: file not found")
            continue
        try:
            segments = extract_segments(path)
        except ExtractionError as exc:
            errors.append(f"{path.name}: {exc.reason}")
            continue
        except OSError as exc:
            errors.append(f"{path.name}: {exc.strerror or 'could not be read'}")
            continue
        text = "\n\n".join(segment.strip() for segment, _page in segments if segment and segment.strip())
        if text:
            documents.append(Document(path.name, text))
        else:
            errors.append(f"{path.name}: no readable text")
    return documents, errors


def chunk_documents(documents: Iterable[Document], options: SynthOptions) -> list[Chunk]:
    from noelle.runtime.rag_engine import chunk_text

    chunks: list[Chunk] = []
    for document in documents:
        for index, piece in enumerate(chunk_text(document.text, None, chunk_tokens=options.chunk_tokens,
                                                 overlap=options.chunk_overlap)):
            if len(piece.text) >= options.min_chunk_chars:
                chunks.append(Chunk(document.name, index, piece.text))
            if options.max_chunks and len(chunks) >= options.max_chunks:
                return chunks
    return chunks


# ------------------------------------------------------------- prompts/parsing


def _language_hint(options: SynthOptions) -> str:
    return f" Write in {LANGUAGE_NAMES[options.language]}." if options.language in LANGUAGE_NAMES else ""


def qa_messages(chunk: str, options: SynthOptions) -> list[dict[str, str]]:
    return [{"role": "system", "content": QA_SYSTEM},
            {"role": "user", "content": QA_TEMPLATE.format(chunk=chunk, count=options.pairs_per_chunk,
                                                           language=_language_hint(options))}]


def rejected_messages(question: str, options: SynthOptions) -> list[dict[str, str]]:
    return [{"role": "system", "content": REJECTED_SYSTEM},
            {"role": "user", "content": REJECTED_TEMPLATE.format(question=question,
                                                                 language=_language_hint(options))}]


_FENCE = re.compile(r"```(?:json)?\s*(.*?)```", re.DOTALL | re.IGNORECASE)
_QA_BLOCK = re.compile(
    r"(?:^|\n)\s*(?:\d+[.)]\s*)?Q(?:uestion)?\s*\d*\s*[:.)-]\s*(.+?)\s*\n\s*A(?:nswer)?\s*\d*\s*[:.)-]\s*(.+?)"
    r"(?=\n\s*(?:\d+[.)]\s*)?Q(?:uestion)?\s*\d*\s*[:.)-]|\Z)", re.DOTALL | re.IGNORECASE)


def _pair_from(item: Any) -> tuple[str, str] | None:
    if not isinstance(item, Mapping):
        return None
    question = item.get("question") or item.get("q") or item.get("instruction") or item.get("prompt")
    answer = item.get("answer") or item.get("a") or item.get("response") or item.get("output")
    if isinstance(question, str) and isinstance(answer, str) and question.strip() and answer.strip():
        return question.strip(), answer.strip()
    return None


def parse_pairs(text: str) -> list[tuple[str, str]]:
    """Extract question/answer pairs from a JSON array, JSON lines or ``Q:``/``A:`` blocks."""
    text = text or ""
    fenced = _FENCE.search(text)
    body = fenced.group(1) if fenced else text
    start, end = body.find("["), body.rfind("]")
    if start != -1 and end > start:
        try:
            data = json.loads(body[start:end + 1])
        except ValueError:
            data = None
        if isinstance(data, list):
            pairs = [pair for pair in (_pair_from(item) for item in data) if pair]
            if pairs:
                return pairs
    pairs = []
    for line in body.splitlines():
        line = line.strip().rstrip(",")
        if line.startswith("{"):
            try:
                pair = _pair_from(json.loads(line))
            except ValueError:
                pair = None
            if pair:
                pairs.append(pair)
    if pairs:
        return pairs
    return [(q.strip(), a.strip()) for q, a in _QA_BLOCK.findall(body) if q.strip() and a.strip()]


def normalize_text(text: str) -> str:
    return " ".join(re.findall(r"\w+", text.lower()))


def is_refusal(text: str) -> bool:
    head = text.lower()[:240]
    return any(pattern in head for pattern in REFUSAL_PATTERNS)


def detect_language(text: str) -> str | None:
    """Tiny stop-word vote; ``None`` when the text is short or ambiguous."""
    words = re.findall(r"[^\W\d_]+", text.lower())
    if len(words) < 6:
        return None
    scores = {language: sum(1 for word in words if word in stop) for language, stop in _STOPWORDS.items()}
    ranked = sorted(scores.items(), key=lambda item: item[1], reverse=True)
    best, top = ranked[0]
    if top < 2 or (len(ranked) > 1 and ranked[1][1] * 1.25 >= top):
        return None
    return best


def quality_issue(question: str, answer: str, options: SynthOptions) -> str | None:
    """The reason a generated pair is dropped, or ``None`` when it passes."""
    question, answer = question.strip(), answer.strip()
    if len(question) < options.min_question_chars or len(answer) < options.min_answer_chars:
        return "too_short"
    if len(question) > options.max_question_chars or len(answer) > options.max_answer_chars:
        return "too_long"
    if normalize_text(question) == normalize_text(answer):
        return "echo"
    if is_refusal(answer):
        return "refusal"
    if options.language:
        detected = detect_language(f"{question} {answer}")
        if detected is not None and detected != options.language:
            return "language"
    return None


def _clean_answer(text: str) -> str:
    text = (text or "").strip()
    fenced = _FENCE.search(text)
    if fenced:
        text = fenced.group(1).strip()
    return re.sub(r"^(?:answer|a)\s*[:.)-]\s*", "", text, flags=re.IGNORECASE).strip().strip('"').strip()


def _system(options: SynthOptions) -> list[dict[str, str]]:
    return [{"role": "system", "content": options.system_prompt.strip()}] if options.system_prompt else []


def sft_row(question: str, answer: str, options: SynthOptions) -> dict[str, Any]:
    return {"messages": [*_system(options), {"role": "user", "content": question},
                         {"role": "assistant", "content": answer}], "source": "synthetic"}


def dpo_row(question: str, chosen: str, rejected: str, options: SynthOptions) -> dict[str, Any]:
    return {"prompt": [*_system(options), {"role": "user", "content": question}],
            "chosen": [{"role": "assistant", "content": chosen}],
            "rejected": [{"role": "assistant", "content": rejected}], "source": "synthetic"}


def pairs_path_for(output: str | Path) -> Path:
    output = Path(output)
    return output.with_name(f"{output.stem}.dpo.jsonl")


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    handle, temporary = tempfile.mkstemp(prefix=f".{path.name}.", dir=str(path.parent))
    try:
        with os.fdopen(handle, "w", encoding="utf-8") as stream:
            for row in rows:
                stream.write(json.dumps(row, ensure_ascii=False) + "\n")
        os.replace(temporary, path)
    except BaseException:
        Path(temporary).unlink(missing_ok=True)
        raise


# ------------------------------------------------------------------ pipeline


def generate_dataset(documents: Iterable[str | Path], output: str | Path, generator: Generator,
                     options: SynthOptions | None = None, *,
                     on_progress: Callable[[dict[str, Any]], None] | None = None,
                     cancel_event: threading.Event | None = None) -> SynthReport:
    """Generate, filter, deduplicate and write ChatML JSONL (plus optional DPO pairs)."""
    options = options or SynthOptions()
    options.validate()
    docs, errors = load_documents(documents)
    chunks = chunk_documents(docs, options)
    report = SynthReport(documents=len(docs), chunks=len(chunks), errors=errors[:8], generator=generator.name)
    if not chunks:
        raise SynthError("No readable text was found in the selected documents." + (
            f" {errors[0]}" if errors else ""))
    seen: set[str] = set()
    rows: list[dict[str, Any]] = []
    pair_rows: list[dict[str, Any]] = []
    consecutive_failures = 0

    def cancelled() -> bool:
        return cancel_event is not None and cancel_event.is_set()

    for index, chunk in enumerate(chunks, start=1):
        if cancelled():
            report.cancelled = True
            break
        try:
            reply = generator.generate(qa_messages(chunk.text, options), max_new_tokens=options.max_new_tokens,
                                       temperature=options.temperature)
            consecutive_failures = 0
        except SynthCancelled:
            report.cancelled = True
            break
        except SynthError as exc:
            report.failed_chunks += 1
            consecutive_failures += 1
            if len(report.errors) < 8:
                report.errors.append(f"chunk {index}: {exc}")
            if consecutive_failures >= 3 and not rows:
                raise SynthError(f"Generation keeps failing: {exc}") from exc
            continue
        pairs = parse_pairs(reply)
        if not pairs:
            report.reject("parse_error")
        for question, answer in pairs[: options.pairs_per_chunk]:
            report.generated += 1
            reason = quality_issue(question, answer, options)
            if reason:
                report.reject(reason)
                continue
            key = normalize_text(question)
            if key in seen:
                report.reject("duplicate")
                continue
            seen.add(key)
            rows.append(sft_row(question, answer, options))
            report.accepted += 1
            if options.preference_pairs and not cancelled():
                try:
                    weak = _clean_answer(generator.generate(
                        rejected_messages(question, options), max_new_tokens=options.max_new_tokens,
                        temperature=min(options.temperature + 0.3, 1.3)))
                except SynthCancelled:
                    report.cancelled = True
                    break
                except SynthError:
                    report.reject("pair_failed")
                    continue
                if (len(weak) < options.min_answer_chars or is_refusal(weak)
                        or normalize_text(weak) == normalize_text(answer)):
                    report.reject("pair_filtered")
                    continue
                pair_rows.append(dpo_row(question, answer, weak, options))
                report.pairs += 1
        report.processed_chunks = index
        if on_progress is not None:
            on_progress({"stage": "generating", "chunk": index, "chunks": len(chunks), "accepted": report.accepted,
                         "pairs": report.pairs, "rejected": sum(report.rejected.values())})
        if report.cancelled:
            break
    output = Path(output).expanduser()
    if rows:
        _write_jsonl(output, rows)
        report.output_path = str(output)
    if pair_rows:
        target = pairs_path_for(output)
        _write_jsonl(target, pair_rows)
        report.pairs_path = str(target)
    log.info("synthetic data: %d chunks, %d accepted, %d pairs, rejected %s, cancelled=%s",
             report.processed_chunks, report.accepted, report.pairs, report.rejected, report.cancelled)
    return report
