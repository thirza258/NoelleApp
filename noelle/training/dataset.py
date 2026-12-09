"""Dataset Studio: load, normalize, validate, deduplicate, split and report local data.

All work is local. The report contains counts and short previews only; the training
manifest stores the dataset hash, not its contents.
"""

from __future__ import annotations

import contextlib
import csv
import hashlib
import json
import os
import random
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable, Iterator, Mapping, TextIO

from noelle.storage import atomic

SUPPORTED_SUFFIXES = (".jsonl", ".json", ".csv", ".parquet", ".txt", ".md", ".markdown")
ROLES = ("system", "user", "assistant", "tool")
PREFERENCE_MODES = ("dpo", "kto")
_PROMPT_KEYS = ("prompt", "question", "instruction", "query")
_COMPLETION_KEYS = ("completion", "response", "output", "answer")
_TRUE_LABELS = frozenset({"true", "1", "yes", "y", "good", "positive", "desirable", "up", "thumbs_up", "thumbsup",
                          "accept", "accepted", "chosen"})
_FALSE_LABELS = frozenset({"false", "0", "no", "n", "bad", "negative", "undesirable", "down", "thumbs_down",
                           "thumbsdown", "reject", "rejected"})
IDENTICAL_PAIR = "chosen and rejected are identical"


@dataclass
class DatasetReport:
    source: str
    sha256: str | None = None
    rows: int = 0
    valid: int = 0
    invalid: int = 0
    duplicates: int = 0
    empty_responses: int = 0
    very_long: int = 0
    avg_tokens: float = 0.0
    max_tokens: int = 0
    train: int = 0
    validation: int = 0
    schema: str = "unknown"
    preview: list[dict[str, Any]] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    mode: str = "sft"
    preference: dict[str, Any] = field(default_factory=dict)  # DPO/KTO counts (never samples)

    @property
    def valid_ratio(self) -> float:
        return self.valid / self.rows if self.rows else 0.0

    @property
    def training_examples(self) -> int:
        """Examples the trainer sees (a KTO pair row becomes two examples)."""
        return int(self.preference.get("examples", self.valid)) if self.preference else self.valid

    def to_dict(self) -> dict[str, Any]:
        return {
            "source": self.source, "sha256": self.sha256, "rows": self.rows, "valid": self.valid,
            "invalid": self.invalid, "duplicates": self.duplicates, "empty_responses": self.empty_responses,
            "very_long": self.very_long, "avg_tokens": round(self.avg_tokens, 1),
            "max_tokens": self.max_tokens, "train": self.train, "validation": self.validation,
            "schema": self.schema, "preview": self.preview, "errors": self.errors, "warnings": self.warnings,
            "valid_ratio": round(self.valid_ratio, 3), "mode": self.mode, "preference": dict(self.preference),
        }


@dataclass
class PreparedDataset:
    train_path: Path
    validation_path: Path
    report_path: Path
    report: DatasetReport

    def to_dict(self) -> dict[str, Any]:
        return {"train_path": str(self.train_path), "validation_path": str(self.validation_path),
                "report_path": str(self.report_path), "report": self.report.to_dict()}


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(4 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _read_jsonl(path: Path) -> tuple[list[Any], int]:
    rows: list[Any] = []
    malformed = 0
    with path.open("r", encoding="utf-8", errors="replace") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except ValueError:
                malformed += 1
                rows.append({"text": line})
    return rows, malformed


def _read_json(path: Path) -> tuple[list[Any], int]:
    try:
        data = json.loads(path.read_text(encoding="utf-8", errors="replace"))
    except (OSError, ValueError):
        return [], 1
    if isinstance(data, list):
        return data, 0
    if isinstance(data, Mapping):
        for key in ("data", "rows", "examples", "records"):
            value = data.get(key)
            if isinstance(value, list):
                return value, 0
    return [data], 0


def _read_csv(path: Path) -> tuple[list[Any], int]:
    try:
        with path.open("r", encoding="utf-8", errors="replace", newline="") as handle:
            return list(csv.DictReader(handle)), 0
    except OSError:
        return [], 1


def _read_parquet(path: Path) -> tuple[list[Any], int]:
    try:
        import pyarrow.parquet as pq
    except ImportError:
        return [], 1
    try:
        return pq.read_table(path).to_pylist(), 0
    except Exception:  # noqa: BLE001 - optional parser; report malformed
        return [], 1


def _read_text(path: Path) -> tuple[list[Any], int]:
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return [], 1
    blocks = [block.strip() for block in text.replace("\r\n", "\n").split("\n\n") if block.strip()]
    return [{"text": block} for block in blocks], 0


def load_raw_rows(path: str | Path) -> tuple[list[Any], int]:
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix == ".jsonl":
        return _read_jsonl(path)
    if suffix == ".json":
        return _read_json(path)
    if suffix == ".csv":
        return _read_csv(path)
    if suffix == ".parquet":
        return _read_parquet(path)
    if suffix in (".txt", ".md", ".markdown"):
        return _read_text(path)
    raise ValueError(f"Unsupported dataset format '{suffix}'. Use JSONL, JSON, CSV, Parquet, TXT or Markdown.")


def _content(row: Mapping[str, Any], *names: str) -> str | None:
    for name in names:
        value = row.get(name)
        if isinstance(value, str) and value.strip():
            return value.strip()
    return None


def _role(value: Any) -> str | None:
    role = str(value or "").lower()
    if role in ("human", "user"):
        return "user"
    if role in ("gpt", "assistant", "bot"):
        return "assistant"
    if role == "system":
        return "system"
    return None


def _clean_messages(value: Any) -> list[dict[str, str]]:
    cleaned: list[dict[str, str]] = []
    if not isinstance(value, list):
        return cleaned
    for message in value:
        if not isinstance(message, Mapping):
            continue
        role = _role(message.get("role") or message.get("from"))
        content = message.get("content") or message.get("value")
        if role and isinstance(content, str) and content.strip():
            cleaned.append({"role": role, "content": content.strip()})
    return cleaned


def normalize_row(row: Any) -> tuple[dict[str, Any] | None, str | None, str]:
    """Return ``(normalized_row, error, schema)`` where normalized is ChatML or ``{"text"}``."""
    if isinstance(row, str):
        text = row.strip()
        return ({"text": text}, None, "text") if text else (None, "empty row", "text")
    if not isinstance(row, Mapping):
        return None, "row is not an object", "unknown"

    messages = row.get("messages") or row.get("conversations")
    if isinstance(messages, list) and messages:
        cleaned = _clean_messages(messages)
        if not cleaned:
            return None, "messages contain no usable turns", "chat"
        if not any(message["role"] == "assistant" for message in cleaned):
            return None, "no assistant turn", "chat"
        result = {"messages": cleaned}
        for key in ("feedback", "rating", "source", "id"):
            if key in row:
                result[key] = row[key]
        return result, None, "chat"

    instruction = _content(row, "instruction", "prompt", "question", "query", "input_text")
    output = _content(row, "output", "response", "answer", "completion", "assistant")
    input_text = _content(row, "input", "context")
    if instruction and output:
        user = f"{instruction}\n\n{input_text}" if input_text and input_text != instruction else instruction
        result = {"messages": [{"role": "user", "content": user},
                               {"role": "assistant", "content": output}]}
        for key in ("feedback", "rating", "source", "id"):
            if key in row:
                result[key] = row[key]
        schema = "instruction" if "instruction" in row else ("query" if "query" in row else "prompt")
        return result, None, schema

    text = _content(row, "text", "content", "document")
    if text:
        return {"text": text}, None, "text"
    return None, "no recognizable instruction/response or text fields", "unknown"


def _row_text(row: Mapping[str, Any]) -> str:
    if isinstance(row.get("messages"), list):
        return "\n".join(str(message.get("content", "")) for message in row["messages"])
    return str(row.get("text") or "")


def _content_key(row: Mapping[str, Any]) -> str:
    """Duplicate key over the trained content only (no row id/source/feedback metadata)."""
    content = row.get("messages") if isinstance(row.get("messages"), list) else str(row.get("text") or "")
    return hashlib.sha1(json.dumps(content, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def _token_count(text: str, tokenizer: Callable[[str], Any] | None) -> int:
    if tokenizer is not None:
        try:
            encoded = tokenizer(text)
            if isinstance(encoded, Mapping) and "input_ids" in encoded:
                ids = encoded["input_ids"]
                return len(ids[0]) if isinstance(ids, list) and ids and isinstance(ids[0], list) else len(ids)
        except Exception:  # noqa: BLE001 - fall back to a rough estimate
            pass
    return max(len(text) // 4, 0)


# ------------------------------------------------------------- preference data


def _first(row: Mapping[str, Any], keys: tuple[str, ...]) -> Any:
    for key in keys:
        if row.get(key) is not None:
            return row[key]
    return None


def _part(value: Any) -> str | list[dict[str, str]] | None:
    """A prompt or completion: a non-empty string or a non-empty list of chat messages."""
    if isinstance(value, str):
        return value.strip() or None
    if isinstance(value, list):
        return _clean_messages(value) or None
    return None


def _as_messages(part: str | list[dict[str, str]], role: str) -> list[dict[str, str]]:
    return part if isinstance(part, list) else [{"role": role, "content": part}]


def _uniform(prompt: Any, completions: list[Any]) -> tuple[Any, list[Any]]:
    """One row is all strings (standard format) or all message lists (conversational format)."""
    if isinstance(prompt, str) and all(isinstance(item, str) for item in completions):
        return prompt, completions
    return _as_messages(prompt, "user"), [_as_messages(item, "assistant") for item in completions]


def _prompt_ok(part: Any) -> bool:
    if isinstance(part, str):
        return bool(part)
    return bool(part) and any(m["role"] == "user" for m in part) and part[-1]["role"] != "assistant"


def _completion_ok(part: Any) -> bool:
    if isinstance(part, str):
        return bool(part)
    return bool(part) and all(m["role"] == "assistant" for m in part)


def _split_implicit(chosen: list[dict[str, str]], rejected: list[dict[str, str]]) -> tuple[Any, Any, Any] | None:
    """Conversational pairs without a ``prompt`` column share the prompt as a common message prefix."""
    shared = 0
    while shared < min(len(chosen), len(rejected)) and chosen[shared] == rejected[shared]:
        shared += 1
    if shared == 0 or shared == len(chosen) or shared == len(rejected):
        return None
    return chosen[:shared], chosen[shared:], rejected[shared:]


def _label(value: Any) -> bool | None:
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)) and value in (0, 1):
        return bool(value)
    if isinstance(value, str):
        text = value.strip().lower()
        if text in _TRUE_LABELS:
            return True
        if text in _FALSE_LABELS:
            return False
    return None


def _normalize_pair(row: Mapping[str, Any]) -> tuple[dict[str, Any] | None, str | None]:
    prompt = _part(_first(row, _PROMPT_KEYS))
    chosen = _part(row.get("chosen"))
    rejected = _part(row.get("rejected"))
    if chosen is None:
        return None, "missing chosen response"
    if rejected is None:
        return None, "missing rejected response"
    if prompt is None:
        if not (isinstance(chosen, list) and isinstance(rejected, list)):
            return None, "missing prompt"
        split = _split_implicit(chosen, rejected)
        if split is None:
            return None, "chosen and rejected conversations do not share a prompt"
        prompt, chosen, rejected = split
    prompt, (chosen, rejected) = _uniform(prompt, [chosen, rejected])
    if not _prompt_ok(prompt):
        return None, "prompt has no user turn or ends with an assistant turn"
    if not (_completion_ok(chosen) and _completion_ok(rejected)):
        return None, "chosen and rejected must contain assistant turns only"
    if chosen == rejected:
        return None, IDENTICAL_PAIR
    return {"prompt": prompt, "chosen": chosen, "rejected": rejected}, None


def normalize_preference_row(row: Any, mode: str) -> tuple[list[dict[str, Any]], str | None, str]:
    """Return ``(examples, error, schema)`` for DPO (one pair) or KTO (one or two unpaired examples).

    DPO rows: ``prompt``/``chosen``/``rejected`` as strings or chat message lists (an implicit prompt is taken
    from the messages ``chosen`` and ``rejected`` share). KTO rows: ``prompt``/``completion``/``label``; a DPO
    pair is split into a desirable and an undesirable example, as TRL does. Errors never quote row content.
    """
    if not isinstance(row, Mapping):
        return [], "row is not an object", "unknown"
    paired = row.get("chosen") is not None or row.get("rejected") is not None
    if mode == "dpo" or (paired and row.get("label") is None and _first(row, _COMPLETION_KEYS) is None):
        pair, error = _normalize_pair(row)
        if pair is None:
            return [], error, "preference"
        chat = isinstance(pair["prompt"], list)
        if mode == "dpo":
            return [pair], None, "preference_chat" if chat else "preference"
        return ([{"prompt": pair["prompt"], "completion": pair["chosen"], "label": True},
                 {"prompt": pair["prompt"], "completion": pair["rejected"], "label": False}],
                None, "unpaired_from_pairs")
    prompt = _part(_first(row, _PROMPT_KEYS))
    completion = _part(_first(row, _COMPLETION_KEYS))
    if prompt is None:
        return [], "missing prompt", "unpaired"
    if completion is None:
        return [], "missing completion", "unpaired"
    label = _label(row["label"] if row.get("label") is not None else row.get("feedback"))
    if label is None:
        return [], "label must be true/false (or good/bad)", "unpaired"
    prompt, (completion,) = _uniform(prompt, [completion])
    if not _prompt_ok(prompt):
        return [], "prompt has no user turn or ends with an assistant turn", "unpaired"
    if not _completion_ok(completion):
        return [], "completion must contain assistant turns only", "unpaired"
    chat = isinstance(prompt, list)
    return [{"prompt": prompt, "completion": completion, "label": label}], None, "unpaired_chat" if chat else "unpaired"


def _part_text(part: Any) -> str:
    if isinstance(part, list):
        return "\n".join(str(message.get("content", "")) for message in part)
    return str(part or "")


def _example_key(example: Mapping[str, Any]) -> str:
    return hashlib.sha1(json.dumps(example, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def _preference_preview(example: Mapping[str, Any]) -> str:
    if "chosen" in example:
        text = (f"prompt: {_part_text(example['prompt'])} | chosen: {_part_text(example['chosen'])} | "
                f"rejected: {_part_text(example['rejected'])}")
    else:
        verdict = "desirable" if example.get("label") else "undesirable"
        text = f"[{verdict}] prompt: {_part_text(example['prompt'])} | completion: {_part_text(example['completion'])}"
    return text[:240] + ("…" if len(text) > 240 else "")


def _split_counts(report: DatasetReport, examples: int, validation_ratio: float) -> None:
    validation = int(round(examples * min(max(validation_ratio, 0.0), 0.5))) if examples > 1 else 0
    report.validation = min(validation, max(examples - 1, 0))
    report.train = examples - report.validation


def _analyze_preference(raw: list[Any], report: DatasetReport, *, mode: str,
                        tokenizer: Callable[[str], Any] | None, max_seq_length: int,
                        max_prompt_length: int, validation_ratio: float, dedupe: bool = True) -> None:
    seen: set[str] = set()
    schema_counts: dict[str, int] = {}
    lengths: list[int] = []
    prompt_lengths: list[int] = []
    stats: dict[str, Any] = {"examples": 0, "identical_pairs": 0, "long_prompts": 0, "conversational": 0,
                             "desirable": 0, "undesirable": 0, "unpaired_from_pairs": 0}
    for index, raw_row in enumerate(raw):
        report.rows += 1
        examples, error, schema = normalize_preference_row(raw_row, mode)
        schema_counts[schema] = schema_counts.get(schema, 0) + 1
        if error:
            report.invalid += 1
            if error == IDENTICAL_PAIR:
                stats["identical_pairs"] += 1
            if len(report.errors) < 8:
                report.errors.append(f"row {index + 1}: {error}")
            continue
        if schema == "unpaired_from_pairs":
            stats["unpaired_from_pairs"] += 1
        fresh = 0
        for example in examples:
            key = _example_key(example)
            if dedupe and key in seen:
                report.duplicates += 1
                continue
            seen.add(key)
            fresh += 1
            completions = [example["chosen"], example["rejected"]] if mode == "dpo" else [example["completion"]]
            prompt_tokens = _token_count(_part_text(example["prompt"]), tokenizer)
            total = prompt_tokens + max(_token_count(_part_text(item), tokenizer) for item in completions)
            lengths.append(total)
            prompt_lengths.append(prompt_tokens)
            if total > max_seq_length:
                report.very_long += 1
            if prompt_tokens > max_prompt_length:
                stats["long_prompts"] += 1
            if isinstance(example["prompt"], list):
                stats["conversational"] += 1
            if mode == "kto":
                stats["desirable" if example["label"] else "undesirable"] += 1
            if len(report.preview) < 3:
                report.preview.append({"schema": schema, "tokens": total, "preview": _preference_preview(example)})
        if fresh:
            report.valid += 1
            stats["examples"] += fresh
    report.schema = max(schema_counts, key=schema_counts.get) if schema_counts else "unknown"
    report.avg_tokens = sum(lengths) / len(lengths) if lengths else 0.0
    report.max_tokens = max(lengths) if lengths else 0
    stats["avg_prompt_tokens"] = round(sum(prompt_lengths) / len(prompt_lengths), 1) if prompt_lengths else 0.0
    if mode == "dpo":
        for key in ("desirable", "undesirable", "unpaired_from_pairs"):
            stats.pop(key)
    report.preference = stats
    _split_counts(report, stats["examples"], validation_ratio)
    if not stats["examples"]:
        report.errors.append("No usable rows after normalization.")
    if report.very_long:
        report.warnings.append(f"{report.very_long} example(s) exceed {max_seq_length} tokens and will be truncated.")
    if stats["long_prompts"]:
        report.warnings.append(f"{stats['long_prompts']} prompt(s) exceed the max prompt length "
                               f"({max_prompt_length} tokens) and will be truncated.")
    if stats["identical_pairs"]:
        report.warnings.append(f"{stats['identical_pairs']} pair(s) had identical chosen and rejected answers.")
    if mode == "kto" and stats["examples"]:
        desirable, undesirable = stats["desirable"], stats["undesirable"]
        if not desirable or not undesirable:
            report.errors.append("KTO needs both desirable (label true) and undesirable (label false) examples.")
        elif max(desirable, undesirable) > 4 * min(desirable, undesirable):
            report.warnings.append(f"Desirable/undesirable examples are imbalanced ({desirable}:{undesirable}); "
                                   "adjust the desirable/undesirable weights.")
        if stats["unpaired_from_pairs"]:
            report.warnings.append(f"{stats['unpaired_from_pairs']} chosen/rejected pair(s) were split into a "
                                   "desirable and an undesirable example.")


def _preference_rows(raw: list[Any], mode: str, *, dedupe: bool) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    seen: set[str] = set()
    for raw_row in raw:
        examples, error, _schema = normalize_preference_row(raw_row, mode)
        if error:
            continue
        for example in examples:
            key = _example_key(example)
            if dedupe and key in seen:
                continue
            seen.add(key)
            rows.append(example)
    if mode == "kto" and rows:
        labels = {bool(row["label"]) for row in rows}
        if labels != {True, False}:
            raise ValueError("KTO needs both desirable (label true) and undesirable (label false) examples.")
    return rows


# ------------------------------------------------------------------ analysis


def analyze_dataset(path: str | Path, *, tokenizer: Callable[[str], Any] | None = None,
                    max_seq_length: int = 1024, validation_ratio: float = 0.1, mode: str = "sft",
                    max_prompt_length: int = 512, dedupe: bool = True) -> DatasetReport:
    source = Path(path)
    raw, malformed = load_raw_rows(source)
    report = DatasetReport(source=str(source), sha256=file_sha256(source) if source.is_file() else None)
    if mode in PREFERENCE_MODES:
        report.mode = mode
        _analyze_preference(raw, report, mode=mode, tokenizer=tokenizer, max_seq_length=max_seq_length,
                            max_prompt_length=max_prompt_length, validation_ratio=validation_ratio,
                            dedupe=dedupe)
        if malformed:
            report.warnings.append(f"{malformed} malformed JSON line(s) could not be read")
        return report
    seen: set[str] = set()
    schema_counts: dict[str, int] = {}
    lengths: list[int] = []
    preview: list[dict[str, Any]] = []
    for index, raw_row in enumerate(raw):
        report.rows += 1
        normalized, error, schema = normalize_row(raw_row)
        schema_counts[schema] = schema_counts.get(schema, 0) + 1
        if error or normalized is None:
            report.invalid += 1
            if len(report.errors) < 8:
                report.errors.append(f"row {index + 1}: {error}")
            continue
        text = _row_text(normalized)
        key = _content_key(normalized)
        if dedupe and key in seen:
            report.duplicates += 1
            continue
        seen.add(key)
        if isinstance(normalized.get("messages"), list) and not any(
                message.get("role") == "assistant" and message.get("content") for message in normalized["messages"]):
            report.empty_responses += 1
            report.invalid += 1
            continue
        tokens = _token_count(text, tokenizer)
        lengths.append(tokens)
        if tokens > max_seq_length:
            report.very_long += 1
        report.valid += 1
        if len(preview) < 3:
            preview.append({"schema": schema, "tokens": tokens,
                            "preview": text[:240] + ("…" if len(text) > 240 else "")})
    if malformed:
        report.warnings.append(f"{malformed} malformed JSON line(s) were treated as plain text")
    report.schema = max(schema_counts, key=schema_counts.get) if schema_counts else "unknown"
    report.avg_tokens = sum(lengths) / len(lengths) if lengths else 0.0
    report.max_tokens = max(lengths) if lengths else 0
    report.preview = preview
    _split_counts(report, report.valid, validation_ratio)
    if report.valid == 0:
        report.errors.append("No usable rows after normalization.")
    if report.very_long:
        report.warnings.append(f"{report.very_long} sample(s) exceed {max_seq_length} tokens.")
    return report


def _sft_rows(raw: list[Any], *, tokenizer: Callable[[str], Any] | None, max_seq_length: int, dedupe: bool,
              trim_long: bool) -> tuple[list[dict[str, Any]], int]:
    rows: list[dict[str, Any]] = []
    seen: set[str] = set()
    invalid = 0
    for raw_row in raw:
        normalized, error, _schema = normalize_row(raw_row)
        if error or normalized is None:
            invalid += 1
            continue
        key = _content_key(normalized)
        if dedupe and key in seen:
            continue
        seen.add(key)
        if trim_long:
            text = _row_text(normalized)
            if _token_count(text, tokenizer) > max_seq_length:
                if isinstance(normalized.get("messages"), list):
                    trimmed: list[dict[str, str]] = []
                    for message in normalized["messages"]:
                        content = str(message.get("content") or "")
                        trimmed.append({**message, "content": content[: max(max_seq_length * 4, 200)]})
                    normalized = {**normalized, "messages": trimmed}
                else:
                    normalized = {**normalized, "text": str(normalized.get("text") or "")[: max_seq_length * 4]}
        rows.append(normalized)
    return rows, invalid


def prepare_dataset(path: str | Path, output_dir: str | Path, *, tokenizer: Callable[[str], Any] | None = None,
                    max_seq_length: int = 1024, validation_ratio: float = 0.1, dedupe: bool = True,
                    drop_invalid: bool = True, trim_long: bool = False, seed: int = 42, mode: str = "sft",
                    max_prompt_length: int = 512) -> PreparedDataset:
    source = Path(path)
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    raw, _malformed = load_raw_rows(source)
    invalid = 0
    if mode in PREFERENCE_MODES:
        rows = _preference_rows(raw, mode, dedupe=dedupe)  # TRL truncates prompts and completions itself
    else:
        # Invalid rows are always skipped (drop_invalid is kept for recipe compatibility).
        rows, invalid = _sft_rows(raw, tokenizer=tokenizer, max_seq_length=max_seq_length, dedupe=dedupe,
                                  trim_long=trim_long)
    if not rows:
        raise ValueError("The dataset has no valid rows after normalization.")
    rng = random.Random(seed)
    rng.shuffle(rows)
    validation_count = min(int(round(len(rows) * min(max(validation_ratio, 0.0), 0.5))), max(len(rows) - 1, 0))
    validation_rows = rows[:validation_count]
    train_rows = rows[validation_count:]

    def write(target: Path, items: Iterable[dict[str, Any]]) -> None:
        # Streamed to a temporary file, then renamed: a crash never leaves a torn split behind.
        with _atomic_text_writer(target) as handle:
            for item in items:
                handle.write(json.dumps(item, ensure_ascii=False) + "\n")

    train_path = output / "train.jsonl"
    validation_path = output / "validation.jsonl"
    write(train_path, train_rows)
    write(validation_path, validation_rows)
    report = analyze_dataset(source, tokenizer=tokenizer, max_seq_length=max_seq_length,
                             validation_ratio=validation_ratio, mode=mode, max_prompt_length=max_prompt_length,
                             dedupe=dedupe)
    report.train = len(train_rows)
    report.validation = len(validation_rows)
    report.invalid = max(report.invalid, invalid)
    report_path = output / "report.json"
    atomic.atomic_write_text(report_path, json.dumps(report.to_dict(), indent=2))
    return PreparedDataset(train_path, validation_path, report_path, report)


@contextlib.contextmanager
def _atomic_text_writer(target: Path) -> Iterator[TextIO]:
    """Stream text into ``target`` atomically (temp file in the same folder, fsync, rename)."""
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{target.name}.", suffix=atomic.TMP_SUFFIX, dir=target.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as handle:
            yield handle
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_name, target)
    except BaseException:
        Path(tmp_name).unlink(missing_ok=True)
        raise
    atomic.sync_directory(target.parent)


def from_feedback(records: Iterable[Mapping[str, Any]], *, min_rating: float = 4.0,
                  positive_only: bool = True) -> list[dict[str, Any]]:
    """Convert feedback records into SFT rows; never treats unverified synthetic text as human data."""
    output: list[dict[str, Any]] = []
    for record in records:
        rating = record.get("rating")
        feedback = str(record.get("feedback") or "").lower()
        if positive_only:
            if isinstance(rating, (int, float)) and rating < min_rating:
                continue
            if feedback and feedback not in ("good", "positive", "up", "thumbs_up"):
                continue
        prompt = record.get("prompt") or record.get("query") or record.get("instruction")
        response = record.get("response") or record.get("output") or record.get("correction")
        if not isinstance(prompt, str) or not isinstance(response, str) or not prompt.strip() or not response.strip():
            continue
        output.append({"messages": [{"role": "user", "content": prompt.strip()},
                                    {"role": "assistant", "content": response.strip()}],
                       "source": "feedback", "rating": rating, "feedback": feedback or None})
    return output