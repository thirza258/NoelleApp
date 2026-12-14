"""Multimodal Vision Extraction Lab (PRD §5.4).

Cloud and local vision models read the same images (invoices, receipts, forms) and return JSON
for a field schema. Their answers are compared field by field with ground-truth JSON:

* **exact**: numbers equal within a tolerance (``Rp 1.250.000`` = ``1250000``), text equal after
  case/whitespace/punctuation normalization;
* **fuzzy**: exact, or text similarity >= ``fuzzy_threshold`` (difflib ratio);
* **missing** fields absent/empty in the answer, **extra** fields not in the ground truth;
* **numeric fidelity**: exact matches among numeric ground-truth fields.

Nested objects are flattened to dotted keys (``vendor.name``) and lists of objects to indexed keys
(``items[0].amount``), so line items are scored individually.

Cases are a JSONL manifest (``{"id", "image", "ground_truth": {...}, "prompt"?}``) or a folder of
images with a ``<stem>.json`` ground truth next to each one.
"""

from __future__ import annotations

import difflib
import json
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Sequence

from noelle.app.i18n import tr
from noelle.evaluation import stats
from noelle.evaluation.labs.common import (
    LabCancelled,
    LabInputError,
    ModelTarget,
    ProgressFn,
    check_cancel,
    default_power_monitor,
    emit,
    ensure_consent,
    md_table,
    resolve_provider,
    timed_call,
)
from noelle.evaluation.scoring import extract_json_object, normalize_text, number_candidates, values_match
from noelle.providers.base import Modality, NodeRequest

IMAGE_SUFFIXES = (".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff")


@dataclass(frozen=True)
class FieldSpec:
    name: str
    kind: str = "text"  # text | number | date | list
    description: str = ""


def parse_schema(value: Any) -> list[FieldSpec]:
    """Field list from names, ``{name: kind}``, ``{name: {type, description}}`` or JSON Schema ``properties``."""
    if value is None:
        return []
    if isinstance(value, str):
        text = value.strip()
        if not text:
            return []
        if text.startswith("{") or text.startswith("["):
            return parse_schema(json.loads(text))
        return [FieldSpec(part.strip()) for part in text.replace("\n", ",").split(",") if part.strip()]
    if isinstance(value, dict) and isinstance(value.get("properties"), dict):
        value = value["properties"]
    if isinstance(value, dict):
        specs = []
        for name, spec in value.items():
            if isinstance(spec, dict):
                kind = str(spec.get("type") or spec.get("kind") or "text")
                specs.append(FieldSpec(str(name), _kind(kind), str(spec.get("description") or "")))
            else:
                specs.append(FieldSpec(str(name), _kind(str(spec or "text"))))
        return specs
    if isinstance(value, (list, tuple)):
        return [s if isinstance(s, FieldSpec) else FieldSpec(str(s)) for s in value]
    raise LabInputError(tr("vision_lab.schema_must_be_list_or_mapping",
                           "a field schema must be a list of names or a mapping"))


def _kind(kind: str) -> str:
    kind = kind.lower()
    if kind in ("number", "integer", "float", "numeric", "amount", "currency"):
        return "number"
    if kind in ("array", "list"):
        return "list"
    if kind == "date":
        return "date"
    return "text"


def schema_from_truth(truth: dict[str, Any]) -> list[FieldSpec]:
    specs = []
    for key, value in truth.items():
        kind = "number" if isinstance(value, (int, float)) and not isinstance(value, bool) else (
            "list" if isinstance(value, list) else "text")
        specs.append(FieldSpec(str(key), kind))
    return specs


def build_prompt(schema: Sequence[FieldSpec], instructions: str = "") -> str:
    lines = ["Extract the following fields from the image and reply with one JSON object only, using exactly "
             "these keys. Use numbers (no currency symbols or thousands separators) for numeric fields, "
             "YYYY-MM-DD for dates, and null when a field is not visible.", ""]
    for spec in schema:
        detail = f" — {spec.description}" if spec.description else ""
        lines.append(f"- {spec.name} ({spec.kind}){detail}")
    if instructions:
        lines += ["", instructions.strip()]
    return "\n".join(lines)


def flatten(value: Any, prefix: str = "") -> dict[str, Any]:
    if isinstance(value, dict):
        flat: dict[str, Any] = {}
        for key, item in value.items():
            flat.update(flatten(item, f"{prefix}.{key}" if prefix else str(key)))
        return flat
    if isinstance(value, list) and any(isinstance(item, dict) for item in value):
        flat = {}
        for index, item in enumerate(value):
            flat.update(flatten(item, f"{prefix}[{index}]"))
        return flat
    return {prefix: value} if prefix else {}


def _empty(value: Any) -> bool:
    return value is None or (isinstance(value, str) and not value.strip()) or value == []


def _similarity(a: Any, b: Any) -> float:
    return difflib.SequenceMatcher(None, normalize_text(a), normalize_text(b)).ratio()


@dataclass
class FieldComparison:
    fields: list[dict[str, Any]]
    exact: int
    fuzzy: int
    missing: int
    extra: int
    total: int
    numeric_total: int
    numeric_exact: int
    parsed: bool

    def to_dict(self) -> dict[str, Any]:
        return dict(self.__dict__)


def compare_fields(predicted: dict[str, Any] | None, truth: dict[str, Any], *, fuzzy_threshold: float = 0.85,
                   tolerance: float = 0.01) -> FieldComparison:
    expected = flatten(truth)
    actual = flatten(predicted or {})
    rows = []
    exact = fuzzy = missing = numeric_total = numeric_exact = 0
    for key, want in expected.items():
        got = actual.get(key)
        # Any single-number ground truth is numeric, including currency-formatted values
        # ("Rp 1.250.000"): every documented locale reading may match the prediction.
        candidates = [] if isinstance(want, bool) else number_candidates(want)
        numeric = bool(candidates)
        if _empty(got):
            missing += 1
            is_exact = is_fuzzy = False
            similarity = 0.0
        else:
            is_exact = (any(values_match(got, candidate, tolerance) for candidate in candidates)
                        if numeric else values_match(got, want, tolerance))
            similarity = 1.0 if is_exact else (0.0 if numeric else _similarity(got, want))
            is_fuzzy = is_exact or (not numeric and similarity >= fuzzy_threshold)
        if numeric:
            numeric_total += 1
            numeric_exact += int(is_exact)
        exact += int(is_exact)
        fuzzy += int(is_fuzzy)
        rows.append({"field": key, "expected": want, "actual": got, "exact": is_exact, "fuzzy": is_fuzzy,
                     "missing": _empty(got), "similarity": round(similarity, 4), "numeric": numeric})
    extra = sorted(k for k in actual if k not in expected and not _empty(actual[k]))
    for key in extra:
        rows.append({"field": key, "expected": None, "actual": actual[key], "exact": False, "fuzzy": False,
                     "missing": False, "similarity": 0.0, "numeric": False, "extra": True})
    return FieldComparison(rows, exact, fuzzy, missing, len(extra), len(expected), numeric_total, numeric_exact,
                           predicted is not None)


@dataclass
class VisionCase:
    case_id: str
    image_path: str
    ground_truth: dict[str, Any]
    prompt: str | None = None


@dataclass
class VisionCaseResult:
    model: str
    provider_id: str
    model_id: str
    case_id: str
    comparison: FieldComparison | None = None
    output: str = ""
    latency_ms: float = 0.0
    cost_usd: float = 0.0
    cost_known: bool = True
    energy_wh: float = 0.0
    power_source: str = ""
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        data = {k: v for k, v in self.__dict__.items() if k != "comparison"}
        data["comparison"] = self.comparison.to_dict() if self.comparison else None
        return data


@dataclass
class VisionLabReport:
    targets: list[dict[str, str]]
    schema: list[dict[str, str]]
    cases: list[VisionCaseResult]
    fuzzy_threshold: float = 0.85
    cancelled: bool = False
    created_at: float = field(default_factory=time.time)

    def rows(self) -> list[dict[str, Any]]:
        from noelle.runtime.power import combine_sources

        rows = []
        for target in self.targets:
            group = [c for c in self.cases if c.model == target["label"]]
            if not group:
                continue
            # failed cases carry an all-missing comparison, so every model is scored on the same fields
            compared = [c.comparison for c in group if c.comparison is not None]
            total = sum(c.total for c in compared)
            exact = sum(c.exact for c in compared)
            fuzzy = sum(c.fuzzy for c in compared)
            numeric_total = sum(c.numeric_total for c in compared)
            good = [c for c in group if c.error is None]
            rows.append({
                "model": target["label"], "cases": len(group), "errors": len(group) - len(good),
                "field_accuracy": (exact / total) if total else None,
                "fuzzy_accuracy": (fuzzy / total) if total else None,
                "numeric_fidelity": (sum(c.numeric_exact for c in compared) / numeric_total) if numeric_total else None,
                "missing": sum(c.missing for c in compared), "extra": sum(c.extra for c in compared),
                "json_rate": (sum(1 for c in compared if c.parsed) / len(group)) if group else None,
                "latency_ms_p50": stats.percentile([c.latency_ms for c in good], 50),
                "latency_ms_p95": stats.percentile([c.latency_ms for c in good], 95),
                "cost_usd": sum(c.cost_usd for c in group), "cost_known": all(c.cost_known for c in group),
                "energy_wh": sum(c.energy_wh for c in group),
                "power_source": combine_sources(c.power_source for c in group),
            })
        return rows

    def to_dict(self) -> dict[str, Any]:
        return {"lab": "vision_extraction", "created_at": self.created_at, "targets": self.targets,
                "schema": self.schema, "fuzzy_threshold": self.fuzzy_threshold, "cancelled": self.cancelled,
                "summary": self.rows(), "cases": [c.to_dict() for c in self.cases]}

    def to_markdown(self) -> str:
        lines = ["# Vision Extraction Lab", "",
                 f"{len({c.case_id for c in self.cases})} image(s) · {len(self.schema)} schema field(s) · "
                 f"fuzzy threshold {self.fuzzy_threshold:g}" + (" · **cancelled**" if self.cancelled else ""), ""]
        table = []
        for row in self.rows():
            energy = f"{row['energy_wh']:.6f} Wh ({row['power_source']})" if row["power_source"] else "—"
            table.append([row["model"], stats.fmt_pct(row["field_accuracy"]), stats.fmt_pct(row["fuzzy_accuracy"]),
                          stats.fmt_pct(row["numeric_fidelity"]), row["missing"], row["extra"],
                          stats.fmt_pct(row["json_rate"]), stats.fmt_ms(row["latency_ms_p50"]),
                          stats.fmt_cost(row["cost_usd"], row["cost_known"]), energy, row["errors"]])
        lines.append(md_table(["Model", "Field accuracy", "Fuzzy accuracy", "Numeric fidelity", "Missing", "Extra",
                               "Valid JSON", "Latency p50", "Cost", "Energy", "Errors"], table))
        return "\n".join(lines) + "\n"


class VisionExtractionLab:
    def __init__(self, schema: Any = None, *, fuzzy_threshold: float = 0.85, tolerance: float = 0.01,
                 instructions: str = "", provider_lookup: Callable[[str], Any] | None = None,
                 power_monitor: Any | None = None) -> None:
        self.schema = parse_schema(schema)
        self.fuzzy_threshold = float(fuzzy_threshold)
        self.tolerance = float(tolerance)
        self.instructions = instructions
        self.cases: list[VisionCase] = []
        self._lookup = provider_lookup
        self._monitor = power_monitor
        self._monitor_resolved = power_monitor is not None

    def add_case(self, case_id: str, image_path: str, ground_truth: dict[str, Any], prompt: str | None = None) -> None:
        if not isinstance(ground_truth, dict):
            raise LabInputError(tr("vision_lab.ground_truth_must_be_object", "case {case}: the ground truth must "
                                   "be a JSON object", case=case_id))
        self.cases.append(VisionCase(str(case_id), str(image_path), dict(ground_truth), prompt))

    def load_cases(self, path: str | Path) -> int:
        source = Path(path).expanduser()
        before = len(self.cases)
        if source.is_dir():
            for image in sorted(p for p in source.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES):
                truth_file = image.with_suffix(".json")
                if not truth_file.is_file():
                    continue
                try:
                    truth = json.loads(truth_file.read_text(encoding="utf-8"))
                except (OSError, ValueError) as exc:
                    raise LabInputError(f"{truth_file.name}: {exc}") from exc
                self.add_case(image.stem, str(image), truth)
        else:
            try:
                lines = source.read_text(encoding="utf-8-sig").splitlines()
            except OSError as exc:
                raise LabInputError(tr("labs_engine_common.cannot_read", "cannot read {path}: {error}", path=source,
                                       error=exc)) from exc
            for number, line in enumerate(lines, start=1):
                if not line.strip() or line.lstrip().startswith("#"):
                    continue
                try:
                    record = json.loads(line)
                except ValueError as exc:
                    raise LabInputError(tr("labs_engine_common.line_invalid_json", "{file} line {line}: invalid JSON "
                                           "({error})", file=source.name, line=number, error=exc.msg)) from exc
                image = record.get("image_path") or record.get("image")
                truth = record.get("ground_truth") or record.get("expected") or record.get("fields")
                if not image or not isinstance(truth, dict):
                    raise LabInputError(tr("vision_lab.line_needs_image_and_truth", "{file} line {line}: needs "
                                           "'image' and a 'ground_truth' object", file=source.name, line=number))
                image_path = Path(str(image)).expanduser()
                if not image_path.is_absolute():
                    image_path = source.parent / image_path
                if not image_path.is_file():
                    raise LabInputError(tr("vision_lab.line_image_not_found", "{file} line {line}: {name} not found",
                                           file=source.name, line=number, name=image_path.name))
                self.add_case(str(record.get("id") or image_path.stem), str(image_path), truth, record.get("prompt"))
        if len(self.cases) == before:
            raise LabInputError(tr("vision_lab.no_cases_found", "no vision cases found in {path}", path=source))
        return len(self.cases) - before

    def _power_monitor(self) -> Any | None:
        if not self._monitor_resolved:
            self._monitor = default_power_monitor()
            self._monitor_resolved = True
        return self._monitor

    def prompt_for(self, case: VisionCase) -> str:
        if case.prompt:
            return case.prompt
        return build_prompt(self.schema or schema_from_truth(case.ground_truth), self.instructions)

    def run(self, targets: Sequence[ModelTarget], *, progress: ProgressFn | None = None,
            cancel: threading.Event | None = None, allow_cloud: bool = False) -> VisionLabReport:
        if not self.cases:
            raise LabInputError(tr("vision_lab.add_images_first", "add images with ground truth first (load_cases "
                                   "or add_case)"))
        if not targets:
            raise LabInputError(tr("vision_lab.choose_a_model", "choose at least one vision model"))
        providers = [resolve_provider(t.provider_id, self._lookup) for t in targets]
        for provider in providers:
            ensure_consent(provider, allow_cloud)
        schema = self.schema or schema_from_truth(self.cases[0].ground_truth)
        report = VisionLabReport(targets=[t.to_dict() for t in targets],
                                 schema=[{"name": s.name, "kind": s.kind} for s in schema], cases=[],
                                 fuzzy_threshold=self.fuzzy_threshold)
        total = len(targets) * len(self.cases)
        done = 0
        monitor = self._power_monitor()
        try:
            for target, provider in zip(targets, providers):
                for case in self.cases:
                    check_cancel(cancel)
                    result = VisionCaseResult(model=target.name, provider_id=target.provider_id,
                                              model_id=target.model_id, case_id=case.case_id)
                    request = NodeRequest(modality=Modality.VISION, prompt=self.prompt_for(case),
                                          image_path=case.image_path, model=target.model_id, temperature=0.0,
                                          extra={"case_id": case.case_id})
                    t0 = time.perf_counter()
                    try:
                        response, energy = timed_call(provider, request, monitor)
                    except Exception as exc:  # noqa: BLE001 - one broken call fails the case, not the lab
                        response, energy = None, None
                        result.error = f"{type(exc).__name__}: {exc}"
                    wall_ms = (time.perf_counter() - t0) * 1000.0
                    predicted = None
                    if response is not None:
                        telemetry = response.telemetry
                        result.latency_ms = float(telemetry.latency_ms) if telemetry.latency_ms > 0 else wall_ms
                        result.cost_usd = float(telemetry.cost_usd or 0.0)
                        result.cost_known = getattr(telemetry, "cost_known", True) is not False
                        if response.is_error:
                            result.error = response.error_message or "vision request failed"
                        else:
                            result.output = str(response.output or "")
                            predicted = extract_json_object(result.output)
                    result.comparison = compare_fields(predicted, case.ground_truth,
                                                       fuzzy_threshold=self.fuzzy_threshold, tolerance=self.tolerance)
                    if energy is not None:
                        result.energy_wh, result.power_source = energy.energy_wh, energy.source
                    report.cases.append(result)
                    done += 1
                    emit(progress, stage="extract", done=done, total=total, model=target.name, case=case.case_id)
        except LabCancelled:
            report.cancelled = True
        return report
