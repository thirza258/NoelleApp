"""Batch workflow replay: run one workflow manifest over every row of a dataset.

* **Cloud nodes** are throttled with a token bucket per provider (requests per minute) and retried
  with exponential backoff when the provider answers 429 / "rate limit".
* **Local nodes** never run concurrently in this process (VRAM safety), whatever ``max_workers``.
* Every case lands in SQLite (:mod:`noelle.workflow.store`) as soon as it finishes, so a crash or a
  cancel keeps the finished part; JSON and Markdown summaries report pass rate (when rows carry an
  ``expected`` answer), latency p50/p95, cost, tokens and local energy.

Only the public runner API is used: ``WorkflowRunner().execute(graph, initial_inputs=...,
consent_given=...)`` (plus ``consent_callback=`` when the caller supplies a per-node consent hook and
the runner accepts it; an "allow_run"/"deny" answer is remembered for the whole batch). Each case runs on its own copy of the graph, whose node ``execute`` methods
are wrapped for throttling, retries, the local lock and energy sampling, so the caller's graph and
the global provider registry are never modified.

Dataset rows (JSON Lines, one object per line)::

    {"id": "case-1",
     "input": "...",                  # or text / prompt / question / query: value of the first input node
     "inputs": {"in_2": "..."},       # explicit values per input node id
     "audio_path": "a.wav",           # read into the input node (audio) and STT nodes; relative to the dataset
     "image_path": "invoice.png",     # same for images and vision nodes
     "documents": ["...", "..."],     # passages for every RAG node
     "parameters": {"llm_1": {"temperature": 0}},
     "output_node": "llm_1",          # which node's output is scored (default: last sink node)
     "expected": "42", "scoring": "numeric"}   # see noelle.evaluation.scoring
"""

from __future__ import annotations

import copy
import hashlib
import inspect
import json
import logging
import re
import threading
import time
import uuid
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterable, Iterator

from noelle.evaluation import scoring, stats
from noelle.workflow.graph import PrivacyMode, WorkflowGraph
from noelle.workflow.runner import PrivacyViolationError, WorkflowRunner

log = logging.getLogger("noelle.workflow.batch")

DEFAULT_RATE_LIMIT_RPM = 60.0
_PRIMARY_INPUT_KEYS = ("input", "text", "prompt", "question", "query")
_OUTPUT_KEYS = ("text", "transcript", "analysis", "context", "output", "embedding", "embeddings", "audio")
_RATE_LIMIT = re.compile(r"\b429\b|too many requests|rate.?limit|RATE_LIMITED|quota exceeded|overloaded",
                         re.IGNORECASE)
_RETRY_AFTER = re.compile(r"retry[- _]after\D{0,4}(\d+(?:\.\d+)?)", re.IGNORECASE)

# One local node at a time in this process, across concurrent cases and concurrent batch runs.
_LOCAL_EXECUTION_LOCK = threading.Lock()


# ============================================================================
# errors
# ============================================================================


class BatchError(RuntimeError):
    """A batch run cannot start or had to stop (bad manifest/dataset, consent, privacy)."""


class ManifestError(BatchError):
    pass


class BatchDatasetError(BatchError):
    pass


class ConsentRequiredError(BatchError, PermissionError):
    """Cloud nodes present but the user did not consent to sending data to them."""


class BatchCancelled(Exception):
    """Raised inside a node wrapper when the run was cancelled while waiting."""


# ============================================================================
# manifests and datasets
# ============================================================================


_NODE_TYPE_ALIASES = {"input_text": "input", "input_audio": "input", "input_image": "input", "text_input": "input",
                      "audio_input": "input", "image_input": "input"}


def normalize_manifest(data: Any) -> tuple[dict[str, Any], dict[str, Any]]:
    """Accept the workflow JSON written by the app and the PRD's YAML manifest shape.

    Returns ``(graph_dict, extras)``; ``extras`` may carry ``dataset`` (a path from the manifest).
    PRD shape: ``workflow: {name, privacy_mode}``, nodes with ``type``/``provider``/``model`` and no
    edges (the nodes are then chained in order).
    """
    if not isinstance(data, dict):
        raise ManifestError("a workflow manifest must be a mapping")
    extras: dict[str, Any] = {}
    graph = dict(data)
    header = graph.pop("workflow", None)
    if isinstance(header, dict):
        for key in ("id", "name", "description", "privacy_mode"):
            if key in header and key not in graph:
                graph[key] = header[key]
    dataset = graph.pop("dataset", None)
    if isinstance(dataset, dict):
        dataset = dataset.get("path")
    if dataset:
        extras["dataset"] = str(dataset)
    graph.pop("providers", None)
    nodes = []
    for raw in graph.get("nodes") or []:
        if not isinstance(raw, dict) or "id" not in raw:
            raise ManifestError("missing a required field: 'id'")
        node = dict(raw)
        if "node_type" not in node and "type" in node:
            node["node_type"] = node.pop("type")
        node["node_type"] = _NODE_TYPE_ALIASES.get(str(node.get("node_type", "base")), node.get("node_type", "base"))
        if "provider_id" not in node and "provider" in node:
            node["provider_id"] = node.pop("provider")
        if "model_id" not in node and "model" in node:
            node["model_id"] = node.pop("model")
        node.setdefault("parameters", {})
        nodes.append(node)
    graph["nodes"] = nodes
    if "edges" not in graph and len(nodes) > 1:
        graph["edges"] = _chain_edges(nodes)
    return graph, extras


def _chain_edges(nodes: list[dict[str, Any]]) -> list[dict[str, str]]:
    from noelle.workflow.nodes import NODE_REGISTRY, BaseNode

    def ports(node: dict[str, Any]) -> tuple[list[str], list[str]]:
        cls = NODE_REGISTRY.get(str(node.get("node_type")), BaseNode)
        instance = cls(id=str(node["id"]), title=str(node["id"]))
        return instance.input_ports(), instance.output_ports()

    edges = []
    for source, target in zip(nodes, nodes[1:]):
        _src_in, src_out = ports(source)
        tgt_in, _tgt_out = ports(target)
        common = [p for p in src_out if p in tgt_in]
        from_port = common[0] if common else (src_out[0] if src_out else "output")
        to_port = common[0] if common else (tgt_in[0] if tgt_in else "input")
        edges.append({"from_node": str(source["id"]), "from_port": from_port,
                      "to_node": str(target["id"]), "to_port": to_port})
    return edges


def parse_manifest(text: str) -> tuple[WorkflowGraph, dict[str, Any]]:
    try:
        data = json.loads(text)
    except ValueError:
        try:
            import yaml

            data = yaml.safe_load(text)
        except Exception as exc:  # noqa: BLE001 - yaml.YAMLError and friends
            raise ManifestError(f"the manifest is neither JSON nor YAML: {exc}") from exc
    graph_dict, extras = normalize_manifest(data)
    try:
        graph = WorkflowGraph.from_dict(graph_dict)
    except (KeyError, TypeError, ValueError) as exc:
        raise ManifestError(f"invalid workflow manifest: {exc}") from exc
    return graph, extras


def load_manifest(path: str | Path) -> tuple[WorkflowGraph, dict[str, Any]]:
    """Graph plus extras (``dataset`` resolved against the manifest's folder)."""
    file = Path(path).expanduser()
    try:
        text = file.read_text(encoding="utf-8")
    except OSError as exc:
        raise ManifestError(f"cannot read manifest {file}: {exc}") from exc
    graph, extras = parse_manifest(text)
    if extras.get("dataset"):
        dataset = Path(extras["dataset"]).expanduser()
        extras["dataset"] = str(dataset if dataset.is_absolute() else (file.parent / dataset))
    return graph, extras


def load_dataset(path: str | Path) -> list[dict[str, Any]]:
    """Rows from a JSON Lines file (``#`` comments and blank lines skipped) or a JSON list."""
    file = Path(path).expanduser()
    try:
        text = file.read_text(encoding="utf-8")
    except OSError as exc:
        raise BatchDatasetError(f"cannot read dataset {file}: {exc}") from exc
    if file.suffix.lower() == ".json":
        try:
            data = json.loads(text)
        except ValueError as exc:
            raise BatchDatasetError(f"{file.name}: invalid JSON: {exc}") from exc
        rows = data.get("cases") if isinstance(data, dict) else data
        if not isinstance(rows, list) or not all(isinstance(r, dict) for r in rows):
            raise BatchDatasetError(f"{file.name}: expected a list of objects")
        return [dict(r) for r in rows]
    rows = []
    for number, line in enumerate(text.splitlines(), start=1):
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        try:
            row = json.loads(stripped)
        except ValueError as exc:
            raise BatchDatasetError(f"{file.name} line {number}: invalid JSON ({exc.msg})") from exc
        if not isinstance(row, dict):
            raise BatchDatasetError(f"{file.name} line {number}: each line must be a JSON object")
        rows.append(row)
    return rows


def file_sha256(path: str | Path) -> str | None:
    try:
        digest = hashlib.sha256()
        with Path(path).open("rb") as handle:
            for chunk in iter(lambda: handle.read(1 << 20), b""):
                digest.update(chunk)
        return digest.hexdigest()
    except OSError:
        return None


def local_only_violations(graph: WorkflowGraph) -> list[Any]:
    """Cloud nodes flagged Local-only (the runner refuses to dispatch them).

    Uses :attr:`BaseNode.local_only` so the batch CLI interprets the flag exactly like the
    runner and the canvas: ``"no"``/``"off"``/``"0"``/``"false"`` are false, not truthy strings.
    """
    return [n for n in graph.nodes.values() if getattr(n, "is_cloud", False) and getattr(n, "local_only", False)]


def privacy_problem(graph: WorkflowGraph) -> str | None:
    """Why ``graph`` may not run at all under its privacy settings (consent aside)."""
    if graph.privacy_mode == PrivacyMode.LOCAL_ONLY and graph.has_cloud_nodes():
        cloud = ", ".join(f"'{n.id}' ({n.provider_id})" for n in graph.get_cloud_nodes())
        return f"Zero Egress Violation: Privacy mode is Local-Only, but the workflow has cloud nodes: {cloud}"
    flagged = local_only_violations(graph)
    if flagged:
        names = ", ".join(f"'{n.id}' ({n.provider_id})" for n in flagged)
        return f"Nodes marked local-only target cloud providers: {names}"
    return None


CONSENT_DENIED = "CONSENT_DENIED"


# ============================================================================
# rate limiting and retries
# ============================================================================


class TokenBucket:
    """Requests-per-minute limiter. ``reserve`` books a slot (thread-safe) and returns the wait."""

    def __init__(self, rate_per_minute: float, *, burst: int = 1, clock: Callable[[], float] = time.monotonic) -> None:
        if rate_per_minute <= 0:
            raise ValueError("rate_per_minute must be positive")
        self.rate_per_minute = float(rate_per_minute)
        self._per_second = self.rate_per_minute / 60.0
        self.capacity = float(max(1, int(burst)))
        self._clock = clock
        self._tokens = self.capacity
        self._last = clock()
        self._lock = threading.Lock()

    def reserve(self) -> float:
        with self._lock:
            now = self._clock()
            self._tokens = min(self.capacity, self._tokens + max(0.0, now - self._last) * self._per_second)
            self._last = now
            self._tokens -= 1.0
            return 0.0 if self._tokens >= 0 else -self._tokens / self._per_second


class RateLimiter:
    """One :class:`TokenBucket` per cloud provider id."""

    def __init__(self, limits: dict[str, float] | None = None, default_rpm: float | None = DEFAULT_RATE_LIMIT_RPM,
                 *, burst: int = 1, clock: Callable[[], float] = time.monotonic) -> None:
        self.limits = {str(k): float(v) for k, v in (limits or {}).items()}
        self.default_rpm = default_rpm
        self.burst = burst
        self._clock = clock
        self._buckets: dict[str, TokenBucket | None] = {}
        self._lock = threading.Lock()

    def rpm_for(self, provider_id: str) -> float | None:
        rpm = self.limits.get(provider_id, self.default_rpm)
        return float(rpm) if rpm and rpm > 0 else None

    def bucket(self, provider_id: str) -> TokenBucket | None:
        with self._lock:
            if provider_id not in self._buckets:
                rpm = self.rpm_for(provider_id)
                self._buckets[provider_id] = (TokenBucket(rpm, burst=self.burst, clock=self._clock)
                                              if rpm else None)
            return self._buckets[provider_id]

    def acquire(self, provider_id: str, sleep: Callable[[float], Any]) -> float:
        bucket = self.bucket(provider_id)
        if bucket is None:
            return 0.0
        delay = bucket.reserve()
        if delay > 0:
            sleep(delay)
        return delay


@dataclass
class RetryPolicy:
    max_attempts: int = 5
    base_delay_s: float = 2.0
    multiplier: float = 2.0
    max_delay_s: float = 60.0

    def delay(self, attempt: int, error: Any = None) -> float:
        """Wait before retry number ``attempt`` (1-based); honours a "Retry-After: N" hint."""
        delay = min(self.max_delay_s, self.base_delay_s * (self.multiplier ** max(0, attempt - 1)))
        hint = retry_after_seconds(error)
        if hint is not None:
            delay = min(self.max_delay_s, max(delay, hint))
        return max(0.0, delay)


def is_rate_limit_error(error: Any) -> bool:
    """429 / "Too Many Requests" / rate-limit / RATE_LIMITED, from an exception or a message."""
    if error is None:
        return False
    if getattr(error, "code", None) == "RATE_LIMITED":
        return True
    response = getattr(error, "response", None)
    if getattr(response, "status_code", None) == 429:
        return True
    return bool(_RATE_LIMIT.search(str(error)))


def retry_after_seconds(error: Any) -> float | None:
    match = _RETRY_AFTER.search(str(error or ""))
    return float(match.group(1)) if match else None


# ============================================================================
# options and results
# ============================================================================


@dataclass
class BatchOptions:
    consent: bool = False
    rate_limits: dict[str, float] = field(default_factory=dict)  # provider id -> requests per minute
    default_rate_limit: float | None = DEFAULT_RATE_LIMIT_RPM      # other cloud providers; None/0 = unlimited
    burst: int = 1
    retry: RetryPolicy = field(default_factory=RetryPolicy)
    max_workers: int = 1
    output_node: str | None = None
    measure_energy: bool = True
    limit: int | None = None
    electricity_kwh_usd: float = 0.15
    projected_monthly_queries: int = 100_000
    # Optional per-node hook ``(node, preview) -> "allow_once" | "allow_run" | "deny"``; implies consent to the
    # run itself. "allow_run" and "deny" are remembered per node for the whole batch.
    consent_callback: Callable[[Any, Any], Any] | None = None

    @classmethod
    def from_settings(cls, settings: Any | None = None, **overrides: Any) -> BatchOptions:
        """Defaults from ``workflow.batch.*`` and ``cost.electricity_kwh_usd``; keyword overrides win."""
        get = getattr(settings, "get", None) or (lambda _key, default=None: default)

        def number(key: str, default: float) -> float:
            try:
                value = get(key, default)
                return float(default if value is None else value)
            except (TypeError, ValueError):
                return float(default)

        limits = get("workflow.batch.provider_rate_limits", {}) or {}
        options = cls(
            rate_limits={str(k): float(v) for k, v in limits.items()} if isinstance(limits, dict) else {},
            default_rate_limit=number("workflow.batch.rate_limit_rpm", DEFAULT_RATE_LIMIT_RPM) or None,
            burst=int(number("workflow.batch.burst", 1)),
            retry=RetryPolicy(max_attempts=int(number("workflow.batch.max_attempts", 5)),
                              base_delay_s=number("workflow.batch.backoff_base_s", 2.0),
                              max_delay_s=number("workflow.batch.backoff_max_s", 60.0)),
            max_workers=max(1, int(number("workflow.batch.max_workers", 1))),
            measure_energy=bool(get("power.enabled", True)),
            electricity_kwh_usd=number("cost.electricity_kwh_usd", 0.15),
            projected_monthly_queries=int(number("cost.projected_monthly_queries", 100_000)),
        )
        for key, value in overrides.items():
            if value is not None:
                setattr(options, key, value)
        return options

    def to_dict(self) -> dict[str, Any]:
        return {"consent": self.consent, "rate_limits": dict(self.rate_limits),
                "default_rate_limit": self.default_rate_limit, "burst": self.burst,
                "retry": {"max_attempts": self.retry.max_attempts, "base_delay_s": self.retry.base_delay_s,
                          "multiplier": self.retry.multiplier, "max_delay_s": self.retry.max_delay_s},
                "max_workers": self.max_workers, "output_node": self.output_node,
                "measure_energy": self.measure_energy, "limit": self.limit,
                "electricity_kwh_usd": self.electricity_kwh_usd,
                "per_node_consent": self.consent_callback is not None}


@dataclass
class CaseResult:
    index: int
    case_id: str
    status: str  # ok | error | cancelled
    output_text: str = ""
    passed: bool | None = None
    score: float | None = None
    score_detail: str = ""
    expected: Any = None
    latency_ms: float = 0.0  # workflow time without rate-limit waits
    wait_ms: float = 0.0
    cost_usd: float = 0.0
    cost_known: bool = True  # False: a provider could not price a call, cost_usd is a lower bound
    input_tokens: int = 0
    output_tokens: int = 0
    energy_wh: float = 0.0
    energy_source: str = ""
    attempts: int = 1
    retries: int = 0
    error: str | None = None
    error_code: str | None = None
    nodes: list[dict[str, Any]] = field(default_factory=list)
    result: dict[str, Any] | None = None
    input: dict[str, Any] | None = None
    started_at: float = 0.0
    finished_at: float = 0.0

    def to_dict(self, *, include_result: bool = False) -> dict[str, Any]:
        data = {"index": self.index, "case_id": self.case_id, "status": self.status, "passed": self.passed,
                "score": self.score, "score_detail": self.score_detail, "expected": self.expected,
                "output_text": self.output_text, "latency_ms": round(self.latency_ms, 2),
                "wait_ms": round(self.wait_ms, 2), "cost_usd": round(self.cost_usd, 6),
                "cost_known": self.cost_known,
                "input_tokens": self.input_tokens, "output_tokens": self.output_tokens,
                "energy_wh": round(self.energy_wh, 6), "energy_source": self.energy_source,
                "attempts": self.attempts, "retries": self.retries, "error": self.error,
                "error_code": self.error_code, "nodes": self.nodes}
        if include_result:
            data["result"] = self.result
        return data


@dataclass
class BatchReport:
    run_id: str
    status: str  # finished | cancelled | failed
    summary: dict[str, Any]
    cases: list[CaseResult]
    db_path: str | None = None

    @property
    def metrics(self) -> dict[str, Any]:
        return self.summary.get("metrics", {})

    def to_dict(self, *, include_results: bool = False) -> dict[str, Any]:
        return {"run_id": self.run_id, "status": self.status, "db_path": self.db_path, "summary": self.summary,
                "cases": [c.to_dict(include_result=include_results) for c in self.cases]}

    def to_json(self, *, include_results: bool = False) -> str:
        return json.dumps(self.to_dict(include_results=include_results), indent=2, ensure_ascii=False, default=str)

    def to_markdown(self, *, max_failures: int = 20) -> str:
        return summary_markdown(self.summary, self.cases, max_failures=max_failures)


# ============================================================================
# the runner
# ============================================================================


class BatchRunner:
    """Run ``graph`` once per dataset row. Use :meth:`run`; cancel through the ``cancel`` event."""

    def __init__(self, graph: WorkflowGraph, rows: Iterable[dict[str, Any]], options: BatchOptions | None = None, *,
                 store: Any | None = None, runner_factory: Callable[[], Any] | None = None,
                 power_monitor: Any | None = None, clock: Callable[[], float] = time.monotonic,
                 sleep: Callable[[float], Any] | None = None, progress: Callable[[dict[str, Any]], Any] | None = None,
                 cancel: threading.Event | None = None, dataset_path: str | Path | None = None) -> None:
        self.graph = graph
        self.rows = list(rows)
        self.options = options or BatchOptions()
        if self.options.limit:
            self.rows = self.rows[: int(self.options.limit)]
        self.store = store
        self.runner_factory = runner_factory or WorkflowRunner
        self.cancel = cancel or threading.Event()
        self._sleep_fn = sleep
        self.clock = clock
        self.progress = progress
        self.dataset_path = Path(dataset_path).expanduser() if dataset_path else None
        self.limiter = RateLimiter(self.options.rate_limits, self.options.default_rate_limit,
                                   burst=self.options.burst, clock=clock)
        if power_monitor is None and self.options.measure_energy:
            from noelle.runtime.power import default_monitor

            power_monitor = default_monitor()
        self.power_monitor = power_monitor
        self.run_id = uuid.uuid4().hex
        self._wrapping_works = True
        self._consent_lock = threading.Lock()
        self._consent_memory: dict[str, Any] = {}
        self._order: list[str] = []
        self._results: list[CaseResult] = []

    # ------------------------------------------------------------ helpers
    def _sleep(self, seconds: float) -> None:
        if seconds <= 0:
            return
        if self._sleep_fn is not None:
            self._sleep_fn(seconds)
        else:
            self.cancel.wait(seconds)

    def _check(self) -> None:
        if self.cancel.is_set():
            raise BatchCancelled("batch run cancelled")

    @contextmanager
    def _local_slot(self) -> Iterator[None]:
        """The process-wide local-node lock, waited for in short steps so a cancel is noticed."""
        while not _LOCAL_EXECUTION_LOCK.acquire(timeout=0.25):
            self._check()
        try:
            yield
        finally:
            _LOCAL_EXECUTION_LOCK.release()

    @staticmethod
    def _is_local(node: Any) -> bool:
        return not getattr(node, "is_cloud", True)

    @property
    def _consent_given(self) -> bool:
        return bool(self.options.consent or self.options.consent_callback is not None)

    def _remembering_consent(self, node: Any, preview: Any) -> Any:
        """Ask the caller's hook once per node for the whole batch when it answers allow_run or deny.

        A remembered ``allow_run`` is replayed as ``allow_once``: it approves *this node* in later
        cases, but a fresh case must still review its other cloud nodes instead of inheriting a
        run-wide approval that was never shown for their payloads.
        """
        from noelle.workflow.consent import ConsentDecision

        key = str(getattr(node, "id", node))
        with self._consent_lock:  # one prompt at a time, even with parallel cases
            if key in self._consent_memory:
                remembered = self._consent_memory[key]
                return (ConsentDecision.ALLOW_ONCE
                        if str(getattr(remembered, "value", remembered)) == "allow_run" else remembered)
            answer = self.options.consent_callback(node, preview)  # type: ignore[misc]
            if str(getattr(answer, "value", answer)) in ("allow_run", "deny"):
                self._consent_memory[key] = answer
            return answer

    def _call_runner(self, runner: Any, graph: WorkflowGraph, initial: dict[str, Any]) -> Any:
        kwargs: dict[str, Any] = {"initial_inputs": initial, "consent_given": self._consent_given}
        if self.options.consent_callback is not None:
            if not _accepts_keyword(runner.execute, "consent_callback"):
                raise BatchError("this workflow runner does not support per-node consent prompts")
            kwargs["consent_callback"] = self._remembering_consent
        return runner.execute(graph, **kwargs)

    def _validate(self) -> None:
        try:
            self._order = self.graph.topological_sort()
        except ValueError as exc:
            raise ManifestError(str(exc)) from exc
        if not self.graph.nodes:
            raise ManifestError("the workflow has no nodes")
        problem = privacy_problem(self.graph)
        if problem:
            raise PrivacyViolationError(problem)
        if self.graph.has_cloud_nodes() and not self._consent_given:
            cloud = ", ".join(f"'{n.id}' ({n.provider_id})" for n in self.graph.get_cloud_nodes())
            raise ConsentRequiredError(
                f"The workflow sends data to cloud providers ({cloud}); consent is required for a batch run.")
        if self.options.consent_callback is not None and not _accepts_keyword(
                getattr(self.runner_factory(), "execute", None), "consent_callback"):
            raise BatchError("this workflow runner does not support per-node consent prompts")
        if not self.rows:
            raise BatchDatasetError("the dataset has no rows")

    # ---------------------------------------------------------------- run
    def run(self) -> BatchReport:
        self._validate()
        started = time.time()
        t0 = time.perf_counter()
        total = len(self.rows)
        log.info("batch run %s: workflow '%s', %d case(s), %d worker(s), cloud=%s, consent=%s", self.run_id,
                 self.graph.id, total, self.options.max_workers, self.graph.has_cloud_nodes(), self.options.consent)
        if self.store is not None:
            self.store.create_run(
                self.run_id, workflow_id=self.graph.id, workflow_name=self.graph.name, manifest=self.graph.to_dict(),
                dataset_path=str(self.dataset_path) if self.dataset_path else None,
                dataset_sha256=file_sha256(self.dataset_path) if self.dataset_path else None,
                privacy_mode=self.graph.privacy_mode.value, consent=self.options.consent, total_cases=total,
                options=self.options.to_dict(), started_at=started)
        status = "finished"
        error: str | None = None
        try:
            if self.options.max_workers <= 1:
                for index, row in enumerate(self.rows):
                    if self.cancel.is_set():
                        break
                    self._record(self._run_case(index, row), total)
            else:
                self._run_parallel(total)
            if self.cancel.is_set() and len(self._results) < total:
                status = "cancelled"
            elif any(c.status == "cancelled" for c in self._results):
                status = "cancelled"
        except KeyboardInterrupt:
            self.cancel.set()
            status, error = "cancelled", "interrupted"
            self._finish(status, started, t0, error)
            raise
        except BaseException as exc:
            self.cancel.set()
            status, error = "failed", str(exc)
            self._finish(status, started, t0, error)
            raise
        report = self._finish(status, started, t0, error)
        log.info("batch run %s %s: %d/%d case(s), %d error(s)", self.run_id, status, len(self._results), total,
                 report.summary.get("errors", 0))
        return report

    def _run_parallel(self, total: int) -> None:
        rows = list(enumerate(self.rows))
        # The first case runs alone: it proves the node wrappers are active before anything runs in parallel.
        first_index, first_row = rows[0]
        self._record(self._run_case(first_index, first_row), total)
        remaining = iter(rows[1:])
        pending: set[Any] = set()
        workers = max(1, int(self.options.max_workers))
        with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="noelle-batch") as pool:
            def submit_next() -> bool:
                if self.cancel.is_set():
                    return False
                try:
                    index, row = next(remaining)
                except StopIteration:
                    return False
                pending.add(pool.submit(self._run_case, index, row))
                return True

            for _ in range(workers * 2):
                if not submit_next():
                    break
            try:
                while pending:
                    done, _ = wait(pending, return_when=FIRST_COMPLETED)
                    for future in done:
                        pending.discard(future)
                        self._record(future.result(), total)
                        submit_next()
            except BaseException:
                self.cancel.set()
                for future in pending:
                    future.cancel()
                raise

    def _record(self, case: CaseResult, total: int) -> None:
        self._results.append(case)
        if self.store is not None:
            self.store.record_case(self.run_id, {
                "index": case.index, "case_id": case.case_id, "status": case.status, "passed": case.passed,
                "score": case.score, "input": case.input, "expected": case.expected, "output_text": case.output_text,
                "result": case.result, "latency_ms": case.latency_ms, "cost_usd": case.cost_usd,
                "cost_known": case.cost_known,
                "input_tokens": case.input_tokens, "output_tokens": case.output_tokens, "energy_wh": case.energy_wh,
                "energy_source": case.energy_source, "attempts": case.attempts, "error": case.error,
                "error_code": case.error_code,
                "started_at": case.started_at, "finished_at": case.finished_at}, case.nodes)
        if self.progress is not None:
            try:
                self.progress({"done": len(self._results), "total": total, "case_id": case.case_id,
                               "status": case.status, "passed": case.passed, "latency_ms": case.latency_ms})
            except Exception:  # noqa: BLE001 - a broken progress sink must not stop the run
                log.debug("progress callback failed", exc_info=True)

    def _finish(self, status: str, started: float, t0: float, error: str | None) -> BatchReport:
        cases = sorted(self._results, key=lambda c: c.index)
        summary = summarize(cases, graph=self.graph, total=len(self.rows), status=status, options=self.options,
                            run_id=self.run_id, started_at=started, duration_s=time.perf_counter() - t0,
                            dataset_path=str(self.dataset_path) if self.dataset_path else None)
        if error:
            summary["error"] = error
        db_path = None
        if self.store is not None:
            try:
                self.store.finish_run(self.run_id, status, summary, error)
                db_path = str(self.store.path)
            except Exception as exc:  # noqa: BLE001 - keep the in-memory report even if the disk failed
                log.error("could not finish batch run %s in the database: %s", self.run_id, exc)
        return BatchReport(self.run_id, status, summary, cases, db_path)

    # ------------------------------------------------------------- a case
    def _prepare(self, row: dict[str, Any]) -> tuple[WorkflowGraph, dict[str, Any]]:
        base = self.dataset_path.parent if self.dataset_path is not None else None
        return prepare_case(self.graph, row, base_dir=base, order=self._order)

    def _run_case(self, index: int, row: dict[str, Any]) -> CaseResult:
        case_id = str(row.get("id") or f"case-{index + 1:04d}")
        started = time.time()
        record_input = {k: v for k, v in row.items() if k not in ("expected", "scoring")}
        case = CaseResult(index=index, case_id=case_id, status="ok", expected=row.get("expected"),
                          input=record_input, started_at=started)
        extras: dict[str, dict[str, Any]] = {}
        try:
            if self.cancel.is_set():
                raise BatchCancelled("batch run cancelled")
            graph, initial = self._prepare(row)
            wrapped = self._wrapping_works and self._wrap_nodes(graph, extras)
            result, attempts = self._execute(graph, initial, wrapped, extras)
            case.attempts = attempts
            if wrapped and result.is_success:
                self._verify_wrapping(graph, result, extras)
            self._fill(case, graph, result, row, extras)
        except BatchCancelled:
            case.status = "cancelled"
            case.error = "cancelled"
        except BatchDatasetError as exc:
            case.status = "error"
            case.error = str(exc)
        except BatchError:
            raise
        except PrivacyViolationError as exc:  # the runner's pre-flight: stop the whole run, not one case
            raise BatchError(str(exc)) from exc
        except PermissionError as exc:
            raise ConsentRequiredError(str(exc)) from exc
        except Exception as exc:  # noqa: BLE001 - one broken case must not stop the batch
            log.warning("batch case %s failed: %s", case_id, type(exc).__name__)
            case.status = "error"
            case.error = f"{type(exc).__name__}: {exc}"
        if case.status == "error" and self.cancel.is_set():
            case.status = "cancelled"
        if case.status == "error" and case.expected is not None and case.passed is None:
            case.passed, case.score, case.score_detail = False, 0.0, "the workflow failed"
        case.finished_at = time.time()
        return case

    def _execute(self, graph: WorkflowGraph, initial: dict[str, Any], wrapped: bool,
                 extras: dict[str, dict[str, Any]]) -> tuple[Any, int]:
        attempts = 0
        has_local = any(self._is_local(n) and n.node_type != "input" for n in graph.nodes.values())
        while True:
            attempts += 1
            runner = self.runner_factory()
            if wrapped:
                result = self._call_runner(runner, graph, initial)
            else:
                # Fallback when node wrapping is unavailable: throttle and serialize the whole case.
                waited = 0.0
                with self._local_slot() if has_local else nullcontext():
                    for node in graph.nodes.values():
                        if not self._is_local(node):
                            waited += self.limiter.acquire(node.provider_id, self._sleep)
                    self._check()
                    meter = self.power_monitor.start() if (has_local and self.power_monitor) else None
                    try:
                        result = self._call_runner(runner, graph, initial)
                    finally:
                        sample = meter.stop() if meter is not None else None
                extras.setdefault("__case__", {"outside_wait_ms": 0.0, "retries": 0})["outside_wait_ms"] += waited * 1000.0
                if sample is not None:
                    _attribute_energy(graph, result, sample)
            if result.is_success or wrapped or self.cancel.is_set():
                return result, attempts
            if not is_rate_limit_error(result.error_message) or attempts >= self.options.retry.max_attempts:
                return result, attempts
            delay = self.options.retry.delay(attempts, result.error_message)
            bookkeeping = extras.setdefault("__case__", {"outside_wait_ms": 0.0, "retries": 0})
            bookkeeping["retries"] += 1
            bookkeeping["outside_wait_ms"] += delay * 1000.0
            log.warning("case rate limited (attempt %d); retrying in %.1f s", attempts, delay)
            self._sleep(delay)

    def _wrap_nodes(self, graph: WorkflowGraph, extras: dict[str, dict[str, Any]]) -> bool:
        for node in graph.nodes.values():
            if node.node_type == "input":
                continue
            try:
                node.execute = self._wrapper(node, node.execute, extras)  # type: ignore[method-assign]
            except (AttributeError, TypeError):
                log.warning("cannot wrap workflow nodes; falling back to whole-case throttling")
                return False
        return True

    def _wrapper(self, node: Any, original: Callable[..., Any], extras: dict[str, dict[str, Any]]) -> Callable[..., Any]:
        local = self._is_local(node)

        def execute(inputs: Any, ctx: Any, *args: Any, **kwargs: Any) -> Any:
            info = extras.setdefault(node.id, {"retries": 0, "wait_ms": 0.0, "samples": []})
            attempt = 0
            while True:
                attempt += 1
                self._check()
                if local:
                    with self._local_slot():
                        self._check()
                        meter = self.power_monitor.start() if self.power_monitor is not None else None
                        try:
                            return original(inputs, ctx, *args, **kwargs)
                        finally:
                            if meter is not None:
                                sample = meter.stop()
                                info["samples"].append(sample)
                                _apply_sample(ctx, node.id, sample)
                waited = self.limiter.acquire(node.provider_id, self._sleep)
                info["wait_ms"] += waited * 1000.0
                self._check()
                try:
                    return original(inputs, ctx, *args, **kwargs)
                except Exception as exc:
                    if not is_rate_limit_error(exc) or attempt >= self.options.retry.max_attempts:
                        raise
                    delay = self.options.retry.delay(attempt, exc)
                    info["retries"] += 1
                    info["wait_ms"] += delay * 1000.0
                    log.warning("rate limited by provider '%s' (attempt %d of %d); retrying in %.1f s",
                                node.provider_id, attempt, self.options.retry.max_attempts, delay)
                    self._sleep(delay)

        return execute

    def _verify_wrapping(self, graph: WorkflowGraph, result: Any, extras: dict[str, dict[str, Any]]) -> None:
        telemetry = getattr(result, "telemetry", {}) or {}
        bypassed = [nid for nid in telemetry if nid in graph.nodes and graph.nodes[nid].node_type != "input"
                    and nid not in extras]
        if bypassed and self._wrapping_works:
            self._wrapping_works = False
            log.warning("workflow runner bypassed node wrappers (%s); using whole-case throttling", ", ".join(bypassed))

    def _fill(self, case: CaseResult, graph: WorkflowGraph, result: Any, row: dict[str, Any],
              extras: dict[str, dict[str, Any]]) -> None:
        data = result.to_dict()
        case.result = data
        telemetry = getattr(result, "telemetry", {}) or {}
        # Waits inside node wrappers are part of the runner's wall time; whole-case waits happen before it.
        inside_wait = sum(float(info.get("wait_ms", 0.0)) for key, info in extras.items() if key != "__case__")
        consent_wait = float(getattr(result, "consent_wait_ms", 0.0) or 0.0)
        case.wait_ms = (inside_wait + float(extras.get("__case__", {}).get("outside_wait_ms", 0.0))
                        + consent_wait)
        case.retries = sum(int(info.get("retries", 0)) for info in extras.values())
        case.latency_ms = max(0.0, float(result.total_latency_ms) - inside_wait)
        for node_id, record in telemetry.items():
            node = graph.nodes.get(node_id)
            case.cost_usd += float(record.cost_usd)
            known = getattr(record, "cost_known", True) is not False
            case.cost_known = case.cost_known and known
            case.input_tokens += int(record.input_tokens)
            case.output_tokens += int(record.output_tokens)
            case.energy_wh += float(getattr(record, "energy_wh", 0.0) or 0.0)
            case.nodes.append({
                "node_id": node_id, "node_type": getattr(node, "node_type", ""),
                "provider_id": getattr(node, "provider_id", ""), "model_id": getattr(node, "model_id", ""),
                "is_cloud": bool(getattr(node, "is_cloud", False)), "latency_ms": float(record.latency_ms),
                "cost_usd": float(record.cost_usd), "cost_known": known, "input_tokens": int(record.input_tokens),
                "output_tokens": int(record.output_tokens), "energy_wh": float(getattr(record, "energy_wh", 0.0) or 0.0),
                "power_w": float(getattr(record, "power_w", 0.0) or 0.0),
                "power_source": str(getattr(record, "power_source", "") or ""),
                "retries": int(extras.get(node_id, {}).get("retries", 0)), "telemetry": record.to_dict()})
        from noelle.runtime.power import combine_sources

        case.energy_source = combine_sources(n["power_source"] for n in case.nodes)
        case.error_code = getattr(result, "error_code", None)
        if not result.is_success:
            case.status = "error"
            case.error = result.error_message or "workflow failed"
            if case.error_code == CONSENT_DENIED:
                case.error = f"cloud dispatch denied by the user: {case.error}"
            if self.cancel.is_set() or "batch run cancelled" in (case.error or ""):
                case.status = "cancelled"
            return
        output_node = row.get("output_node") or self.options.output_node or _default_output_node(graph, self._order)
        value = (result.node_outputs.get(output_node) or {}) if output_node else {}
        output = next((value[k] for k in _OUTPUT_KEYS if k in value), None)
        case.output_text = _as_text(output)
        if row.get("expected") is not None:
            try:
                score = scoring.score_output(output, row.get("expected"), row.get("scoring"))
            except ValueError as exc:
                score = scoring.ScoreResult(False, 0.0, str(row.get("scoring")), f"invalid scoring rule: {exc}")
            case.passed, case.score, case.score_detail = score.passed, score.score, score.detail


def prepare_case(graph: WorkflowGraph, row: dict[str, Any], *, base_dir: str | Path | None = None,
                 order: list[str] | None = None) -> tuple[WorkflowGraph, dict[str, Any]]:
    """A copy of ``graph`` carrying one dataset row, plus the ``initial_inputs`` for the runner.

    The runner seeds ``initial_inputs`` and then executes every node, so an InputNode would replace a
    seeded value with its own ``parameters["value"]``. The row is therefore written into the copy's
    input-node parameters as well (see the module docstring for the row fields).
    """
    case_graph = _clone(graph)
    sequence = [nid for nid in (order or case_graph.topological_sort()) if nid in case_graph.nodes]
    inputs = [case_graph.nodes[nid] for nid in sequence if case_graph.nodes[nid].node_type == "input"]
    initial: dict[str, Any] = {}
    explicit = row.get("inputs") if isinstance(row.get("inputs"), dict) else {}
    for key, value in explicit.items():
        node = case_graph.nodes.get(key)
        if node is not None and node.node_type == "input":
            node.parameters["value"] = value
        initial[key] = value
    primary = next((row[k] for k in _PRIMARY_INPUT_KEYS if k in row and row[k] is not None), None)
    if primary is not None:
        if inputs and inputs[0].id not in explicit:
            inputs[0].parameters["value"] = primary
            initial[inputs[0].id] = primary
        elif not inputs:
            initial.setdefault("in_1", primary)  # the legacy CLI's default input id
    for key, node_types, param, input_param in (("audio_path", ("stt",), "audio_path", "audio_bytes"),
                                                ("image_path", ("vision",), "image_path", "image_bytes")):
        if not row.get(key):
            continue
        resolved = Path(str(row[key])).expanduser()
        if not resolved.is_absolute() and base_dir is not None:
            resolved = Path(base_dir) / resolved
        if inputs:
            try:
                inputs[0].parameters[input_param] = resolved.read_bytes()
            except OSError as exc:
                raise BatchDatasetError(f"cannot read {key} '{row[key]}': {exc}") from exc
        for node in case_graph.nodes.values():
            if node.node_type in node_types:
                node.parameters[param] = str(resolved)
    if isinstance(row.get("documents"), list):
        for node in case_graph.nodes.values():
            if node.node_type == "rag":
                node.parameters["documents"] = list(row["documents"])
    overrides = row.get("parameters")
    if isinstance(overrides, dict):
        from noelle.workflow.nodes import without_reserved_parameters

        for node_id, params in overrides.items():
            node = case_graph.nodes.get(node_id)
            if node is not None and isinstance(params, dict):
                # A dataset row may supply ordinary node settings, never consent/privacy state.
                node.parameters.update(without_reserved_parameters(params))
    return case_graph, initial


def _accepts_keyword(func: Any, name: str) -> bool:
    try:
        parameters = inspect.signature(func).parameters.values()
    except (TypeError, ValueError):
        return False
    return any(p.name == name or p.kind is inspect.Parameter.VAR_KEYWORD for p in parameters)


def _clone(graph: WorkflowGraph) -> WorkflowGraph:
    try:
        return copy.deepcopy(graph)
    except Exception:  # noqa: BLE001 - fall back to a serialization round trip
        return WorkflowGraph.from_dict(copy.deepcopy(graph.to_dict()))


def _apply_sample(ctx: Any, node_id: str, sample: Any) -> None:
    records = getattr(ctx, "telemetry_records", None)
    record = records.get(node_id) if isinstance(records, dict) else None
    if record is not None:
        sample.apply_to(record)


def _attribute_energy(graph: WorkflowGraph, result: Any, sample: Any) -> None:
    """Whole-case energy (fallback mode) split over the local nodes by their latency."""
    telemetry = getattr(result, "telemetry", {}) or {}
    local = [(nid, rec) for nid, rec in telemetry.items()
             if nid in graph.nodes and not graph.nodes[nid].is_cloud]
    total = sum(float(rec.latency_ms) for _nid, rec in local)
    for _nid, rec in local:
        share = (float(rec.latency_ms) / total) if total > 0 else 1.0 / len(local)
        rec.energy_wh = sample.energy_wh * share
        rec.power_w = sample.power_w
        rec.power_source = sample.source


def _default_output_node(graph: WorkflowGraph, order: list[str]) -> str | None:
    sources = {e.from_node for e in graph.edges}
    sinks = [nid for nid in order if nid in graph.nodes and nid not in sources and graph.nodes[nid].node_type != "input"]
    if sinks:
        return sinks[-1]
    candidates = [nid for nid in order if graph.nodes[nid].node_type != "input"]
    return candidates[-1] if candidates else (order[-1] if order else None)


def _as_text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, (bytes, bytearray)):
        return f"<binary {len(value)} bytes>"
    if isinstance(value, str):
        return value
    try:
        return json.dumps(value, ensure_ascii=False, default=str)[:2000]
    except (TypeError, ValueError):
        return str(value)[:2000]


# ============================================================================
# summaries
# ============================================================================


def summarize(cases: list[CaseResult], *, graph: WorkflowGraph, total: int, status: str, options: BatchOptions,
              run_id: str = "", started_at: float | None = None, duration_s: float = 0.0,
              dataset_path: str | None = None) -> dict[str, Any]:
    from noelle.runtime.power import combine_sources

    ok = [c for c in cases if c.status == "ok"]
    errors = [c for c in cases if c.status == "error"]
    scored = [c for c in cases if c.passed is not None and c.status != "cancelled"]
    passed = sum(1 for c in scored if c.passed)
    pass_rate = (passed / len(scored)) if scored else None
    latency = stats.latency_stats([c.latency_ms for c in ok])
    energy = sum(c.energy_wh for c in cases)
    energy_source = combine_sources(c.energy_source for c in cases)
    cost = sum(c.cost_usd for c in cases)
    cost_known = all(c.cost_known for c in cases)
    tokens_in = sum(c.input_tokens for c in cases)
    tokens_out = sum(c.output_tokens for c in cases)
    electricity = energy / 1000.0 * options.electricity_kwh_usd
    nodes: dict[str, dict[str, Any]] = {}
    for case in cases:
        for node in case.nodes:
            entry = nodes.setdefault(node["node_id"], {
                "provider_id": node.get("provider_id"), "model_id": node.get("model_id"),
                "node_type": node.get("node_type"), "is_cloud": node.get("is_cloud"), "calls": 0, "latencies": [],
                "cost_usd": 0.0, "cost_known": True, "tokens": 0, "energy_wh": 0.0, "retries": 0, "sources": []})
            entry["calls"] += 1
            entry["latencies"].append(float(node.get("latency_ms") or 0.0))
            entry["cost_usd"] += float(node.get("cost_usd") or 0.0)
            entry["cost_known"] = entry["cost_known"] and node.get("cost_known", True) is not False
            entry["tokens"] += int(node.get("input_tokens") or 0) + int(node.get("output_tokens") or 0)
            entry["energy_wh"] += float(node.get("energy_wh") or 0.0)
            entry["retries"] += int(node.get("retries") or 0)
            entry["sources"].append(node.get("power_source") or "")
    per_node = {}
    for node_id, entry in nodes.items():
        latencies = entry.pop("latencies")
        sources = entry.pop("sources")
        per_node[node_id] = {**entry, "latency_ms_p50": stats.percentile(latencies, 50),
                             "latency_ms_p95": stats.percentile(latencies, 95),
                             "energy_source": combine_sources(sources)}
    summary: dict[str, Any] = {
        "run_id": run_id,
        "workflow": {"id": graph.id, "name": graph.name, "privacy_mode": graph.privacy_mode.value,
                     "cloud_nodes": [n.id for n in graph.get_cloud_nodes()]},
        "dataset": dataset_path,
        "status": status,
        "started_at": (datetime.fromtimestamp(started_at, tz=timezone.utc).isoformat(timespec="seconds")
                       if started_at else None),
        "duration_s": round(duration_s, 3),
        "cases": total,
        "completed": len(cases),
        "succeeded": len(ok),
        "errors": len(errors),
        "cancelled_cases": sum(1 for c in cases if c.status == "cancelled"),
        "scored": len(scored),
        "passed": passed,
        "pass_rate": pass_rate,
        "latency_ms": latency,
        "total_cost_usd": cost,
        "cost_known": cost_known,
        "tokens": {"input": tokens_in, "output": tokens_out, "total": tokens_in + tokens_out},
        "energy_wh": energy,
        "energy_source": energy_source,
        "energy_wh_per_case": (energy / len(ok)) if ok else None,
        "electricity_cost_usd": electricity,
        "electricity_kwh_usd": options.electricity_kwh_usd,
        "retries": sum(c.retries for c in cases),
        "rate_limited_cases": sum(1 for c in cases if c.retries),
        "consent_denied": sum(1 for c in cases if c.error_code == CONSENT_DENIED),
        "per_node": per_node,
        "options": options.to_dict(),
    }
    projection = _projection(cases, ok, energy, energy_source, options)
    if projection:
        summary["projection"] = projection
    summary["metrics"] = {
        "pass_rate": pass_rate, "accuracy": pass_rate, "latency_ms_p50": latency["p50"],
        "latency_ms_p95": latency["p95"], "cost_usd": cost, "cost_known": cost_known, "energy_wh": energy,
        "errors": len(errors),
        "error_rate": (len(errors) / len(cases)) if cases else None, "tokens": tokens_in + tokens_out,
    }
    return summary


def _projection(cases: list[CaseResult], ok: list[CaseResult], energy: float, source: str,
                options: BatchOptions) -> dict[str, Any] | None:
    """Monthly electricity for the projected volume, from measured energy when there is some."""
    if not ok or energy <= 0 or source != "measured":
        return None  # estimated energy says nothing beyond the advisor's static workstation profile
    from noelle.services.cost_advisor import DecisionAdvisor, EnergyProfile, LocalHardwareParams

    params = LocalHardwareParams(electricity_kwh_cost=options.electricity_kwh_usd)
    profile = EnergyProfile(energy_wh=energy, executions=len(ok), source=source or "estimated")
    queries = max(1, int(options.projected_monthly_queries))
    avg_in = int(sum(c.input_tokens for c in ok) / len(ok))
    avg_out = int(sum(c.output_tokens for c in ok) / len(ok))
    assessment = DecisionAdvisor(params).evaluate(queries, max(1, avg_in), max(1, avg_out), energy=profile)
    return {"monthly_queries": queries, "electricity_monthly_usd": assessment.electricity_monthly_usd,
            "electricity_source": assessment.electricity_source, "wh_per_case": profile.wh_per_execution}


def summary_markdown(summary: dict[str, Any], cases: list[CaseResult] | None = None, *, max_failures: int = 20) -> str:
    workflow = summary.get("workflow") or {}
    latency = summary.get("latency_ms") or {}
    tokens = summary.get("tokens") or {}
    source = summary.get("energy_source") or ""
    energy_label = source if source else "not measured"
    lines = [
        f"# Batch replay: {workflow.get('name', 'workflow')}",
        "",
        "| | |",
        "| --- | --- |",
        f"| Run | `{summary.get('run_id', '')}` |",
        f"| Workflow | `{workflow.get('id', '')}` ({workflow.get('privacy_mode', '')}) |",
        f"| Dataset | {summary.get('dataset') or '—'} |",
        f"| Status | {summary.get('status')} |",
        f"| Started | {summary.get('started_at') or '—'} |",
        f"| Duration | {summary.get('duration_s', 0):.1f} s |",
        "",
        "## Results",
        "",
        "| Metric | Value |",
        "| --- | --- |",
        f"| Cases | {summary.get('completed', 0)} of {summary.get('cases', 0)} run "
        f"({summary.get('succeeded', 0)} ok, {summary.get('errors', 0)} errors) |",
        f"| Pass rate | {stats.fmt_pct(summary.get('pass_rate'))} "
        f"({summary.get('passed', 0)}/{summary.get('scored', 0)} scored) |",
        f"| Latency p50 | {stats.fmt_ms(latency.get('p50'))} |",
        f"| Latency p95 | {stats.fmt_ms(latency.get('p95'))} |",
        f"| Latency mean | {stats.fmt_ms(latency.get('mean'))} |",
        f"| Total cost | {stats.fmt_cost(summary.get('total_cost_usd'), summary.get('cost_known', True), total=True)} |",
        f"| Tokens | {tokens.get('total', 0):,} (in {tokens.get('input', 0):,} / out {tokens.get('output', 0):,}) |",
        f"| Energy | {summary.get('energy_wh', 0.0):.6f} Wh ({energy_label}) |",
        f"| Electricity | {stats.fmt_usd(summary.get('electricity_cost_usd'))} at "
        f"${summary.get('electricity_kwh_usd', 0):.2f}/kWh |",
        f"| Rate-limit retries | {summary.get('retries', 0)} |",
    ]
    if summary.get("consent_denied"):
        lines.append(f"| Cloud dispatch denied | {summary['consent_denied']} case(s) |")
    projection = summary.get("projection")
    if projection:
        lines.append(f"| Projected electricity | ${projection['electricity_monthly_usd']:,.2f}/month for "
                     f"{projection['monthly_queries']:,} cases ({projection['electricity_source']}) |")
    per_node = summary.get("per_node") or {}
    if per_node:
        lines += ["", "## Per node", "",
                  "| Node | Provider | Model | Calls | p50 | p95 | Cost | Energy |",
                  "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |"]
        for node_id, node in per_node.items():
            energy = node.get("energy_wh") or 0.0
            energy_text = f"{energy:.6f} Wh ({node.get('energy_source')})" if node.get("energy_source") else "—"
            lines.append(f"| {node_id} | {node.get('provider_id') or ''} | {node.get('model_id') or ''} | "
                         f"{node.get('calls', 0)} | {stats.fmt_ms(node.get('latency_ms_p50'))} | "
                         f"{stats.fmt_ms(node.get('latency_ms_p95'))} | "
                         f"{stats.fmt_cost(node.get('cost_usd'), node.get('cost_known', True))} | "
                         f"{energy_text} |")
    failures = [c for c in (cases or []) if c.status == "error" or c.passed is False]
    if failures:
        lines += ["", f"## Failures (first {min(len(failures), max_failures)} of {len(failures)})", ""]
        for case in failures[:max_failures]:
            reason = case.error or case.score_detail or "wrong answer"
            lines.append(f"- `{case.case_id}`: {reason[:200]}")
    if summary.get("error"):
        lines += ["", f"Run stopped: {summary['error']}"]
    return "\n".join(lines) + "\n"


# ============================================================================
# thresholds (noelle eval --workflow ... -t pass_rate>=0.9)
# ============================================================================

THRESHOLD_ALIASES = {
    "pass_rate": "pass_rate", "accuracy": "pass_rate", "acc": "pass_rate",
    "latency_ms": "latency_ms_p50", "latency_ms_p50": "latency_ms_p50", "latency_p50": "latency_ms_p50",
    "p50": "latency_ms_p50", "latency_ms_p95": "latency_ms_p95", "latency_p95": "latency_ms_p95", "p95": "latency_ms_p95",
    "cost": "cost_usd", "cost_usd": "cost_usd", "total_cost_usd": "cost_usd",
    "energy": "energy_wh", "energy_wh": "energy_wh", "errors": "errors", "error_rate": "error_rate",
    "tokens": "tokens",
}
_THRESHOLD = re.compile(r"^\s*([a-z_0-9]+)\s*(>=|<=|==|>|<)\s*(-?\d+(?:\.\d+)?)\s*$", re.IGNORECASE)


@dataclass(frozen=True)
class Threshold:
    metric: str
    op: str
    value: float

    def check(self, metrics: dict[str, Any]) -> tuple[bool, str]:
        actual = metrics.get(self.metric)
        if actual is None:
            return False, f"{self.metric} was not measured"
        if self.metric == "cost_usd" and metrics.get("cost_known") is False and self.op in ("<=", "<", "=="):
            return False, f"cost_usd is at least {actual:.4g} but some prices are unknown (needs {self.op} {self.value:g})"
        ok = {">=": actual >= self.value, "<=": actual <= self.value, ">": actual > self.value,
              "<": actual < self.value, "==": actual == self.value}[self.op]
        return ok, f"{self.metric} = {actual:.4g} (needs {self.op} {self.value:g})"


def parse_threshold(text: str) -> Threshold:
    match = _THRESHOLD.match(str(text))
    if not match:
        raise ValueError(f"invalid threshold {text!r}; use e.g. pass_rate>=0.8 or latency_ms_p95<=2000")
    name, op, value = match.groups()
    metric = THRESHOLD_ALIASES.get(name.lower())
    if metric is None:
        raise ValueError(f"unknown metric '{name}' (use: {', '.join(sorted(THRESHOLD_ALIASES))})")
    return Threshold(metric, op, float(value))


def check_thresholds(metrics: dict[str, Any], thresholds: Iterable[Threshold]) -> list[str]:
    return [message for ok, message in (t.check(metrics) for t in thresholds) if not ok]


def parse_rate_limits(values: Iterable[str] | None) -> tuple[dict[str, float], float | None]:
    """``["60", "openai=30"]`` -> ``({"openai": 30.0}, 60.0)``; the bare number is the default for clouds."""
    limits: dict[str, float] = {}
    default: float | None = None
    for raw in values or []:
        text = str(raw).strip()
        if not text:
            continue
        key, sep, value = text.partition("=")
        try:
            number = float(value if sep else key)
        except ValueError as exc:
            raise ValueError(f"invalid rate limit {text!r}; use N or provider=N requests per minute") from exc
        if number < 0:
            raise ValueError(f"invalid rate limit {text!r}: must not be negative")
        if sep:
            limits[key.strip()] = number
        else:
            default = number
    return limits, default
