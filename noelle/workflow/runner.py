"""Workflow execution runner for the Noelle Hybrid Lab.

Executes topologically ordered processing pipelines with boundary privacy enforcement,
sequential local GPU safety, and comprehensive telemetry aggregation.

Cloud egress is gated twice:

1. **Run level** -- a graph with cloud nodes only runs when the caller recorded the user's
   consent (``consent_given=True``) in Hybrid *and* Cloud-Only mode; Local-Only mode and nodes
   marked *Local only* never reach a cloud provider at all.
2. **Node level** (optional ``consent_callback``) -- right before each cloud node dispatches,
   the callback receives the node and a :class:`~noelle.workflow.consent.DispatchPreview` of the
   exact payload and answers ``allow_once``, ``allow_run`` or ``deny``. Nodes with a standing
   approval (``cloud_approved``) are not asked; ``allow_run`` stops asking for the rest of the run;
   ``deny`` (or a callback error, timeout or unknown answer) stops the run before that node sends.

``node_callback(node_id, status)`` reports progress with the statuses ``awaiting_consent``,
``running``, ``done``, ``error`` and ``denied``.

Before the first node runs, every provider-backed node is checked against the capability
matrix (:mod:`noelle.providers.discovery`); a provider or model that cannot serve the node's
modality stops the run with ``INCOMPATIBLE_PROVIDER`` and nothing is dispatched.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from typing import Any, Callable

from noelle.app.i18n import tr
from noelle.providers.base import TelemetryRecord
from noelle.workflow.consent import ConsentCallback, ConsentDecision, DispatchPreview, build_preview
from noelle.workflow.graph import PrivacyMode, WorkflowGraph
from noelle.workflow.nodes import BaseNode

log = logging.getLogger("noelle.workflow.runner")

# WorkflowResult.error_code values
ERROR_INVALID_GRAPH = "INVALID_GRAPH"
ERROR_NODE_FAILED = "NODE_FAILED"
ERROR_CONSENT_DENIED = "CONSENT_DENIED"
ERROR_LOCAL_ONLY_NODE = "LOCAL_ONLY_NODE"
ERROR_INCOMPATIBLE_PROVIDER = "INCOMPATIBLE_PROVIDER"


class PrivacyViolationError(RuntimeError):
    """Raised when an operation attempts external network egress in Local-Only mode."""
    pass


@dataclass
class WorkflowResult:
    """Consolidated result returned after executing a workflow graph."""
    workflow_id: str
    workflow_name: str
    is_success: bool
    total_latency_ms: float
    total_cost_usd: float
    total_tokens: int
    node_outputs: dict[str, dict[str, Any]] = field(default_factory=dict)
    telemetry: dict[str, TelemetryRecord] = field(default_factory=dict)
    error_message: str | None = None
    error_code: str | None = None
    #: Time spent waiting for the user to review a cloud payload; excluded from ``total_latency_ms``.
    consent_wait_ms: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "workflow_id": self.workflow_id,
            "workflow_name": self.workflow_name,
            "is_success": self.is_success,
            "total_latency_ms": round(self.total_latency_ms, 2),
            "consent_wait_ms": round(self.consent_wait_ms, 2),
            "total_cost_usd": round(self.total_cost_usd, 6),
            "total_tokens": self.total_tokens,
            "node_outputs": {
                k: {
                    pk: (pv if not isinstance(pv, bytes) else f"<binary {len(pv)} bytes>")
                    for pk, pv in v.items() if pk != "response"
                }
                for k, v in self.node_outputs.items()
            },
            "telemetry": {k: v.to_dict() for k, v in self.telemetry.items()},
            "error_message": self.error_message,
            "error_code": self.error_code,
        }


class WorkflowExecutionContext:
    """State and telemetry collector passed through node execution."""

    def __init__(self, privacy_mode: PrivacyMode = PrivacyMode.HYBRID) -> None:
        self.privacy_mode = privacy_mode
        self.node_outputs: dict[str, dict[str, Any]] = {}
        self.telemetry_records: dict[str, TelemetryRecord] = {}
        self.consent_wait_ms = 0.0

    def record_telemetry(self, node_id: str, record: TelemetryRecord) -> None:
        self.telemetry_records[node_id] = record

    @property
    def total_cost_usd(self) -> float:
        return sum(t.cost_usd for t in self.telemetry_records.values())

    @property
    def total_tokens(self) -> int:
        return sum(t.input_tokens + t.output_tokens for t in self.telemetry_records.values())


class WorkflowRunner:
    """Executes a WorkflowGraph with privacy checks and edge value routing."""

    def __init__(self, node_callback: Callable[[str, str], None] | None = None,
                 consent_callback: ConsentCallback | None = None) -> None:
        self.node_callback = node_callback
        self.consent_callback = consent_callback

    def execute(self, graph: WorkflowGraph, initial_inputs: dict[str, Any] | None = None,
                consent_given: bool = False, *,
                consent_callback: ConsentCallback | None = None) -> WorkflowResult:
        """Run workflow graph to completion.

        Consent defaults to **false**: a graph with cloud nodes fails closed (``PermissionError``)
        unless the caller (UI/CLI) explicitly recorded the user's consent for this run.
        ``consent_callback`` (or the one given to the constructor) additionally asks before each
        cloud node dispatches; see the module docstring.
        """
        start_time = time.perf_counter()
        ask = consent_callback if consent_callback is not None else self.consent_callback

        # 1. Privacy Governance Check
        # Error messages reach the user (run banner): they are in the UI language, the log stays English.
        if graph.privacy_mode == PrivacyMode.LOCAL_ONLY and graph.has_cloud_nodes():
            cloud_nodes = ", ".join(f"'{n.id}' ({n.provider_id})" for n in graph.get_cloud_nodes())
            log.error("Zero Egress Violation: Privacy mode is Local-Only, but workflow contains cloud nodes: %s",
                      cloud_nodes)
            raise PrivacyViolationError(tr(
                "runner.zero_egress_violation",
                "Zero Egress Violation: Privacy mode is Local-Only, but workflow contains cloud nodes: {nodes}",
                nodes=cloud_nodes))

        blocked = graph.local_only_violations()
        if blocked:
            names = ", ".join(f"'{n.id}' ({n.provider_id})" for n in blocked)
            log.error("Local-only nodes cannot be sent to a cloud provider: %s. "
                      "Switch them to a local provider or clear their Local only flag.", names)
            raise PrivacyViolationError(tr(
                "runner.local_only_nodes_to_cloud",
                "Local-only nodes cannot be sent to a cloud provider: {nodes}. Switch them to a local provider "
                "or clear their Local only flag.", nodes=names))

        if graph.has_cloud_nodes() and not consent_given:
            if graph.privacy_mode == PrivacyMode.CLOUD_ONLY:
                log.warning("Cloud-Only Privacy Mode requires explicit user consent before transmitting data "
                            "to cloud endpoints.")
                raise PermissionError(tr(
                    "runner.cloud_only_needs_consent",
                    "Cloud-Only Privacy Mode requires explicit user consent before transmitting data to cloud "
                    "endpoints."))
            log.warning("Hybrid Privacy Mode requires explicit user consent before transmitting data "
                        "to cloud endpoints.")
            raise PermissionError(tr(
                "runner.hybrid_needs_consent",
                "Hybrid Privacy Mode requires explicit user consent before transmitting data to cloud endpoints."))

        # 2. Validation & Ordering
        connection_issues = graph.connection_issues()
        if connection_issues:
            message = tr("runner.invalid_graph", "Invalid graph: {issues}", issues="; ".join(connection_issues))
            log.error("Invalid graph: %s", "; ".join(connection_issues))
            return WorkflowResult(
                workflow_id=graph.id,
                workflow_name=graph.name,
                is_success=False,
                total_latency_ms=0.0,
                total_cost_usd=0.0,
                total_tokens=0,
                error_message=message,
                error_code=ERROR_INVALID_GRAPH,
            )
        # A node whose provider/model cannot serve its modality is refused before anything is
        # dispatched (PRD §3). Only the cached/static capability matrix is read: no network.
        incompatible = graph.compatibility_issues()
        if incompatible:
            details = "; ".join(f"'{node.title}' ({node.id}): {result.reason}" for node, result in incompatible)
            message = tr("runner.run_refused_incompatible", "Run refused: incompatible provider. {details} Switch "
                         "these nodes to a compatible provider.", details=details)
            log.error("run refused: %d incompatible node(s)", len(incompatible))
            for node, _result in incompatible:
                self._notify(node.id, "error")
            return WorkflowResult(
                workflow_id=graph.id,
                workflow_name=graph.name,
                is_success=False,
                total_latency_ms=0.0,
                total_cost_usd=0.0,
                total_tokens=0,
                error_message=message,
                error_code=ERROR_INCOMPATIBLE_PROVIDER,
            )
        exec_order = graph.topological_sort()

        ctx = WorkflowExecutionContext(graph.privacy_mode)
        if initial_inputs:
            for k, v in initial_inputs.items():
                ctx.node_outputs[k] = {"output": v, "value": v}

        run_approved = False  # set by an "allow_run" answer

        # 3. Step-by-step Topological Execution
        for node_id in exec_order:
            node = graph.nodes[node_id]

            # Resolve input values from incoming edges
            resolved_inputs: dict[str, Any] = {}
            for edge in graph.edges:
                if edge.to_node == node_id:
                    src_outputs = ctx.node_outputs.get(edge.from_node, {})
                    if edge.from_port in src_outputs:
                        resolved_inputs[edge.to_port] = src_outputs[edge.from_port]
                    elif "output" in src_outputs:
                        resolved_inputs[edge.to_port] = src_outputs["output"]
            # A caller-supplied value for an input node (CLI --input, one dataset item) replaces the
            # value stored in the node's parameters for this run only.
            if initial_inputs and node_id in initial_inputs and getattr(node, "node_type", "") == "input":
                resolved_inputs["value"] = initial_inputs[node_id]

            try:
                if node.is_cloud:
                    if node.local_only:  # the graph changed after the pre-flight check
                        self._notify(node_id, "denied")
                        return self._failure(
                            graph, ctx, start_time,
                            tr("runner.local_only_node_stopped", "Run stopped: '{title}' is marked Local only and "
                               "cannot be sent to provider '{provider}'.", title=node.title,
                               provider=node.provider_id),
                            ERROR_LOCAL_ONLY_NODE)
                    if ask is not None and not run_approved and not node.cloud_approved:
                        preview = build_preview(node, resolved_inputs, node.build_request(resolved_inputs))
                        wait_started = time.perf_counter()
                        decision = self._ask_consent(ask, node, preview)
                        ctx.consent_wait_ms += (time.perf_counter() - wait_started) * 1000.0
                        if decision is ConsentDecision.DENY:
                            self._notify(node_id, "denied")
                            log.info("cloud dispatch denied: node=%s provider=%s", node_id, node.provider_id)
                            return self._failure(graph, ctx, start_time, _denied_message(preview),
                                                 ERROR_CONSENT_DENIED)
                        if decision is ConsentDecision.ALLOW_RUN:
                            run_approved = True
                        log.info("cloud dispatch allowed (%s): node=%s provider=%s",
                                 decision.value, node_id, node.provider_id)

                self._notify(node_id, "running")
                outputs = node.execute(resolved_inputs, ctx)
                ctx.node_outputs[node_id] = outputs
                self._notify(node_id, "done")
            except Exception as exc:
                log.exception("Node execution error at '%s': %s", node_id, exc)
                self._notify(node_id, "error")
                return self._failure(graph, ctx, start_time,
                                     tr("runner.node_failed", "Node '{node_id}' failed: {error}", node_id=node_id,
                                        error=exc),
                                     ERROR_NODE_FAILED)

        total_latency = max(0.0, (time.perf_counter() - start_time) * 1000.0 - ctx.consent_wait_ms)
        return WorkflowResult(
            workflow_id=graph.id,
            workflow_name=graph.name,
            is_success=True,
            total_latency_ms=total_latency,
            total_cost_usd=ctx.total_cost_usd,
            total_tokens=ctx.total_tokens,
            node_outputs=ctx.node_outputs,
            telemetry=ctx.telemetry_records,
            consent_wait_ms=ctx.consent_wait_ms,
        )

    # ------------------------------------------------------------ helpers
    def _notify(self, node_id: str, status: str) -> None:
        if self.node_callback is None:
            return
        try:
            self.node_callback(node_id, status)
        except Exception:  # noqa: BLE001 - a progress listener (e.g. a closed page) must not stop a run
            log.debug("node callback failed for %s (%s)", node_id, status, exc_info=True)

    def _ask_consent(self, ask: ConsentCallback, node: BaseNode, preview: DispatchPreview) -> ConsentDecision:
        self._notify(node.id, "awaiting_consent")
        log.info("awaiting cloud consent: node=%s provider=%s", node.id, node.provider_id)
        try:
            answer = ask(node, preview)
        except Exception:  # noqa: BLE001 - a broken consent prompt fails closed
            log.warning("consent callback failed for node=%s; treating as deny", node.id, exc_info=True)
            return ConsentDecision.DENY
        return ConsentDecision.coerce(answer)

    @staticmethod
    def _failure(graph: WorkflowGraph, ctx: WorkflowExecutionContext, start_time: float, message: str,
                 code: str) -> WorkflowResult:
        return WorkflowResult(
            workflow_id=graph.id,
            workflow_name=graph.name,
            is_success=False,
            total_latency_ms=max(0.0, (time.perf_counter() - start_time) * 1000.0 - ctx.consent_wait_ms),
            total_cost_usd=ctx.total_cost_usd,
            total_tokens=ctx.total_tokens,
            node_outputs=ctx.node_outputs,
            telemetry=ctx.telemetry_records,
            error_message=message,
            error_code=code,
            consent_wait_ms=ctx.consent_wait_ms,
        )


def _denied_message(preview: DispatchPreview) -> str:
    return tr("runner.dispatch_denied", "Run stopped: '{title}' was not allowed to send data to {provider} "
              "({destination}). Nothing from this step was sent.", title=preview.node_title,
              provider=preview.provider_name, destination=preview.destination_label())
