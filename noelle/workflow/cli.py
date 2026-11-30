"""Command-line interface for workflow execution, batch evaluation, and test synthesis."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from noelle.evaluation.generators.tts_generator import generate_tts_suite
from noelle.services.cost_advisor import DecisionAdvisor
from noelle.workflow.graph import PrivacyMode, WorkflowGraph
from noelle.workflow.runner import PrivacyViolationError, WorkflowRunner


def add_workflow_arguments(parser: argparse.ArgumentParser) -> None:
    """Register ``noelle workflow`` subcommands."""
    sub = parser.add_subparsers(dest="workflow_command", metavar="{run,test-gen,advisor}")

    # run command
    run_cmd = sub.add_parser("run", help="execute a workflow manifest against an input or dataset")
    run_cmd.add_argument("manifest", help="path to workflow JSON or YAML file")
    run_cmd.add_argument("--dataset", default=None, help="path to test dataset JSONL file (batch replay)")
    run_cmd.add_argument("--input", "-i", default=None, help="single inline input string")
    run_cmd.add_argument("--output", "-o", default=None, help="save results to JSON file")
    run_cmd.add_argument("--privacy-mode", choices=["local", "hybrid", "cloud"], default=None,
                         help="override privacy mode")
    run_cmd.add_argument("--allow-cloud", action="store_true",
                         help="consent to sending data to configured cloud providers in this run")
    run_cmd.add_argument("--rate-limit", action="append", default=[], metavar="N|PROVIDER=N",
                         help="batch: cloud requests per minute; a bare N applies to every cloud provider "
                              "(default from settings, 60), PROVIDER=N to one (repeatable)")
    run_cmd.add_argument("--db", action=argparse.BooleanOptionalAction, default=True,
                         help="batch: store the run in <NOELLE_HOME>/workflow_runs.db (default: on)")
    run_cmd.add_argument("--report-md", default=None, metavar="PATH", help="batch: write a Markdown summary")
    run_cmd.add_argument("--max-workers", type=int, default=None,
                         help="batch: cases run in parallel; local nodes still run one at a time (default 1)")
    run_cmd.add_argument("--limit", type=int, default=None, help="batch: only the first N dataset rows")
    run_cmd.add_argument("--output-node", default=None, help="batch: node whose output is scored (default: last)")

    # test-gen command
    tg_cmd = sub.add_parser("test-gen", help="generate adversarial test suites (TTS, STT, LLM, RAG)")
    tg_cmd.add_argument("--modality", choices=["tts", "stt", "llm", "rag"], default="tts")
    tg_cmd.add_argument("--category", action="append", default=None, help="category filter (repeatable)")
    tg_cmd.add_argument("--count", type=int, default=10, help="number of test cases to generate")
    tg_cmd.add_argument("--lang", default="id", help="language target (default: id)")
    tg_cmd.add_argument("--seed", type=int, default=0, help="random seed (llm, rag, stt); same seed, same cases")
    tg_cmd.add_argument("--inline-context", action="store_true",
                        help="rag: put the passages into the prompt (for workflows without a RAG node)")
    tg_cmd.add_argument("--output", "-o", default=None, help="save test cases to JSONL")

    # advisor command
    adv_cmd = sub.add_parser("advisor", help="calculate Cloud vs Local TCO and break-even point")
    adv_cmd.add_argument("--queries", type=int, default=500_000, help="projected monthly queries")
    adv_cmd.add_argument("--input-tokens", type=int, default=1200, help="avg input tokens per query")
    adv_cmd.add_argument("--output-tokens", type=int, default=350, help="avg output tokens per query")
    adv_cmd.add_argument("--model", default="gpt-4o", help="cloud model for comparison (default: gpt-4o)")


def main(args: argparse.Namespace) -> int:
    """Dispatch ``noelle workflow <subcommand>``."""
    cmd = getattr(args, "workflow_command", None)

    if cmd == "run":
        return _run_workflow_cli(args)
    elif cmd == "test-gen":
        return _run_test_gen_cli(args)
    elif cmd == "advisor":
        return _run_advisor_cli(args)

    print("Usage: noelle workflow {run,test-gen,advisor} [options]", file=sys.stderr)
    return 1


# ---------------------------------------------------------------------------
# local runtime for CLI runs
# ---------------------------------------------------------------------------


def install_cli_local_provider(graph: WorkflowGraph) -> tuple[Any, Any] | None:
    """CLI runs have no desktop runtime: give local nodes a worker spawned for this process.

    Only replaces an unconnected default :class:`LocalProvider`; a provider attached to a running
    runtime (or a test double) is left alone. Returns what :func:`restore_cli_local_provider` needs.
    """
    if not any(n.provider_id == "local" and n.node_type not in ("input", "rag") for n in graph.nodes.values()):
        return None
    from noelle.providers import registry
    from noelle.providers.local_provider import LocalProvider

    current = registry.get_provider("local")
    if (not isinstance(current, LocalProvider) or current.runtime_client is not None
            or getattr(current, "_endpoint", None)):
        return None
    owned = LocalProvider(auto_spawn=True)
    registry.register_provider(owned)
    return current, owned


def restore_cli_local_provider(installed: tuple[Any, Any] | None) -> None:
    if installed is None:
        return
    from noelle.providers import registry

    previous, owned = installed
    if previous is not None:
        registry.register_provider(previous)
    try:
        owned.close()
    except Exception:  # noqa: BLE001 - best effort when the process is exiting anyway
        pass


def _consent_problem(graph: WorkflowGraph, consent: bool) -> str | None:
    from noelle.workflow.batch import privacy_problem

    problem = privacy_problem(graph)  # Local-Only mode or local-only nodes pointed at a cloud provider
    if problem:
        return problem
    if not graph.has_cloud_nodes():
        return None
    cloud = ", ".join(f"'{n.id}' ({n.provider_id})" for n in graph.get_cloud_nodes())
    if not consent:
        return (f"This workflow sends data to cloud providers ({cloud}).\n"
                "Re-run with --allow-cloud to consent.")
    return None


CONSENT_DENIED_MESSAGE = "Cloud dispatch was denied, so nothing was sent to the cloud node(s)."


# ---------------------------------------------------------------------------
# run
# ---------------------------------------------------------------------------


def _run_workflow_cli(args: argparse.Namespace) -> int:
    from noelle.workflow import batch

    manifest_path = Path(args.manifest)
    if not manifest_path.is_file():
        print(f"Error: manifest file '{manifest_path}' does not exist.", file=sys.stderr)
        return 1
    try:
        graph, extras = batch.load_manifest(manifest_path)
    except batch.ManifestError as exc:
        print(f"Error parsing manifest as JSON/YAML: {exc}", file=sys.stderr)
        return 1

    if args.privacy_mode:
        graph.privacy_mode = PrivacyMode(args.privacy_mode)

    consent = bool(getattr(args, "allow_cloud", False))
    dataset = getattr(args, "dataset", None) or (extras.get("dataset") if not getattr(args, "input", None) else None)
    if dataset:
        return _run_batch_cli(args, graph, Path(dataset), consent)

    problem = _consent_problem(graph, consent)
    if problem:
        print(f"Error: {problem}", file=sys.stderr)
        return 1

    # Single execution mode
    row = {"input": args.input} if args.input else {}
    try:
        case_graph, initial_inputs = batch.prepare_case(graph, row)
    except (batch.BatchError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    installed = install_cli_local_provider(case_graph)
    try:
        runner = WorkflowRunner()
        res = runner.execute(case_graph, initial_inputs=initial_inputs, consent_given=consent)
    except PermissionError as exc:
        print(f"Error: {exc}\nRe-run with --allow-cloud to consent.", file=sys.stderr)
        return 1
    except Exception as exc:  # noqa: BLE001 - zero-egress violations and malformed graphs
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    finally:
        restore_cli_local_provider(installed)
    out_dict = res.to_dict()

    if args.output:
        Path(args.output).write_text(json.dumps(out_dict, indent=2), encoding="utf-8")
        print(f"Saved execution result to {args.output}")
    else:
        print(json.dumps(out_dict, indent=2))

    if getattr(res, "error_code", None) == "CONSENT_DENIED":
        print(f"Error: {CONSENT_DENIED_MESSAGE}", file=sys.stderr)
        return 1
    return 0 if res.is_success else 1


def batch_options_from_args(args: argparse.Namespace, consent: bool) -> Any:
    """:class:`BatchOptions` from settings plus ``--rate-limit``/``--max-workers``/``--limit``/``--output-node``."""
    from noelle.config import get_settings
    from noelle.workflow import batch

    limits, default_rpm = batch.parse_rate_limits(getattr(args, "rate_limit", None))
    options = batch.BatchOptions.from_settings(get_settings(), consent=consent,
                                               max_workers=getattr(args, "max_workers", None),
                                               limit=getattr(args, "limit", None),
                                               output_node=getattr(args, "output_node", None))
    options.rate_limits.update(limits)
    if default_rpm is not None:
        options.default_rate_limit = default_rpm or None
    options.max_workers = max(1, int(options.max_workers or 1))
    return options


def print_batch_progress(event: dict[str, Any]) -> None:
    mark = {"ok": "·", "error": "!", "cancelled": "-"}.get(str(event.get("status")), "?")
    if event.get("passed") is True:
        mark = "✓"
    elif event.get("passed") is False:
        mark = "✗"
    print(f"   [{event.get('done')}/{event.get('total')}] {mark} {event.get('case_id')} "
          f"{float(event.get('latency_ms') or 0.0):.0f} ms", file=sys.stderr)


def print_batch_summary(report: Any) -> None:
    from noelle.evaluation import stats

    summary = report.summary
    latency = summary.get("latency_ms") or {}
    energy_source = summary.get("energy_source") or "not measured"
    print(f"Completed {summary.get('completed', 0)} items ({summary.get('errors', 0)} errors). "
          f"Avg Latency: {float(latency.get('mean') or 0.0):.1f} ms, "
          f"p50 {stats.fmt_ms(latency.get('p50'))}, p95 {stats.fmt_ms(latency.get('p95'))}, "
          f"Total Cost: {stats.fmt_cost(float(summary.get('total_cost_usd') or 0.0), summary.get('cost_known', True), total=True)}, "
          f"Energy: {float(summary.get('energy_wh') or 0.0):.6f} Wh ({energy_source})")
    if summary.get("pass_rate") is not None:
        print(f"Pass rate: {stats.fmt_pct(summary['pass_rate'])} ({summary.get('passed')}/{summary.get('scored')})")
    if report.db_path:
        print(f"Run {report.run_id} stored in {report.db_path}")


def _run_batch_cli(args: argparse.Namespace, graph: WorkflowGraph, ds_path: Path, consent: bool) -> int:
    from noelle.workflow import batch
    from noelle.workflow.store import WorkflowRunStore, WorkflowStoreError

    if not ds_path.is_file():
        print(f"Error: dataset file '{ds_path}' not found.", file=sys.stderr)
        return 1
    problem = _consent_problem(graph, consent)
    if problem:
        print(f"Error: {problem}", file=sys.stderr)
        return 1
    try:
        rows = batch.load_dataset(ds_path)
        options = batch_options_from_args(args, consent)
    except (batch.BatchError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    store = None
    if getattr(args, "db", True):
        try:
            store = WorkflowRunStore()
        except WorkflowStoreError as exc:
            print(f"Error: {exc}", file=sys.stderr)
            return 1
    print(f"Running workflow '{graph.name}' over dataset: {ds_path}...")
    installed = install_cli_local_provider(graph)
    try:
        report = batch.BatchRunner(graph, rows, options, store=store, runner_factory=WorkflowRunner,
                                   progress=print_batch_progress, dataset_path=ds_path).run()
    except (batch.ConsentRequiredError, PermissionError) as exc:
        print(f"Error: {exc}\nRe-run with --allow-cloud to consent.", file=sys.stderr)
        return 1
    except (batch.BatchError, PrivacyViolationError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("cancelled", file=sys.stderr)
        return 1
    finally:
        restore_cli_local_provider(installed)
        if store is not None:
            store.close()

    print_batch_summary(report)
    if args.output:
        Path(args.output).write_text(report.to_json(include_results=True), encoding="utf-8")
        print(f"Saved results to {args.output}")
    if getattr(args, "report_md", None):
        Path(args.report_md).write_text(report.to_markdown(), encoding="utf-8")
        print(f"Saved Markdown summary to {args.report_md}")
    denied = int(report.summary.get("consent_denied") or 0)
    if denied:
        print(f"Error: {CONSENT_DENIED_MESSAGE} ({denied} case(s))", file=sys.stderr)
        return 1
    return 0 if report.status == "finished" else 1


# ---------------------------------------------------------------------------
# test-gen / advisor
# ---------------------------------------------------------------------------


def generate_test_records(modality: str, *, categories: list[str] | None = None, count: int = 10,
                          language: str = "id", seed: int = 0, inline_context: bool = False) -> list[dict[str, Any]]:
    """Test cases of one modality as JSON-ready rows (also used by the Labs page)."""
    if modality == "tts":
        return [{"id": c.id, "category": c.category, "language": c.language, "difficulty": c.difficulty,
                 "text": c.text, "expected_challenges": c.expected_challenges}
                for c in generate_tts_suite(categories=categories, count=count, language=language)]
    if modality == "stt":
        from noelle.evaluation.generators.stt_generator import generate_stt_suite

        return [c.to_dict() for c in generate_stt_suite(categories, count=count, language=language, seed=seed)]
    if modality == "llm":
        from noelle.evaluation.generators.llm_generator import generate_llm_suite

        return [c.to_dict() for c in generate_llm_suite(categories, count=count, seed=seed, language=language)]
    if modality == "rag":
        from noelle.evaluation.generators.rag_generator import generate_rag_suite

        return [c.to_dict(inline_context=inline_context)
                for c in generate_rag_suite(categories, count=count, seed=seed, language=language)]
    raise ValueError(f"unknown modality '{modality}'")


def _run_test_gen_cli(args: argparse.Namespace) -> int:
    try:
        records = generate_test_records(getattr(args, "modality", "tts") or "tts", categories=args.category,
                                        count=args.count, language=args.lang, seed=getattr(args, "seed", 0) or 0,
                                        inline_context=bool(getattr(args, "inline_context", False)))
    except ValueError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    if args.output:
        with open(args.output, "w", encoding="utf-8") as f:
            for r in records:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"Wrote {len(records)} test cases to {args.output}")
    else:
        print(json.dumps(records, indent=2, ensure_ascii=False))

    return 0


def _run_advisor_cli(args: argparse.Namespace) -> int:
    advisor = DecisionAdvisor()
    res = advisor.evaluate(
        projected_monthly_queries=args.queries,
        avg_input_tokens=args.input_tokens,
        avg_output_tokens=args.output_tokens,
        cloud_model=args.model,
    )

    print("\n" + "=" * 65)
    print(" NOELLE HYBRID CLOUD VS LOCAL DECISION ADVISOR")
    print("=" * 65)
    print(f"Projected Workload:     {res.projected_monthly_queries:,} queries / month")
    print(f"Avg Payload Tokens:     {res.avg_input_tokens} input / {res.avg_output_tokens} output")
    print(f"Cloud Comparison Model: {res.cloud_model}")
    print("-" * 65)
    print(f"Cloud API Cost:         ${res.cloud_monthly_cost_usd:,.2f} / month")
    print(f"Local Workstation TCO:  ${res.local_monthly_cost_usd:,.2f} / month (Power + Amortization)")
    print(f"Monthly Net Savings:    ${res.monthly_savings_usd:,.2f} ({res.savings_percentage:.1f}%)")
    print(f"Break-Even Volume:      {res.break_even_queries_per_day:,} queries / day")
    print(f"Payback Parity:         {res.break_even_days:.1f} days")
    print("-" * 65)
    print(f"RECOMMENDED STRATEGY:   {res.recommended_strategy}")
    print(f"Rationale: {res.strategic_rationale}")
    print("=" * 65 + "\n")
    return 0
