"""Long-running stability (soak) test against a real model worker.

Repeats load → generate → (cancel) → unload cycles for a fixed time, optionally kills the worker
now and then, and checks that

* every request ends (no hangs), with errors counted by code;
* a killed worker is detected quickly and a new one serves again;
* the worker's memory after unloading does not keep growing (leak check).

It uses only models that are already in the local Hugging Face cache and never downloads.

Examples::

    python scripts/soak_test.py --duration 600                     # 10 minutes
    python scripts/soak_test.py --duration 86400 --kill-every 50   # the 24 h soak, with crash injection
    python scripts/soak_test.py --duration 300 --report soak.json

Exit code 0 means every check passed; 1 means a check failed (see the report); 2 means it could not run.
"""

from __future__ import annotations

import argparse
import json
import os
import signal
import statistics
import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from noelle.runtime.client import WorkerClient, WorkerError, WorkerProcess, spawn_worker  # noqa: E402
from noelle.runtime.hub_cache import cached_snapshot_path  # noqa: E402
from noelle.runtime.protocol import Command, Event  # noqa: E402

DEFAULT_MODEL = "HuggingFaceTB/SmolLM2-135M-Instruct"


@dataclass
class SoakStats:
    cycles: int = 0
    generations: int = 0
    cancels: int = 0
    kills: int = 0
    recoveries: list[float] = field(default_factory=list)
    errors: dict[str, int] = field(default_factory=dict)
    hangs: int = 0
    idle_rss: list[list[int]] = field(default_factory=lambda: [[]])  # one list per worker process
    worker_cycles: int = 0  # cycles served by the current worker process
    started: float = field(default_factory=time.time)

    def error(self, code: str) -> None:
        self.errors[code] = self.errors.get(code, 0) + 1


def rss_of(pid: int) -> int | None:
    try:
        import psutil

        return int(psutil.Process(pid).memory_info().rss)
    except Exception:  # noqa: BLE001 - psutil missing or the process is gone
        return None


def generate(client: WorkerClient, model: str, prompt: str, max_new_tokens: int,
             timeout: float) -> tuple[str, dict[str, Any]]:
    text: list[str] = []
    final: dict[str, Any] = {}
    for message in client.stream(Command.GENERATE_STREAM, {
            "model_id": model, "messages": [{"role": "user", "content": prompt}],
            "params": {"temperature": 0, "max_new_tokens": max_new_tokens}}, timeout=timeout):
        if message["event"] == Event.TOKEN_STREAM:
            text.append(message["payload"].get("text", ""))
        elif message["event"] in (Event.GENERATION_COMPLETE, Event.ERROR):
            final = message
    return "".join(text), final


def cancelled_generation(client: WorkerClient, model: str, timeout: float) -> str:
    """Start a long generation, stop it after the first token, and return how it ended.

    A stopped generation ends with ``GENERATION_COMPLETE`` (the partial text is kept) and
    ``metrics.finish_reason == "cancelled"``; a request stopped while queued ends with ``CANCELLED``.
    """
    request_id = f"soak-cancel-{time.monotonic_ns()}"
    outcome = "no-terminal-event"
    stopper = WorkerClient(client.endpoint, client.token, pid=client.pid)
    for message in client.stream(Command.GENERATE_STREAM, {
            "model_id": model, "messages": [{"role": "user", "content": "Count from 1 to 500, one per line."}],
            "params": {"temperature": 0, "max_new_tokens": 400}}, timeout=timeout, request_id=request_id):
        if message["event"] == Event.TOKEN_STREAM and outcome == "no-terminal-event":
            stopper.stop(request_id)
            outcome = "stop-sent"
        elif message["event"] == Event.GENERATION_COMPLETE:
            reason = (message["payload"].get("metrics") or {}).get("finish_reason")
            return "CANCELLED" if reason == "cancelled" else f"completed({reason})"
        elif message["event"] == Event.ERROR:
            return str(message["payload"].get("code"))
    return outcome


class Soak:
    def __init__(self, args: argparse.Namespace) -> None:
        self.args = args
        self.stats = SoakStats()
        self.proc: WorkerProcess | None = None

    # ------------------------------------------------------------------ worker
    def start_worker(self) -> None:
        self.proc = spawn_worker(parent_pid=os.getpid())
        self.client = self.proc.client()

    def restart_after_kill(self) -> None:
        assert self.proc is not None
        old = self.proc
        killed = time.monotonic()
        os.kill(old.process.pid, signal.SIGKILL)
        try:  # the client must notice the dead worker quickly instead of hanging
            self.client.call(Command.PING, timeout=10)
            self.stats.error("PING_TO_DEAD_WORKER_SUCCEEDED")
        except (WorkerError, TimeoutError) as exc:
            code = exc.payload.get("code") if isinstance(exc, WorkerError) else "TIMEOUT"
            if code != "WORKER_CRASHED":
                self.stats.error(f"KILL_DETECTED_AS_{code}")
        old.process.wait(timeout=10)
        old.stop()
        self.start_worker()
        self.client.call(Command.PING, timeout=30)
        self.stats.kills += 1
        self.stats.recoveries.append(round(time.monotonic() - killed, 2))

    # ------------------------------------------------------------------ cycle
    def cycle(self) -> None:
        args = self.args
        stats = self.stats
        stats.cycles += 1
        stats.worker_cycles += 1
        try:
            self.client.call(Command.LOAD_MODEL, {"model_id": args.model}, timeout=args.timeout)
            text, final = generate(self.client, args.model, f"Write one short sentence about the number {stats.cycles}.",
                                   args.max_new_tokens, args.timeout)
            if final.get("event") == Event.GENERATION_COMPLETE and text:
                stats.generations += 1
            else:
                stats.error(str((final.get("payload") or {}).get("code") or "EMPTY_GENERATION"))
            if args.cancel_every and stats.cycles % args.cancel_every == 0:
                outcome = cancelled_generation(self.client, args.model, args.timeout)
                if outcome == "CANCELLED":
                    stats.cancels += 1
                else:
                    stats.error(f"CANCEL_ENDED_AS_{outcome}")
            if args.concurrent > 1:
                self.concurrent_burst()
            self.client.call(Command.UNLOAD_MODEL, {"all": True}, timeout=args.timeout)
        except TimeoutError:
            stats.hangs += 1
            stats.error("HANG")
        except WorkerError as exc:
            stats.error(str(exc.payload.get("code") or "WORKER_ERROR"))
        assert self.proc is not None
        if stats.worker_cycles > args.warmup_cycles:  # after the imports and first allocations settle
            rss = rss_of(self.proc.process.pid)
            if rss is not None:
                stats.idle_rss[-1].append(rss)

    def concurrent_burst(self) -> None:
        """Several clients generate at once; every one must finish."""
        results: list[str] = []
        lock = threading.Lock()

        def one(index: int) -> None:
            assert self.proc is not None
            client = self.proc.client()
            try:
                text, final = generate(client, self.args.model, f"Say the word {index}.", 8, self.args.timeout)
                outcome = "ok" if final.get("event") == Event.GENERATION_COMPLETE else \
                    str((final.get("payload") or {}).get("code"))
            except TimeoutError:
                outcome = "HANG"
            except WorkerError as exc:
                outcome = str(exc.payload.get("code"))
            with lock:
                results.append(outcome)

        threads = [threading.Thread(target=one, args=(i,), daemon=True) for i in range(self.args.concurrent)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(self.args.timeout + 30)
        for outcome in results:
            if outcome != "ok":
                self.stats.error(f"CONCURRENT_{outcome}")
        missing = self.args.concurrent - len(results)
        if missing:
            self.stats.hangs += missing

    # ------------------------------------------------------------------ run
    def run(self) -> dict[str, Any]:
        args = self.args
        self.start_worker()
        deadline = time.monotonic() + args.duration
        try:
            while time.monotonic() < deadline:
                self.cycle()
                if args.kill_every and self.stats.cycles % args.kill_every == 0:
                    self.restart_after_kill()
                    self.stats.idle_rss.append([])  # a new process starts a new memory baseline
                    self.stats.worker_cycles = 0
                if args.progress and self.stats.cycles % args.progress == 0:
                    print(json.dumps(self.summary(final=False)), flush=True)
        finally:
            if self.proc is not None:
                self.proc.stop()
        return self.summary(final=True)

    def summary(self, *, final: bool) -> dict[str, Any]:
        stats = self.stats
        verdicts = [leak_verdict(samples, self.args.leak_threshold) for samples in stats.idle_rss]
        judged = [v for v in verdicts if v["judged"]]
        leak = max(judged, key=lambda v: v["growth"]) if judged else \
            {"samples": max((len(x) for x in stats.idle_rss), default=0), "leak": False, "growth": None,
             "judged": False}
        leak = {**leak, "worker_processes": len(stats.idle_rss), "judged_processes": len(judged)}
        failures: list[str] = []
        if stats.hangs:
            failures.append(f"{stats.hangs} request(s) hung")
        if leak["leak"]:
            failures.append(f"worker memory after unload grew {leak['growth']:.0%}")
        unexpected = {code: n for code, n in stats.errors.items() if code not in self.args.allow_error}
        if unexpected:
            failures.append(f"errors: {unexpected}")
        if stats.recoveries and max(stats.recoveries) > self.args.max_recovery_s:
            failures.append(f"slowest recovery {max(stats.recoveries)} s > {self.args.max_recovery_s} s")
        if final and stats.generations == 0:
            failures.append("no generation succeeded")
        return {
            "final": final, "elapsed_s": round(time.time() - stats.started, 1), "model": self.args.model,
            "cycles": stats.cycles, "generations": stats.generations, "cancels": stats.cancels,
            "kills": stats.kills, "recovery_s": stats.recoveries, "hangs": stats.hangs, "errors": stats.errors,
            "memory": leak, "passed": not failures, "failures": failures,
        }


def leak_verdict(samples: list[int], threshold: float) -> dict[str, Any]:
    """Compare the median idle RSS of the first and last thirds; needs at least 6 samples to judge."""
    if len(samples) < 6:
        return {"samples": len(samples), "leak": False, "growth": None, "judged": False}
    third = max(2, len(samples) // 3)
    first = statistics.median(samples[:third])
    last = statistics.median(samples[-third:])
    growth = (last - first) / first if first else 0.0
    return {"samples": len(samples), "first_mb": round(first / 2**20, 1), "last_mb": round(last / 2**20, 1),
            "growth": round(growth, 4), "leak": growth > threshold, "judged": True}


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--duration", type=float, default=300, help="seconds to run (86400 = 24 h)")
    parser.add_argument("--model", default=DEFAULT_MODEL, help="a model already in the local HF cache")
    parser.add_argument("--max-new-tokens", type=int, default=24)
    parser.add_argument("--timeout", type=float, default=300, help="inactivity timeout per request (s)")
    parser.add_argument("--cancel-every", type=int, default=3, help="cancel a generation every N cycles (0 = off)")
    parser.add_argument("--kill-every", type=int, default=0,
                        help="SIGKILL the worker every N cycles (0 = off); the leak check needs N >= warm-up + 6")
    parser.add_argument("--concurrent", type=int, default=3, help="parallel generations per cycle (1 = off)")
    parser.add_argument("--warmup-cycles", type=int, default=3, help="cycles excluded from the memory baseline")
    parser.add_argument("--leak-threshold", type=float, default=0.15, help="allowed idle-RSS growth (0.15 = 15%%)")
    parser.add_argument("--max-recovery-s", type=float, default=10.0)
    parser.add_argument("--allow-error", action="append", default=[], help="an error code that does not fail the run")
    parser.add_argument("--progress", type=int, default=10, help="print a progress line every N cycles (0 = off)")
    parser.add_argument("--report", type=Path, help="also write the final JSON report here")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if cached_snapshot_path(args.model) is None:
        print(f"{args.model} is not in the local Hugging Face cache; download it first.", file=sys.stderr)
        return 2
    if os.name == "nt" and args.kill_every:
        print("--kill-every uses SIGKILL and is not supported on Windows.", file=sys.stderr)
        return 2
    report = Soak(args).run()
    text = json.dumps(report, indent=2)
    print(text)
    if args.report:
        args.report.write_text(text + "\n", encoding="utf-8")
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
