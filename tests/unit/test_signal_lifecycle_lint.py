"""Lint: per-model widgets must not connect lambdas to long-lived context signals.

Widgets under ``noelle/app/ui/widgets/`` are rebuilt every time a model opens and the old ones are
``deleteLater()``-ed. PySide only disconnects *bound methods* of a destroyed QObject automatically.
A lambda connected to a signal that lives on the shared context (``ctx.downloads``, ``ctx.runtime``,
``ctx.registry``, ``ctx.hardware``, ``ctx.settings``, ...) keeps firing into the dead widget:
``RuntimeError: Internal C++ object (...) already deleted`` (see docs/FIX_PLAN_model_runnability.md,
RC3), plus a leak per opened model.

The check classifies each ``.connect(lambda ...)`` by the *signal owner* (the receiver of
``.connect``), not by the lambda body: ``self.pause_btn.clicked.connect(lambda: self.ctx.downloads...)``
is fine because the button dies with the widget. Chains broken by a call (``ctx.runtime.request(...)
.finished``) are per-request handles and are not flagged either.
"""

from __future__ import annotations

import ast
from dataclasses import dataclass
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
WIDGETS = REPO_ROOT / "noelle" / "app" / "ui" / "widgets"
CONTEXT_NAMES = frozenset({"ctx", "_ctx"})
FIX_HINT = ("connect a bound method instead (e.g. `...connect(self._on_job_finished)`): PySide disconnects "
            "bound methods of a deleted widget automatically, but keeps calling lambdas")

# "relative/path.py:signal.chain" -> why it is safe. Every entry must still match a finding (checked below),
# so the list cannot silently go stale. Empty: no widget connects a lambda to a context signal today.
ALLOWLIST: dict[str, str] = {}


@dataclass(frozen=True)
class Finding:
    path: str
    line: int
    signal: str

    @property
    def key(self) -> str:
        return f"{self.path}:{self.signal}"

    def __str__(self) -> str:
        return (f"{self.path}:{self.line}: lambda connected to long-lived context signal '{self.signal}' — "
                f"it keeps firing after this per-model widget is deleted; {FIX_HINT}")


def _attribute_chain(node: ast.expr) -> list[str] | None:
    """``self.ctx.downloads.job_finished`` -> ["self", "ctx", "downloads", "job_finished"]; None if not a plain chain."""
    parts: list[str] = []
    while isinstance(node, ast.Attribute):
        parts.append(node.attr)
        node = node.value
    if not isinstance(node, ast.Name):
        return None  # a call or subscript in the chain: per-request handles, list items, ...
    parts.append(node.id)
    return parts[::-1]


def _context_signal(chain: list[str]) -> str | None:
    """The signal path when the owner is reached through the context (``ctx.<holder>.<signal>``)."""
    for index, name in enumerate(chain):
        if name in CONTEXT_NAMES and index < len(chain) - 1:
            return ".".join(chain[index:])
    return None


def find_context_lambda_connections(source: str, path: str = "<string>") -> list[Finding]:
    """Every ``<...>.ctx.<holder>.<signal>.connect(lambda ...)`` in ``source``."""
    findings: list[Finding] = []
    for node in ast.walk(ast.parse(source, filename=path)):
        if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "connect"):
            continue
        slots = list(node.args) + [keyword.value for keyword in node.keywords]
        if not any(isinstance(slot, ast.Lambda) for slot in slots):
            continue
        chain = _attribute_chain(node.func.value)
        signal = _context_signal(chain) if chain else None
        if signal:
            findings.append(Finding(path, node.lineno, signal))
    return findings


def scan_widgets(root: Path = WIDGETS) -> list[Finding]:
    findings: list[Finding] = []
    for file in sorted(root.rglob("*.py")):
        relative = file.relative_to(REPO_ROOT).as_posix()
        findings += find_context_lambda_connections(file.read_text(encoding="utf-8"), relative)
    return findings


def test_widgets_do_not_connect_lambdas_to_context_signals() -> None:
    assert WIDGETS.is_dir(), WIDGETS
    offenders = [finding for finding in scan_widgets() if finding.key not in ALLOWLIST]
    assert not offenders, "\n".join(map(str, offenders))


def test_allowlist_entries_still_match_a_finding() -> None:
    keys = {finding.key for finding in scan_widgets()}
    stale = sorted(set(ALLOWLIST) - keys)
    assert not stale, f"remove these fixed entries from ALLOWLIST: {stale}"


SNIPPET = '''
class Panel(QWidget):
    def __init__(self, ctx, page):
        super().__init__()
        self.ctx = ctx
        ctx.downloads.job_finished.connect(lambda repo, ok: self.refresh())
        self.ctx.runtime.models_changed.connect(
            lambda models: self.refresh())
        page.ctx.registry.changed.connect(slot=lambda: self.refresh())
        self.ctx.downloads.job_finished.connect(self._on_finished)
        self.pause_btn.clicked.connect(lambda: self.ctx.downloads.pause(self.repo_id))
        self.ctx.runtime.request(cmd, {}).finished.connect(lambda result: self.show(result))
        self.recorder.error.connect(lambda message: self.ctx.toast(message, "error"))
        handle = self.ctx.runtime.request(cmd, {})
        handle.failed.connect(lambda error: self.fail(error))
'''


def test_checker_flags_context_lambdas_only() -> None:
    findings = find_context_lambda_connections(SNIPPET, "noelle/app/ui/widgets/panel.py")
    assert [(finding.line, finding.signal) for finding in findings] == [
        (6, "ctx.downloads.job_finished"),
        (7, "ctx.runtime.models_changed"),
        (9, "ctx.registry.changed"),
    ]
    message = str(findings[0])
    assert message.startswith("noelle/app/ui/widgets/panel.py:6: ")
    assert "bound method" in message


@pytest.mark.parametrize("line", [
    "self.ctx.hardware.hardware_telemetry_updated.connect(lambda metrics: self.update(metrics))",
    "self.ctx.settings.changed.connect(lambda key, value: None)",
    "self._ctx.downloads.job_updated.connect(lambda job: None)",
])
def test_checker_covers_every_context_holder(line: str) -> None:
    assert len(find_context_lambda_connections(line)) == 1


def test_checker_fails_on_a_synthetic_offending_widget(tmp_path: Path) -> None:
    widgets = tmp_path / "widgets"
    widgets.mkdir()
    (widgets / "bad_panel.py").write_text(
        "def build(ctx, panel):\n    ctx.downloads.job_finished.connect(lambda *a: panel.refresh())\n",
        encoding="utf-8")
    findings: list[Finding] = []
    for file in widgets.rglob("*.py"):
        findings += find_context_lambda_connections(file.read_text(encoding="utf-8"), file.name)
    assert [str(finding).split(": lambda")[0] for finding in findings] == ["bad_panel.py:2"]
