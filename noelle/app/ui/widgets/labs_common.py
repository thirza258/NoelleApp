"""Shared building blocks of the Labs page: backends, the cloud gate, the run controller, tables and export.

Every lab run happens on a background thread (``task_runner``) with a ``threading.Event`` for
cancellation; the labs check it between batches/clips. Providers are resolved on the GUI thread
before the run starts and handed to the lab as a plain lookup, so the worker never touches Qt.

Nothing here logs corpus text, transcripts, sentences or extracted fields: only counts, backend
names and outcomes.
"""

from __future__ import annotations

import logging
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterable, Sequence

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QHeaderView,
    QListWidget,
    QListWidgetItem,
    QMessageBox,
    QProgressBar,
    QScrollArea,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)
from noelle.app.i18n import tr

from noelle.app import theme
from noelle.app.services.task_runner import runner
from noelle.app.ui.widgets.common import ErrorLine, button, label
from noelle.runtime import tasks

log = logging.getLogger("noelle.ui")

# lab modality -> model family of downloaded models (noelle.runtime.tasks)
MODALITY_FAMILIES = {"embedding": tasks.EMBEDDING, "stt": tasks.ASR, "tts": tasks.TTS, "vision": tasks.VISION}


@dataclass(frozen=True)
class Backend:
    """One provider/model pair a lab can evaluate."""

    provider_id: str
    model_id: str
    label: str
    is_local: bool
    destination: str = ""  # host the data goes to (cloud backends)
    provider_name: str = ""

    @property
    def key(self) -> str:
        return f"{self.provider_id}:{self.model_id}"

    def target(self) -> Any:
        from noelle.evaluation.labs.common import ModelTarget

        return ModelTarget(self.provider_id, self.model_id, self.label)


def unique_targets(backends: Sequence[Backend]) -> list[Any]:
    """Lab targets with distinct labels (reports group results by label)."""
    seen: dict[str, int] = {}
    targets = []
    for backend in backends:
        target = backend.target()
        count = seen.get(target.label, 0) + 1
        seen[target.label] = count
        if count > 1:
            from noelle.evaluation.labs.common import ModelTarget

            target = ModelTarget(target.provider_id, target.model_id, f"{target.label} #{count}")
        targets.append(target)
    return targets


def setup_scroll(panel: QWidget) -> QScrollArea:
    """Wrap a lab's setup column so it scrolls on small windows."""
    area = QScrollArea()
    area.setWidgetResizable(True)
    area.setFrameShape(QFrame.Shape.NoFrame)
    area.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
    area.setWidget(panel)
    area.setMinimumWidth(330)
    area.setMaximumWidth(420)
    return area


def cloud_model_matches(modality: str, model_id: str) -> bool:
    """Whether a cloud catalogue model serves ``modality`` (the catalogues mix chat, embedding and audio models)."""
    name = model_id.lower()
    if modality == "embedding":
        return "embed" in name
    if modality == "stt":
        return "whisper" in name or "transcribe" in name
    if modality == "tts":
        return name.startswith("tts") or "-tts" in name
    if modality == "vision":
        if any(token in name for token in ("embed", "whisper", "tts", "transcribe")):
            return False
        # catalogue chat models known to be text-only (a "-vl"/"vision" variant of them reads images)
        if "vl" not in name and "vision" not in name and any(token in name for token in _TEXT_ONLY_CHAT):
            return False
        return True
    return False


_TEXT_ONLY_CHAT = ("o1-mini", "o3-mini", "deepseek", "llama-3.3", "qwen-2.5-72b-instruct")


def local_backends(ctx: Any, modality: str) -> list[Backend]:
    """Downloaded models of the modality's family, run by the on-device engine."""
    family = MODALITY_FAMILIES[modality]
    backends = []
    for record in ctx.registry.list_models(only_existing=True):
        if record.family == family:
            backends.append(Backend("local", record.api_name,
                                    tr("labs_common.model_on_this_device", "{name} (on this device)",
                                       name=record.display_name), True,
                                    provider_name=tr("labs_common.on_device_engine", "On-device engine")))
    return backends


def cloud_backends(modality: str) -> list[Backend]:
    """Cloud models for ``modality`` whose provider has an API key (keys are never read into the UI)."""
    from noelle.providers.credentials import has_api_key
    from noelle.providers.registry import list_providers
    from noelle.workflow.consent import provider_destination

    backends: list[Backend] = []
    for provider in list_providers():
        if getattr(provider, "is_local", False):
            continue
        try:
            caps = provider.get_capabilities()
            if not caps.supports_modality(modality) or not has_api_key(provider.id):
                continue
        except Exception:  # noqa: BLE001 - one broken provider must not hide the others
            log.debug("labs: provider %s skipped", getattr(provider, "id", "?"), exc_info=True)
            continue
        _url, host = provider_destination(provider, provider.id)
        name = str(getattr(provider, "name", "") or provider.id)
        for model in caps.supported_models:
            if cloud_model_matches(modality, model):
                backends.append(Backend(provider.id, model, f"{model} ({name})", False, host, name))
    return backends


class ProviderLookup:
    """provider id -> provider object for lab runs.

    Built-in providers (the hashing baseline, test doubles) come first, then the worker-backed
    on-device engine for ``local``, then the provider registry.
    """

    def __init__(self, ctx: Any) -> None:
        self.ctx = ctx
        self.builtin: dict[str, Any] = {}

    def register(self, provider_id: str, provider: Any) -> None:
        self.builtin[provider_id] = provider

    def resolve(self, provider_ids: Iterable[str]) -> dict[str, Any]:
        """Resolve on the GUI thread; the returned dict's ``get`` is the lab's ``provider_lookup``."""
        resolved: dict[str, Any] = {}
        for provider_id in set(provider_ids):
            if provider_id in self.builtin:
                resolved[provider_id] = self.builtin[provider_id]
            elif provider_id == "local":
                resolved[provider_id] = self.ctx.local_provider()
            else:
                from noelle.providers.registry import get_provider

                provider = get_provider(provider_id)
                if provider is not None:
                    resolved[provider_id] = provider
        return resolved


# ----------------------------------------------------------------------------- backends
class BackendPicker(QWidget):
    """Checkable backend list with the "Allow cloud" gate.

    Cloud backends appear only when their provider has an API key. They stay disabled until the
    user ticks "Allow cloud" and confirms a dialog naming every destination, and they are always
    disabled while ``privacy.local_only`` is on.
    """

    changed = Signal()

    def __init__(self, ctx: Any, modality: str, data_description: str, *, hint: str = "") -> None:
        super().__init__()
        self.ctx = ctx
        self.modality = modality
        self.data_description = data_description
        self.empty_hint = hint
        self.builtin: list[Backend] = []
        self.backends: list[Backend] = []
        self._loaded = False
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(6)
        self.list = QListWidget()
        self.list.setMinimumHeight(110)
        self.list.itemChanged.connect(self._on_item_changed)
        layout.addWidget(self.list)
        self.allow_cloud = QCheckBox(tr("labs_common.allow_cloud_backends", "Allow cloud backends"))
        self.allow_cloud.toggled.connect(self._on_allow_cloud)
        layout.addWidget(self.allow_cloud)
        self.hint = label("", "faint", wrap=True)
        layout.addWidget(self.hint)

    # ----------------------------------------------------------------- state
    def local_only(self) -> bool:
        return bool(self.ctx.settings.get("privacy.local_only", False))

    def add_backend(self, backend: Backend) -> None:
        """A backend that is always offered (the built-in baseline, test doubles)."""
        self.builtin.append(backend)
        if self._loaded:
            self.refresh()

    def ensure_loaded(self) -> None:
        if not self._loaded:
            self.refresh()

    def refresh(self) -> None:
        """Rebuild the list (downloaded models, keys and the local-only setting may have changed)."""
        checked = set(self.checked_keys())
        local_only = self.local_only()
        try:
            cloud = cloud_backends(self.modality)
        except Exception as exc:  # noqa: BLE001 - the local backends stay usable
            log.warning("labs: could not list cloud backends: %s", exc)
            cloud = []
        self.backends = list(self.builtin) + local_backends(self.ctx, self.modality) + cloud
        self._loaded = True
        if local_only and self.allow_cloud.isChecked():
            self.allow_cloud.blockSignals(True)
            self.allow_cloud.setChecked(False)
            self.allow_cloud.blockSignals(False)
        has_cloud = any(not b.is_local for b in self.backends)
        self.allow_cloud.setEnabled(has_cloud and not local_only)
        if local_only:
            self.allow_cloud.setToolTip(tr("labs_common.local_only_mode_is_on", "Local-only mode is on (Settings › Privacy): nothing is sent to the cloud."))
        elif not has_cloud:
            self.allow_cloud.setToolTip(tr("labs_common.add_a_cloud_provider_s", "Add a cloud provider's API key in Settings to compare against it."))
        else:
            self.allow_cloud.setToolTip("")
        self.list.blockSignals(True)
        self.list.clear()
        for backend in self.backends:
            text = backend.label if backend.is_local else tr(
                "labs_common.backend_sends_data_to", "{label} · sends data to {destination}",
                label=backend.label, destination=backend.destination)
            item = QListWidgetItem(text)
            item.setToolTip(text)
            item.setData(Qt.ItemDataRole.UserRole, backend.key)
            item.setFlags(item.flags() | Qt.ItemFlag.ItemIsUserCheckable)
            enabled = backend.is_local or self.cloud_allowed()
            if not enabled:
                item.setFlags(item.flags() & ~Qt.ItemFlag.ItemIsEnabled)
                item.setToolTip(tr("labs_common.local_only_mode_is_on_2", "Local-only mode is on.") if local_only else tr("labs_common.tick_allow_cloud_backends_first", "Tick \"Allow cloud backends\" first."))
            item.setCheckState(Qt.CheckState.Checked if (backend.key in checked and enabled)
                               else Qt.CheckState.Unchecked)
            self.list.addItem(item)
        self.list.blockSignals(False)
        if not self.backends:
            self.hint.setText(self.empty_hint)
        elif local_only:
            self.hint.setText(tr("labs_common.local_only_mode_is_on_3", "Local-only mode is on: cloud backends are disabled."))
        else:
            self.hint.setText("")
        self.changed.emit()

    def cloud_allowed(self) -> bool:
        """True only after the user ticked and confirmed "Allow cloud", and while local-only mode is off."""
        return self.allow_cloud.isChecked() and not self.local_only()

    def checked_keys(self) -> list[str]:
        return [self.list.item(i).data(Qt.ItemDataRole.UserRole) for i in range(self.list.count())
                if self.list.item(i).checkState() == Qt.CheckState.Checked]

    def selected(self) -> list[Backend]:
        by_key = {b.key: b for b in self.backends}
        return [by_key[k] for k in self.checked_keys() if k in by_key]

    def set_checked(self, keys: Sequence[str]) -> None:
        self.ensure_loaded()
        for i in range(self.list.count()):
            item = self.list.item(i)
            usable = bool(item.flags() & Qt.ItemFlag.ItemIsEnabled)
            item.setCheckState(Qt.CheckState.Checked if (item.data(Qt.ItemDataRole.UserRole) in keys and usable)
                               else Qt.CheckState.Unchecked)

    def item_for(self, key: str) -> QListWidgetItem | None:
        for i in range(self.list.count()):
            if self.list.item(i).data(Qt.ItemDataRole.UserRole) == key:
                return self.list.item(i)
        return None

    # ----------------------------------------------------------------- consent
    def confirm_cloud(self, backends: Sequence[Backend]) -> bool:
        """Ask before cloud backends become selectable; names every destination host."""
        destinations = sorted({f"• {b.provider_name or b.provider_id} → {b.destination}" for b in backends})
        box = QMessageBox(self)
        box.setWindowTitle(tr("labs_common.allow_cloud_backends_2", "Allow cloud backends?"))
        box.setIcon(QMessageBox.Icon.Warning)
        box.setText(tr("labs_common.confirm_cloud_backends",
                       "Running a cloud backend sends {data} to:\n\n{destinations}\n\nOnly the backends you tick are "
                       "used, and their providers may charge for the requests. Allow cloud backends for this lab?",
                       data=self.data_description, destinations="\n".join(destinations)))
        box.setStandardButtons(QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.Cancel)
        box.setDefaultButton(QMessageBox.StandardButton.Cancel)
        return QMessageBox.StandardButton(box.exec()) == QMessageBox.StandardButton.Yes

    def _on_allow_cloud(self, checked: bool) -> None:
        if checked:
            cloud = [b for b in self.backends if not b.is_local]
            if self.local_only() or not cloud or not self.confirm_cloud(cloud):
                self.allow_cloud.blockSignals(True)
                self.allow_cloud.setChecked(False)
                self.allow_cloud.blockSignals(False)
                return
            log.info("labs: cloud backends allowed for the %s lab (%d listed)", self.modality, len(cloud))
        self.refresh()

    def _on_item_changed(self, _item: QListWidgetItem) -> None:
        self.changed.emit()


# ----------------------------------------------------------------------------- tables
def make_table(headers: list[str], stretch: int | None = 0) -> QTableWidget:
    table = QTableWidget(0, len(headers))
    table.setHorizontalHeaderLabels(headers)
    table.verticalHeader().setVisible(False)
    table.verticalHeader().setDefaultSectionSize(theme.TABLE_ROW_HEIGHT)
    table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
    table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
    table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
    table.setAlternatingRowColors(True)
    table.setShowGrid(False)
    header = table.horizontalHeader()
    header.setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
    if stretch is not None:
        header.setSectionResizeMode(stretch, QHeaderView.ResizeMode.Stretch)
    return table


def fill_table(table: QTableWidget, headers: list[str], rows: list[list[Any]], *, left_columns: int = 1,
               error_column: int | None = None) -> None:
    """Replace the table contents; cells after the first ``left_columns`` are right-aligned numbers."""
    table.setColumnCount(len(headers))
    table.setHorizontalHeaderLabels(headers)
    table.setRowCount(len(rows))
    for r, row in enumerate(rows):
        for c, value in enumerate(row):
            item = QTableWidgetItem("—" if value in (None, "") else str(value))
            if c >= left_columns and c != error_column:
                item.setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
            if c == error_column and value not in (None, "", "—", 0, "0"):
                item.setForeground(QColor(theme.DANGER))
                item.setToolTip(str(value))
            table.setItem(r, c, item)


def fmt_rtf(value: float | None) -> str:
    return "—" if value is None else f"{value:.3f}"


# ----------------------------------------------------------------------------- run controller
class LabRunPanel(QWidget):
    """Run and Cancel buttons, progress bar, status line and the shared error widget of one lab tab."""

    finished = Signal()

    def __init__(self, run_text: str, run_icon: str = "play") -> None:
        super().__init__()
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(6)
        row = QHBoxLayout()
        row.setSpacing(6)
        self.run_btn = button(run_text, run_icon, "primary")
        row.addWidget(self.run_btn, 1)
        self.cancel_btn = button(tr("labs_common.cancel", "Cancel"), "stop", "ghost")
        self.cancel_btn.clicked.connect(self.cancel)
        self.cancel_btn.hide()
        row.addWidget(self.cancel_btn)
        layout.addLayout(row)
        self.progress = QProgressBar()
        self.progress.setRange(0, 1000)
        self.progress.setTextVisible(False)
        self.progress.hide()
        layout.addWidget(self.progress)
        self.status = label("", "faint", wrap=True)
        layout.addWidget(self.status)
        self.error = ErrorLine()
        layout.addWidget(self.error)
        self.inputs: list[QWidget] = []  # disabled while a job runs
        self._cancel: threading.Event | None = None
        self._job = ""
        self._started = 0.0
        self._on_result: Callable[[Any], None] | None = None

    @property
    def running(self) -> bool:
        return self._cancel is not None

    def start(self, job: str, fn: Callable[..., Any], *args: Any, on_result: Callable[[Any], None],
              status: str | None = None, **kwargs: Any) -> threading.Event | None:
        """Run ``fn(*args, cancel=event, progress=emit, **kwargs)`` on a background thread."""
        if self.running:
            return None
        cancel = threading.Event()
        self._cancel = cancel
        self._job = job
        self._started = time.monotonic()
        self._on_result = on_result
        self.error.clear()
        self.progress.setValue(0)
        self.progress.show()
        self.status.setText(status if status is not None else tr("labs_common.starting", "Starting…"))
        self.cancel_btn.setEnabled(True)
        self.cancel_btn.show()
        self.run_btn.setEnabled(False)
        for widget in self.inputs:
            widget.setEnabled(False)
        runner().submit(fn, *args, cancel=cancel, on_result=self._deliver, on_error=self._failed,
                        on_progress=self._progress, on_finished=self._done, **kwargs)
        return cancel

    def cancel(self) -> None:
        if self._cancel is None:
            return
        self._cancel.set()
        self.cancel_btn.setEnabled(False)
        self.status.setText(tr("labs_common.stopping_after_the_current_step", "Stopping after the current step…"))
        log.info("labs: %s cancelled by the user", self._job)

    def shutdown(self) -> None:
        if self._cancel is not None:
            self._cancel.set()

    def show_error(self, message: str, hint: str | None = None) -> None:
        self.error.set_error(message, hint)

    def _progress(self, payload: Any) -> None:
        if not isinstance(payload, dict):
            return
        done, total = payload.get("done"), payload.get("total")
        fraction = (float(done) / float(total)) if done is not None and total else None
        models, index = payload.get("models"), payload.get("model_index")
        if fraction is not None and models and index is not None:
            fraction = (int(index) + fraction) / int(models)
        if fraction is not None:
            self.progress.setValue(int(max(0.0, min(1.0, fraction)) * 1000))
        from noelle.evaluation.labs.common import stage_label
        from noelle.evaluation.labs.stt_lab import condition_label

        parts = [str(payload["model"])] if payload.get("model") else []
        if payload.get("condition"):
            parts.append(condition_label(str(payload["condition"])))
        stage = payload.get("stage")
        if stage:
            parts.append(stage_label(str(stage)))
        if done is not None and total:
            parts.append(f"{int(done):,} / {int(total):,}")
        if parts and self._cancel is not None and not self._cancel.is_set():
            self.status.setText(" · ".join(parts))

    def _deliver(self, value: Any) -> None:
        callback = self._on_result
        if callback is not None:
            callback(value)

    def _failed(self, message: str) -> None:
        log.warning("labs: %s failed: %s", self._job, message)
        self.show_error(message)

    def _done(self) -> None:
        cancelled = self._cancel is not None and self._cancel.is_set()
        elapsed = time.monotonic() - self._started
        self._cancel = None
        self._on_result = None
        self.progress.hide()
        self.cancel_btn.hide()
        for widget in self.inputs:
            widget.setEnabled(True)
        if not self.error.message():
            self.status.setText(tr("labs_common.cancelled_in_seconds", "Cancelled in {seconds:.1f} s.", seconds=elapsed)
                                if cancelled else
                                tr("labs_common.finished_in_seconds", "Finished in {seconds:.1f} s.", seconds=elapsed))
        else:
            self.status.setText("")
        log.info("labs: %s %s after %.1f s", self._job, "cancelled" if cancelled else "ended", elapsed)
        self.finished.emit()


# ----------------------------------------------------------------------------- export
class ExportBar(QWidget):
    """"Export Markdown" and "Export JSON" for the tab's current report (``to_markdown()`` / ``to_dict()``)."""

    def __init__(self, slug: str, on_error: Callable[[str], None]) -> None:
        super().__init__()
        self.slug = slug
        self.report: Any = None
        self.on_error = on_error
        self.last_path: Path | None = None
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(6)
        self.md_btn = button(tr("labs_common.export_markdown", "Export Markdown"), "download", "ghost", tooltip=tr("labs_common.save_the_report_as_markdown", "Save the report as Markdown"))
        self.md_btn.clicked.connect(self._export_md)
        self.json_btn = button(tr("labs_common.export_json", "Export JSON"), "download", "ghost", tooltip=tr("labs_common.save_the_full_results_as", "Save the full results as JSON"))
        self.json_btn.clicked.connect(self._export_json)
        for widget in (self.md_btn, self.json_btn):
            widget.setEnabled(False)
            layout.addWidget(widget)

    def set_report(self, report: Any) -> None:
        self.report = report
        for widget in (self.md_btn, self.json_btn):
            widget.setEnabled(report is not None)

    def _export_md(self) -> None:
        self.export("md")

    def _export_json(self) -> None:
        self.export("json")

    def export(self, kind: str) -> Path | None:
        if self.report is None:
            return None
        from noelle.evaluation.labs.common import labs_dir, write_report

        suffix = ".md" if kind == "md" else ".json"
        default = labs_dir() / f"{self.slug}-{time.strftime('%Y%m%d-%H%M%S')}{suffix}"
        filters = "Markdown (*.md)" if kind == "md" else "JSON (*.json)"
        path, _ = QFileDialog.getSaveFileName(self, tr("labs_common.export_lab_report", "Export lab report"), str(default), filters)
        if not path:
            return None
        target = Path(path)
        if target.suffix.lower() != suffix and not (kind == "md" and target.suffix.lower() == ".markdown"):
            target = target.with_name(target.name + suffix)
        try:
            written = write_report(target, self.report)
        except (OSError, TypeError, ValueError) as exc:
            self.on_error(tr("labs_common.could_not_save_the_report", "Could not save the report: {error}", error=exc))
            return None
        self.last_path = written
        log.info("labs: %s report exported as %s", self.slug, kind)
        return written
