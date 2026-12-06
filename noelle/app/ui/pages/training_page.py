"""Training Studio: local dataset preparation, hardware planning and fine-tuning runs."""

from __future__ import annotations

import json
import shutil
import threading
import time
from pathlib import Path
from typing import Any

from PySide6.QtCore import QRectF, Qt, QTimer, QUrl
from PySide6.QtGui import QColor, QDesktopServices, QFont, QPainter, QPen
from PySide6.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QFrame,
    QHBoxLayout,
    QHeaderView,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMessageBox,
    QPlainTextEdit,
    QProgressBar,
    QScrollArea,
    QSpinBox,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from noelle import paths
from noelle.app import theme
from noelle.app.context import AppContext
from noelle.app.services.task_runner import runner
from noelle.app.ui.widgets.common import (
    ErrorLine,
    Panel,
    StatTile,
    button,
    human_bytes,
    human_duration,
    label,
    time_ago,
)
from noelle.runtime import environment_manager, tasks
from noelle.training.autotune import AutotuneError, AutotuneSpec, parse_floats, parse_ints
from noelle.training.config import (
    DPO_LOSS_TYPES,
    KTO_LOSS_TYPES,
    ConfigError,
    DatasetConfig,
    HardwareInfo,
    LoRAConfig,
    MLXConfig,
    ModelConfig,
    PreferenceConfig,
    TrainingConfig,
    TrainingParams,
    estimate_plan,
    load_recipe,
    missing_packages,
    mlx_supported,
    save_recipe,
)
from noelle.training.dataset import DatasetReport, analyze_dataset, prepare_dataset

STATUS_LABELS = {
    "preparing": "Preparing", "queued": "Queued", "training": "Training", "stopping": "Stopping",
    "completed": "Completed", "stopped": "Stopped", "interrupted": "Interrupted", "failed": "Failed",
    "oom": "Out of memory",
}

MODES = [("LoRA (recommended)", "lora"), ("QLoRA (4-bit, CUDA)", "qlora"),
         ("Full fine-tuning", "full"), ("Continued pretraining", "continued_pretrain"),
         ("DPO (preference pairs)", "dpo"), ("KTO (good/bad feedback)", "kto")]
PREFERENCE_ADAPTERS = [("LoRA adapter", "lora"), ("QLoRA adapter (4-bit, CUDA)", "qlora"), ("Full weights", "full")]
SYNTH_LANGUAGES = [("Any language", ""), ("English", "en"), ("Indonesian", "id"), ("Spanish", "es"),
                   ("French", "fr"), ("German", "de"), ("Portuguese", "pt"), ("Italian", "it"), ("Dutch", "nl")]
FORMAT_HELP = {
    "sft": "Rows: ChatML <code>messages</code>, ShareGPT <code>conversations</code>, instruction/input/output, "
           "query/response or <code>text</code>.",
    "dpo": "DPO rows: <code>prompt</code>, <code>chosen</code>, <code>rejected</code> — strings or chat message "
           "lists. Without <code>prompt</code>, chat pairs may share their opening turns.",
    "kto": "KTO rows: <code>prompt</code>, <code>completion</code> and <code>label</code> (true/false, good/bad). "
           "Chosen/rejected pairs are split into one good and one bad example.",
}


def _dataset_summary(report: DatasetReport) -> str:
    warnings = "".join(f"<br>⚠ {item}" for item in report.warnings[:4])
    errors = "".join(f"<br>✕ {item}" for item in report.errors[:4])
    stats = report.preference or {}
    extra = ""
    if report.mode == "kto":
        extra = (f"<br>{stats.get('examples', 0):,} examples · {stats.get('desirable', 0):,} good · "
                 f"{stats.get('undesirable', 0):,} bad")
    elif report.mode == "dpo":
        extra = (f"<br>{stats.get('examples', 0):,} pairs · {stats.get('identical_pairs', 0):,} identical · "
                 f"{stats.get('long_prompts', 0):,} prompts over the prompt limit")
    return (f"<b>{report.valid:,}</b> valid rows · {report.invalid:,} invalid · {report.duplicates:,} duplicates<br>"
            f"~{report.avg_tokens:.0f} tokens average · {report.max_tokens:,} max · "
            f"{report.very_long:,} over the sequence limit<br>"
            f"schema: {report.schema} · split: {report.train:,} train / {report.validation:,} validation"
            f"{extra}{warnings}{errors}")


def _run_traits(run: dict[str, Any]) -> TrainingConfig:
    """The stored recipe of a run (mode, adapter, backend, trial flag) with safe defaults."""
    data = dict(run.get("config") or {})
    data.setdefault("mode", run.get("mode") or "lora")
    try:
        return TrainingConfig.from_dict(data)
    except (TypeError, ValueError):
        return TrainingConfig(name="run", output_name="run", mode=str(run.get("mode") or "lora"))


class LossChart(QWidget):
    """Small dependency-free loss curve (no QtCharts requirement)."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._points: list[tuple[float, float]] = []
        self.setMinimumHeight(190)
        self.setObjectName("LossChart")

    def set_metrics(self, metrics: list[dict[str, Any]]) -> None:
        points: list[tuple[float, float]] = []
        for index, metric in enumerate(metrics):
            loss = metric.get("loss")
            if not isinstance(loss, (int, float)) or loss != loss:
                continue
            step = metric.get("step")
            points.append((float(step) if isinstance(step, (int, float)) else float(index), float(loss)))
        self._points = points[-3000:]
        self.update()

    def paintEvent(self, _event: Any) -> None:  # noqa: N802 - Qt API
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.fillRect(self.rect(), QColor(theme.SURFACE_2))
        area = QRectF(self.rect()).adjusted(46, 14, -14, -26)
        painter.setPen(QPen(QColor(theme.BORDER), 1))
        painter.drawRect(area)
        painter.setPen(QPen(QColor(theme.TEXT_FAINT), 1))
        for index in range(1, 4):
            y = area.top() + area.height() * index / 4
            painter.drawLine(area.left(), y, area.right(), y)
        if len(self._points) < 2:
            painter.setPen(QColor(theme.TEXT_FAINT))
            painter.drawText(area, Qt.AlignmentFlag.AlignCenter, "The loss curve appears after the first steps.")
            return
        losses = [point[1] for point in self._points]
        low, high = min(losses), max(losses)
        if high <= low:
            high = low + 1.0
        span = high - low
        low -= span * 0.08
        high += span * 0.08
        x0, x1 = self._points[0][0], self._points[-1][0]
        if x1 <= x0:
            x1 = x0 + 1
        painter.setPen(QPen(QColor(theme.ACCENT), 2))
        previous: Any = None
        for step, loss in self._points:
            x = area.left() + (step - x0) / (x1 - x0) * area.width()
            y = area.bottom() - (loss - low) / (high - low) * area.height()
            point = (x, y)
            if previous is not None:
                painter.drawLine(previous[0], previous[1], x, y)
            previous = point
        if previous is not None:
            painter.setBrush(QColor(theme.ACCENT))
            painter.drawEllipse(QRectF(previous[0] - 3, previous[1] - 3, 6, 6))
        painter.setPen(QColor(theme.TEXT_FAINT))
        font = QFont(painter.font())
        font.setPointSizeF(max(font.pointSizeF() * 0.85, 7))
        painter.setFont(font)
        painter.drawText(QRectF(0, area.bottom() + 4, area.left() - 6, 18),
                         Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter, f"{low:.3f}")
        painter.drawText(QRectF(0, area.top() - 4, area.left() - 6, 18),
                         Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter, f"{high:.3f}")
        painter.drawText(QRectF(area.left(), area.bottom() + 4, area.width(), 18),
                         Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter, f"step {x0:.0f}")
        painter.drawText(QRectF(area.left(), area.bottom() + 4, area.width(), 18),
                         Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter, f"step {x1:.0f}")


def _table(headers: list[str], stretch: int | None = None) -> QTableWidget:
    table = QTableWidget(0, len(headers))
    table.setHorizontalHeaderLabels(headers)
    table.verticalHeader().setVisible(False)
    table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
    table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
    table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
    table.setAlternatingRowColors(True)
    header = table.horizontalHeader()
    header.setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
    if stretch is not None:
        header.setSectionResizeMode(stretch, QHeaderView.ResizeMode.Stretch)
    return table


class TrainingPage(QWidget):
    def __init__(self, ctx: AppContext, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.ctx = ctx
        self.manager = ctx.training
        self._selected_run_id: str | None = None
        self._plan: Any = None
        self._dataset_report: DatasetReport | None = None
        self._studio_report: DatasetReport | None = None
        self._starting = False
        self._loaded_config: TrainingConfig | None = None  # recipe values the form does not expose
        self._render_pending = False
        self._log_run_id: str | None = None
        self._autotune: Any = None  # AutotuneSession while trials run (and after, for the confirmation)
        self._cuda_gpus: list[Any] | None = None  # detected lazily (nvidia-smi) when the page is shown
        self._synth_cancel: threading.Event | None = None
        self._synth_generator: Any = None
        self._inspected_mode = "sft"
        self._render_timer = QTimer(self)
        self._render_timer.setSingleShot(True)
        self._render_timer.setInterval(300)
        self._render_timer.timeout.connect(self._render_later)

        root = QVBoxLayout(self)
        root.setContentsMargins(20, 16, 20, 14)
        root.setSpacing(10)
        titles = QVBoxLayout()
        titles.setSpacing(2)
        titles.addWidget(label("TRAINING", "eyebrow"))
        titles.addWidget(label("Training Studio", "h2"))
        titles.addWidget(label("Prepare data, estimate the hardware budget, fine-tune locally and keep every "
                               "checkpoint. Data and models never leave this machine unless you export them.",
                               "muted", wrap=True))
        root.addLayout(titles)
        self.banner = ErrorLine()
        root.addWidget(self.banner)

        self.tabs = QTabWidget()
        self.tabs.setDocumentMode(True)
        self.tabs.addTab(self._build_runs_tab(), "Runs")
        self.tabs.addTab(self._build_new_run_tab(), "New training run")
        self.tabs.addTab(self._build_dataset_tab(), "Dataset Studio")
        root.addWidget(self.tabs, 1)

        if self.manager is not None:
            self.manager.job_added.connect(self._on_job_added)
            self.manager.job_updated.connect(self._on_job_updated)
            self.manager.job_finished.connect(self._on_job_finished)
            self.manager.log_line.connect(self._on_log_line)
        self.refresh_runs()
        self.refresh_environments()
        self.refresh_models()

    # ------------------------------------------------------------- runs tab
    def _build_runs_tab(self) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(0, 10, 0, 0)
        splitter = QSplitter(Qt.Orientation.Horizontal)
        splitter.setChildrenCollapsible(False)
        layout.addWidget(splitter, 1)

        side = Panel()
        side.setMinimumWidth(250)
        side.setMaximumWidth(320)
        side_layout = QVBoxLayout(side)
        side_layout.setContentsMargins(14, 12, 14, 12)
        side_layout.setSpacing(8)
        new_btn = button("New training run", "wand", "primary")
        new_btn.clicked.connect(lambda: self.tabs.setCurrentIndex(1))
        side_layout.addWidget(new_btn)
        refresh_btn = button("", "refresh", "ghost", tooltip="Refresh runs")
        refresh_btn.clicked.connect(self.refresh_runs)
        head = QHBoxLayout()
        head.addWidget(label("RUNS", "eyebrow"), 1)
        head.addWidget(refresh_btn)
        side_layout.addLayout(head)
        self.run_list = QListWidget()
        self.run_list.setSpacing(2)
        self.run_list.itemSelectionChanged.connect(self._on_run_selected)
        side_layout.addWidget(self.run_list, 1)
        self.run_hint = label("", "faint", wrap=True)
        side_layout.addWidget(self.run_hint)
        splitter.addWidget(side)

        detail = QWidget()
        detail_layout = QVBoxLayout(detail)
        detail_layout.setContentsMargins(16, 4, 0, 0)
        detail_layout.setSpacing(8)
        head_row = QHBoxLayout()
        self.run_title = label("No training run selected", "h2")
        head_row.addWidget(self.run_title, 1)
        detail_layout.addLayout(head_row)
        self.run_meta = label("Select a run to see its progress, checkpoints and logs.", "faint", wrap=True)
        detail_layout.addWidget(self.run_meta)
        self.run_error = ErrorLine()
        detail_layout.addWidget(self.run_error)

        tiles = QHBoxLayout()
        tiles.setSpacing(8)
        self.tile_status = StatTile("Status", "—")
        self.tile_step = StatTile("Progress", "—")
        self.tile_loss = StatTile("Loss", "—")
        self.tile_eta = StatTile("Estimated remaining", "—")
        for tile in (self.tile_status, self.tile_step, self.tile_loss, self.tile_eta):
            tiles.addWidget(tile, 1)
        detail_layout.addLayout(tiles)
        self.progress = QProgressBar()
        self.progress.setRange(0, 1)
        self.progress.setValue(0)
        self.progress.setTextVisible(True)
        detail_layout.addWidget(self.progress)

        actions = QHBoxLayout()
        actions.setSpacing(6)
        self.stop_btn = button("Stop", "stop", "ghost", tooltip="Save a checkpoint and stop after this step")
        self.stop_btn.clicked.connect(lambda: self._stop_selected(False))
        self.force_btn = button("Force stop", "trash", "ghost", tooltip="Terminate the worker now")
        self.force_btn.clicked.connect(lambda: self._stop_selected(True))
        self.resume_btn = button("Resume", "play", "ghost", tooltip="Resume from the last checkpoint")
        self.resume_btn.clicked.connect(self._resume_selected)
        self.open_btn = button("Open folder", "folder", "ghost")
        self.open_btn.clicked.connect(self._open_output)
        self.merge_btn = button("Merge adapter", "layers", "ghost",
                                tooltip="Merge the LoRA adapter into a full checkpoint for inference")
        self.merge_btn.clicked.connect(self._merge_selected)
        self.eval_btn = button("Evaluate", "activity", "ghost", tooltip="Open the Evaluation Lab for this model")
        self.eval_btn.clicked.connect(self._evaluate_selected)
        self.delete_btn = button("", "trash", "ghost", tooltip="Delete this run record")
        self.delete_btn.clicked.connect(self._delete_selected)
        for widget in (self.stop_btn, self.force_btn, self.resume_btn, self.open_btn, self.merge_btn,
                       self.eval_btn, self.delete_btn):
            actions.addWidget(widget)
        actions.addStretch(1)
        detail_layout.addLayout(actions)

        self.detail_tabs = QTabWidget()
        self.detail_tabs.setDocumentMode(True)
        progress_page = QWidget()
        progress_layout = QVBoxLayout(progress_page)
        progress_layout.setContentsMargins(0, 8, 0, 0)
        progress_layout.setSpacing(8)
        self.chart = LossChart()
        progress_layout.addWidget(self.chart, 3)
        progress_layout.addWidget(label("LOGS", "eyebrow"))
        self.log_view = QPlainTextEdit()
        self.log_view.setReadOnly(True)
        self.log_view.setMaximumBlockCount(4000)
        self.log_view.setPlaceholderText("Training output appears here.")
        progress_layout.addWidget(self.log_view, 2)
        self.detail_tabs.addTab(progress_page, "Progress")

        checkpoints_page = QWidget()
        checkpoints_layout = QVBoxLayout(checkpoints_page)
        checkpoints_layout.setContentsMargins(0, 8, 0, 0)
        self.checkpoints = _table(["Step", "Size", "Created", "Path"], 3)
        self.checkpoints.doubleClicked.connect(lambda _i: self._open_checkpoint())
        checkpoints_layout.addWidget(self.checkpoints)
        self.detail_tabs.addTab(checkpoints_page, "Checkpoints")

        details_page = QWidget()
        details_layout = QVBoxLayout(details_page)
        details_layout.setContentsMargins(0, 8, 0, 0)
        self.details_view = QPlainTextEdit()
        self.details_view.setReadOnly(True)
        self.details_view.setPlaceholderText("Run manifest and recipe.")
        details_layout.addWidget(self.details_view)
        self.detail_tabs.addTab(details_page, "Manifest")
        detail_layout.addWidget(self.detail_tabs, 1)
        splitter.addWidget(detail)
        splitter.setStretchFactor(1, 1)
        return page

    def _build_new_run_tab(self) -> QWidget:
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        container = QWidget()
        layout = QVBoxLayout(container)
        layout.setContentsMargins(0, 10, 0, 10)
        layout.setSpacing(10)
        scroll.setWidget(container)

        # environment
        env_panel = Panel()
        env_layout = QVBoxLayout(env_panel)
        env_layout.setContentsMargins(16, 12, 16, 12)
        env_layout.setSpacing(6)
        env_layout.addWidget(label("TRAINING ENVIRONMENT", "eyebrow"))
        row = QHBoxLayout()
        self.env_combo = QComboBox()
        self.env_combo.setMinimumWidth(220)
        self.env_combo.currentIndexChanged.connect(self._on_environment_changed)
        row.addWidget(self.env_combo, 1)
        manage_btn = button("Manage environments…", "sliders", "ghost")
        manage_btn.clicked.connect(self.ctx.open_settings)
        row.addWidget(manage_btn)
        check_btn = button("Check dependencies", "refresh", "ghost")
        check_btn.clicked.connect(self._check_dependencies)
        row.addWidget(check_btn)
        env_layout.addLayout(row)
        self.env_status = label("", "faint", wrap=True)
        env_layout.addWidget(self.env_status)
        layout.addWidget(env_panel)

        # dataset
        dataset_panel = Panel()
        dataset_layout = QVBoxLayout(dataset_panel)
        dataset_layout.setContentsMargins(16, 12, 16, 12)
        dataset_layout.setSpacing(6)
        dataset_layout.addWidget(label("DATASET", "eyebrow"))
        row = QHBoxLayout()
        self.dataset_path = QLineEdit()
        self.dataset_path.setPlaceholderText("JSONL, JSON, CSV, Parquet, TXT or Markdown")
        self.dataset_path.textChanged.connect(self._on_dataset_path_changed)
        row.addWidget(self.dataset_path, 1)
        browse = button("", "folder", "ghost", tooltip="Choose a dataset file")
        browse.clicked.connect(self._browse_dataset)
        row.addWidget(browse)
        inspect = button("Inspect", "eye", "ghost")
        inspect.clicked.connect(self._inspect_dataset)
        row.addWidget(inspect)
        dataset_layout.addLayout(row)
        self.format_help = label(FORMAT_HELP["sft"], "faint", wrap=True)
        dataset_layout.addWidget(self.format_help)
        self.dataset_report_label = label("Choose a dataset to see row counts, duplicates and previews.", "faint",
                                          wrap=True)
        dataset_layout.addWidget(self.dataset_report_label)
        self.dataset_preview = QPlainTextEdit()
        self.dataset_preview.setReadOnly(True)
        self.dataset_preview.setMaximumHeight(110)
        self.dataset_preview.setPlaceholderText("Short previews stay on this machine.")
        dataset_layout.addWidget(self.dataset_preview)
        layout.addWidget(dataset_panel)

        # model
        model_panel = Panel()
        model_layout = QVBoxLayout(model_panel)
        model_layout.setContentsMargins(16, 12, 16, 12)
        model_layout.setSpacing(6)
        model_layout.addWidget(label("BASE MODEL", "eyebrow"))
        row = QHBoxLayout()
        self.model_combo = QComboBox()
        self.model_combo.setMinimumWidth(240)
        self.model_combo.currentIndexChanged.connect(self._on_model_combo)
        row.addWidget(self.model_combo, 1)
        self.model_id = QLineEdit()
        self.model_id.setPlaceholderText("Hub repo id or local model folder")
        self.model_id.textEdited.connect(lambda: self.model_combo.setCurrentIndex(0))
        row.addWidget(self.model_id, 2)
        browse_model = button("", "folder", "ghost", tooltip="Choose a local model folder")
        browse_model.clicked.connect(self._browse_model)
        row.addWidget(browse_model)
        model_layout.addLayout(row)
        advanced = QFormLayout()
        advanced.setVerticalSpacing(6)
        self.revision = QLineEdit()
        self.revision.setPlaceholderText("main")
        advanced.addRow("Revision", self.revision)
        self.trust_remote = QCheckBox("Allow remote code from this model")
        advanced.addRow("", self.trust_remote)
        model_layout.addLayout(advanced)
        layout.addWidget(model_panel)

        # method + parameters
        methods = QHBoxLayout()
        methods.setSpacing(10)
        method_panel = Panel()
        method_layout = QFormLayout(method_panel)
        method_layout.setContentsMargins(16, 12, 16, 12)
        method_layout.setVerticalSpacing(6)
        method_layout.addRow(label("METHOD", "eyebrow"))
        self.mode_combo = QComboBox()
        for text, value in MODES:
            self.mode_combo.addItem(text, value)
        self.mode_combo.currentIndexChanged.connect(self._update_mode_fields)
        method_layout.addRow("Training mode", self.mode_combo)
        self.lora_rank = QSpinBox()
        self.lora_rank.setRange(1, 512)
        self.lora_rank.setValue(16)
        method_layout.addRow("LoRA rank", self.lora_rank)
        self.lora_alpha = QSpinBox()
        self.lora_alpha.setRange(1, 1024)
        self.lora_alpha.setValue(32)
        method_layout.addRow("LoRA alpha", self.lora_alpha)
        self.lora_dropout = QDoubleSpinBox()
        self.lora_dropout.setRange(0.0, 0.9)
        self.lora_dropout.setSingleStep(0.05)
        self.lora_dropout.setValue(0.05)
        method_layout.addRow("LoRA dropout", self.lora_dropout)
        self.lora_targets = QLineEdit(", ".join(("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj",
                                                 "down_proj")))
        method_layout.addRow("Target modules", self.lora_targets)
        # preference optimization (DPO/KTO)
        self.pref_adapter = QComboBox()
        for text, value in PREFERENCE_ADAPTERS:
            self.pref_adapter.addItem(text, value)
        self.pref_adapter.setToolTip("Adapters use the base model (adapter disabled) as the reference; full weights "
                                     "keep a frozen copy of the model in memory.")
        self.pref_adapter.currentIndexChanged.connect(self._update_mode_fields)
        method_layout.addRow("Preference weights", self.pref_adapter)
        self.pref_beta = QDoubleSpinBox()
        self.pref_beta.setDecimals(3)
        self.pref_beta.setRange(0.001, 10.0)
        self.pref_beta.setSingleStep(0.05)
        self.pref_beta.setValue(0.1)
        self.pref_beta.setToolTip("How far the model may move away from the reference (higher = closer).")
        method_layout.addRow("Beta", self.pref_beta)
        self.pref_loss = QComboBox()
        method_layout.addRow("Loss type", self.pref_loss)
        self.pref_prompt = QSpinBox()
        self.pref_prompt.setRange(16, 32768)
        self.pref_prompt.setSingleStep(64)
        self.pref_prompt.setValue(512)
        method_layout.addRow("Max prompt length", self.pref_prompt)
        self.kto_desirable = QDoubleSpinBox()
        self.kto_desirable.setRange(0.01, 100.0)
        self.kto_desirable.setSingleStep(0.1)
        self.kto_desirable.setValue(1.0)
        method_layout.addRow("Good example weight", self.kto_desirable)
        self.kto_undesirable = QDoubleSpinBox()
        self.kto_undesirable.setRange(0.01, 100.0)
        self.kto_undesirable.setSingleStep(0.1)
        self.kto_undesirable.setValue(1.0)
        method_layout.addRow("Bad example weight", self.kto_undesirable)
        # backend
        self.backend_combo = QComboBox()
        self.backend_combo.addItem("Transformers (PyTorch)", "transformers")
        if mlx_supported():  # MLX is offered on Apple Silicon only
            self.backend_combo.addItem("MLX (Apple Silicon)", "mlx")
        self.backend_combo.setToolTip("MLX trains LoRA adapters natively on Apple Silicon.")
        self.backend_combo.currentIndexChanged.connect(self._update_mode_fields)
        method_layout.addRow("Backend", self.backend_combo)
        self.mlx_layers = QSpinBox()
        self.mlx_layers.setRange(0, 512)
        self.mlx_layers.setSpecialValueText("All")
        self.mlx_layers.setValue(16)
        self.mlx_layers.setToolTip("Transformer blocks to adapt, counted from the top (All = every block).")
        method_layout.addRow("MLX layers", self.mlx_layers)
        self.mlx_fuse = QCheckBox("Fuse the adapter into a full MLX model")
        method_layout.addRow("", self.mlx_fuse)
        methods.addWidget(method_panel, 1)

        params_panel = Panel()
        params_layout = QFormLayout(params_panel)
        params_layout.setContentsMargins(16, 12, 16, 12)
        params_layout.setVerticalSpacing(6)
        params_layout.addRow(label("PARAMETERS", "eyebrow"))
        self.output_name = QLineEdit("noelle-lora")
        params_layout.addRow("Output name", self.output_name)
        self.epochs = QDoubleSpinBox()
        self.epochs.setRange(0.1, 100.0)
        self.epochs.setSingleStep(0.5)
        self.epochs.setValue(3.0)
        params_layout.addRow("Epochs", self.epochs)
        self.learning_rate = QDoubleSpinBox()
        self.learning_rate.setDecimals(8)
        self.learning_rate.setRange(1e-7, 1e-2)
        self.learning_rate.setSingleStep(1e-5)
        self.learning_rate.setValue(2e-4)
        params_layout.addRow("Learning rate", self.learning_rate)
        self.batch_size = QSpinBox()
        self.batch_size.setRange(1, 128)
        params_layout.addRow("Batch size", self.batch_size)
        self.grad_accum = QSpinBox()
        self.grad_accum.setRange(1, 512)
        self.grad_accum.setValue(8)
        params_layout.addRow("Gradient accumulation", self.grad_accum)
        self.max_seq = QSpinBox()
        self.max_seq.setRange(128, 32768)
        self.max_seq.setSingleStep(256)
        self.max_seq.setValue(1024)
        params_layout.addRow("Max sequence length", self.max_seq)
        self.precision = QComboBox()
        for text, value in (("Auto", "auto"), ("bf16", "bf16"), ("fp16", "fp16"), ("fp32", "fp32")):
            self.precision.addItem(text, value)
        params_layout.addRow("Precision", self.precision)
        self.save_steps = QSpinBox()
        self.save_steps.setRange(1, 100000)
        self.save_steps.setValue(100)
        params_layout.addRow("Save every N steps", self.save_steps)
        self.validation_ratio = QDoubleSpinBox()
        self.validation_ratio.setRange(0.0, 0.5)
        self.validation_ratio.setSingleStep(0.05)
        self.validation_ratio.setValue(0.1)
        params_layout.addRow("Validation split", self.validation_ratio)
        self.dedupe = QCheckBox("Remove duplicate rows")
        self.dedupe.setChecked(True)
        self.trim_long = QCheckBox("Trim samples longer than the sequence limit")
        params_layout.addRow("", self.dedupe)
        params_layout.addRow("", self.trim_long)
        self.grad_checkpoint = QCheckBox("Gradient checkpointing (saves memory)")
        self.grad_checkpoint.setChecked(True)
        params_layout.addRow("", self.grad_checkpoint)
        self.num_gpus = QSpinBox()
        self.num_gpus.setRange(1, 1)
        self.num_gpus.setToolTip("Several NVIDIA GPUs train with DDP: one full model copy per GPU and a larger "
                                 "effective batch.")
        self.num_gpus.valueChanged.connect(lambda _value: self._refresh_plan())
        params_layout.addRow("GPUs", self.num_gpus)
        methods.addWidget(params_panel, 1)
        layout.addLayout(methods)

        # plan + start
        plan_panel = Panel()
        plan_layout = QVBoxLayout(plan_panel)
        plan_layout.setContentsMargins(16, 12, 16, 12)
        plan_layout.setSpacing(6)
        plan_head = QHBoxLayout()
        plan_head.addWidget(label("HARDWARE PLAN", "eyebrow"), 1)
        plan_btn = button("Refresh plan", "refresh", "ghost")
        plan_btn.clicked.connect(self._refresh_plan)
        plan_head.addWidget(plan_btn)
        self.recommend_btn = button("Apply recommendation", "check", "ghost")
        self.recommend_btn.clicked.connect(self._apply_recommendation)
        self.recommend_btn.setEnabled(False)
        plan_head.addWidget(self.recommend_btn)
        plan_layout.addLayout(plan_head)
        self.plan_risk = label("Choose a model and dataset to estimate memory and time.", "faint", wrap=True)
        plan_layout.addWidget(self.plan_risk)
        self.plan_notes = label("", "faint", wrap=True)
        plan_layout.addWidget(self.plan_notes)
        self.form_error = ErrorLine()
        plan_layout.addWidget(self.form_error)
        row = QHBoxLayout()
        self.load_recipe_btn = button("Load recipe", "upload", "ghost")
        self.load_recipe_btn.clicked.connect(self._load_recipe)
        save_recipe_btn = button("Save recipe", "download", "ghost")
        save_recipe_btn.clicked.connect(self._save_recipe)
        row.addWidget(self.load_recipe_btn)
        row.addWidget(save_recipe_btn)
        row.addStretch(1)
        self.start_btn = button("Start training", "play", "primary")
        self.start_btn.clicked.connect(self._start_training)
        row.addWidget(self.start_btn)
        plan_layout.addLayout(row)
        self.start_status = label("", "faint", wrap=True)
        plan_layout.addWidget(self.start_status)
        layout.addWidget(plan_panel)
        layout.addWidget(self._build_autotune_panel())
        layout.addStretch(1)
        self._update_mode_fields()
        return scroll

    def _build_autotune_panel(self) -> QWidget:
        panel = Panel()
        panel_layout = QVBoxLayout(panel)
        panel_layout.setContentsMargins(16, 12, 16, 12)
        panel_layout.setSpacing(6)
        panel_layout.addWidget(label("AUTO-TUNE", "eyebrow"))
        panel_layout.addWidget(label(
            "Runs a few short trial runs one after another (learning rate × LoRA rank), compares their validation "
            "loss and proposes the best settings. It never starts the full run by itself: you confirm it.",
            "faint", wrap=True))
        form = QFormLayout()
        form.setVerticalSpacing(6)
        self.autotune_rates = QLineEdit("5e-5, 1e-4, 2e-4")
        form.addRow("Learning rates", self.autotune_rates)
        self.autotune_ranks = QLineEdit("8, 16")
        form.addRow("LoRA ranks", self.autotune_ranks)
        self.autotune_steps = QSpinBox()
        self.autotune_steps.setRange(1, 10000)
        self.autotune_steps.setValue(30)
        form.addRow("Steps per trial", self.autotune_steps)
        self.autotune_samples = QSpinBox()
        self.autotune_samples.setRange(1, 100000)
        self.autotune_samples.setValue(64)
        form.addRow("Validation samples", self.autotune_samples)
        panel_layout.addLayout(form)
        row = QHBoxLayout()
        self.autotune_btn = button("Run trials", "activity", "ghost")
        self.autotune_btn.clicked.connect(self._start_autotune)
        self.autotune_cancel_btn = button("Cancel trials", "stop", "ghost")
        self.autotune_cancel_btn.clicked.connect(self._cancel_autotune)
        self.autotune_cancel_btn.setEnabled(False)
        self.autotune_launch_btn = button("Start full run with the best settings…", "play", "primary")
        self.autotune_launch_btn.clicked.connect(self._launch_autotune_best)
        self.autotune_launch_btn.setEnabled(False)
        row.addWidget(self.autotune_btn)
        row.addWidget(self.autotune_cancel_btn)
        row.addStretch(1)
        row.addWidget(self.autotune_launch_btn)
        panel_layout.addLayout(row)
        self.autotune_table = _table(["Rank", "Learning rate", "LoRA rank", "Status", "Validation loss", "Run"], 5)
        self.autotune_table.setMinimumHeight(150)
        panel_layout.addWidget(self.autotune_table)
        self.autotune_status = label("", "faint", wrap=True)
        panel_layout.addWidget(self.autotune_status)
        return panel

    def _build_dataset_tab(self) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(0, 10, 0, 0)
        layout.setSpacing(8)
        panel = Panel()
        panel_layout = QVBoxLayout(panel)
        panel_layout.setContentsMargins(16, 12, 16, 12)
        panel_layout.setSpacing(8)
        panel_layout.addWidget(label("DATASET STUDIO", "eyebrow"))
        panel_layout.addWidget(label("Normalize ChatML, instruction, query and plain-text rows locally. Names are "
                                     "hashed and counts are saved with the run; dataset contents are not written to logs.",
                                     "faint", wrap=True))
        row = QHBoxLayout()
        self.studio_path = QLineEdit()
        self.studio_path.setPlaceholderText("Choose a dataset file")
        row.addWidget(self.studio_path, 1)
        browse = button("", "folder", "ghost", tooltip="Choose a dataset file")
        browse.clicked.connect(self._browse_studio_dataset)
        row.addWidget(browse)
        inspect = button("Inspect", "eye", "ghost")
        inspect.clicked.connect(self._inspect_studio_dataset)
        row.addWidget(inspect)
        prepare = button("Prepare split", "layers", "ghost")
        prepare.clicked.connect(self._prepare_studio_dataset)
        row.addWidget(prepare)
        use_btn = button("Use in new run", "wand", "primary")
        use_btn.clicked.connect(self._use_studio_dataset)
        row.addWidget(use_btn)
        panel_layout.addLayout(row)
        self.studio_report_label = label("", "faint", wrap=True)
        panel_layout.addWidget(self.studio_report_label)
        self.studio_preview = QPlainTextEdit()
        self.studio_preview.setReadOnly(True)
        panel_layout.addWidget(self.studio_preview, 1)
        layout.addWidget(panel, 1)
        layout.addWidget(self._build_synth_panel())
        return page

    def _build_synth_panel(self) -> QWidget:
        panel = Panel()
        panel_layout = QVBoxLayout(panel)
        panel_layout.setContentsMargins(16, 12, 16, 12)
        panel_layout.setSpacing(6)
        panel_layout.addWidget(label("SYNTHETIC DATA", "eyebrow"))
        panel_layout.addWidget(label(
            "Generate question/answer pairs from your documents with a local model. The result is ChatML JSONL "
            "for Prepare split; samples are never written to logs.", "faint", wrap=True))
        columns = QHBoxLayout()
        columns.setSpacing(10)
        documents = QVBoxLayout()
        self.synth_docs = QListWidget()
        self.synth_docs.setMaximumHeight(110)
        documents.addWidget(self.synth_docs)
        doc_buttons = QHBoxLayout()
        add_docs = button("Add documents…", "upload", "ghost")
        add_docs.clicked.connect(self._add_synth_documents)
        clear_docs = button("Clear", "trash", "ghost")
        clear_docs.clicked.connect(self.synth_docs.clear)
        doc_buttons.addWidget(add_docs)
        doc_buttons.addWidget(clear_docs)
        doc_buttons.addStretch(1)
        documents.addLayout(doc_buttons)
        columns.addLayout(documents, 1)
        form = QFormLayout()
        form.setVerticalSpacing(6)
        self.synth_model = QComboBox()
        self.synth_model.setMinimumWidth(220)
        form.addRow("Local model", self.synth_model)
        self.synth_pairs_per_chunk = QSpinBox()
        self.synth_pairs_per_chunk.setRange(1, 20)
        self.synth_pairs_per_chunk.setValue(3)
        form.addRow("Pairs per chunk", self.synth_pairs_per_chunk)
        self.synth_max_chunks = QSpinBox()
        self.synth_max_chunks.setRange(0, 100000)
        self.synth_max_chunks.setSpecialValueText("All")
        form.addRow("Chunks", self.synth_max_chunks)
        self.synth_language = QComboBox()
        for text, value in SYNTH_LANGUAGES:
            self.synth_language.addItem(text, value)
        form.addRow("Language check", self.synth_language)
        self.synth_dpo = QCheckBox("Also write DPO preference pairs")
        form.addRow("", self.synth_dpo)
        self.synth_cloud = QCheckBox("Use a cloud provider instead (sends document excerpts)")
        self.synth_cloud.setChecked(False)
        self.synth_cloud.toggled.connect(self._on_synth_cloud_toggled)
        form.addRow("", self.synth_cloud)
        cloud_row = QHBoxLayout()
        self.synth_provider = QComboBox()
        self.synth_provider.addItem("OpenAI", "openai")
        self.synth_provider.addItem("OpenRouter", "openrouter")
        self.synth_cloud_model = QLineEdit()
        self.synth_cloud_model.setPlaceholderText("provider model (optional)")
        cloud_row.addWidget(self.synth_provider)
        cloud_row.addWidget(self.synth_cloud_model, 1)
        form.addRow("Cloud", cloud_row)
        columns.addLayout(form, 1)
        panel_layout.addLayout(columns)
        row = QHBoxLayout()
        self.synth_output = QLineEdit()
        self.synth_output.setPlaceholderText("Output JSONL")
        row.addWidget(self.synth_output, 1)
        browse = button("", "folder", "ghost", tooltip="Choose where to save the dataset")
        browse.clicked.connect(self._browse_synth_output)
        row.addWidget(browse)
        self.synth_btn = button("Generate", "wand", "primary")
        self.synth_btn.clicked.connect(self._start_synth)
        self.synth_cancel_btn = button("Cancel", "stop", "ghost")
        self.synth_cancel_btn.clicked.connect(self._cancel_synth)
        self.synth_cancel_btn.setEnabled(False)
        self.synth_use_btn = button("Inspect result", "eye", "ghost")
        self.synth_use_btn.clicked.connect(self._use_synth_output)
        self.synth_use_btn.setEnabled(False)
        for widget in (self.synth_btn, self.synth_cancel_btn, self.synth_use_btn):
            row.addWidget(widget)
        panel_layout.addLayout(row)
        self.synth_progress = QProgressBar()
        self.synth_progress.setRange(0, 1)
        self.synth_progress.setValue(0)
        panel_layout.addWidget(self.synth_progress)
        self.synth_status = label("", "faint", wrap=True)
        panel_layout.addWidget(self.synth_status)
        self._on_synth_cloud_toggled(False)
        return panel

    # ----------------------------------------------------------- lifecycle
    def start(self) -> None:
        self.refresh_runs()
        self.refresh_environments()
        self.refresh_models()
        if not self._selected_run_id and self.run_list.count():
            self.run_list.setCurrentRow(0)
        if self._cuda_gpus is None:
            self._cuda_gpus = []
            from noelle.training.distributed import list_cuda_gpus

            runner().submit(list_cuda_gpus, on_result=self._gpus_detected)

    def _gpus_detected(self, gpus: list[Any]) -> None:
        self._cuda_gpus = list(gpus or [])
        count = max(len(self._cuda_gpus), 1)
        self.num_gpus.setRange(1, count)
        self.num_gpus.setToolTip(f"{len(self._cuda_gpus)} CUDA GPU(s) detected. Several GPUs train with DDP: one "
                                 "full model copy per GPU and a larger effective batch."
                                 if len(self._cuda_gpus) > 1 else "Multi-GPU training needs two or more NVIDIA GPUs.")
        self._update_mode_fields()

    def on_activated(self) -> None:
        self.start()

    def on_library_changed(self) -> None:
        self.refresh_models()

    def shutdown(self) -> None:
        if self._synth_cancel is not None:
            self._cancel_synth()
        if self._autotune is not None:
            self._autotune.dispose()
        if self.manager is not None:
            self.manager.shutdown()

    # --------------------------------------------------------------- runs
    def refresh_runs(self, select: str | None = None) -> None:
        self._update_start_state()
        if self.manager is None:
            self.run_hint.setText("The training service is unavailable.")
            return
        runs = self.manager.list_runs(200)
        chosen = select or self._selected_run_id
        self.run_list.blockSignals(True)
        self.run_list.clear()
        for run in runs:
            item = QListWidgetItem(self._run_item_text(run))
            item.setData(Qt.ItemDataRole.UserRole, run["id"])
            item.setToolTip(f"{run['id']}\n{run.get('model_id') or ''}")
            self.run_list.addItem(item)
        self.run_list.blockSignals(False)
        self.run_hint.setText("" if runs else "No runs yet. Prepare a dataset and start your first local fine-tuning run.")
        if runs:
            index = next((i for i in range(self.run_list.count())
                          if self.run_list.item(i).data(Qt.ItemDataRole.UserRole) == chosen), 0)
            self.run_list.blockSignals(True)
            self.run_list.setCurrentRow(index)
            self.run_list.blockSignals(False)
            self._selected_run_id = self.run_list.item(index).data(Qt.ItemDataRole.UserRole)
            self._render_run()
        else:
            self._selected_run_id = None
            self.run_title.setText("No training run selected")
            self.run_meta.setText("Select a run to see its progress, checkpoints and logs.")
            self.run_error.clear()
            self._render_empty_details()

    @staticmethod
    def _run_item_text(run: dict[str, Any]) -> str:
        status = STATUS_LABELS.get(str(run.get("status")), str(run.get("status") or "unknown"))
        name = run.get("name") or run.get("output_name") or run["id"]
        traits = _run_traits(run)
        kind = (run.get("mode") or "") + (" · MLX" if traits.backend == "mlx" else "")
        kind += " · trial" if traits.trial else ""
        return f"{name}\n{status} · {kind} · {time_ago(run.get('created_at'))}"

    def _update_run_item(self, run_id: str) -> None:
        run = self.manager.get(run_id) if self.manager is not None else None
        if run is None:
            return
        for index in range(self.run_list.count()):
            item = self.run_list.item(index)
            if item.data(Qt.ItemDataRole.UserRole) == run_id:
                item.setText(self._run_item_text(run))
                break

    def _update_start_state(self) -> None:
        if not hasattr(self, "start_btn") or self.manager is None:
            return
        tuning = self._autotune is not None and self._autotune.running
        busy = self._starting or tuning or self.manager.has_active_run()
        self.start_btn.setEnabled(not busy)
        self.start_btn.setToolTip("Auto-tune trials are running." if tuning else
                                  "Another training run is active. Stop it before starting a new one."
                                  if busy and not self._starting else "Start training in a dedicated worker process.")
        if hasattr(self, "autotune_btn"):
            self.autotune_btn.setEnabled(not busy)
            self.autotune_cancel_btn.setEnabled(tuning)
            best = self._autotune.best() if self._autotune is not None and not tuning else None
            self.autotune_launch_btn.setEnabled(best is not None and not busy)

    def _on_job_added(self, run_id: str) -> None:
        self.refresh_runs(select=run_id)
        self.ctx.toast(f"Training run {run_id} started.", "info")

    def _on_job_updated(self, run_id: str) -> None:
        self._update_start_state()
        self._update_run_item(run_id)
        if run_id == self._selected_run_id:
            self._render_pending = True
            if not self._render_timer.isActive():
                self._render_timer.start()

    def _render_later(self) -> None:
        if self._render_pending:
            self._render_pending = False
            self._render_run()

    def _on_job_finished(self, run_id: str, ok: bool) -> None:
        self._update_start_state()
        self._update_run_item(run_id)
        if run_id == self._selected_run_id:
            self._render_pending = False
            self._render_timer.stop()
            self._render_run()
        run = self.manager.get(run_id) if self.manager is not None else None
        if ok:
            self.ctx.toast(f"Training completed: {run_id}", "success")
        elif run is not None and run.get("status") in ("failed", "oom"):
            self.ctx.toast(f"Training failed: {run.get('error') or run_id}", "error")

    def _on_log_line(self, run_id: str, line: str) -> None:
        if run_id == self._selected_run_id:
            self.log_view.appendPlainText(line)

    def _on_run_selected(self) -> None:
        item = self.run_list.currentItem()
        if item is None:
            return
        self._selected_run_id = item.data(Qt.ItemDataRole.UserRole)
        self._render_run()

    def _render_empty_details(self) -> None:
        self.tile_status.set("—")
        self.tile_step.set("—")
        self.tile_loss.set("—")
        self.tile_eta.set("—")
        self.progress.setRange(0, 1)
        self.progress.setValue(0)
        self.chart.set_metrics([])
        self.log_view.clear()
        self._log_run_id = None
        self.checkpoints.setRowCount(0)
        self.details_view.clear()
        for widget in (self.stop_btn, self.force_btn, self.resume_btn, self.open_btn, self.merge_btn,
                       self.eval_btn, self.delete_btn):
            widget.setEnabled(False)

    def _render_run(self) -> None:
        if self.manager is None or not self._selected_run_id:
            return
        run = self.manager.get(self._selected_run_id)
        if run is None:
            return
        status = str(run.get("status") or "")
        self.run_title.setText(str(run.get("name") or run.get("output_name") or run["id"]))
        active = self.manager.is_active(run["id"])
        mode = run.get("mode") or ""
        created = time_ago(run.get("created_at"))
        self.run_meta.setText(f"{STATUS_LABELS.get(status, status)} · {mode} · {run.get('model_id') or '—'} · "
                              f"started {created}")
        if run.get("error") and status in ("failed", "oom", "interrupted"):
            self.run_error.set_error(str(run["error"]),
                                     "Resume from the latest checkpoint, or lower batch size / sequence length.")
        else:
            self.run_error.clear()

        step = int(run.get("step") or 0)
        total = int(run.get("total_steps") or 0)
        progress_text = f"{step:,} / {total:,}" if total else f"{step:,}"
        self.tile_status.set(STATUS_LABELS.get(status, status), f"updated {time_ago(run.get('finished_at') or run.get('started_at'))}")
        self.tile_step.set(progress_text, f"epoch {run.get('epoch') or 0:.2f}" if run.get("epoch") else "")
        loss = run.get("loss")
        self.tile_loss.set(f"{loss:.4f}" if isinstance(loss, (int, float)) else "—",
                           f"{run.get('tokens_per_second'):.1f} tok/s" if run.get("tokens_per_second") else "")
        self.progress.setRange(0, max(total, 1))
        self.progress.setValue(min(step, max(total, 1)))
        self.progress.setFormat(f"{min(step, total):,} / {total:,} steps" if total else "Preparing…")

        if status in ("training", "stopping") and total and 0 < step < total and run.get("started_at"):
            elapsed = max(time.time() - float(run["started_at"]), 1.0)
            remaining = elapsed / step * (total - step)
            self.tile_eta.set(human_duration(remaining))
        elif status == "completed":
            self.tile_eta.set("Done")
        else:
            self.tile_eta.set("—")

        self.chart.set_metrics(self.manager.metrics(run["id"]) if self.manager else [])
        if self._log_run_id != run["id"]:
            self.log_view.setPlainText(self.manager.logs(run["id"]) if self.manager else "")
            self._log_run_id = run["id"]
        self._render_checkpoints(run)
        manifest = run.get("manifest") or {}
        details = {"run": {k: v for k, v in run.items() if k not in ("config", "manifest")},
                   "config": run.get("config") or {}, "manifest": manifest}
        self.details_view.setPlainText(json.dumps(details, indent=2, default=str))

        self.stop_btn.setEnabled(active and status != "stopping")
        self.force_btn.setEnabled(active)
        checkpoints = self.manager.checkpoints(run["id"]) if self.manager else []
        self.resume_btn.setEnabled(not active and bool(checkpoints)
                                   and status in ("stopped", "interrupted", "failed", "oom"))
        output = str(run.get("output_path") or "")
        traits = _run_traits(run)
        exists = bool(output) and Path(output).exists()
        fused = str(manifest.get("fused_path") or "")
        self.open_btn.setEnabled(exists)
        self.merge_btn.setEnabled(exists and (traits.uses_lora or traits.backend == "mlx"))
        self.merge_btn.setToolTip("Fuse the MLX adapter into a full MLX model" if traits.backend == "mlx"
                                  else "Merge the LoRA adapter into a full checkpoint for inference")
        self.eval_btn.setEnabled((exists and not traits.uses_lora and traits.backend != "mlx")
                                 or (bool(fused) and Path(fused).exists()))
        self.delete_btn.setEnabled(not active)

    def _render_checkpoints(self, run: dict[str, Any]) -> None:
        rows = self.manager.checkpoints(run["id"]) if self.manager else []
        self.checkpoints.setRowCount(len(rows))
        for index, checkpoint in enumerate(rows):
            self.checkpoints.setItem(index, 0, QTableWidgetItem(str(checkpoint.get("step") or "—")))
            self.checkpoints.setItem(index, 1, QTableWidgetItem(human_bytes(checkpoint.get("size_bytes"))))
            self.checkpoints.setItem(index, 2, QTableWidgetItem(time_ago(checkpoint.get("created_at"))))
            item = QTableWidgetItem(str(checkpoint.get("path") or ""))
            item.setData(Qt.ItemDataRole.UserRole, checkpoint.get("path"))
            self.checkpoints.setItem(index, 3, item)

    def _stop_selected(self, force: bool) -> None:
        if not self._selected_run_id or self.manager is None:
            return
        self.manager.stop(self._selected_run_id, force=force)
        self.ctx.toast("Stopping the training worker…" if not force else "Terminating the training worker…", "info")
        self._render_run()

    def _resume_selected(self) -> None:
        if not self._selected_run_id or self.manager is None:
            return
        try:
            self.manager.resume(self._selected_run_id)
        except ConfigError as exc:
            self.banner.set_error(str(exc))
            return
        self.ctx.toast("Resuming from the latest checkpoint.", "info")
        self.refresh_runs(select=self._selected_run_id)

    def _open_output(self) -> None:
        if not self._selected_run_id or self.manager is None:
            return
        run = self.manager.get(self._selected_run_id) or {}
        path = Path(str(run.get("output_path") or ""))
        if path.is_dir():
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(path)))

    def _open_checkpoint(self) -> None:
        row = self.checkpoints.currentRow()
        if row < 0:
            return
        item = self.checkpoints.item(row, 3)
        path = Path(str(item.data(Qt.ItemDataRole.UserRole) or "")) if item else Path()
        if path.is_dir():
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(path)))

    def _delete_selected(self) -> None:
        if not self._selected_run_id or self.manager is None:
            return
        answer = QMessageBox.question(
            self, "Delete training run?",
            "Remove this run from Training Studio? Checkpoints and the trained model stay on disk.",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No)
        if answer != QMessageBox.StandardButton.Yes:
            return
        self.manager.store.delete(self._selected_run_id)
        self._selected_run_id = None
        self.refresh_runs()

    # ------------------------------------------------------------ merge/eval
    def _merge_selected(self) -> None:
        if not self._selected_run_id or self.manager is None:
            return
        run = self.manager.get(self._selected_run_id) or {}
        config = run.get("config") or {}
        model = config.get("model") or {}
        base = str(model.get("local_path") or "")
        if not base:
            from noelle.runtime.hub_cache import cached_snapshot_path

            snapshot = cached_snapshot_path(str(model.get("id") or ""))
            base = str(snapshot) if snapshot else ""
        if not base or not Path(base).exists():
            self.banner.set_error("The base model is not available locally.",
                                  "Download it on Discover first so the merge stays offline.")
            return
        output = str(run.get("output_path") or "")
        traits = _run_traits(run)
        mlx = traits.backend == "mlx"
        target = Path(self.manager.store.run_dir(run["id"])) / "exports" / f"{run.get('output_name')}-merged"
        self.merge_btn.setEnabled(False)
        self.ctx.toast("Fusing the MLX adapter into a full model…" if mlx
                       else "Merging the adapter into a full checkpoint…", "info")

        def work() -> str:
            return self.manager.merge(base, output, str(target), backend="mlx" if mlx else "transformers")

        def done(path: str) -> None:
            from noelle.app.services.model_registry import ModelRecord

            if mlx:
                repo = self.manager.register_mlx_model(run["id"], path, traits.output_name, str(model.get("id") or ""))
                if repo:
                    self.ctx.toast(f"Fused MLX model added to the library as {repo}", "success")
                self._render_run()
                return
            repo_id = f"trained/{Path(path).name}"
            size = sum(item.stat().st_size for item in Path(path).rglob("*") if item.is_file())
            self.ctx.registry.upsert_model(ModelRecord(
                repo_id=repo_id, pipeline_tag="text-generation", local_path=path, source="local",
                base_model=str(model.get("id") or "") or None, size_bytes=size, engine="transformers",
                metadata={"training_run": run["id"], "merged": True}))
            self.ctx.toast(f"Merged model added to the library as {repo_id}", "success")
            self._render_run()

        runner().submit(work, on_result=done,
                        on_error=lambda message: self.banner.set_error(f"Merge failed: {message}"),
                        on_finished=lambda: self._render_run())

    def _evaluate_selected(self) -> None:
        if not self._selected_run_id or self.manager is None:
            return
        run = self.manager.get(self._selected_run_id) or {}
        name = f"trained/{run.get('output_name') or run['id']}"
        if _run_traits(run).backend == "mlx":
            name += "-mlx"
        self.ctx.navigate("evaluate")
        page = self.ctx.extras.get("evaluate_page")
        if page is None:
            self.ctx.toast("Open Evaluate and select the trained model.", "info")
            return
        page.set_checked([name])

    # --------------------------------------------------------------- new run
    def refresh_environments(self) -> None:
        if not hasattr(self, "env_combo"):
            return
        current = str(self.ctx.settings.get("training.environment") or "")
        self.env_combo.blockSignals(True)
        self.env_combo.clear()
        self.env_combo.addItem("App Python (bundled runtime)", "")
        try:
            environments = environment_manager.list_environments()
        except Exception:  # noqa: BLE001
            environments = []
        for environment in environments:
            if environment.get("status") == "incomplete":
                continue
            profiles = ", ".join(environment.get("profiles") or [])
            self.env_combo.addItem(f"{environment['name']}  ({profiles or 'base'})", environment["name"])
        index = self.env_combo.findData(current)
        self.env_combo.setCurrentIndex(index if index >= 0 else 0)
        self.env_combo.blockSignals(False)
        self._on_environment_changed()

    def _on_environment_changed(self) -> None:
        selected = self.env_combo.currentData() or ""
        if selected != str(self.ctx.settings.get("training.environment") or ""):
            self.ctx.settings.set("training.environment", selected or None)
        if selected:
            self.env_status.setText(f"Runs use the isolated environment “{selected}”. Its packages are checked by the "
                                    "training worker; QLoRA also needs the cuda-quant profile.")
        else:
            self.env_status.setText("Runs use the app's Python. For a clean install, create an environment with the "
                                    "training profile in Settings › Runtime environments.")

    def refresh_models(self) -> None:
        if not hasattr(self, "model_combo"):
            return
        self.model_combo.blockSignals(True)
        self.model_combo.clear()
        self.model_combo.addItem("Choose from the library…", None)
        try:
            records = [record for record in self.ctx.registry.list_models(only_existing=True)
                       if (record.family or tasks.TEXT) == tasks.TEXT]
        except Exception:  # noqa: BLE001
            records = []
        for record in records:
            payload = {"id": record.repo_id, "local_path": record.local_path, "param_count": record.param_count}
            self.model_combo.addItem(f"{record.display_name}  ·  {record.precision}", payload)
        self.model_combo.blockSignals(False)
        if hasattr(self, "synth_model"):
            current = self.synth_model.currentData()
            self.synth_model.clear()
            self.synth_model.addItem("Choose a downloaded text model…", None)
            for record in records:
                self.synth_model.addItem(record.display_name, record.repo_id)
            index = self.synth_model.findData(current)
            self.synth_model.setCurrentIndex(index if index >= 0 else 0)

    def _on_model_combo(self, index: int) -> None:
        payload = self.model_combo.itemData(index)
        if isinstance(payload, dict):
            self.model_id.setText(str(payload.get("local_path") or payload.get("id") or ""))
            self.model_combo.setToolTip(str(payload.get("id") or ""))

    def _browse_dataset(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, "Choose a training dataset", str(Path.home()),
            "Datasets (*.jsonl *.json *.csv *.parquet *.txt *.md *.markdown);;All files (*)")
        if path:
            self.dataset_path.setText(path)
            self._inspect_dataset()

    def _browse_studio_dataset(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, "Choose a dataset", str(Path.home()),
            "Datasets (*.jsonl *.json *.csv *.parquet *.txt *.md *.markdown);;All files (*)")
        if path:
            self.studio_path.setText(path)
            self._inspect_studio_dataset()

    def _browse_model(self) -> None:
        path = QFileDialog.getExistingDirectory(self, "Choose a local model folder", str(Path.home()))
        if path:
            self.model_id.setText(path)

    def _inspect_dataset(self) -> None:
        path = self.dataset_path.text().strip()
        if not path:
            self.form_error.set_error("Choose a dataset file first.")
            return
        if not Path(path).expanduser().is_file():
            self.form_error.set_error(f"Dataset not found: {path}")
            return
        self.dataset_report_label.setText("Inspecting dataset locally…")
        self.form_error.clear()
        mode = self._dataset_mode()
        self._inspected_mode = mode

        def done(report: DatasetReport) -> None:
            if self.dataset_path.text().strip() != path or self._dataset_mode() != mode:
                return
            self._dataset_report = report
            self.dataset_report_label.setText(_dataset_summary(report))
            preview = []
            for row in report.preview:
                preview.append(f"[{row.get('schema')}, {row.get('tokens')} tokens] {row.get('preview')}")
            self.dataset_preview.setPlainText("\n\n".join(preview) or "(no preview)")
            self._refresh_plan()

        runner().submit(analyze_dataset, path, max_seq_length=self.max_seq.value(),
                        validation_ratio=self.validation_ratio.value(), mode=mode,
                        max_prompt_length=self.pref_prompt.value(), on_result=done,
                        on_error=lambda message: self.dataset_report_label.setText(f"Could not read the dataset: {message}"))

    def _dataset_mode(self) -> str:
        mode = str(self.mode_combo.currentData() or "lora")
        return mode if mode in ("dpo", "kto") else "sft"

    def _inspect_studio_dataset(self) -> None:
        path = self.studio_path.text().strip()
        if not path:
            self.studio_report_label.setText("Choose a dataset file first.")
            return
        if not Path(path).expanduser().is_file():
            self.studio_report_label.setText(f"Dataset not found: {path}")
            return
        self.studio_report_label.setText("Inspecting dataset locally…")

        def done(report: DatasetReport) -> None:
            if self.studio_path.text().strip() != path:
                return
            self._studio_report = report
            self.studio_report_label.setText(_dataset_summary(report))
            preview = [f"[{row.get('schema')}, {row.get('tokens')} tokens] {row.get('preview')}"
                       for row in report.preview]
            self.studio_preview.setPlainText("\n\n".join(preview) or "(no preview)")

        runner().submit(analyze_dataset, path, on_result=done,
                        on_error=lambda message: self.studio_report_label.setText(f"Could not read the dataset: {message}"))

    def _use_studio_dataset(self) -> None:
        path = self.studio_path.text().strip()
        if path:
            self.dataset_path.setText(path)
            self.dataset_report_label.setText(self.studio_report_label.text())
            self.dataset_preview.setPlainText(self.studio_preview.toPlainText())
            self._dataset_report = self._studio_report
            self.tabs.setCurrentIndex(1)
            self._refresh_plan()

    def _prepare_studio_dataset(self) -> None:
        path = self.studio_path.text().strip()
        if not path or not Path(path).expanduser().is_file():
            self.studio_report_label.setText("Choose a dataset file first.")
            return
        output = QFileDialog.getExistingDirectory(self, "Choose a folder for the prepared dataset",
                                                  str(Path.home()))
        if not output:
            return
        self.studio_report_label.setText("Normalizing and splitting the dataset locally…")

        def done(prepared: Any) -> None:
            if self.studio_path.text().strip() != path:
                return
            self._studio_report = prepared.report
            self.studio_report_label.setText(
                _dataset_summary(prepared.report)
                + f"<br>Prepared: {prepared.train_path} and {prepared.validation_path}")

        runner().submit(prepare_dataset, path, str(Path(output) / "noelle-prepared"), max_seq_length=1024,
                        validation_ratio=0.1, on_result=done,
                        on_error=lambda message: self.studio_report_label.setText(
                            f"Could not prepare the dataset: {message}"))

    def _update_mode_fields(self) -> None:
        mode = str(self.mode_combo.currentData() or "lora")
        preference = mode in ("dpo", "kto")
        adapter = str(self.pref_adapter.currentData() or "lora") if preference else mode
        lora = adapter in ("lora", "qlora")
        for widget in (self.lora_rank, self.lora_alpha, self.lora_dropout, self.lora_targets):
            widget.setEnabled(lora)
        if adapter == "qlora":
            self.precision.setCurrentIndex(0)
        for widget in (self.pref_adapter, self.pref_beta, self.pref_loss, self.pref_prompt):
            widget.setEnabled(preference)
        for widget in (self.kto_desirable, self.kto_undesirable):
            widget.setEnabled(mode == "kto")
        losses = DPO_LOSS_TYPES if mode == "dpo" else KTO_LOSS_TYPES if mode == "kto" else ()
        if [self.pref_loss.itemData(i) for i in range(self.pref_loss.count())] != list(losses):
            current = self.pref_loss.currentData()
            self.pref_loss.blockSignals(True)
            self.pref_loss.clear()
            for loss in losses:
                self.pref_loss.addItem(loss, loss)
            index = self.pref_loss.findData(current)
            self.pref_loss.setCurrentIndex(index if index >= 0 else 0)
            self.pref_loss.blockSignals(False)
        if mode == "kto" and self.batch_size.value() < 2:
            self.batch_size.setValue(2)  # KTO's KL estimate needs other samples in the batch
        self.format_help.setText(FORMAT_HELP["dpo" if mode == "dpo" else "kto" if mode == "kto" else "sft"])
        # MLX trains LoRA adapters only and on one Apple GPU.
        if mode != "lora" and self.backend_combo.currentData() == "mlx":
            self.backend_combo.blockSignals(True)
            self.backend_combo.setCurrentIndex(0)
            self.backend_combo.blockSignals(False)
        self.backend_combo.setEnabled(mode == "lora" and self.backend_combo.count() > 1)
        mlx = self.backend_combo.currentData() == "mlx"
        for widget in (self.mlx_layers, self.mlx_fuse):
            widget.setEnabled(mlx)
        self.precision.setEnabled(not mlx)
        self.num_gpus.setEnabled(not mlx and self.num_gpus.maximum() > 1)
        if mlx and self.num_gpus.value() != 1:
            self.num_gpus.setValue(1)
        path = self.dataset_path.text().strip() if hasattr(self, "dataset_report_label") else ""
        if path and self._dataset_mode() != self._inspected_mode and Path(path).expanduser().is_file():
            self._inspect_dataset()  # DPO/KTO rows are normalized differently: inspect again

    # -------------------------------------------------------------- planning
    def _hardware(self) -> HardwareInfo:
        budget = self.ctx.hardware.memory_budget(0.0)
        gpu = getattr(self.ctx.hardware, "gpu", None)
        try:
            disk = int(shutil.disk_usage(paths.home()).free)
        except OSError:
            disk = 0
        cuda = list(self._cuda_gpus or [])
        return HardwareInfo(device=budget.device, gpu_name=getattr(gpu, "name", "") or "",
                            vram_total_bytes=int(getattr(gpu, "total_memory", 0) or 0),
                            vram_usable_bytes=int(budget.usable_bytes) if budget.device != "cpu" else 0,
                            ram_total_bytes=int(budget.system_ram_bytes or 0), disk_free_bytes=disk,
                            gpu_count=len(cuda), gpu_memory=tuple(int(item.total_memory) for item in cuda))

    def _config(self) -> TrainingConfig:
        # A loaded recipe may carry values the form does not expose (scheduler, seed, max_steps,
        # mask_prompt, ...). Keep them instead of silently resetting them to the dataclass defaults.
        base = self._loaded_config
        model_text = self.model_id.text().strip()
        if not model_text:
            raise ConfigError(["Choose a base model or local model folder."])
        if Path(model_text).expanduser().is_dir():
            local_path = str(Path(model_text).expanduser())
            try:
                records = self.ctx.registry.list_models()
            except Exception:  # noqa: BLE001 - a damaged registry must not block local folder training
                records = []
            record = next((item for item in records
                           if item.local_path and Path(item.local_path).expanduser() == Path(local_path)), None)
            model = ModelConfig(id=record.repo_id if record else Path(local_path).name, local_path=local_path,
                                trust_remote_code=self.trust_remote.isChecked())
        else:
            model = ModelConfig(id=model_text, revision=self.revision.text().strip() or None,
                                trust_remote_code=self.trust_remote.isChecked())
        if base is not None and (base.model.id, base.model.local_path) == (model.id, model.local_path):
            model.tokenizer = base.model.tokenizer
        name_field = self.output_name.text().strip()
        if not name_field:
            raise ConfigError(["Give the output a name."])
        name = base.name if base is not None and base.output_name == name_field and base.name else name_field
        targets = [item.strip() for item in self.lora_targets.text().split(",") if item.strip()]
        dataset = DatasetConfig(**(
            {**vars(base.dataset), "path": str(Path(self.dataset_path.text().strip()).expanduser()),
             "validation_ratio": self.validation_ratio.value(), "max_seq_length": self.max_seq.value(),
             "dedupe": self.dedupe.isChecked(), "trim_long": self.trim_long.isChecked()}
            if base is not None else
            {"path": str(Path(self.dataset_path.text().strip()).expanduser()),
             "validation_ratio": self.validation_ratio.value(), "max_seq_length": self.max_seq.value(),
             "dedupe": self.dedupe.isChecked(), "trim_long": self.trim_long.isChecked()}))
        if base is not None and dataset.path != base.dataset.path:
            dataset.prepared_dir = None  # a prepared split belongs to the recipe's original dataset
            dataset.sha256 = None
        lora = LoRAConfig(**(
            {**vars(base.lora), "rank": self.lora_rank.value(), "alpha": self.lora_alpha.value(),
             "dropout": self.lora_dropout.value(), "target_modules": targets}
            if base is not None else
            {"rank": self.lora_rank.value(), "alpha": self.lora_alpha.value(),
             "dropout": self.lora_dropout.value(), "target_modules": targets}))
        gpu_ids = base.params.gpu_ids if base is not None and base.params.num_gpus == self.num_gpus.value() else []
        params = TrainingParams(**(
            {**vars(base.params), "epochs": self.epochs.value(), "learning_rate": self.learning_rate.value(),
             "batch_size": self.batch_size.value(),
             "gradient_accumulation_steps": self.grad_accum.value(),
             "precision": str(self.precision.currentData()),
             "gradient_checkpointing": self.grad_checkpoint.isChecked(),
             "save_steps": self.save_steps.value(), "num_gpus": self.num_gpus.value(), "gpu_ids": gpu_ids}
            if base is not None else
            {"epochs": self.epochs.value(), "learning_rate": self.learning_rate.value(),
             "batch_size": self.batch_size.value(),
             "gradient_accumulation_steps": self.grad_accum.value(),
             "precision": str(self.precision.currentData()),
             "gradient_checkpointing": self.grad_checkpoint.isChecked(),
             "save_steps": self.save_steps.value(), "num_gpus": self.num_gpus.value(), "gpu_ids": gpu_ids}))
        config = TrainingConfig(
            name=name, output_name=name_field, mode=str(self.mode_combo.currentData()),
            model=model, dataset=dataset, lora=lora, params=params,
            seed=base.seed if base is not None else 42,
            resume_from=base.resume_from if base is not None else None,
            backend=str(self.backend_combo.currentData() or "transformers"),
            preference=PreferenceConfig(adapter=str(self.pref_adapter.currentData() or "lora"),
                                        beta=self.pref_beta.value(), loss_type=str(self.pref_loss.currentData() or ""),
                                        max_prompt_length=self.pref_prompt.value(),
                                        desirable_weight=self.kto_desirable.value(),
                                        undesirable_weight=self.kto_undesirable.value()),
            mlx=MLXConfig(num_layers=self.mlx_layers.value() or -1, fuse=self.mlx_fuse.isChecked(),
                          mask_prompt=base.mlx.mask_prompt if base is not None else False),
        )
        return config

    def _refresh_plan(self) -> None:
        if not self.model_id.text().strip() or not self.dataset_path.text().strip():
            self._plan = None
            self.recommend_btn.setEnabled(False)
            self.plan_risk.setText("Choose a model and dataset to estimate memory and time.")
            self.plan_notes.clear()
            self.form_error.clear()
            return
        try:
            config = self._config()
            config.validate()
        except ConfigError as exc:
            self.form_error.set_error("; ".join(exc.problems))
            self.recommend_btn.setEnabled(False)
            self.plan_risk.setText("Complete the model and dataset fields to estimate the plan.")
            self.plan_notes.clear()
            return
        param_count = None
        payload = self.model_combo.currentData()
        if isinstance(payload, dict):
            param_count = payload.get("param_count")
        report = self._dataset_report
        plan = estimate_plan(config, self._hardware(), param_count=param_count,
                             dataset_samples=report.training_examples if report else 0,
                             dataset_avg_tokens=int(report.avg_tokens) if report else 0)
        self._plan = plan
        self.recommend_btn.setEnabled(bool(plan.recommended))
        color = {"SAFE": theme.SUCCESS, "WARNING": theme.WARNING, "HIGH RISK": theme.DANGER,
                 "UNSUPPORTED": theme.DANGER}.get(plan.risk, theme.TEXT_MUTED)
        vram = f"{plan.estimated_vram_bytes / 1e9:.1f} GB VRAM" if plan.estimated_vram_bytes else "CPU only"
        if plan.num_gpus > 1 and plan.estimated_vram_bytes:
            vram = f"{plan.estimated_vram_bytes / 1e9:.1f} GB VRAM per GPU × {plan.num_gpus}"
        method = plan.mode.upper() + (f" ({plan.adapter})" if plan.adapter and plan.adapter != plan.mode else "")
        method += " · MLX" if plan.backend == "mlx" else ""
        self.plan_risk.setText(
            f"<span style='color:{color}'><b>{plan.risk}</b></span> · {method} · {plan.precision} · "
            f"{vram} · {plan.estimated_ram_bytes / 1e9:.1f} GB RAM · {plan.disk_bytes / 1e9:.1f} GB disk · "
            f"~{human_duration(plan.estimated_seconds)} · {plan.expected_steps:,} steps · "
            f"effective batch {plan.effective_batch}")
        notes = list(plan.notes)
        recommendation = plan.recommended or {}
        if recommendation.get("note"):
            notes.append(str(recommendation["note"]))
        self.plan_notes.setText("<br>".join(f"• {note}" for note in notes))
        self.form_error.clear()

    def _apply_recommendation(self) -> None:
        if self._plan is None or not self._plan.recommended:
            return
        recommendation = self._plan.recommended
        index = self.mode_combo.findData(recommendation.get("mode"))
        if index >= 0:
            self.mode_combo.setCurrentIndex(index)
        adapter_index = self.pref_adapter.findData(recommendation.get("adapter"))
        if adapter_index >= 0:
            self.pref_adapter.setCurrentIndex(adapter_index)
        backend_index = self.backend_combo.findData(recommendation.get("backend"))
        if backend_index >= 0:
            self.backend_combo.setCurrentIndex(backend_index)
        self.max_seq.setValue(int(recommendation.get("max_seq_length") or self.max_seq.value()))
        self.batch_size.setValue(int(recommendation.get("batch_size") or self.batch_size.value()))
        self.grad_accum.setValue(int(recommendation.get("gradient_accumulation_steps") or self.grad_accum.value()))
        precision_index = self.precision.findData(recommendation.get("precision"))
        if precision_index >= 0:
            self.precision.setCurrentIndex(precision_index)
        self._update_mode_fields()
        self._refresh_plan()
        self.start_status.setText("Applied the conservative recommendation for this hardware.")

    def _check_dependencies(self) -> None:
        if self.manager is None:
            return
        self.env_status.setText("Checking training packages…")
        runner().submit(self.manager.dependencies, on_result=self._dependencies_done,
                        on_error=lambda message: self.env_status.setText(f"Could not check packages: {message}"))

    def _form_traits(self) -> TrainingConfig:
        """Mode/adapter/backend of the form, for dependency checks (no validation of other fields)."""
        mode = str(self.mode_combo.currentData() or "lora")
        return TrainingConfig(name="check", output_name="check", mode=mode,
                              backend=str(self.backend_combo.currentData() or "transformers"),
                              preference=PreferenceConfig(adapter=str(self.pref_adapter.currentData() or "lora")),
                              params=TrainingParams(num_gpus=self.num_gpus.value()))

    def _dependencies_done(self, report: dict[str, Any]) -> None:
        missing = missing_packages(report, self._form_traits())
        if report.get("error"):
            self.env_status.setText(f"Training environment error: {report['error']}")
            return
        if missing:
            self.env_status.setText("Missing packages: " + ", ".join(missing)
                                    + ". Create an environment with the training profile in Settings, or install them.")
            return
        versions = report.get("versions") or {}
        bits = " · bitsandbytes installed" if report.get("bitsandbytes") else ""
        torch_version = versions.get("torch") or "?"
        selected = self.env_combo.currentData() or ""
        fallback = ("The selected environment cannot import Noelle; using the bundled runtime. "
                    if selected and self.manager.training_python() is None else "")
        self.env_status.setText(f"{fallback}Training packages are ready (torch {torch_version}){bits}.")

    def _start_training(self) -> None:
        if self.manager is None or self._starting:
            return
        try:
            config = self._config()
            config.validate()
        except ConfigError as exc:
            self.form_error.set_error("; ".join(exc.problems))
            return
        self._starting = True
        self.start_btn.setEnabled(False)
        self.start_status.setText("Checking the training environment…")
        self.form_error.clear()

        def proceed() -> None:
            try:
                run_id = self.manager.start(config)
            except ConfigError as exc:
                self.form_error.set_error("; ".join(exc.problems))
                self.start_status.setText("")
                return
            except Exception as exc:  # noqa: BLE001
                self.form_error.set_error(f"Could not start training: {exc}")
                self.start_status.setText("")
                return
            finally:
                self._starting = False
                self._update_start_state()
            self.start_status.setText(f"Run {run_id} started in its own worker process.")
            self.tabs.setCurrentIndex(0)
            self.refresh_runs(select=run_id)

        def checked(report: dict[str, Any]) -> None:
            missing = missing_packages(report, config)
            gpus = report.get("cuda_gpus")
            if report.get("error"):
                self.form_error.set_error(f"Training environment error: {report['error']}")
            elif missing:
                profile = "mlx" if config.backend == "mlx" else "training"
                self.form_error.set_error("Install the training packages first: " + ", ".join(missing),
                                          f"Settings › Runtime environments › Create with the {profile} profile.")
            elif config.world_size > 1 and isinstance(gpus, int) and gpus < config.world_size:
                self.form_error.set_error(f"The run asks for {config.world_size} GPUs but {gpus} CUDA GPU(s) "
                                          "are available.", "Lower the GPU count.")
            else:
                proceed()
                return
            self._starting = False
            self._update_start_state()
            self.start_status.setText("")

        if config.uses_qlora and self._hardware().device != "cuda":
            self.form_error.set_error("QLoRA needs an NVIDIA CUDA GPU (bitsandbytes NF4).",
                                      "Choose LoRA or full fine-tuning on this machine.")
            self._starting = False
            self._update_start_state()
            self.start_status.setText("")
            return
        runner().submit(self.manager.dependencies, on_result=checked,
                        on_error=lambda message: self._start_error(message))

    def _start_error(self, message: str) -> None:
        self._starting = False
        self._update_start_state()
        self.start_status.setText("")
        self.form_error.set_error(f"Could not check the training environment: {message}")

    # --------------------------------------------------------------- recipes
    def _load_recipe(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "Load a training recipe", str(Path.home()),
                                              "Recipes (*.yaml *.yml *.json);;All files (*)")
        if not path:
            return
        try:
            config = load_recipe(path)
        except Exception as exc:  # noqa: BLE001 - hand-edited recipes can fail in many parser/library ways
            self.form_error.set_error(f"Could not load the recipe: {exc}")
            return
        self._populate_form(config)
        self._refresh_plan()

    def _save_recipe(self) -> None:
        try:
            config = self._config()
        except ConfigError as exc:
            self.form_error.set_error("; ".join(exc.problems))
            return
        path, _ = QFileDialog.getSaveFileName(self, "Save training recipe",
                                              str(Path.home() / f"{config.output_name}.yaml"),
                                              "Recipe (*.yaml);;JSON (*.json)")
        if not path:
            return
        try:
            saved_path = Path(path)
            if saved_path.suffix.lower() == ".json":
                saved_path.write_text(json.dumps(config.to_dict(), indent=2, default=str), encoding="utf-8")
                saved = saved_path
            else:
                saved = save_recipe(config, path)
        except OSError as exc:
            self.form_error.set_error(f"Could not save the recipe: {exc}")
            return
        self.ctx.toast(f"Recipe saved to {saved}", "success")

    def _populate_form(self, config: TrainingConfig) -> None:
        self._loaded_config = config
        self.model_id.setText(config.model.local_path or config.model.id)
        self.revision.setText(config.model.revision or "")
        self.trust_remote.setChecked(config.model.trust_remote_code)
        self.dataset_path.setText(config.dataset.path)
        index = self.mode_combo.findData(config.mode)
        self.mode_combo.setCurrentIndex(index if index >= 0 else 0)
        self.lora_rank.setValue(config.lora.rank)
        self.lora_alpha.setValue(config.lora.alpha)
        self.lora_dropout.setValue(config.lora.dropout)
        self.lora_targets.setText(", ".join(config.lora.target_modules))
        self.output_name.setText(config.output_name)
        self.epochs.setValue(config.params.epochs)
        self.learning_rate.setValue(config.params.learning_rate)
        self.batch_size.setValue(config.params.batch_size)
        self.grad_accum.setValue(config.params.gradient_accumulation_steps)
        self.max_seq.setValue(config.dataset.max_seq_length)
        precision_index = self.precision.findData(config.params.precision)
        self.precision.setCurrentIndex(precision_index if precision_index >= 0 else 0)
        self.save_steps.setValue(config.params.save_steps)
        self.validation_ratio.setValue(config.dataset.validation_ratio)
        self.dedupe.setChecked(config.dataset.dedupe)
        self.trim_long.setChecked(config.dataset.trim_long)
        self.grad_checkpoint.setChecked(config.params.gradient_checkpointing)
        adapter_index = self.pref_adapter.findData(config.preference.adapter)
        self.pref_adapter.setCurrentIndex(adapter_index if adapter_index >= 0 else 0)
        self.pref_beta.setValue(config.preference.beta)
        self.pref_prompt.setValue(config.preference.max_prompt_length)
        self.kto_desirable.setValue(config.preference.desirable_weight)
        self.kto_undesirable.setValue(config.preference.undesirable_weight)
        backend_index = self.backend_combo.findData(config.backend)
        if config.backend == "mlx" and backend_index < 0:
            self.form_error.set_error("This recipe uses the MLX backend, which needs an Apple Silicon Mac; "
                                      "the Transformers backend is selected instead.")
        self.backend_combo.setCurrentIndex(backend_index if backend_index >= 0 else 0)
        self.mlx_layers.setValue(0 if config.mlx.num_layers < 0 else config.mlx.num_layers)
        self.mlx_fuse.setChecked(config.mlx.fuse)
        if self.num_gpus.maximum() < config.params.num_gpus:
            self.num_gpus.setMaximum(config.params.num_gpus)  # the plan flags missing GPUs
        self.num_gpus.setValue(config.params.num_gpus)
        self._update_mode_fields()
        loss_index = self.pref_loss.findData(config.preference.resolved_loss(config.mode))
        if loss_index >= 0:
            self.pref_loss.setCurrentIndex(loss_index)

    def _on_dataset_path_changed(self) -> None:
        self._dataset_report = None

    # -------------------------------------------------------------- auto-tune
    def _start_autotune(self) -> None:
        if self.manager is None or (self._autotune is not None and self._autotune.running):
            return
        try:
            config = self._config()
            config.validate()
            if config.world_size > 1:
                raise ConfigError(["Auto-tune trials run on one GPU; set GPUs to 1."])
            spec = AutotuneSpec(learning_rates=parse_floats(self.autotune_rates.text()),
                                lora_ranks=parse_ints(self.autotune_ranks.text()) if config.uses_lora else [],
                                max_steps=self.autotune_steps.value(), eval_samples=self.autotune_samples.value())
            from noelle.training.manager import AutotuneSession

            session = AutotuneSession(self.manager, config, spec, self)
        except ValueError as exc:  # ConfigError/AutotuneError are ValueErrors; so are unparsable numbers
            problems = getattr(exc, "problems", None) or [f"Check the learning rates and ranks: {exc}"]
            self.autotune_status.setText("; ".join(problems))
            return
        if self._autotune is not None:
            self._autotune.dispose()
        self._autotune = session
        session.trial_started.connect(lambda _index: self._render_autotune())
        session.trial_finished.connect(lambda _index: self._render_autotune())
        session.finished.connect(self._autotune_finished)
        session.failed.connect(lambda message: self.autotune_status.setText(f"Auto-tune stopped: {message}"))
        try:
            session.start()
        except AutotuneError as exc:
            self.autotune_status.setText("; ".join(exc.problems))
            return
        self._render_autotune()
        self._update_start_state()
        self.autotune_status.setText(f"Running {len(session.trials)} trial(s) one after another…")

    def _cancel_autotune(self) -> None:
        if self._autotune is not None and self._autotune.running:
            self._autotune.cancel()
            self.autotune_status.setText("Stopping the current trial; no further trials will start.")
        self._update_start_state()

    def _autotune_finished(self, complete: bool) -> None:
        self._render_autotune()
        self._update_start_state()
        best = self._autotune.best() if self._autotune is not None else None
        if best is None:
            self.autotune_status.setText("No trial finished with a usable loss. Check the runs' logs.")
        else:
            prefix = "Auto-tune finished." if complete else "Auto-tune was cancelled."
            self.autotune_status.setText(f"{prefix} Best: {best.label}. Review the ranking, then start the full run.")

    def _render_autotune(self) -> None:
        session = self._autotune
        trials = session.ranking() if session is not None and not session.running else (
            session.trials if session is not None else [])
        self.autotune_table.setRowCount(len(trials))
        for row, trial in enumerate(trials):
            loss = trial.eval_loss if trial.eval_loss is not None else trial.train_loss
            loss_text = f"{loss:.4f}" + ("" if trial.eval_loss is not None else " (train)") if loss is not None else "—"
            values = [str(row + 1) if session is not None and not session.running else str(trial.index),
                      f"{trial.learning_rate:.1e}", str(trial.lora_rank or "—"), trial.status, loss_text,
                      trial.run_id or ""]
            for column, value in enumerate(values):
                self.autotune_table.setItem(row, column, QTableWidgetItem(value))
        self.refresh_runs(select=self._selected_run_id)

    def _launch_autotune_best(self) -> None:
        session = self._autotune
        if session is None or session.running:
            return
        best = session.best()
        if best is None:
            return
        loss = best.eval_loss if best.eval_loss is not None else best.train_loss
        answer = QMessageBox.question(
            self, "Start the full training run?",
            f"Auto-tune ranked {best.label} best (loss {loss:.4f}).\n\nStart the full run with these settings "
            f"and the recipe's epochs and checkpoints?",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No, QMessageBox.StandardButton.No)
        if answer != QMessageBox.StandardButton.Yes:
            return
        try:
            run_id = session.launch_best(confirmed=True)
        except (ConfigError, RuntimeError) as exc:
            self.autotune_status.setText(f"Could not start the full run: {exc}")
            return
        self.autotune_status.setText(f"Full run {run_id} started with {best.label}.")
        self.tabs.setCurrentIndex(0)
        self.refresh_runs(select=run_id)

    # --------------------------------------------------------- synthetic data
    def _add_synth_documents(self) -> None:
        paths, _ = QFileDialog.getOpenFileNames(self, "Choose documents", str(Path.home()),
                                                "Documents (*.txt *.md *.markdown *.pdf *.docx);;All files (*)")
        existing = {self.synth_docs.item(i).text() for i in range(self.synth_docs.count())}
        for path in paths:
            if path not in existing:
                self.synth_docs.addItem(path)
        if paths and not self.synth_output.text().strip():
            self.synth_output.setText(str(Path(paths[0]).with_name("synthetic.jsonl")))

    def _browse_synth_output(self) -> None:
        path, _ = QFileDialog.getSaveFileName(self, "Save the synthetic dataset",
                                              self.synth_output.text().strip() or str(Path.home() / "synthetic.jsonl"),
                                              "JSON Lines (*.jsonl)")
        if path:
            self.synth_output.setText(path)

    def _local_only(self) -> bool:
        try:
            return bool(self.ctx.settings.get("privacy.local_only"))
        except Exception:  # noqa: BLE001
            return False

    def _on_synth_cloud_toggled(self, checked: bool) -> None:
        if checked:
            if self._local_only():
                self.synth_cloud.blockSignals(True)
                self.synth_cloud.setChecked(False)
                self.synth_cloud.blockSignals(False)
                self.synth_status.setText("Cloud generation is off because Local only is enabled in Settings › "
                                          "Privacy.")
                checked = False
            else:
                answer = QMessageBox.question(
                    self, "Send document excerpts to a cloud provider?",
                    "Cloud generation sends excerpts of the selected documents to the provider you choose. "
                    "Local generation keeps everything on this machine.\n\nUse the cloud provider for this dataset?",
                    QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No, QMessageBox.StandardButton.No)
                if answer != QMessageBox.StandardButton.Yes:
                    self.synth_cloud.blockSignals(True)
                    self.synth_cloud.setChecked(False)
                    self.synth_cloud.blockSignals(False)
                    checked = False
        self.synth_provider.setEnabled(checked)
        self.synth_cloud_model.setEnabled(checked)
        self.synth_model.setEnabled(not checked)

    def _start_synth(self) -> None:
        if self._synth_cancel is not None:
            return
        documents = [self.synth_docs.item(i).text() for i in range(self.synth_docs.count())]
        output = self.synth_output.text().strip()
        if not documents or not output:
            self.synth_status.setText("Add at least one document and choose where to save the dataset.")
            return
        from noelle.training.synth import (
            CloudGenerator,
            SynthOptions,
            WorkerGenerator,
            generate_dataset,
        )

        options = SynthOptions(pairs_per_chunk=self.synth_pairs_per_chunk.value(),
                               max_chunks=self.synth_max_chunks.value(), preference_pairs=self.synth_dpo.isChecked(),
                               language=str(self.synth_language.currentData() or "") or None)
        use_cloud = self.synth_cloud.isChecked()
        provider_id = str(self.synth_provider.currentData() or "openai")
        cloud_model = self.synth_cloud_model.text().strip() or None
        payload: dict[str, Any] | None = None
        runtime = getattr(self.ctx, "runtime", None)
        if not use_cloud:
            repo_id = self.synth_model.currentData()
            record = None
            if repo_id:
                try:
                    record = self.ctx.registry.get_model(repo_id)
                except Exception:  # noqa: BLE001
                    record = None
            if record is None:
                self.synth_status.setText("Choose a downloaded local text model, or opt in to a cloud provider.")
                return
            payload = record.worker_payload(self.ctx.settings)
            if runtime is None or not getattr(runtime, "endpoint", None):
                self.synth_status.setText("The local model runtime is not running. Start it, then try again.")
                return
        endpoint = getattr(runtime, "endpoint", None)
        token = getattr(runtime, "token", None)
        local_only = self._local_only()
        cancel = threading.Event()
        self._synth_cancel = cancel

        def work(progress: Any) -> Any:
            if use_cloud:
                generator: Any = CloudGenerator(provider_id, cloud_model, allow_cloud=True, local_only=local_only)
            else:
                generator = WorkerGenerator(payload or {}, endpoint=endpoint, token=token)
            self._synth_generator = generator
            return generate_dataset(documents, output, generator, options, on_progress=progress, cancel_event=cancel)

        self.synth_btn.setEnabled(False)
        self.synth_cancel_btn.setEnabled(True)
        self.synth_use_btn.setEnabled(False)
        self.synth_progress.setRange(0, 0)
        self.synth_status.setText("Reading and chunking documents…")
        runner().submit(work, on_progress=self._synth_progress, on_result=self._synth_done,
                        on_error=lambda message: self.synth_status.setText(f"Generation failed: {message}"),
                        on_finished=self._synth_finished)

    def _synth_progress(self, update: Any) -> None:
        if not isinstance(update, dict):
            return
        self.synth_progress.setRange(0, max(int(update.get("chunks") or 1), 1))
        self.synth_progress.setValue(int(update.get("chunk") or 0))
        self.synth_status.setText(f"Chunk {update.get('chunk')}/{update.get('chunks')} · {update.get('accepted')} "
                                  f"accepted · {update.get('pairs')} pairs · {update.get('rejected')} filtered")

    def _synth_done(self, report: Any) -> None:
        rejected = ", ".join(f"{reason} {count}" for reason, count in sorted(report.rejected.items()))
        state = "Cancelled: kept" if report.cancelled else "Done:"
        text = f"{state} {report.accepted} sample(s) from {report.processed_chunks}/{report.chunks} chunk(s)"
        if report.pairs:
            text += f", {report.pairs} DPO pair(s)"
        if rejected:
            text += f" · filtered: {rejected}"
        if report.output_path:
            text += f"<br>Saved to {report.output_path}"
        self.synth_status.setText(text)
        self.synth_use_btn.setEnabled(bool(report.output_path))

    def _synth_finished(self) -> None:
        self._synth_cancel = None
        self._synth_generator = None
        self.synth_btn.setEnabled(True)
        self.synth_cancel_btn.setEnabled(False)
        self.synth_progress.setRange(0, 1)
        self.synth_progress.setValue(1 if self.synth_use_btn.isEnabled() else 0)

    def _cancel_synth(self) -> None:
        if self._synth_cancel is not None:
            self._synth_cancel.set()
        generator = self._synth_generator
        if generator is not None:
            generator.cancel()  # aborts the in-flight local generation (STOP_GENERATION)
        self.synth_status.setText("Cancelling after the current generation…")

    def _use_synth_output(self) -> None:
        path = self.synth_output.text().strip()
        if path and Path(path).is_file():
            self.studio_path.setText(path)
            self._inspect_studio_dataset()