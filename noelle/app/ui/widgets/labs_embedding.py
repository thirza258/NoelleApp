"""Embedding Retrieval Lab tab (PRD §5.1): corpus, backends, batched benchmark, metrics table and charts."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QComboBox,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QLineEdit,
    QSpinBox,
    QSplitter,
    QVBoxLayout,
    QWidget,
)

from noelle.app import theme
from noelle.app.services.task_runner import runner
from noelle.app.ui.widgets.common import Panel, button, human_bytes, label
from noelle.app.ui.widgets.labs_charts import HistogramChart, LineChart
from noelle.app.ui.widgets.labs_common import (
    Backend,
    BackendPicker,
    ExportBar,
    LabRunPanel,
    ProviderLookup,
    fill_table,
    log,
    make_table,
    setup_scroll,
    unique_targets,
)

HASHING_BACKEND = Backend("hashing", "hashing-1024", "Hashing baseline (lexical, built in)", True,
                          provider_name="Built-in")
DEFAULT_K_TEXT = "1, 3, 5, 10"


def parse_k_values(text: str) -> list[int]:
    """``"1, 3, 5, 10"`` -> ``[1, 3, 5, 10]`` (sorted, unique, each >= 1)."""
    values = set()
    for part in re.split(r"[,\s;]+", text.strip()):
        if not part:
            continue
        try:
            value = int(part)
        except ValueError:
            raise ValueError(f"K values must be whole numbers, got '{part}'") from None
        if value < 1:
            raise ValueError("K values must be 1 or more")
        values.add(value)
    if not values:
        raise ValueError("Enter at least one K value, for example 1, 5, 10")
    return sorted(values)


def run_embedding_lab(corpus: Any, targets: list[Any], k_values: list[int], batch_size: int,
                      providers: dict[str, Any], allow_cloud: bool, *, progress: Any = None,
                      cancel: Any = None) -> Any:
    """Background job: benchmark every target on ``corpus`` (one after another)."""
    from noelle.evaluation.labs.embedding_lab import DEFAULT_CURVE_KS, EmbeddingEvaluationLab

    lab = EmbeddingEvaluationLab(batch_size, provider_lookup=providers.get)
    lab.set_corpus(corpus)
    return lab.compare(targets, tuple(k_values), batch_size=batch_size, progress=progress, cancel=cancel,
                       allow_cloud=allow_cloud, curve_ks=sorted(set(DEFAULT_CURVE_KS) | set(k_values)))


def _load_corpus(path: str) -> Any:
    from noelle.evaluation.labs.corpus import load_corpus

    return load_corpus(path)


def _synthetic(documents: int, queries: int, seed: int) -> Any:
    from noelle.evaluation.labs.corpus import synthetic_corpus

    return synthetic_corpus(documents, queries, seed=seed)


def _footprint(result: Any) -> str:
    if result.vram_mb and result.vram_mb > 0:
        return human_bytes(result.vram_mb * 1024 * 1024)
    return "remote" if not result.is_local else "—"


class EmbeddingLabTab(QWidget):
    def __init__(self, ctx: Any, providers: ProviderLookup, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.ctx = ctx
        self.providers = providers
        self.corpus: Any = None
        self.report: Any = None
        self._loading = False
        from noelle.evaluation.labs.corpus import HashingEmbeddingProvider

        providers.register(HASHING_BACKEND.provider_id, HashingEmbeddingProvider(HASHING_BACKEND.provider_id, 1024))

        root = QHBoxLayout(self)
        root.setContentsMargins(0, 10, 0, 0)
        splitter = QSplitter(Qt.Orientation.Horizontal)
        splitter.setChildrenCollapsible(False)
        root.addWidget(splitter)

        # ------------------------------------------------------------ setup
        setup = Panel()
        side = QVBoxLayout(setup)
        side.setContentsMargins(16, 14, 16, 14)
        side.setSpacing(9)
        side.addWidget(label("CORPUS", "eyebrow"))
        side.addWidget(label("Generate a synthetic corpus with exact ground truth, or load your own passages and "
                             "queries (BEIR folder, JSONL, JSON or CSV).", "faint", wrap=True))
        form = QFormLayout()
        form.setVerticalSpacing(6)
        self.docs_spin = QSpinBox()
        self.docs_spin.setRange(50, 20_000)
        self.docs_spin.setSingleStep(50)
        self.docs_spin.setGroupSeparatorShown(True)
        self.docs_spin.setValue(5000)
        form.addRow("Passages", self.docs_spin)
        self.queries_spin = QSpinBox()
        self.queries_spin.setRange(5, 5000)
        self.queries_spin.setSingleStep(25)
        self.queries_spin.setValue(200)
        form.addRow("Queries", self.queries_spin)
        self.seed_spin = QSpinBox()
        self.seed_spin.setRange(0, 999_999)
        self.seed_spin.setToolTip("The same seed always generates the same corpus.")
        form.addRow("Seed", self.seed_spin)
        side.addLayout(form)
        self.generate_btn = button("Generate synthetic corpus", "sparkles")
        self.generate_btn.clicked.connect(self._generate_clicked)
        side.addWidget(self.generate_btn)
        row = QHBoxLayout()
        row.setSpacing(6)
        self.load_file_btn = button("Load file…", "file", "ghost")
        self.load_file_btn.clicked.connect(self._choose_file)
        self.load_dir_btn = button("Load BEIR folder…", "folder", "ghost")
        self.load_dir_btn.clicked.connect(self._choose_folder)
        row.addWidget(self.load_file_btn)
        row.addWidget(self.load_dir_btn)
        side.addLayout(row)
        self.corpus_info = label("No corpus yet.", "faint", wrap=True)
        side.addWidget(self.corpus_info)

        side.addWidget(label("BACKENDS", "eyebrow"))
        self.picker = BackendPicker(ctx, "embedding", "the corpus passages and queries",
                                    hint="Download an embedding model on Discover (Embeddings) to compare it.")
        self.picker.add_backend(HASHING_BACKEND)
        self.picker.changed.connect(self._update_run_state)
        side.addWidget(self.picker)

        side.addWidget(label("SETTINGS", "eyebrow"))
        settings = QFormLayout()
        settings.setVerticalSpacing(6)
        self.batch_spin = QSpinBox()
        self.batch_spin.setRange(1, 4096)
        self.batch_spin.setValue(64)
        self.batch_spin.setToolTip("Texts sent per embedding request. Progress and Cancel act between batches.")
        settings.addRow("Batch size", self.batch_spin)
        self.k_edit = QLineEdit(DEFAULT_K_TEXT)
        self.k_edit.setToolTip("Cut-offs for Recall@K and nDCG@K, separated by commas.")
        settings.addRow("K values", self.k_edit)
        side.addLayout(settings)
        self.run_panel = LabRunPanel("Run benchmark")
        self.run_panel.run_btn.clicked.connect(self.run)
        self.run_panel.finished.connect(self._update_run_state)
        self.run_panel.inputs = [self.generate_btn, self.load_file_btn, self.load_dir_btn, self.picker,
                                 self.batch_spin, self.k_edit, self.docs_spin, self.queries_spin, self.seed_spin]
        side.addWidget(self.run_panel)
        side.addStretch(1)
        splitter.addWidget(setup_scroll(setup))

        # ---------------------------------------------------------- results
        results = QWidget()
        res = QVBoxLayout(results)
        res.setContentsMargins(4, 0, 0, 0)
        res.setSpacing(8)
        head = QHBoxLayout()
        self.result_title = label("No results yet", "h3")
        head.addWidget(self.result_title, 1)
        self.export_bar = ExportBar("embedding-lab", self.run_panel.show_error)
        head.addWidget(self.export_bar)
        res.addLayout(head)
        self.result_meta = label("", "faint", wrap=True)
        res.addWidget(self.result_meta)
        self.headers = self._headers([1, 3, 5, 10])
        self.table = make_table(self.headers, None)
        self.table.horizontalHeader().setStretchLastSection(True)
        self.table.setMinimumHeight(110)
        res.addWidget(self.table, 2)
        hist_head = QHBoxLayout()
        hist_head.addStretch(1)
        hist_head.addWidget(label("Similarity histogram of", "faint"))
        self.hist_backend = QComboBox()
        self.hist_backend.setMinimumWidth(220)
        self.hist_backend.currentIndexChanged.connect(self._render_histogram)
        hist_head.addWidget(self.hist_backend)
        res.addLayout(hist_head)
        charts = QHBoxLayout()
        charts.setSpacing(10)
        self.recall_chart = LineChart("Recall@K curve", "K (log scale)", "recall", log_x=True,
                                      x_format=lambda v: f"{v:g}")
        self.pr_chart = LineChart("Precision–recall (growing K)", "recall", "precision",
                                  x_format=lambda v: f"{v * 100:.0f}%")
        self.histogram = HistogramChart("Top-1 cosine score", "cosine similarity")
        self.histogram.setToolTip("Each query's best-scoring passage, split by whether it is relevant. Separated "
                                  "peaks mean a similarity threshold can tell hits from misses.")
        charts.addWidget(self.recall_chart)
        charts.addWidget(self.pr_chart)
        charts.addWidget(self.histogram)
        res.addLayout(charts, 3)
        splitter.addWidget(results)
        splitter.setStretchFactor(1, 1)
        self._update_run_state()

    # ------------------------------------------------------------- lifecycle
    def on_activated(self) -> None:
        if not self.run_panel.running:
            self.picker.refresh()

    def shutdown(self) -> None:
        self.run_panel.shutdown()

    # ---------------------------------------------------------------- corpus
    def _generate_clicked(self) -> None:
        self.generate_synthetic(self.docs_spin.value(), self.queries_spin.value(), self.seed_spin.value())

    def generate_synthetic(self, documents: int, queries: int, seed: int = 0) -> None:
        self._start_corpus_job(f"Generating {documents:,} passages…", _synthetic, int(documents), int(queries),
                               int(seed))

    def _choose_file(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "Load retrieval corpus", str(Path.home()),
                                              "Corpus files (*.jsonl *.json *.csv *.tsv);;All files (*)")
        if path:
            self.load_corpus_path(path)

    def _choose_folder(self) -> None:
        path = QFileDialog.getExistingDirectory(self, "Load BEIR folder", str(Path.home()))
        if path:
            self.load_corpus_path(path)

    def load_corpus_path(self, path: str) -> None:
        self._start_corpus_job(f"Loading {Path(path).name}…", _load_corpus, str(path))

    def _start_corpus_job(self, text: str, fn: Any, *args: Any) -> None:
        if self._loading or self.run_panel.running:
            return
        self._loading = True
        self.run_panel.error.clear()
        self.corpus_info.setText(text)
        for widget in (self.generate_btn, self.load_file_btn, self.load_dir_btn):
            widget.setEnabled(False)
        self._update_run_state()
        runner().submit(fn, *args, on_result=self._set_corpus, on_error=self._corpus_failed,
                        on_finished=self._corpus_done)

    def _set_corpus(self, corpus: Any) -> None:
        self.corpus = corpus
        info = corpus.stats()
        notes = "".join(f"<br>{note}" for note in info.get("notes") or [])
        self.corpus_info.setText(f"<b>{info.get('name') or 'corpus'}</b>: {info['documents']:,} passages · "
                                 f"{info['queries']:,} queries · {info['avg_relevant_per_query']:.1f} relevant per "
                                 f"query{notes}")
        log.info("labs: embedding corpus ready (%d passages, %d queries)", info["documents"], info["queries"])

    def _corpus_failed(self, message: str) -> None:
        self.corpus_info.setText("No corpus loaded." if self.corpus is None else self.corpus_info.text())
        self.run_panel.show_error(message, "Check the file layout: BEIR folder, JSONL, JSON or CSV with ids, "
                                           "texts and relevant_doc_ids.")

    def _corpus_done(self) -> None:
        self._loading = False
        if not self.run_panel.running:
            for widget in (self.generate_btn, self.load_file_btn, self.load_dir_btn):
                widget.setEnabled(True)
        self._update_run_state()

    # ------------------------------------------------------------------- run
    def _update_run_state(self) -> None:
        ready = self.corpus is not None and bool(self.picker.selected()) and not self._loading
        self.run_panel.run_btn.setEnabled(ready and not self.run_panel.running)

    def run(self) -> bool:
        if self.run_panel.running or self._loading or self.corpus is None:
            return False
        backends = self.picker.selected()
        if not backends:
            self.run_panel.show_error("Choose at least one backend.")
            return False
        try:
            k_values = parse_k_values(self.k_edit.text())
        except ValueError as exc:
            self.run_panel.show_error(str(exc))
            return False
        allow_cloud = self.picker.cloud_allowed()
        if any(not b.is_local for b in backends) and not allow_cloud:
            self.picker.refresh()
            self.run_panel.show_error("Cloud backends are not allowed right now.",
                                      "Tick \"Allow cloud backends\" (and turn off local-only mode) or choose "
                                      "local backends only.")
            return False
        providers = self.providers.resolve(b.provider_id for b in backends)
        batch = self.batch_spin.value()
        info = self.corpus.stats()
        log.info("labs: embedding run started: %d backend(s) (%d cloud), %d passages, %d queries, batch %d",
                 len(backends), sum(1 for b in backends if not b.is_local), info["documents"], info["queries"], batch)
        self.run_panel.start("embedding lab", run_embedding_lab, self.corpus, unique_targets(backends), k_values,
                             batch, providers, allow_cloud, on_result=self.show_report,
                             status=f"Embedding {info['documents'] + info['queries']:,} texts per backend…")
        return True

    # --------------------------------------------------------------- results
    @staticmethod
    def _headers(k_values: list[int]) -> list[str]:
        return (["Backend", "Deployment"] + [f"Recall@{k}" for k in k_values] + [f"nDCG@{k}" for k in k_values]
                + ["MRR", "Avg latency / item", "Batch p50", "Batch p95", "Throughput", "Cost", "Footprint",
                   "Status"])

    def show_report(self, report: Any) -> None:
        from noelle.evaluation import stats

        self.report = report
        ks = list(report.k_values)
        self.headers = self._headers(ks)
        rows = []
        for r in report.results:
            deployment = "local" if r.is_local else "cloud"
            if r.error:
                rows.append([r.name, deployment] + ["—"] * (2 * len(ks) + 7) + [f"error: {r.error}"])
                continue
            rows.append([r.name, deployment]
                        + [stats.fmt_pct(r.recall_at_k.get(k)) for k in ks]
                        + [f"{r.ndcg_at_k.get(k, 0.0):.4f}" for k in ks]
                        + [f"{r.mrr:.4f}", stats.fmt_ms(r.avg_latency_ms), stats.fmt_ms(r.batch_latency_p50_ms),
                           stats.fmt_ms(r.batch_latency_p95_ms),
                           "—" if not r.throughput_items_s else f"{r.throughput_items_s:,.0f} texts/s",
                           stats.fmt_cost(r.total_cost_usd, r.cost_known), _footprint(r), "ok"])
        fill_table(self.table, self.headers, rows, left_columns=2, error_column=len(self.headers) - 1)
        corpus = report.corpus
        self.result_title.setText(f"Results · {corpus.get('name') or 'corpus'}")
        meta = (f"{corpus.get('documents', 0):,} passages · {corpus.get('queries', 0):,} queries · "
                f"batch size {report.batch_size}")
        if report.cancelled:
            meta += " · cancelled: showing the backends that finished"
        self.result_meta.setText(meta)
        good = [r for r in report.results if not r.error]
        self.recall_chart.set_series([(r.name, sorted(r.recall_curve.items())) for r in good])
        self.pr_chart.set_series([(r.name, [(p["recall"], p["precision"]) for p in r.pr_curve]) for r in good])
        self.hist_backend.blockSignals(True)
        self.hist_backend.clear()
        for r in good:
            self.hist_backend.addItem(r.name)
        self.hist_backend.blockSignals(False)
        self._render_histogram()
        self.export_bar.set_report(report)

    def _render_histogram(self) -> None:
        name = self.hist_backend.currentText()
        result = next((r for r in (self.report.results if self.report else []) if r.name == name and not r.error),
                      None)
        sim = result.similarity if result is not None else {}
        if not sim:
            self.histogram.set_data([], [])
            return
        self.histogram.set_data(sim.get("edges") or [],
                                [("Top-1 relevant", sim.get("relevant") or [], theme.SUCCESS),
                                 ("Top-1 not relevant", sim.get("non_relevant") or [], theme.DANGER)])
