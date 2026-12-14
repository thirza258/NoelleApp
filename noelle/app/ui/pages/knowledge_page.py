"""Knowledge page (RAG Studio): local knowledge bases with documents, search, retrieval evaluation and settings.

Everything that touches the store runs in the model runtime (``RAG_*`` commands): listing knowledge
bases and their documents, indexing, search, and removing documents or whole bases. The shell never
opens the vector store itself.
"""

from __future__ import annotations

import html
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QColor, QGuiApplication
from PySide6.QtWidgets import (
    QAbstractItemView,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFileDialog,
    QFormLayout,
    QGridLayout,
    QHBoxLayout,
    QHeaderView,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMessageBox,
    QProgressBar,
    QSpinBox,
    QSplitter,
    QStackedWidget,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QTreeWidget,
    QTreeWidgetItem,
    QVBoxLayout,
    QWidget,
)
from noelle.app.i18n import tr

from noelle import paths
from noelle.app import icons, theme
from noelle.app.context import AppContext
from noelle.app.ui.widgets.common import (
    Banner,
    EmptyState,
    Panel,
    Pill,
    SearchField,
    Spinner,
    StatTile,
    button,
    human_bytes,
    label,
    time_ago,
)
from noelle.app.ui.widgets.knowledge_panel import EMBEDDING_CHOICES, FILE_FILTER, SUPPORTED_SUFFIXES, stage_label
from noelle.runtime import retrieval_eval
from noelle.runtime.hub_cache import is_downloaded
from noelle.runtime.protocol import Command, ErrorCode

OPTIONS_KEY = "rag.knowledge_bases"  # settings: {base name: {"chunk_tokens": int, "chunk_overlap": int}}
CHUNK_RANGE = (64, 2048)  # the bounds of Settings › Grounding
OVERLAP_RANGE = (1, 512)  # the runtime reads an overlap of 0 as "use the global default"
CASE_FILTER = tr("knowledge_page.case_file_filter", "JSON Lines (*.jsonl *.ndjson);;All files (*)")
# Search modes: None lets the runtime pick (rag.retrieval_mode, else hybrid where SQLite has FTS5).
RETRIEVAL_CHOICES = ((tr("knowledge_page.mode_auto", "Auto"), None),
                     (tr("knowledge_page.mode_hybrid", "Hybrid"), "hybrid"),
                     (tr("knowledge_page.mode_keyword", "Keyword"), "keyword"),
                     (tr("knowledge_page.mode_semantic", "Semantic"), "dense"))
RETRIEVAL_TIP = tr("knowledge_page.retrieval_tip",
                   "Hybrid merges keyword (BM25) and semantic (embedding) rankings with reciprocal rank fusion; "
                   "Keyword finds exact terms such as codes and names; Semantic finds passages with a similar "
                   "meaning. Auto uses the default from settings.")
SCORE_TIP = tr("knowledge_page.score_tip",
               "Semantic: cosine similarity. Keyword: BM25 relevance. Hybrid: fused rank score, 1.0 when both "
               "rankings put the passage first.")
ROLE = Qt.ItemDataRole.UserRole
STARTING = (tr("knowledge_page.runtime_starting", "Starting the model runtime…"),
            tr("knowledge_page.runtime_starting_message", "Knowledge bases appear as soon as it is ready."))
RUNTIME_STATES = {
    "stopped": (tr("knowledge_page.runtime_stopped", "The model runtime is not running"),
                tr("knowledge_page.runtime_stopped_message",
                   "Knowledge bases are indexed and searched by the local runtime. Restart it from the status bar.")),
    "crashed": (tr("knowledge_page.runtime_crashed", "The model runtime crashed"),
                tr("knowledge_page.runtime_crashed_message",
                   "Restart it from the status bar. Your knowledge bases are safe on disk.")),
    "unresponsive": (tr("knowledge_page.runtime_unresponsive", "The model runtime is not responding"),
                     tr("knowledge_page.runtime_unresponsive_message",
                        "It may be busy with a long job. This page comes back when the runtime answers again.")),
    "restarting": (tr("knowledge_page.runtime_restarting", "Restarting the model runtime…"),
                   tr("knowledge_page.runtime_restarting_message",
                      "It stopped unexpectedly and is being restarted. Your knowledge bases are safe on disk.")),
    "reconnecting": (tr("knowledge_page.runtime_reconnecting", "Reconnecting to the model runtime…"),
                     tr("knowledge_page.runtime_reconnecting_message", "This page comes back as soon as it answers.")),
    "failed": (tr("knowledge_page.runtime_failed", "The model runtime keeps crashing"),
               tr("knowledge_page.runtime_failed_message",
                  "Automatic restarts are paused. Check the runtime log, then restart it from the status bar.")),
}


# ============================================================================
# store access and formatting (no Qt)
# ============================================================================


def expand_documents(items: Iterable[str | Path]) -> list[str]:
    """Files to index: a folder stands for the supported files inside it, skipping hidden folders and files."""
    files: list[str] = []
    for item in items:
        path = Path(item)
        if not path.is_dir():
            files.append(str(path))
            continue
        found = (candidate for candidate in path.rglob("*")
                 if candidate.suffix.lower() in SUPPORTED_SUFFIXES and candidate.is_file()
                 and not any(part.startswith(".") for part in candidate.relative_to(path).parts))
        files += sorted(str(candidate) for candidate in found)
    return files


def snippet(text: Any, limit: int = 280) -> str:
    flat = " ".join(str(text or "").split())
    return flat if len(flat) <= limit else flat[:limit - 1].rstrip() + "…"


def format_citation(hit: dict[str, Any]) -> str:
    """A pasteable quote of a search hit: passage, document, page and location."""
    path = str(hit.get("path") or "")
    source = str(hit.get("source") or Path(path).name or tr("knowledge_page.citation_document", "document"))
    page = hit.get("page")
    where = tr("knowledge_page.citation_page", "{source}, p. {page}", source=source, page=page) \
        if page not in (None, "") else source
    location = f" ({path})" if path and path != source else ""
    return f"“{snippet(hit.get('text'))}” — {where}{location}"


def split_relevant(text: str) -> list[str]:
    return [part.strip() for part in text.replace("\n", ";").split(";") if part.strip()]


def _bounded(value: Any, bounds: tuple[int, int], fallback: Any) -> int:
    for candidate in (value, fallback):
        try:
            return min(max(int(candidate), bounds[0]), bounds[1])
        except (TypeError, ValueError):
            continue
    return bounds[0]


def _short_model(model: Any) -> str:
    return str(model or "").split("/")[-1]


# ============================================================================
# page
# ============================================================================


class KnowledgePage(QWidget):
    """Knowledge bases (local RAG collections): documents, search, retrieval evaluation and ingestion settings."""

    collections_changed = Signal()  # a knowledge base was filled, emptied or deleted

    def __init__(self, ctx: AppContext, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.ctx = ctx
        self.bases: list[dict[str, Any]] = []  # as RAG_LIST_COLLECTIONS reports them
        self.drafts: dict[str, str] = {}  # created here, no documents yet: name -> embedding model
        self.catalog: dict[str, list[dict[str, Any]]] = {}
        self.catalog_loaded = False
        self.catalog_error: str | None = None
        self.setAcceptDrops(True)

        root = QVBoxLayout(self)
        root.setContentsMargins(24, 18, 24, 18)
        root.setSpacing(14)
        head = QHBoxLayout()
        titles = QVBoxLayout()
        titles.setSpacing(2)
        titles.addWidget(label(tr("knowledge_page.knowledge_eyebrow", "KNOWLEDGE"), "eyebrow"))
        titles.addWidget(label(tr("knowledge.knowledge", "Knowledge"), "h2"))
        titles.addWidget(label(tr("knowledge.local_knowledge_bases_for_grounded", "Local knowledge bases for grounded answers: index documents, search them and measure "
                               "how well retrieval finds the right ones. Everything runs on this machine."), "muted",
                               wrap=True))
        head.addLayout(titles, 1)
        self.spinner = Spinner(16)
        head.addWidget(self.spinner)
        self.refresh_btn = button(tr("knowledge.refresh", "Refresh"), "refresh", "ghost")
        self.refresh_btn.clicked.connect(self.refresh)
        head.addWidget(self.refresh_btn)
        root.addLayout(head)
        self.error = Banner("danger", "")
        self.error.hide()
        root.addWidget(self.error)

        self.stack = QStackedWidget()
        root.addWidget(self.stack, 1)
        self.offline = EmptyState("cpu", *STARTING)
        self.stack.addWidget(self.offline)
        self.body = QSplitter(Qt.Orientation.Horizontal)
        self.stack.addWidget(self.body)

        side = Panel()
        side_layout = QVBoxLayout(side)
        side_layout.setContentsMargins(12, 12, 12, 12)
        side_layout.setSpacing(8)
        side_layout.addWidget(label(tr("knowledge.knowledge_bases", "KNOWLEDGE BASES"), "eyebrow"))
        self.list = QListWidget()
        self.list.currentRowChanged.connect(lambda _row: self._show_detail())
        side_layout.addWidget(self.list, 1)
        self.new_btn = button(tr("knowledge.new_knowledge_base", "New knowledge base"), "plus", "primary")
        self.new_btn.clicked.connect(self.new_base)
        side_layout.addWidget(self.new_btn)
        self.body.addWidget(side)

        self.detail_stack = QStackedWidget()
        self.no_bases = EmptyState("database", tr("knowledge.no_knowledge_bases_yet", "No knowledge bases yet"),
                                   tr("knowledge.create_one_add_documents_then", "Create one, add documents, then search it and measure its retrieval quality."),
                                   action=tr("knowledge.new_knowledge_base", "New knowledge base"))
        self.no_bases.action_clicked.connect(self.new_base)
        self.detail_stack.addWidget(self.no_bases)
        self.detail = QWidget()
        detail_layout = QVBoxLayout(self.detail)
        detail_layout.setContentsMargins(16, 0, 0, 0)
        detail_layout.setSpacing(8)
        title_row = QHBoxLayout()
        self.title = label("", "h3")
        title_row.addWidget(self.title)
        self.embedder_pill = Pill("", "unknown")
        title_row.addWidget(self.embedder_pill)
        title_row.addStretch(1)
        detail_layout.addLayout(title_row)
        self.info = label("", "faint", wrap=True)
        detail_layout.addWidget(self.info)
        self.embed_banner = Banner("warning", "")
        self.download_btn = self.embed_banner.add_action(tr("knowledge.download", "Download"),
                                                         lambda: self.download_embedder(self._model()), "primary")
        self.embed_banner.hide()
        detail_layout.addWidget(self.embed_banner)
        self.tabs = QTabWidget()
        self.documents = DocumentsTab(self)
        self.search = SearchTab(self)
        self.evaluate = EvaluateTab(self)
        self.settings_tab = SettingsTab(self)
        for widget, icon_name, text in ((self.documents, "file", tr("knowledge_page.tab_documents", "Documents")),
                                        (self.search, "search", tr("knowledge.search", "Search")),
                                        (self.evaluate, "gauge", tr("knowledge_page.tab_evaluate", "Evaluate")),
                                        (self.settings_tab, "sliders", tr("knowledge_page.tab_settings", "Settings"))):
            self.tabs.addTab(widget, icons.icon(icon_name, theme.TEXT_MUTED, 14), text)
        detail_layout.addWidget(self.tabs, 1)
        self.detail_stack.addWidget(self.detail)
        self.body.addWidget(self.detail_stack)
        self.body.setStretchFactor(1, 1)
        self.body.setSizes([290, 910])

        ctx.runtime.state_changed.connect(self._sync_runtime)
        ctx.downloads.job_updated.connect(self._on_download)
        ctx.downloads.job_finished.connect(self._on_download)
        self._sync_runtime()
        self._render_bases()

    # ------------------------------------------------------------- lifecycle
    def on_activated(self) -> None:
        self._sync_runtime()
        self.refresh()

    def shutdown(self) -> None:
        self.documents.cancel()
        self.evaluate.cancel()

    def _sync_runtime(self, _state: str = "") -> None:
        ready = bool(self.ctx.runtime.is_ready)
        if not ready:
            title, message = RUNTIME_STATES.get(str(self.ctx.runtime.state), STARTING)
            self.offline.title.setText(title)
            self.offline.message.setText(message)
        was_ready = self.stack.currentWidget() is self.body
        self.stack.setCurrentWidget(self.body if ready else self.offline)
        self.refresh_btn.setEnabled(ready)
        if ready and not was_ready and self.isVisible():
            self.refresh()

    # ------------------------------------------------------------------ data
    def refresh(self) -> None:
        """Ask the runtime for the knowledge bases and re-read the document catalogue."""
        if not self.ctx.runtime.is_ready:
            return
        self.spinner.start()
        handle = self.ctx.runtime.request(Command.RAG_LIST_COLLECTIONS)
        handle.finished.connect(self._on_bases)
        handle.failed.connect(self._on_bases_failed)
        documents = self.ctx.runtime.request(Command.RAG_LIST_DOCUMENTS)
        documents.finished.connect(lambda payload: self._on_catalog(payload.get("documents") or {}))
        documents.failed.connect(lambda payload: self._on_catalog_failed(
            payload.get("message") or tr("knowledge_page.unknown_error", "unknown error")))

    def after_change(self) -> None:
        self.refresh()
        self.collections_changed.emit()

    def _on_bases(self, payload: dict[str, Any]) -> None:
        self.spinner.stop()
        self.error.hide()
        self.bases = [dict(item) for item in payload.get("collections") or [] if item.get("name")]
        built = {item["name"] for item in self.bases}
        self.drafts = {name: model for name, model in self.drafts.items() if name not in built}
        self._render_bases()

    def _on_bases_failed(self, payload: dict[str, Any]) -> None:
        self.spinner.stop()
        self.show_error(tr("knowledge_page.could_not_list_bases", "Could not list the knowledge bases: {error}",
                           error=payload.get("message") or tr("knowledge_page.unknown_error", "unknown error")))

    def _on_catalog(self, catalog: dict[str, list[dict[str, Any]]]) -> None:
        self.catalog, self.catalog_loaded, self.catalog_error = catalog, True, None
        self._render_bases()

    def _on_catalog_failed(self, message: str) -> None:
        self.catalog, self.catalog_loaded, self.catalog_error = {}, True, message
        self._render_bases()

    def show_error(self, text: str) -> None:
        self.error.set_text(html.escape(text, quote=False))
        self.error.show()

    def base_names(self) -> set[str]:
        return {item["name"] for item in self.bases} | set(self.drafts)

    def all_bases(self) -> list[dict[str, Any]]:
        merged = [dict(item) for item in self.bases]
        merged += [{"name": name, "embedding_model": model, "documents": 0, "chunks": 0, "draft": True}
                   for name, model in self.drafts.items()]
        return sorted(merged, key=lambda item: (str(item["name"]).casefold(), str(item["name"])))

    def base_info(self, name: str | None) -> dict[str, Any] | None:
        return next((item for item in self.all_bases() if item["name"] == name), None)

    def current_base(self) -> str | None:
        item = self.list.currentItem()
        return item.data(ROLE) if item is not None else None

    def current_info(self) -> dict[str, Any] | None:
        return self.base_info(self.current_base())

    def select_base(self, name: str) -> None:
        for row in range(self.list.count()):
            if self.list.item(row).data(ROLE) == name:
                self.list.setCurrentRow(row)
                return

    def _source_bytes(self, name: str) -> int | None:
        documents = self.catalog.get(name)
        return sum(doc["size_bytes"] for doc in documents) if documents else None

    def _render_bases(self, select: str | None = None) -> None:
        current = select or self.current_base()
        bases = self.all_bases()
        self.list.blockSignals(True)
        self.list.clear()
        for info in bases:
            item = QListWidgetItem(self._describe(info))
            item.setData(ROLE, info["name"])
            item.setToolTip(self._tooltip(info))
            self.list.addItem(item)
        names = [info["name"] for info in bases]
        self.list.setCurrentRow(names.index(current) if current in names else (0 if names else -1))
        self.list.blockSignals(False)
        self._show_detail()

    def _describe(self, info: dict[str, Any]) -> str:
        model = _short_model(info.get("embedding_model"))
        if info.get("draft"):
            return tr("knowledge_page.draft_item", "{name}\nNew · add documents to build it\n{model}",
                      name=info["name"], model=model)
        counts = tr("knowledge_page.base_counts", "{documents} docs · {chunks} chunks",
                    documents=info.get("documents", 0), chunks=info.get("chunks", 0))
        size = self._source_bytes(info["name"])
        if size is not None:
            counts += f" · {human_bytes(size)}"
        return tr("knowledge_page.base_item", "{name}\n{counts}\n{model} · updated {updated}", name=info["name"],
                  counts=counts, model=model, updated=time_ago(info.get("updated_at")))

    def _tooltip(self, info: dict[str, Any]) -> str:
        lines = [str(info["name"]), tr("knowledge_page.tip_embedding_model", "Embedding model: {model}",
                                       model=info.get("embedding_model"))]
        if not info.get("draft"):
            lines.append(tr("knowledge_page.tip_vectors", "{dimension}-d vectors · {backend} search",
                            dimension=info.get("dimension", "?"), backend=info.get("backend", "?")))
            lines.append(tr("knowledge_page.tip_created_updated", "Created {created} · updated {updated}",
                            created=time_ago(info.get("created_at")), updated=time_ago(info.get("updated_at"))))
            size = self._source_bytes(info["name"])
            if size is not None:
                lines.append(tr("knowledge_page.tip_source_files", "Source files: {size}", size=human_bytes(size)))
        return "\n".join(lines)

    def _summary(self, info: dict[str, Any]) -> str:
        model = info.get("embedding_model")
        if info.get("draft"):
            return tr("knowledge_page.draft_summary",
                      "Not indexed yet · embedding model {model} · add files or a folder to build it", model=model)
        parts = [tr("knowledge_page.summary_documents", "{count} documents", count=info.get("documents", 0)),
                 tr("knowledge_page.summary_chunks", "{count} chunks", count=info.get("chunks", 0)),
                 tr("knowledge_page.summary_vectors", "{dimension}-d vectors ({backend})",
                    dimension=info.get("dimension", "?"), backend=info.get("backend", "?")),
                 tr("knowledge_page.summary_embedding_model", "embedding model {model}", model=model)]
        size = self._source_bytes(info["name"])
        if size is not None:
            parts.append(tr("knowledge_page.summary_source_size", "{size} of source files", size=human_bytes(size)))
        parts.append(tr("knowledge_page.summary_updated", "updated {when}", when=time_ago(info.get("updated_at"))))
        return " · ".join(parts)

    def _show_detail(self) -> None:
        info = self.current_info()
        self.detail_stack.setCurrentWidget(self.detail if info is not None else self.no_bases)
        documents: list[dict[str, Any]] | None = None
        if info is not None:
            self.title.setText(str(info["name"]))
            self.info.setText(self._summary(info))
            if info.get("draft"):
                documents = []
            elif self.catalog_loaded and self.catalog_error is None:
                documents = self.catalog.get(info["name"], [])
        self._update_embedder()
        self.documents.set_base(info, documents, self.catalog_error)
        self.search.set_base(info)
        self.evaluate.set_base(info, self.all_bases())
        self.settings_tab.set_base(info)

    # ------------------------------------------------------------- embedders
    def default_embedder(self) -> str:
        return str(self.ctx.settings.get("rag.embedding_model") or EMBEDDING_CHOICES[0]).strip()

    def embedder_ready(self, model: str) -> bool:
        model = model.strip()
        if not model:
            return False
        if model in self.ctx.downloaded_ids():
            return True
        return is_downloaded(model, cache_dir=paths.hf_hub_cache(self.ctx.settings.get("storage.hf_home")))

    def download_embedder(self, model: str) -> None:
        model = model.strip()
        if not model:
            return
        from noelle.app.services.hf_client import ModelSummary

        self.ctx.downloads.start(model, summary=ModelSummary(id=model, pipeline_tag="sentence-similarity"))
        self.ctx.toast(tr("knowledge.downloading_model", "Downloading {model}…", model=model), "info")
        self._update_embedder()

    def _model(self) -> str:
        info = self.current_info()
        return str(info.get("embedding_model") or "") if info is not None else ""

    def _update_embedder(self) -> None:
        model = self._model()
        if not model or self.embedder_ready(model):
            self.embedder_pill.set_level("green")
            self.embedder_pill.set_text(tr("knowledge.embedder_ready", "Embedder ready"))
            self.embedder_pill.setToolTip(model)
            self.embed_banner.hide()
            return
        job = self.ctx.downloads.job(model)
        downloading = job is not None and job.active
        self.embedder_pill.set_level("yellow")
        self.embedder_pill.set_text(tr("knowledge.embedder_downloading", "Embedder downloading") if downloading else tr("knowledge.embedder_missing", "Embedder missing"))
        self.embedder_pill.setToolTip(model)
        shown = html.escape(model, quote=False)
        if downloading:
            self.embed_banner.set_text(tr("knowledge.downloading_the_embedding_model_b", "Downloading the embedding model <b>{shown}</b>… {fraction:.0%}", shown=shown, fraction=job.fraction))
        else:
            self.embed_banner.set_text(tr("knowledge.the_embedding_model_b_shown", "The embedding model <b>{shown}</b> is not downloaded yet. Adding documents, search and evaluation need it.", shown=shown))
        self.download_btn.setVisible(not downloading)
        self.embed_banner.show()

    def _on_download(self, repo_id: str, *_args: Any) -> None:
        if repo_id == self._model():
            self._update_embedder()

    # --------------------------------------------------------------- actions
    def new_base(self) -> None:
        dialog = NewBaseDialog(self)
        try:
            if dialog.exec() == QDialog.DialogCode.Accepted:
                self.create_base(*dialog.values())
        finally:
            dialog.deleteLater()

    def create_base(self, name: str, model: str) -> bool:
        """Add an empty knowledge base; the runtime creates it with the first documents added to it."""
        name, model = name.strip(), model.strip()
        if not name or not model or name in self.base_names():
            return False
        self.drafts[name] = model
        self._render_bases(select=name)
        self.tabs.setCurrentWidget(self.documents)
        return True

    def delete_current_base(self) -> None:
        info = self.current_info()
        if info is None:
            return
        name = str(info["name"])
        if QMessageBox.question(self, tr("knowledge.delete_knowledge_base", "Delete knowledge base"), tr("knowledge.delete_the_knowledge_base_name", "Delete the knowledge base '{name}' and its index? Your original files are not touched.", name=name)) != QMessageBox.StandardButton.Yes:
            return
        if info.get("draft"):
            self.drafts.pop(name, None)
            self.forget_base_options(name)
            self._render_bases()
            return
        handle = self.ctx.runtime.request(Command.RAG_DELETE_COLLECTION, {"collection": name})
        handle.finished.connect(lambda _payload: self._on_deleted(name))
        handle.failed.connect(lambda payload: self.show_error(tr(
            "knowledge_page.could_not_delete_base", "Could not delete '{name}': {error}", name=name,
            error=payload.get("message") or tr("knowledge_page.unknown_error", "unknown error"))))

    def _on_deleted(self, name: str) -> None:
        self.forget_base_options(name)
        self.ctx.toast(tr("knowledge.deleted_the_knowledge_base_name", "Deleted the knowledge base '{name}'.", name=name), "success")
        self.after_change()

    # ------------------------------------------------------ ingestion options
    def base_options(self, name: str) -> dict[str, int]:
        """Chunk size and overlap for documents added to ``name`` (its own values, else the global ones)."""
        stored = self._stored_options().get(name)
        stored = stored if isinstance(stored, dict) else {}
        return {"chunk_tokens": _bounded(stored.get("chunk_tokens"), CHUNK_RANGE,
                                         self.ctx.settings.get("rag.chunk_tokens", 512)),
                "chunk_overlap": _bounded(stored.get("chunk_overlap"), OVERLAP_RANGE,
                                          self.ctx.settings.get("rag.chunk_overlap", 64))}

    def set_base_options(self, name: str, chunk_tokens: int, chunk_overlap: int) -> None:
        stored = self._stored_options()
        stored[name] = {"chunk_tokens": int(chunk_tokens), "chunk_overlap": int(chunk_overlap)}
        self.ctx.settings.set(OPTIONS_KEY, stored)

    def forget_base_options(self, name: str) -> None:
        stored = self._stored_options()
        if stored.pop(name, None) is not None:
            self.ctx.settings.set(OPTIONS_KEY, stored)

    def _stored_options(self) -> dict[str, Any]:
        stored = self.ctx.settings.get(OPTIONS_KEY)
        return dict(stored) if isinstance(stored, dict) else {}

    # ------------------------------------------------------------ drag & drop
    def dragEnterEvent(self, event: Any) -> None:  # noqa: N802
        if event.mimeData().hasUrls() and self.ctx.runtime.is_ready and self.current_info() is not None:
            event.acceptProposedAction()

    def dropEvent(self, event: Any) -> None:  # noqa: N802
        files = [url.toLocalFile() for url in event.mimeData().urls() if url.isLocalFile()]
        if files:
            self.tabs.setCurrentWidget(self.documents)
            self.documents.ingest(files)


# ============================================================================
# new knowledge base
# ============================================================================


class NewBaseDialog(QDialog):
    """Name and embedding model of a new knowledge base; offers to download a missing embedding model."""

    def __init__(self, page: KnowledgePage) -> None:
        super().__init__(page)
        self.page = page
        self.setWindowTitle(tr("knowledge.new_knowledge_base", "New knowledge base"))
        self.setMinimumWidth(520)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(20, 18, 20, 16)
        layout.setSpacing(12)
        form = QFormLayout()
        form.setVerticalSpacing(10)
        self.name = QLineEdit()
        self.name.setMaxLength(200)
        self.name.setPlaceholderText(tr("knowledge.e_g_product_manuals", "e.g. Product manuals"))
        form.addRow(tr("knowledge.name", "Name"), self.name)
        self.model = QComboBox()
        self.model.setEditable(True)
        self.model.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.model.setMinimumContentsLength(28)
        default = page.default_embedder()
        for choice in [default] + [c for c in EMBEDDING_CHOICES if c != default]:
            self.model.addItem(choice)
        form.addRow(tr("knowledge.embedding_model", "Embedding model"), self.model)
        layout.addLayout(form)
        status = QHBoxLayout()
        self.pill = Pill("", "unknown")
        status.addWidget(self.pill)
        self.note = label("", "faint", wrap=True)
        status.addWidget(self.note, 1)
        self.download_btn = button(tr("knowledge.download", "Download"), "download")
        self.download_btn.clicked.connect(self._download)
        status.addWidget(self.download_btn)
        layout.addLayout(status)
        layout.addWidget(label(tr("knowledge.the_embedding_model_is_fixed", "The embedding model is fixed once the base has documents. Bases can use different "
                               "models, and Evaluate › Compare measures which one retrieves better."), "faint",
                               wrap=True))
        self.problem = label("", "error", wrap=True)
        self.problem.hide()
        layout.addWidget(self.problem)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        self.create_btn = buttons.button(QDialogButtonBox.StandardButton.Ok)
        self.create_btn.setText(tr("knowledge.create", "Create"))
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)
        self.name.textChanged.connect(lambda _text: self._validate())
        self.model.currentTextChanged.connect(lambda _text: self._update_status())
        page.ctx.downloads.job_updated.connect(self._on_download)
        page.ctx.downloads.job_finished.connect(self._on_download)
        self._update_status()

    def values(self) -> tuple[str, str]:
        return self.name.text().strip(), self.model.currentText().strip()

    def _validate(self) -> None:
        name, model = self.values()
        taken = bool(name) and name in self.page.base_names()
        self.problem.setText(tr("knowledge.a_knowledge_base_with_this", "A knowledge base with this name already exists.") if taken else "")
        self.problem.setVisible(taken)
        self.create_btn.setEnabled(bool(name) and bool(model) and not taken)

    def _update_status(self) -> None:
        model = self.model.currentText().strip()
        job = self.page.ctx.downloads.job(model) if model else None
        if model and self.page.embedder_ready(model):
            level, text, note = ("green", tr("knowledge_page.embedder_downloaded", "Downloaded"),
                                 tr("knowledge_page.ready_to_index", "Ready to index on this machine."))
        elif job is not None and job.active:
            level, text, note = ("info", tr("knowledge_page.embedder_downloading", "Downloading"),
                                 tr("knowledge_page.fraction_downloaded", "{fraction:.0%} downloaded…",
                                    fraction=job.fraction))
        else:
            level, text, note = ("yellow", tr("knowledge_page.embedder_not_downloaded", "Not downloaded"),
                                 tr("knowledge_page.download_before_adding",
                                    "Download it before adding documents (one-time download)."))
        self.pill.set_level(level)
        self.pill.set_text(text)
        self.note.setText(note)
        self.download_btn.setVisible(level == "yellow" and bool(model))
        self._validate()

    def _download(self) -> None:
        self.page.download_embedder(self.model.currentText())
        self._update_status()

    def _on_download(self, repo_id: str, *_args: Any) -> None:
        if repo_id == self.model.currentText().strip():
            self._update_status()


# ============================================================================
# documents
# ============================================================================


class DocumentsTab(QWidget):
    def __init__(self, page: KnowledgePage) -> None:
        super().__init__()
        self.page = page
        self.ctx = page.ctx
        self.base: dict[str, Any] | None = None
        self._ingest: Any = None
        self._removing = False
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 12, 0, 0)
        layout.setSpacing(10)
        bar = QHBoxLayout()
        self.add_files_btn = button(tr("knowledge.add_files", "Add files…"), "upload", "primary")
        self.add_files_btn.clicked.connect(self._pick_files)
        bar.addWidget(self.add_files_btn)
        self.add_folder_btn = button(tr("knowledge.add_folder", "Add folder…"), "folder")
        self.add_folder_btn.clicked.connect(self._pick_folder)
        bar.addWidget(self.add_folder_btn)
        bar.addWidget(label(tr("knowledge.or_drop_files_and_folders", "or drop files and folders here"), "faint"))
        bar.addStretch(1)
        self.remove_btn = button(tr("knowledge.remove", "Remove"), "trash", "ghost",
                                 tooltip=tr("knowledge.remove_the_selected_documents_from", "Remove the selected documents from this knowledge base (files stay on disk)"))
        self.remove_btn.clicked.connect(self.remove_selected)
        bar.addWidget(self.remove_btn)
        self.delete_btn = button(tr("knowledge.delete_knowledge_base_2", "Delete knowledge base…"), "trash", "danger")
        self.delete_btn.clicked.connect(self.page.delete_current_base)
        bar.addWidget(self.delete_btn)
        layout.addLayout(bar)

        self.progress_row = QWidget()
        progress_layout = QHBoxLayout(self.progress_row)
        progress_layout.setContentsMargins(0, 0, 0, 0)
        self.progress = QProgressBar()
        self.progress.setRange(0, 1000)
        progress_layout.addWidget(self.progress, 1)
        self.cancel_btn = button(tr("knowledge.cancel", "Cancel"), "x", "ghost")
        self.cancel_btn.clicked.connect(self.cancel)
        progress_layout.addWidget(self.cancel_btn)
        self.progress_row.hide()
        layout.addWidget(self.progress_row)
        self.status = label("", "faint", wrap=True)
        layout.addWidget(self.status)

        self.tree = QTreeWidget()
        self.tree.setHeaderLabels([tr("knowledge.document", "Document"), tr("knowledge.chunks", "Chunks"), tr("knowledge.size", "Size"), tr("knowledge.added", "Added")])
        self.tree.setRootIsDecorated(False)
        self.tree.setUniformRowHeights(True)
        self.tree.setAlternatingRowColors(True)
        self.tree.setIndentation(0)
        self.tree.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self.tree.header().setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        for column, width in ((1, 70), (2, 90), (3, 110)):
            self.tree.setColumnWidth(column, width)
        self.tree.itemSelectionChanged.connect(self._update_buttons)
        layout.addWidget(self.tree, 1)
        self.hint = label("", "muted", wrap=True)
        layout.addWidget(self.hint)

    @property
    def busy(self) -> bool:
        return self._ingest is not None or self._removing

    def set_base(self, info: dict[str, Any] | None, documents: list[dict[str, Any]] | None,
                 error: str | None) -> None:
        self.base = info
        self.tree.clear()
        for doc in documents or []:
            item = QTreeWidgetItem([doc["name"], str(doc["chunks"]), human_bytes(doc["size_bytes"]),
                                    time_ago(doc["added_at"])])
            item.setData(0, ROLE, doc["path"])
            item.setToolTip(0, doc["path"])
            for column in (1, 2):
                item.setTextAlignment(column, Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
            self.tree.addTopLevelItem(item)
        if info is None or documents:
            hint = ""
        elif documents is None:
            hint = tr("knowledge_page.document_list_unavailable", "The document list is unavailable: {error}",
                      error=error) if error else tr("knowledge_page.reading_document_list", "Reading the document list…")
        elif info.get("documents"):
            hint = tr("knowledge_page.documents_not_listed",
                      "The runtime reports {count} document(s) but listed none for this base. Refresh to "
                      "read it again.", count=info["documents"])
        else:
            hint = tr("knowledge_page.no_documents_yet",
                      "No documents yet. Add files or a whole folder: PDF, Word, Markdown, text, HTML, CSV, JSON and "
                      "code files are indexed on this machine.")
        self.hint.setText(hint)
        self.hint.setVisible(bool(hint))
        self._update_buttons()

    def _update_buttons(self) -> None:
        idle = self.base is not None and not self.busy
        self.add_files_btn.setEnabled(idle)
        self.add_folder_btn.setEnabled(idle)
        self.delete_btn.setEnabled(idle)
        self.remove_btn.setEnabled(idle and bool(self.tree.selectedItems()))

    def _pick_files(self) -> None:
        files, _ = QFileDialog.getOpenFileNames(self, tr("knowledge.add_documents", "Add documents"), "", FILE_FILTER)
        if files:
            self.ingest(files)

    def _pick_folder(self) -> None:
        folder = QFileDialog.getExistingDirectory(self, tr("knowledge.add_a_folder_of_documents", "Add a folder of documents"))
        if folder:
            self.ingest([folder])

    # --------------------------------------------------------------- ingest
    def ingest(self, items: Iterable[str | Path]) -> bool:
        """Index files (folders are expanded) into the selected knowledge base with its chunk settings."""
        if self.base is None or self.busy:
            return False
        files = expand_documents(items)
        if not files:
            self.ctx.toast(tr("knowledge.no_supported_documents_found", "No supported documents found."), "info")
            return False
        name = str(self.base["name"])
        model = str(self.base.get("embedding_model") or "")
        if not self.page.embedder_ready(model):
            self.ctx.toast(tr("knowledge.download_the_embedding_model_first", "Download the embedding model first."), "warning")
            return False
        options = self.page.base_options(name)
        handle = self.ctx.runtime.request(Command.RAG_INGEST, {"collection": name, "files": files,
                                                               "embedding_model": model, **options})
        handle.progress.connect(self._on_progress)
        handle.status.connect(lambda payload: self.status.setText(str(payload.get("message") or "")))
        handle.finished.connect(lambda result: self._on_ingested(name, result))
        handle.failed.connect(lambda payload: self._on_ingest_failed(name, payload))
        self._ingest = handle
        self.progress.setValue(0)
        self.progress_row.show()
        self.status.setText(tr("knowledge.indexing_len_file_s_into", "Indexing {len} file(s) into '{name}'…", len=len(files), name=name))
        self._update_buttons()
        return True

    def cancel(self) -> None:
        if self._ingest is not None:
            self._ingest.cancel()
            self.status.setText(tr("knowledge.cancelling_files_already_indexed_are", "Cancelling… files already indexed are kept."))

    def _on_progress(self, data: dict[str, Any]) -> None:
        total = int(data.get("total") or 0)
        current = int(data.get("current") or 0)
        stage = str(data.get("stage") or "")
        name = str(data.get("file") or "")
        if stage == "embed":  # counts chunks inside the current file; the bar stays on the file scale
            self.status.setText(tr("knowledge.embedding_name_chunk_current_total", "Embedding {name} · chunk {current}/{total}", name=name, current=current, total=total))
            return
        if total:
            self.progress.setValue(int(current / total * 1000))
        self.status.setText(tr("knowledge.capitalize_name_current_total_files", "{capitalize} · {name} ({current}/{total} files)", capitalize=stage_label(stage), name=name, current=current, total=total))

    def _finish_ingest(self) -> None:
        self._ingest = None
        self.progress_row.hide()
        self._update_buttons()
        self.page.after_change()

    def _on_ingested(self, name: str, result: dict[str, Any]) -> None:
        skipped = result.get("skipped") or []
        note = ""
        if skipped:
            shown = ", ".join(f"{Path(str(item.get('path') or '')).name} ({item.get('reason')})"
                              for item in skipped[:3])
            note = tr("knowledge_page.skipped_note_more", " · skipped {count}: {files} and {more} more",
                      count=len(skipped), files=shown, more=len(skipped) - 3) if len(skipped) > 3 else \
                tr("knowledge_page.skipped_note", " · skipped {count}: {files}", count=len(skipped), files=shown)
        self.status.setText(tr("knowledge.added_get_document_s_to", "Added {get} document(s) to '{name}', {get_2} chunks in {value:.1f} s{note}", get=result.get('documents_added', 0), name=name, get_2=result.get('chunks_added', 0), value=float(result.get('elapsed_ms') or 0) / 1000, note=note))
        self._finish_ingest()

    def _on_ingest_failed(self, name: str, payload: dict[str, Any]) -> None:
        if payload.get("code") == ErrorCode.CANCELLED:
            self.status.setText(tr("knowledge.indexing_into_name_was_cancelled", "Indexing into '{name}' was cancelled. Files finished before that were kept.", name=name))
        else:
            self.status.setText(tr("knowledge.indexing_into_name_failed_value", "Indexing into '{name}' failed: {value}", name=name, value=payload.get('message') or tr("knowledge_page.unknown_error", "unknown error")))
        self._finish_ingest()

    # --------------------------------------------------------------- remove
    def remove_selected(self) -> None:
        if self.base is None or self.busy:
            return
        selected = [str(item.data(0, ROLE)) for item in self.tree.selectedItems()]
        if not selected:
            return
        name = str(self.base["name"])
        what = f"'{Path(selected[0]).name}'" if len(selected) == 1 else \
            tr("knowledge_page.n_documents", "{count} documents", count=len(selected))
        if QMessageBox.question(self, tr("knowledge.remove_documents", "Remove documents"), tr("knowledge.remove_what_from_name_the", "Remove {what} from '{name}'? The files on disk are not touched.", what=what, name=name)) != QMessageBox.StandardButton.Yes:
            return
        self._removing = True
        self._update_buttons()
        self.status.setText(tr("knowledge.removing_what", "Removing {what}…", what=what))
        handle = self.page.ctx.runtime.request(Command.RAG_DELETE_DOCUMENT, {"collection": name, "paths": selected})
        handle.finished.connect(lambda payload: self._on_removed(name, int(payload.get("removed") or 0)))
        handle.failed.connect(lambda payload: self._on_remove_failed(
            payload.get("message") or tr("knowledge_page.unknown_error", "unknown error")))

    def _on_removed(self, name: str, count: int) -> None:
        self._removing = False
        self.status.setText(tr("knowledge.removed_count_document_s_from", "Removed {count} document(s) from '{name}'.", count=count, name=name))
        self._update_buttons()
        self.page.after_change()

    def _on_remove_failed(self, message: str) -> None:
        self._removing = False
        self.status.setText(tr("knowledge.could_not_remove_the_documents", "Could not remove the documents: {message}", message=message))
        self._update_buttons()


# ============================================================================
# search
# ============================================================================


class SearchTab(QWidget):
    def __init__(self, page: KnowledgePage) -> None:
        super().__init__()
        self.page = page
        self.ctx = page.ctx
        self.base: dict[str, Any] | None = None
        self.hits: list[dict[str, Any]] = []
        self._token = 0
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 12, 0, 0)
        layout.setSpacing(10)
        row = QHBoxLayout()
        self.query = SearchField(tr("knowledge.ask_something_your_documents_answer", "Ask something your documents answer…"))
        self.query.returnPressed.connect(self.run_search)
        row.addWidget(self.query, 1)
        row.addWidget(label(tr("knowledge.mode", "Mode"), "muted"))
        self.mode = QComboBox()
        for text, value in RETRIEVAL_CHOICES:
            self.mode.addItem(text, value)
        self.mode.setToolTip(RETRIEVAL_TIP)
        row.addWidget(self.mode)
        row.addWidget(label(tr("knowledge.top_k", "Top k"), "muted"))
        self.top_k = QSpinBox()
        self.top_k.setRange(1, 50)
        self.top_k.setValue(_bounded(self.ctx.settings.get("rag.top_k"), (1, 50), 4))
        row.addWidget(self.top_k)
        self.search_btn = button(tr("knowledge.search", "Search"), "search", "primary")
        self.search_btn.clicked.connect(self.run_search)
        row.addWidget(self.search_btn)
        layout.addLayout(row)
        self.results = QTreeWidget()
        self.results.setHeaderLabels(["#", tr("knowledge.score", "Score"), tr("knowledge.document", "Document"), tr("knowledge.page", "Page"), tr("knowledge.passage", "Passage")])
        self.results.headerItem().setToolTip(1, SCORE_TIP)
        self.results.setRootIsDecorated(False)
        self.results.setUniformRowHeights(True)
        self.results.setAlternatingRowColors(True)
        self.results.setIndentation(0)
        self.results.header().setSectionResizeMode(4, QHeaderView.ResizeMode.Stretch)
        for column, width in ((0, 36), (1, 64), (2, 200), (3, 50)):
            self.results.setColumnWidth(column, width)
        self.results.itemSelectionChanged.connect(self._update_copy)
        self.results.itemDoubleClicked.connect(lambda *_args: self.copy_citation())
        layout.addWidget(self.results, 1)
        foot = QHBoxLayout()
        self.status = label("", "faint", wrap=True)
        foot.addWidget(self.status, 1)
        self.copy_btn = button(tr("knowledge.copy_citation", "Copy citation"), "copy", tooltip=tr("knowledge.copy_the_passage_with_its", "Copy the passage with its document and page"))
        self.copy_btn.clicked.connect(self.copy_citation)
        foot.addWidget(self.copy_btn)
        layout.addLayout(foot)
        self._update_copy()

    def set_base(self, info: dict[str, Any] | None) -> None:
        if (info or {}).get("name") != (self.base or {}).get("name"):
            self._token += 1  # drop answers for the previous base
            self.results.clear()
            self.hits = []
            self.status.setText("")
        self.base = info
        searchable = info is not None and bool(info.get("chunks"))
        for widget in (self.query, self.mode, self.top_k, self.search_btn):
            widget.setEnabled(searchable)
        if info is not None and not searchable:
            self.status.setText(tr("knowledge.add_documents_to_this_knowledge", "Add documents to this knowledge base to search it."))
        self._update_copy()

    def run_search(self) -> None:
        text = self.query.text().strip()
        if self.base is None or not self.base.get("chunks") or not text:
            return
        if not self.page.embedder_ready(str(self.base.get("embedding_model") or "")):
            self.status.setText(tr("knowledge.download_the_embedding_model_of", "Download the embedding model of this knowledge base first."))
            return
        self._token += 1
        token = self._token
        self.results.clear()
        self.hits = []
        self.status.setText(tr("knowledge.searching", "Searching…"))
        request: dict[str, Any] = {"collection": self.base["name"], "query": text, "top_k": self.top_k.value()}
        mode = self.mode.currentData()
        if mode:
            request["retrieval_mode"] = mode
        handle = self.ctx.runtime.request(Command.RAG_QUERY, request)
        handle.finished.connect(lambda payload: self._show(token, payload))
        handle.failed.connect(lambda payload: self._failed(token, payload))
        self._update_copy()

    def _show(self, token: int, payload: dict[str, Any]) -> None:
        if token != self._token:
            return
        self.hits = [dict(hit) for hit in payload.get("hits") or []]
        for rank, hit in enumerate(self.hits, start=1):
            page = hit.get("page")
            item = QTreeWidgetItem([str(rank), f"{float(hit.get('score') or 0.0):.3f}", str(hit.get("source") or ""),
                                    str(page) if page not in (None, "") else "—", snippet(hit.get("text"), 220)])
            item.setData(0, ROLE, rank - 1)
            item.setToolTip(2, str(hit.get("path") or ""))
            item.setToolTip(4, str(hit.get("text") or "")[:1500])
            self.results.addTopLevelItem(item)
        latency = payload.get("latency_ms")
        if not self.hits:
            self.status.setText(tr("knowledge.no_matches", "No matches."))
        else:
            took = tr("knowledge_page.took_ms", " in {ms:.0f} ms", ms=float(latency)) if latency is not None else ""
            mode = self.hits[0].get("retrieval")
            via = tr("knowledge_page.via_mode", " · {mode} search", mode=mode) if isinstance(mode, str) and mode else ""
            self.status.setText(tr("knowledge.len_passage_s_took_via", "{len} passage(s){took}{via}. Select one to copy it as a citation.", len=len(self.hits), took=took, via=via))
            self.results.setCurrentItem(self.results.topLevelItem(0))
        self._update_copy()

    def _failed(self, token: int, payload: dict[str, Any]) -> None:
        if token == self._token:
            self.status.setText(tr("knowledge.search_failed_value", "Search failed: {value}",
                                   value=payload.get('message') or tr("knowledge_page.unknown_error", "unknown error")))

    def _update_copy(self) -> None:
        self.copy_btn.setEnabled(self.results.currentItem() is not None and bool(self.hits))

    def copy_citation(self) -> None:
        item = self.results.currentItem()
        if item is None or not self.hits:
            return
        QGuiApplication.clipboard().setText(format_citation(self.hits[int(item.data(0, ROLE))]))
        self.ctx.toast(tr("knowledge.citation_copied", "Citation copied"), "success")


# ============================================================================
# evaluation
# ============================================================================


@dataclass
class _EvalRun:
    token: int
    cases: list[retrieval_eval.EvalCase]
    k: int
    bases: list[str]
    queue: list[tuple[str, int]]  # (base, case index) still to query: every case on A, then on B
    hits: dict[str, list[list[dict[str, Any]] | None]]
    handle: Any = None

    @property
    def total(self) -> int:
        return len(self.cases) * len(self.bases)


class RunView(QWidget):
    """Mean metrics and per-case results of one knowledge base."""

    COLUMNS = [tr("knowledge.query", "Query"), tr("knowledge_page.col_hit", "Hit"),
               tr("knowledge_page.col_recall", "Recall"), tr("knowledge_page.col_precision", "Precision"), "RR",
               "nDCG", tr("knowledge_page.col_rank", "Rank")]

    def __init__(self, tag: str) -> None:
        super().__init__()
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(8)
        head = QHBoxLayout()
        head.addWidget(Pill(tag, "accent"))
        self.title = label("", "h3")
        head.addWidget(self.title, 1)
        layout.addLayout(head)
        self.grid = QGridLayout()
        self.grid.setSpacing(8)
        self.tiles = {key: StatTile(retrieval_eval.metric_label(key, 5)) for key, _template in retrieval_eval.METRICS}
        self.set_columns(len(self.tiles))
        layout.addLayout(self.grid)
        self.table = QTableWidget(0, len(self.COLUMNS))
        self.table.setHorizontalHeaderLabels(self.COLUMNS)
        self.table.verticalHeader().setDefaultSectionSize(theme.TABLE_ROW_HEIGHT)
        self.table.setShowGrid(False)
        self.table.setAlternatingRowColors(True)
        self.table.horizontalHeaderItem(4).setToolTip(tr("knowledge.reciprocal_rank_1_rank_of", "Reciprocal rank: 1 / rank of the first relevant hit"))
        self.table.horizontalHeaderItem(6).setToolTip(tr("knowledge.rank_of_the_first_relevant", "Rank of the first relevant hit"))
        header = self.table.horizontalHeader()
        header.setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        header.setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        layout.addWidget(self.table, 1)

    def set_columns(self, columns: int) -> None:
        """Lay the metric tiles out in ``columns`` columns (one row alone, a narrower grid side by side)."""
        for index, tile in enumerate(self.tiles.values()):
            self.grid.removeWidget(tile)
            self.grid.addWidget(tile, index // columns, index % columns)
        for column in range(len(self.tiles)):
            self.grid.setColumnStretch(column, 1 if column < columns else 0)

    def show_report(self, base: str, report: retrieval_eval.EvalReport,
                    baseline: retrieval_eval.EvalReport | None = None) -> None:
        self.title.setText(base)
        for key, tile in self.tiles.items():
            tile.title.setText(retrieval_eval.metric_label(key, report.k).upper())
            value = report.metric(key)
            notes = [tr("knowledge_page.hits_of_queries", "{hits} of {total} queries", hits=report.hits,
                        total=len(report.cases))] if key == "hit_rate" else []
            if baseline is not None:
                notes.append(tr("knowledge_page.delta_vs_a", "{delta:+.2f} vs A", delta=value - baseline.metric(key)))
            tile.set(f"{value:.2f}", " · ".join(notes))
        self.table.setRowCount(len(report.cases))
        for row, result in enumerate(report.cases):
            cells = [result.case.query, tr("knowledge_page.hit_yes", "yes") if result.hit else
                     tr("knowledge_page.hit_no", "no"), f"{result.recall:.2f}",
                     f"{result.precision:.2f}", f"{result.reciprocal_rank:.2f}", f"{result.ndcg:.2f}",
                     f"#{result.first_rank}" if result.first_rank else "—"]
            for column, text in enumerate(cells):
                item = QTableWidgetItem(text)
                if column:
                    item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
                self.table.setItem(row, column, item)
            self.table.item(row, 0).setToolTip(_case_tooltip(result))
            self.table.item(row, 1).setForeground(QColor(theme.SUCCESS if result.hit else theme.DANGER))


def _case_tooltip(result: retrieval_eval.CaseResult) -> str:
    relevant = set(result.relevant_ranks)
    lines = [result.case.query, "", tr("knowledge_page.retrieved_heading", "Retrieved:")]
    lines += [tr("knowledge_page.retrieved_relevant", "{rank}. {name}  (relevant)", rank=rank, name=name)
              if rank in relevant else f"{rank}. {name}"
              for rank, name in enumerate(result.retrieved, start=1)] or [tr("knowledge_page.retrieved_nothing", "nothing")]
    if result.missed:
        lines += ["", tr("knowledge_page.not_found", "Not found: {names}", names=", ".join(result.missed))]
    return "\n".join(lines)


class EvaluateTab(QWidget):
    """Test cases, a run over one or two knowledge bases, and their metrics side by side."""

    def __init__(self, page: KnowledgePage) -> None:
        super().__init__()
        self.page = page
        self.ctx = page.ctx
        self.base: dict[str, Any] | None = None
        self.reports: dict[str, retrieval_eval.EvalReport] = {}
        self._run: _EvalRun | None = None
        self._token = 0
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 12, 0, 0)
        splitter = QSplitter(Qt.Orientation.Vertical)
        layout.addWidget(splitter)

        editor = QWidget()
        editor_layout = QVBoxLayout(editor)
        editor_layout.setContentsMargins(0, 0, 0, 8)
        editor_layout.setSpacing(8)
        head = QHBoxLayout()
        head.addWidget(label(tr("knowledge.test_cases", "TEST CASES"), "eyebrow"))
        head.addWidget(label(tr("knowledge.a_query_per_row_and", "A query per row and the documents that answer it: file names or path fragments, "
                             "separated by ;"), "faint"), 1)
        self.add_btn = button(tr("knowledge.add", "Add"), "plus", "ghost")
        self.add_btn.clicked.connect(self.add_case)
        head.addWidget(self.add_btn)
        self.remove_btn = button(tr("knowledge.remove", "Remove"), "trash", "ghost")
        self.remove_btn.clicked.connect(self.remove_cases)
        head.addWidget(self.remove_btn)
        self.import_btn = button(tr("knowledge.import", "Import…"), "upload", "ghost", tooltip=tr("knowledge.load_test_cases_from_a", "Load test cases from a JSON Lines file"))
        self.import_btn.clicked.connect(self._pick_import)
        head.addWidget(self.import_btn)
        self.export_btn = button(tr("knowledge.export", "Export…"), "download", "ghost", tooltip=tr("knowledge.save_the_test_cases_as", "Save the test cases as JSON Lines"))
        self.export_btn.clicked.connect(self._pick_export)
        head.addWidget(self.export_btn)
        editor_layout.addLayout(head)
        self.table = QTableWidget(0, 2)
        self.table.setHorizontalHeaderLabels([tr("knowledge.query", "Query"), tr("knowledge.relevant_documents", "Relevant documents")])
        self.table.verticalHeader().setDefaultSectionSize(theme.TABLE_ROW_HEIGHT)
        self.table.setShowGrid(False)
        self.table.setAlternatingRowColors(True)
        self.table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        self.table.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        editor_layout.addWidget(self.table, 1)

        controls = QHBoxLayout()
        self.base_label = label("", "muted")
        controls.addWidget(self.base_label)
        controls.addSpacing(12)
        controls.addWidget(label(tr("knowledge.compare_with", "Compare with"), "muted"))
        self.compare = QComboBox()
        self.compare.setMinimumWidth(200)
        controls.addWidget(self.compare)
        controls.addSpacing(12)
        controls.addWidget(label("k", "muted"))
        self.k = QSpinBox()
        self.k.setRange(1, 50)
        self.k.setValue(5)
        controls.addWidget(self.k)
        controls.addStretch(1)
        self.progress = QProgressBar()
        self.progress.setRange(0, 1000)
        self.progress.setFixedWidth(160)
        self.progress.hide()
        controls.addWidget(self.progress)
        self.cancel_btn = button(tr("knowledge.cancel", "Cancel"), "x", "ghost")
        self.cancel_btn.clicked.connect(self.cancel)
        self.cancel_btn.hide()
        controls.addWidget(self.cancel_btn)
        self.run_btn = button(tr("knowledge.run_evaluation", "Run evaluation"), "play", "primary")
        self.run_btn.clicked.connect(self.run)
        controls.addWidget(self.run_btn)
        editor_layout.addLayout(controls)
        self.status = label("", "faint", wrap=True)
        editor_layout.addWidget(self.status)
        self.error = Banner("danger", "")
        self.error.hide()
        editor_layout.addWidget(self.error)
        splitter.addWidget(editor)

        self.results = QWidget()
        results_layout = QHBoxLayout(self.results)
        results_layout.setContentsMargins(0, 8, 0, 0)
        results_layout.setSpacing(16)
        self.view_a = RunView(tr("knowledge_page.tag_a", "A"))
        self.view_b = RunView(tr("knowledge_page.tag_b", "B"))
        results_layout.addWidget(self.view_a, 1)
        results_layout.addWidget(self.view_b, 1)
        self.view_a.table.currentCellChanged.connect(lambda row, *_args: self._sync_row(self.view_b, row))
        self.view_b.table.currentCellChanged.connect(lambda row, *_args: self._sync_row(self.view_a, row))
        self.view_b.hide()
        self.results.hide()
        splitter.addWidget(self.results)
        splitter.setSizes([300, 460])
        self._update_buttons()

    @property
    def running(self) -> bool:
        return self._run is not None

    def set_base(self, info: dict[str, Any] | None, bases: list[dict[str, Any]]) -> None:
        self.base = info
        self.base_label.setText(tr("knowledge.a_name", "A: {name}", name=info['name']) if info is not None else "")
        chosen = self.compare.currentData()
        self.compare.blockSignals(True)
        self.compare.clear()
        self.compare.addItem(tr("knowledge.no_comparison", "No comparison"), None)
        for other in bases:
            if info is not None and other["name"] != info["name"] and other.get("chunks"):
                self.compare.addItem(tr("knowledge.b_name", "B: {name}", name=other['name']), other["name"])
        index = self.compare.findData(chosen) if chosen else 0
        self.compare.setCurrentIndex(max(index, 0))
        self.compare.blockSignals(False)
        self._update_buttons()

    def _update_buttons(self) -> None:
        running = self.running
        for widget in (self.table, self.add_btn, self.remove_btn, self.import_btn, self.compare, self.k):
            widget.setEnabled(not running)
        self.export_btn.setEnabled(not running and self.table.rowCount() > 0)
        self.run_btn.setEnabled(not running and self.base is not None and bool(self.base.get("chunks")))
        self.run_btn.setVisible(not running)
        self.cancel_btn.setVisible(running)
        self.progress.setVisible(running)

    # ----------------------------------------------------------------- cases
    def add_case(self) -> None:
        row = self._append_row("", "")
        self.table.setCurrentCell(row, 0)
        self.table.editItem(self.table.item(row, 0))

    def remove_cases(self) -> None:
        for row in sorted({index.row() for index in self.table.selectedIndexes()}, reverse=True):
            self.table.removeRow(row)
        self._update_buttons()

    def _append_row(self, query: str, relevant: str) -> int:
        row = self.table.rowCount()
        self.table.insertRow(row)
        self.table.setItem(row, 0, QTableWidgetItem(query))
        self.table.setItem(row, 1, QTableWidgetItem(relevant))
        self._update_buttons()
        return row

    def _cell(self, row: int, column: int) -> str:
        item = self.table.item(row, column)
        return item.text() if item is not None else ""

    def cases(self) -> list[retrieval_eval.EvalCase]:
        """The table's cases (blank rows skipped); raises ValueError naming the first bad row."""
        cases: list[retrieval_eval.EvalCase] = []
        for row in range(self.table.rowCount()):
            query, relevant = self._cell(row, 0), self._cell(row, 1)
            if not query.strip() and not relevant.strip():
                continue
            try:
                cases.append(retrieval_eval.EvalCase.create(query, split_relevant(relevant)))
            except ValueError as exc:
                raise ValueError(tr("knowledge_page.row_error", "Row {row}: {error}", row=row + 1, error=exc)) from None
        return cases

    def set_cases(self, cases: Iterable[retrieval_eval.EvalCase]) -> None:
        self.table.setRowCount(0)
        for case in cases:
            self._append_row(case.query, "; ".join(case.relevant))
        self._update_buttons()

    def import_cases(self, path: str | Path) -> bool:
        try:
            cases = retrieval_eval.load_cases(path)
        except (OSError, ValueError) as exc:
            self._show_error(tr("knowledge_page.could_not_import", "Could not import {name}: {error}",
                                name=Path(path).name, error=exc))
            return False
        self.set_cases(cases)
        self.error.hide()
        self.status.setText(tr("knowledge.imported_len_test_case_s", "Imported {len} test case(s) from {name}.", len=len(cases), name=Path(path).name))
        return True

    def export_cases(self, path: str | Path) -> bool:
        try:
            retrieval_eval.save_cases(path, self.cases())
        except (OSError, ValueError) as exc:
            self._show_error(tr("knowledge_page.could_not_export", "Could not export the test cases: {error}", error=exc))
            return False
        self.error.hide()
        self.status.setText(tr("knowledge.saved_the_test_cases_to", "Saved the test cases to {path}.", path=path))
        return True

    def _pick_import(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, tr("knowledge.import_test_cases", "Import test cases"), "", CASE_FILTER)
        if path:
            self.import_cases(path)

    def _pick_export(self) -> None:
        name = str(self.base["name"]) if self.base is not None else "knowledge"
        default = paths.exports_dir() / f"{name}-retrieval-cases.jsonl"
        path, _ = QFileDialog.getSaveFileName(self, tr("knowledge.export_test_cases", "Export test cases"), str(default), CASE_FILTER)
        if path:
            self.export_cases(path)

    def _show_error(self, text: str) -> None:
        self.error.set_text(html.escape(text, quote=False))
        self.error.show()

    # ------------------------------------------------------------------- run
    def run(self) -> bool:
        """Query every case on the selected base (A), then on the comparison base (B), one query at a time."""
        if self.running or self.base is None:
            return False
        self.error.hide()
        try:
            cases = self.cases()
        except ValueError as exc:
            self._show_error(str(exc))
            return False
        if not cases:
            self._show_error(tr("knowledge_page.add_a_test_case",
                                "Add at least one test case: a query and the documents that answer it."))
            return False
        bases = [str(self.base["name"])] + ([self.compare.currentData()] if self.compare.currentData() else [])
        for name in bases:
            info = self.page.base_info(name)
            model = str((info or {}).get("embedding_model") or "")
            if info is None or not info.get("chunks"):
                self._show_error(tr("knowledge_page.base_not_indexed", "'{name}' has no indexed documents yet.",
                                    name=name))
                return False
            if not self.page.embedder_ready(model):
                self._show_error(tr("knowledge_page.base_embedder_missing",
                                    "The embedding model of '{name}' ({model}) is not downloaded.", name=name,
                                    model=model))
                return False
        self._token += 1
        self._run = _EvalRun(token=self._token, cases=cases, k=self.k.value(), bases=bases,
                             queue=[(name, index) for name in bases for index in range(len(cases))],
                             hits={name: [None] * len(cases) for name in bases})
        self.reports = {}
        self.results.hide()
        self.progress.setValue(0)
        self._update_buttons()
        self._next()
        return True

    def cancel(self) -> None:
        run = self._run
        if run is None:
            return
        if run.handle is not None:
            run.handle.cancel()  # the runtime finishes a query it has started; its answer is ignored
        self._stop(run, tr("knowledge_page.evaluation_cancelled", "Evaluation cancelled."))

    def _next(self) -> None:
        run = self._run
        if run is None:
            return
        if not run.queue:
            if len(run.bases) > 1:
                message = tr("knowledge_page.evaluated_two", "Evaluated {count} test case(s) at k = {k} on '{first}' "
                             "and '{second}'.", count=len(run.cases), k=run.k, first=run.bases[0], second=run.bases[1])
            else:
                message = tr("knowledge_page.evaluated_one", "Evaluated {count} test case(s) at k = {k} on '{name}'.",
                             count=len(run.cases), k=run.k, name=run.bases[0])
            self._stop(run, message)
            return
        name, index = run.queue[0]
        done = run.total - len(run.queue)
        self.progress.setValue(int(done / run.total * 1000))
        self.status.setText(tr("knowledge.query_value_of_total_name", "Query {value} of {total} · {name}", value=done + 1, total=run.total, name=name))
        handle = self.ctx.runtime.request(Command.RAG_QUERY, {"collection": name, "query": run.cases[index].query,
                                                              "top_k": run.k})
        handle.finished.connect(lambda payload: self._on_hits(run.token, payload))
        handle.failed.connect(lambda payload: self._on_failed(run.token, payload))
        run.handle = handle

    def _on_hits(self, token: int, payload: dict[str, Any]) -> None:
        run = self._run
        if run is None or run.token != token:
            return
        name, index = run.queue.pop(0)
        run.hits[name][index] = [dict(hit) for hit in payload.get("hits") or []]
        self._next()

    def _on_failed(self, token: int, payload: dict[str, Any]) -> None:
        run = self._run
        if run is None or run.token != token:
            return
        message = tr("knowledge_page.evaluation_stopped", "Evaluation stopped: {error}",
                     error=payload.get("message") or tr("knowledge_page.unknown_error", "unknown error"))
        self._stop(run, message)
        self._show_error(message)

    def _stop(self, run: _EvalRun, message: str) -> None:
        """End ``run`` and show every knowledge base whose queries all finished."""
        self._run = None
        self._update_buttons()
        for name in run.bases:
            answered = [hits for hits in run.hits[name] if hits is not None]
            if len(answered) == len(run.cases):
                self.reports[name] = retrieval_eval.evaluate(run.cases, answered, run.k)
        first = self.reports.get(run.bases[0])
        second = self.reports.get(run.bases[1]) if len(run.bases) > 1 else None
        columns = 3 if second is not None else len(retrieval_eval.METRICS)
        if first is not None:
            self.view_a.set_columns(columns)
            self.view_a.show_report(run.bases[0], first)
        if second is not None:
            self.view_b.set_columns(columns)
            self.view_b.show_report(run.bases[1], second, baseline=first)
        self.view_b.setVisible(second is not None)
        self.results.setVisible(first is not None)
        partial = first is not None and len(self.reports) < len(run.bases)
        self.status.setText(tr("knowledge_page.partial_results", "{message} Showing the knowledge base that finished.",
                               message=message) if partial else message)

    @staticmethod
    def _sync_row(view: RunView, row: int) -> None:
        if 0 <= row < view.table.rowCount() and view.table.currentRow() != row:
            view.table.selectRow(row)


# ============================================================================
# settings
# ============================================================================


class SettingsTab(QWidget):
    """Chunking used when documents are added to the selected base, and facts about its index."""

    def __init__(self, page: KnowledgePage) -> None:
        super().__init__()
        self.page = page
        self.base: dict[str, Any] | None = None
        self._loading = False
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 12, 0, 0)
        layout.setSpacing(10)
        layout.addWidget(label(tr("knowledge_page.ingestion_eyebrow", "INGESTION"), "eyebrow"))
        form = QFormLayout()
        form.setVerticalSpacing(10)
        form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.FieldsStayAtSizeHint)
        self.chunk = QSpinBox()
        self.chunk.setRange(*CHUNK_RANGE)
        self.chunk.setSingleStep(64)
        self.chunk.setSuffix(tr("knowledge_page.tokens_suffix", " tokens"))
        self.chunk.valueChanged.connect(lambda _value: self._on_chunk())
        form.addRow(tr("knowledge.chunk_size", "Chunk size"), self.chunk)
        self.overlap = QSpinBox()
        self.overlap.setRange(*OVERLAP_RANGE)
        self.overlap.setSingleStep(16)
        self.overlap.setSuffix(tr("knowledge_page.tokens_suffix", " tokens"))
        self.overlap.valueChanged.connect(lambda _value: self._save())
        form.addRow(tr("knowledge.overlap", "Overlap"), self.overlap)
        for spin in (self.chunk, self.overlap):
            spin.setMinimumWidth(150)
        layout.addLayout(form)
        reset_row = QHBoxLayout()
        self.reset_btn = button(tr("knowledge.use_the_global_defaults", "Use the global defaults"), "refresh", "ghost")
        self.reset_btn.clicked.connect(self._reset)
        reset_row.addWidget(self.reset_btn)
        self.globals = label("", "faint")
        reset_row.addWidget(self.globals, 1)
        layout.addLayout(reset_row)
        layout.addWidget(label(
            tr("knowledge.these_values_apply_when_documents", "These values apply when documents are added to this knowledge base. Documents already indexed keep "
            "their chunks, and adding an unchanged file again is skipped. To compare chunk sizes, build a second "
            "base from the same files and use Evaluate › Compare with."), "faint", wrap=True))
        layout.addWidget(label(
            tr("knowledge.the_chunk_size_is_capped", "The chunk size is capped by the embedding model's maximum sequence length, and the overlap by half the "
            "chunk size. The runtime reads an overlap of 0 as \"use the global default\", so the smallest overlap "
            "here is 1 token."), "faint", wrap=True))
        layout.addSpacing(6)
        layout.addWidget(label(tr("knowledge_page.index_eyebrow", "INDEX"), "eyebrow"))
        self.details = label("", "muted", wrap=True, selectable=True)
        layout.addWidget(self.details)
        layout.addStretch(1)

    def set_base(self, info: dict[str, Any] | None) -> None:
        self.base = info
        settings = self.page.ctx.settings
        self.globals.setText(tr("knowledge.global_defaults_settings_grounding_bounded", "Global defaults (Settings › Grounding): {bounded}-token chunks, {get}-token overlap.", bounded=_bounded(settings.get('rag.chunk_tokens'), CHUNK_RANGE, 512), get=settings.get('rag.chunk_overlap', 64)))
        for widget in (self.chunk, self.overlap, self.reset_btn):
            widget.setEnabled(info is not None)
        if info is None:
            self.details.setText("")
            return
        options = self.page.base_options(str(info["name"]))
        self._loading = True
        self.chunk.setValue(options["chunk_tokens"])
        self._limit_overlap()
        self.overlap.setValue(options["chunk_overlap"])
        self._loading = False
        model = info.get("embedding_model")
        if info.get("draft"):
            self.details.setText(tr("knowledge.not_indexed_yet_the_first", "Not indexed yet. The first documents added are embedded with {model}.", model=model))
            return
        self.details.setText(
            tr("knowledge.embedding_model_model_fixed_now", "Embedding model: {model} (fixed now that the base has documents)\nVectors: {get} dimensions · {get_2} search\nCreated {time_ago} · updated {time_ago_2}\nStore: {vector_store_dir}", model=model, get=info.get('dimension', '?'), get_2=info.get('backend', '?'), time_ago=time_ago(info.get('created_at')), time_ago_2=time_ago(info.get('updated_at')), vector_store_dir=paths.vector_store_dir()))

    def _limit_overlap(self) -> None:
        self.overlap.setMaximum(max(OVERLAP_RANGE[0], min(OVERLAP_RANGE[1], self.chunk.value() // 2)))

    def _on_chunk(self) -> None:
        self._limit_overlap()
        self._save()

    def _save(self) -> None:
        if self._loading or self.base is None:
            return
        self.page.set_base_options(str(self.base["name"]), self.chunk.value(), self.overlap.value())

    def _reset(self) -> None:
        if self.base is not None:
            self.page.forget_base_options(str(self.base["name"]))
            self.set_base(self.base)
