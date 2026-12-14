"""Download a model for Ollama or LM Studio, straight into that app's own model folder.

* Ollama: a name such as ``llama3.2:3b`` (or ``hf.co/<user>/<repo>:<quant>``) is fetched from the
  registry by :mod:`noelle.runtime.ollama_pull`. Ollama does not need to be running; it lists the
  model the next time it starts.
* LM Studio: a GGUF file (all parts of a split model, plus an optional vision projector) from a
  Hugging Face repository is saved to ``<LM Studio models>/<publisher>/<repo>/``.

Both go through the normal download queue (pause, resume, cancel, disk-space checks) and are
added to Noelle's library when they finish, the same way "Find Ollama / LM Studio models" adds them.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QCheckBox,
    QDialog,
    QHBoxLayout,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QTabWidget,
    QTreeWidget,
    QTreeWidgetItem,
    QVBoxLayout,
    QWidget,
)
from noelle.app.i18n import tr

from noelle.app.services import external_models
from noelle.app.services.task_runner import runner
from noelle.app.ui.widgets.common import FlowLayout, button, label, widget_alive
from noelle.runtime.preflight import format_bytes

OLLAMA_SUGGESTIONS = ("llama3.2:3b", "qwen3:4b", "gemma3:4b", "qwen2.5:7b", "mistral:7b", "deepseek-r1:7b",
                      "phi4-mini", "smollm2:360m")
LMSTUDIO_DEFAULT_AUTHOR = "lmstudio-community"
ROLE_FILE = Qt.ItemDataRole.UserRole


def gguf_choices(siblings: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """One row per downloadable model file in a repository: split models count once, projectors not at all."""
    sizes = {str(s.get("name")): s.get("size") for s in siblings if isinstance(s, dict) and s.get("name")}
    names = [name for name in sizes if name.lower().endswith(".gguf")]
    rows = []
    for name in names:
        if not external_models.is_primary_gguf(name):
            continue
        parts = external_models.gguf_parts(name, names)
        known = [sizes.get(part) for part in parts]
        size = sum(int(v) for v in known if isinstance(v, int)) if all(isinstance(v, int) for v in known) else None
        rows.append({"file": name, "parts": parts, "size": size, "quant": external_models.quant_from_name(name) or ""})
    return sorted(rows, key=lambda row: (row["size"] is None, row["size"] or 0, row["file"]))


def projector_file(siblings: list[dict[str, Any]]) -> str | None:
    """The repository's vision projector (``mmproj*.gguf``), preferring a 16-bit one."""
    names = [str(s.get("name")) for s in siblings if isinstance(s, dict) and s.get("name")]
    projectors = sorted(n for n in names if Path(n).name.lower().startswith("mmproj") and n.lower().endswith(".gguf"))
    preferred = [n for n in projectors if "f16" in n.lower()]
    return (preferred or projectors or [None])[0]


class ExternalDownloadDialog(QDialog):
    def __init__(self, ctx: Any, parent: QWidget | None = None, *, tab: str = "ollama",
                 repo_id: str | None = None) -> None:
        super().__init__(parent)
        self.ctx = ctx
        self.setWindowTitle(tr("external_download.download_for_ollama_or_lm", "Download for Ollama or LM Studio"))
        self.setMinimumSize(720, 560)
        self._summary: Any = None
        self._choices: list[dict[str, Any]] = []
        self._ollama_info: dict[str, Any] | None = None

        root = QVBoxLayout(self)
        root.setContentsMargins(20, 18, 20, 16)
        root.setSpacing(10)
        root.addWidget(label(tr("external_download.download_for_ollama_or_lm", "Download for Ollama or LM Studio"), "h2"))
        root.addWidget(label(tr("external_download.the_model_is_saved_in", "The model is saved in that app's own model folder, so both the app and Noelle can use "
                             "it. The app does not need to be running. Progress appears in Storage."), "muted",
                             wrap=True))
        self.tabs = QTabWidget()
        self.tabs.addTab(self._build_ollama(), tr("external_download.ollama", "Ollama"))
        self.tabs.addTab(self._build_lmstudio(), tr("external_download.lm_studio", "LM Studio"))
        root.addWidget(self.tabs, 1)
        footer = QHBoxLayout()
        footer.addStretch(1)
        close = button(tr("external_download.close", "Close"), None, "ghost")
        close.clicked.connect(self.reject)
        footer.addWidget(close)
        root.addLayout(footer)
        if repo_id:
            self.tabs.setCurrentIndex(1)
            self.lm_search.setText(repo_id)
            self._load_repo(repo_id)
        elif tab == "lmstudio":
            self.tabs.setCurrentIndex(1)
            self._search()
        self.tabs.currentChanged.connect(self._tab_changed)

    # ------------------------------------------------------------------ Ollama
    def _build_ollama(self) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(4, 12, 4, 4)
        layout.setSpacing(10)
        folder = self.ctx.downloads.ollama_dir()
        layout.addWidget(label(tr("external_download.saved_to_ollama_s_model", "Saved to Ollama's model folder: {folder}", folder=folder), "faint", wrap=True, selectable=True))
        row = QHBoxLayout()
        self.ollama_name = QLineEdit()
        self.ollama_name.setPlaceholderText(tr("external_download.llama3_2_3b_or_hf", "llama3.2:3b   or   hf.co/bartowski/Llama-3.2-3B-Instruct-GGUF:Q4_K_M"))
        self.ollama_name.textChanged.connect(self._ollama_changed)
        self.ollama_name.returnPressed.connect(self._ollama_check)
        row.addWidget(self.ollama_name, 1)
        self.ollama_check_btn = button(tr("external_download.check", "Check"), "search", "ghost", tooltip=tr("external_download.look_up_the_model_s", "Look up the model's size and format"))
        self.ollama_check_btn.clicked.connect(self._ollama_check)
        row.addWidget(self.ollama_check_btn)
        self.ollama_download_btn = button(tr("external_download.download", "Download"), "download", "primary")
        self.ollama_download_btn.clicked.connect(self._ollama_download)
        row.addWidget(self.ollama_download_btn)
        layout.addLayout(row)
        layout.addWidget(label(tr("external_download.popular_models", "Popular models"), "eyebrow"))
        chips = QWidget()
        flow = FlowLayout(chips)
        for name in OLLAMA_SUGGESTIONS:
            chip = button(name, None, "ghost")
            chip.clicked.connect(lambda _=False, n=name: self._ollama_pick(n))
            flow.addWidget(chip)
        layout.addWidget(chips)
        self.ollama_status = label("", "muted", wrap=True, selectable=True)
        layout.addWidget(self.ollama_status)
        layout.addStretch(1)
        layout.addWidget(label(tr("external_download.names_work_as_in_ollama", "Names work as in 'ollama pull': name:tag, user/name:tag, or hf.co/<user>/<repo>:<quant> "
                               "for a GGUF repository on Hugging Face. The model appears in 'ollama list' the next "
                               "time Ollama starts."), "faint", wrap=True))
        self._ollama_changed("")
        return page

    def _ollama_ref(self) -> Any:
        from noelle.runtime import ollama_pull

        try:
            return ollama_pull.parse_reference(self.ollama_name.text())
        except ValueError:
            return None

    def _ollama_changed(self, _text: str) -> None:
        self._ollama_info = None
        ok = self._ollama_ref() is not None
        self.ollama_check_btn.setEnabled(ok)
        self.ollama_download_btn.setEnabled(ok)
        if self.ollama_name.text().strip() and not ok:
            from noelle.runtime import ollama_pull

            try:
                ollama_pull.parse_reference(self.ollama_name.text())
            except ValueError as exc:
                self.ollama_status.setText(str(exc))
        else:
            self.ollama_status.setText("")

    def _ollama_pick(self, name: str) -> None:
        self.ollama_name.setText(name)
        self._ollama_check()

    def _ollama_check(self) -> None:
        ref = self._ollama_ref()
        if ref is None:
            return
        from noelle.runtime import ollama_pull

        root = self.ctx.downloads.ollama_dir()
        self.ollama_status.setText(tr("external_download.looking_up_display", "Looking up {display}…", display=ref.display))
        self.ollama_check_btn.setEnabled(False)

        def done(info: dict[str, Any]) -> None:
            if not widget_alive(self) or self.ollama_name.text().strip() != reference:
                return
            self.ollama_check_btn.setEnabled(True)
            self._ollama_info = info
            self.ollama_status.setText(_describe_ollama(info))

        def failed(message: str) -> None:
            if not widget_alive(self) or self.ollama_name.text().strip() != reference:
                return
            self.ollama_check_btn.setEnabled(True)
            self.ollama_status.setText(message)

        reference = self.ollama_name.text().strip()
        runner().submit(ollama_pull.describe, reference, root=root, on_result=done, on_error=failed,
                        latest_key="ollama-describe")

    def _ollama_download(self) -> None:
        ref = self._ollama_ref()
        if ref is None:
            return
        info = self._ollama_info or {}
        try:
            job = self.ctx.downloads.start_ollama(self.ollama_name.text(),
                                                 estimate_bytes=int(info.get("download_bytes") or 0))
        except ValueError as exc:
            self.ollama_status.setText(str(exc))
            return
        self.ctx.toast(tr("external_download.downloading_display_name_progress_is", "Downloading {display_name}. Progress is in Storage.", display_name=job.display_name), "info")
        self.ollama_status.setText(tr("external_download.queued_display_name_you_can", "Queued {display_name}. You can close this window; the download continues.", display_name=job.display_name))

    # --------------------------------------------------------------- LM Studio
    def _build_lmstudio(self) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(4, 12, 4, 4)
        layout.setSpacing(10)
        folder = self.ctx.downloads.lmstudio_dir()
        layout.addWidget(label(tr("external_download.saved_to_lm_studio_s", "Saved to LM Studio's model folder: {folder}/<publisher>/<repository>", folder=folder), "faint",
                               wrap=True, selectable=True))
        row = QHBoxLayout()
        self.lm_search = QLineEdit()
        self.lm_search.setPlaceholderText(tr("external_download.search_gguf_models_on_hugging", "Search GGUF models on Hugging Face, or paste a repository id"))
        self.lm_search.returnPressed.connect(self._search)
        row.addWidget(self.lm_search, 1)
        search = button(tr("external_download.search", "Search"), "search", "ghost")
        search.clicked.connect(self._search)
        row.addWidget(search)
        layout.addLayout(row)
        body = QHBoxLayout()
        body.setSpacing(12)
        self.lm_repos = QListWidget()
        self.lm_repos.setMinimumWidth(250)
        self.lm_repos.currentItemChanged.connect(self._repo_selected)
        body.addWidget(self.lm_repos, 2)
        right = QVBoxLayout()
        self.lm_repo_title = label("", "h3", selectable=True)
        right.addWidget(self.lm_repo_title)
        self.lm_files = QTreeWidget()
        self.lm_files.setHeaderLabels([tr("external_download.quantization", "Quantization"), tr("external_download.size", "Size"), tr("external_download.file", "File")])
        self.lm_files.setRootIsDecorated(False)
        self.lm_files.setColumnWidth(0, 110)
        self.lm_files.setColumnWidth(1, 80)
        self.lm_files.currentItemChanged.connect(lambda *_: self._lm_update())
        right.addWidget(self.lm_files, 1)
        self.lm_projector = QCheckBox(tr("external_download.include_the_vision_projector", "Include the vision projector"))
        self.lm_projector.setChecked(True)
        self.lm_projector.hide()
        right.addWidget(self.lm_projector)
        actions = QHBoxLayout()
        self.lm_status = label("", "muted", wrap=True)
        actions.addWidget(self.lm_status, 1)
        self.lm_download_btn = button(tr("external_download.download", "Download"), "download", "primary")
        self.lm_download_btn.clicked.connect(self._lm_download)
        self.lm_download_btn.setEnabled(False)
        actions.addWidget(self.lm_download_btn, 0, Qt.AlignmentFlag.AlignTop)
        right.addLayout(actions)
        body.addLayout(right, 3)
        layout.addLayout(body, 1)
        return page

    def _tab_changed(self, index: int) -> None:
        if index == 1 and self.lm_repos.count() == 0 and not self.lm_search.text().strip():
            self._search()

    def _search(self) -> None:
        from noelle.app.services.hf_client import HFClient

        query = self.lm_search.text().strip()
        if query.count("/") == 1 and " " not in query:  # a pasted repository id
            self._load_repo(query)
            return
        author = None if query else LMSTUDIO_DEFAULT_AUTHOR
        self.lm_status.setText(tr("external_download.searching", "Searching…"))

        def done(ids: list[str]) -> None:
            if not widget_alive(self):
                return
            self.lm_repos.clear()
            for repo in ids:
                item = QListWidgetItem(repo)
                item.setData(ROLE_FILE, repo)
                self.lm_repos.addItem(item)
            self.lm_status.setText("" if ids else tr("external_download.no_gguf_repositories_found", "No GGUF repositories found."))

        runner().submit(lambda: HFClient().search_gguf(query or None, author=author), on_result=done,
                        on_error=lambda message: widget_alive(self) and self.lm_status.setText(message),
                        latest_key="lmstudio-search")

    def _repo_selected(self, item: QListWidgetItem | None, _previous: Any = None) -> None:
        if item is not None:
            self._load_repo(str(item.data(ROLE_FILE)))

    def _load_repo(self, repo_id: str) -> None:
        from noelle.app.services.hf_client import HFClient

        self._summary = None
        self._choices = []
        self.lm_files.clear()
        self.lm_projector.hide()
        self.lm_download_btn.setEnabled(False)
        self.lm_repo_title.setText(repo_id)
        self.lm_status.setText(tr("external_download.loading_files", "Loading files…"))

        def done(summary: Any) -> None:
            if not widget_alive(self) or self.lm_repo_title.text() != repo_id:
                return
            self._show_repo(summary)

        def failed(message: str) -> None:
            if widget_alive(self) and self.lm_repo_title.text() == repo_id:
                self.lm_status.setText(message)

        runner().submit(HFClient().model_info, repo_id, on_result=done, on_error=failed, latest_key="lmstudio-repo")

    def _show_repo(self, summary: Any) -> None:
        self._summary = summary
        siblings = list(getattr(summary, "siblings", None) or [])
        self._choices = gguf_choices(siblings)
        folder = self.ctx.downloads.lmstudio_dir() / summary.id
        for choice in self._choices:
            have = (folder / choice["file"]).is_file()
            shown = (tr("external_download_dialog.file_already_in_lm_studio", "{file}   (already in LM Studio)",
                        file=choice["file"]) if have else choice["file"])
            item = QTreeWidgetItem([choice["quant"] or "—", format_bytes(choice["size"]) if choice["size"] else "?",
                                    shown])
            item.setData(0, ROLE_FILE, choice["file"])
            self.lm_files.addTopLevelItem(item)
        projector = projector_file(siblings)
        self.lm_projector.setText(tr("external_download.include_the_vision_projector_projector", "Include the vision projector ({projector})", projector=projector) if projector else "")
        self.lm_projector.setVisible(projector is not None)
        default = next((i for i, c in enumerate(self._choices) if c["quant"].upper() == "Q4_K_M"), 0)
        if self._choices:
            self.lm_files.setCurrentItem(self.lm_files.topLevelItem(default))
        gated = getattr(summary, "gated", False)
        self.lm_status.setText(tr("external_download.this_repository_has_no_gguf", "This repository has no GGUF files.") if not self._choices else
                               tr("external_download.this_model_is_gated_accept", "This model is gated: accept its license on huggingface.co and add your token in "
                               "Settings first.") if gated else "")
        self._lm_update()

    def _selected_choice(self) -> dict[str, Any] | None:
        item = self.lm_files.currentItem()
        if item is None:
            return None
        name = item.data(0, ROLE_FILE)
        return next((c for c in self._choices if c["file"] == name), None)

    def _lm_update(self) -> None:
        self.lm_download_btn.setEnabled(self._summary is not None and self._selected_choice() is not None)

    def _lm_download(self) -> None:
        choice = self._selected_choice()
        if choice is None or self._summary is None:
            return
        files = list(choice["parts"])
        projector = projector_file(list(getattr(self._summary, "siblings", None) or []))
        if projector and self.lm_projector.isChecked():
            files.append(projector)
        try:
            job = self.ctx.downloads.start_lmstudio(self._summary.id, files, summary=self._summary)
        except ValueError as exc:
            self.lm_status.setText(str(exc))
            return
        self.ctx.toast(tr("external_download.downloading_display_name_progress_is", "Downloading {display_name}. Progress is in Storage.", display_name=job.display_name), "info")
        self.lm_status.setText(tr("external_download.queued_you_can_close_this", "Queued. You can close this window; the download continues."))


def _describe_ollama(info: dict[str, Any]) -> str:
    details = [str(v) for v in (info.get("quantization"), info.get("family"), info.get("parameters")) if v]
    reference = info.get("reference")
    described = " · ".join(details) if details else tr("external_download_dialog.model", "model")
    if not info.get("gguf"):
        return tr("external_download_dialog.ollama_no_gguf_layer",
                  "{reference}: {details}. This entry has no GGUF model layer, so Noelle cannot run it "
                  "(Ollama may still).", reference=reference, details=described)
    if info.get("installed"):
        return tr("external_download_dialog.ollama_already_installed", "{reference}: {details}. Already in Ollama ({size}).",
                  reference=reference, details=described, size=format_bytes(info.get("total_bytes")))
    total, needed = info.get("total_bytes") or 0, info.get("download_bytes") or 0
    if total > needed:
        return tr("external_download_dialog.ollama_to_download_shared",
                  "{reference}: {details}. {needed} to download, {shared} already on disk.",
                  reference=reference, details=described, needed=format_bytes(needed),
                  shared=format_bytes(total - needed))
    return tr("external_download_dialog.ollama_to_download", "{reference}: {details}. {needed} to download.",
              reference=reference, details=described, needed=format_bytes(needed))
