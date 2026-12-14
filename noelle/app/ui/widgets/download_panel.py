"""Per-model download manager panel on the workspace page (task T-301 UI)."""

from __future__ import annotations

import shutil
from typing import Any

from PySide6.QtCore import QUrl, Signal
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import QHBoxLayout, QProgressBar, QTreeWidget, QTreeWidgetItem, QVBoxLayout, QWidget

from noelle import paths
from noelle.app.context import AppContext
from noelle.app.ui.widgets.common import button, human_bytes, human_duration, label
from noelle.runtime.downloader import RepoFile, select_files
from noelle.app.i18n import tr


class DownloadPanel(QWidget):
    downloaded = Signal()

    def __init__(self, ctx: AppContext) -> None:
        super().__init__()
        self.ctx = ctx
        self.summary: Any = None
        self.repo_id: str | None = None
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(8)
        self.status = label("", "muted", wrap=True)
        layout.addWidget(self.status)
        self.progress = QProgressBar()
        self.progress.setRange(0, 1000)
        self.progress.hide()
        layout.addWidget(self.progress)
        self.detail = label("", "faint", wrap=True)
        layout.addWidget(self.detail)
        buttons = QHBoxLayout()
        buttons.setSpacing(6)
        self.download_btn = button(tr("download.download", "Download"), "download", "primary")
        self.download_btn.clicked.connect(self._start)
        buttons.addWidget(self.download_btn)
        self.pause_btn = button(tr("download.pause", "Pause"), "pause")
        self.pause_btn.clicked.connect(lambda: self.repo_id and self.ctx.downloads.pause(self.repo_id))
        buttons.addWidget(self.pause_btn)
        self.resume_btn = button(tr("download.resume", "Resume"), "play")
        self.resume_btn.clicked.connect(lambda: self.repo_id and self.ctx.downloads.resume(self.repo_id))
        buttons.addWidget(self.resume_btn)
        self.open_page_btn = button(tr("download.open_model_page", "Open model page"), "external")
        self.open_page_btn.setToolTip(tr("download.accept_the_model_s_licence", "Accept the model's licence on huggingface.co, then download again"))
        self.open_page_btn.clicked.connect(self._open_model_page)
        self.open_page_btn.hide()
        buttons.addWidget(self.open_page_btn)
        self.cancel_btn = button(tr("download.cancel", "Cancel"), "x", "ghost")
        self.cancel_btn.clicked.connect(lambda: self.repo_id and self.ctx.downloads.cancel(self.repo_id))
        buttons.addWidget(self.cancel_btn)
        self.reveal_btn = button(tr("download.show_files", "Show files"), "folder", "ghost")
        self.reveal_btn.clicked.connect(self._reveal)
        buttons.addWidget(self.reveal_btn)
        self.lmstudio_btn = button(tr("download.for_lm_studio", "For LM Studio…"), "download", "ghost",
                                   tooltip=tr("download.download_one_gguf_file_of", "Download one GGUF file of this repository into LM Studio's model folder"))
        self.lmstudio_btn.clicked.connect(self._open_lmstudio)
        self.lmstudio_btn.hide()
        buttons.addWidget(self.lmstudio_btn)
        buttons.addStretch(1)
        layout.addLayout(buttons)
        self.files = QTreeWidget()
        self.files.setHeaderLabels([tr("download.file", "File"), tr("download.size", "Size"), tr("download.progress", "Progress")])
        self.files.setRootIsDecorated(False)
        self.files.setColumnWidth(0, 170)
        self.files.setColumnWidth(1, 70)
        self.files.setMaximumHeight(170)
        self.files.hide()
        layout.addWidget(self.files)
        ctx.downloads.job_updated.connect(self._on_job)
        ctx.downloads.job_finished.connect(self._on_finished)

    def set_model(self, summary: Any) -> None:
        self.summary = summary
        self.repo_id = summary.id if summary is not None else None
        self.refresh()

    def planned_files(self) -> list[RepoFile]:
        siblings = getattr(self.summary, "siblings", None) or []
        files = [RepoFile(s["name"], s.get("size"), None, None) for s in siblings]
        return select_files(files, None, None)

    def refresh(self) -> None:
        self._refresh()
        self.detail.setVisible(bool(self.detail.text()))

    def _refresh(self) -> None:
        if self.repo_id is None:
            return
        job = self.ctx.downloads.job(self.repo_id)
        record = self.ctx.registry.get_model(self.repo_id, source="hub")
        downloaded = record is not None and record.exists_on_disk()
        free = shutil.disk_usage(paths.home()).free
        is_gguf = bool(getattr(self.summary, "is_gguf", False))
        self.lmstudio_btn.setVisible(is_gguf and not (job is not None and job.active))
        if job is not None and job.active:
            self._render_job(job)
            return
        self.progress.hide()
        self.files.hide()
        self.pause_btn.hide()
        self.cancel_btn.hide()
        gated = job is not None and job.error_code == "GATED"
        gated_model = bool(getattr(self.summary, "gated", False)) and not downloaded
        self.open_page_btn.setVisible(gated or gated_model)
        self.resume_btn.setVisible(job is not None and job.status in ("paused", "error", "cancelled")
                                   and not downloaded and not gated)
        if downloaded:
            size = human_bytes(record.size_bytes) if record.size_bytes else ""
            self.status.setText(tr("download_panel.downloaded_size", "✓ Downloaded {size}", size=size).strip())
            self.detail.setText(tr("download.revision_value_stored_in_the", "Revision {value} · stored in the Hugging Face cache", value=str(record.commit_hash or '')[:8])
                                if record.commit_hash else "")
            self.download_btn.hide()
            self.reveal_btn.show()
            return
        self.reveal_btn.hide()
        self.download_btn.show()
        planned = self.planned_files()
        total = sum(f.size or 0 for f in planned)
        if job is not None and job.status == "error":
            self.status.setText(tr("download.download_failed_value", "Download failed: {value}", value=job.error or tr("download_panel.unknown_error", "unknown error")))
        elif job is not None and job.status == "paused":
            self.status.setText(tr("download.paused_at_value_0f_resume", "Paused at {value:.0f}% — resume to continue; finished files are kept.", value=job.fraction * 100))
        else:
            self.status.setText(tr("download.len_files_human_bytes", "{len} files · {human_bytes}", len=len(planned), human_bytes=human_bytes(total)) if planned else
                                tr("download.file_list_loads_with_the", "File list loads with the model details…"))
        warn = " — " + tr("download_panel.not_enough_space", "not enough free space!") if total and total > free * 0.95 else ""
        self.detail.setText(tr("download.human_bytes_free_on_this", "{human_bytes} free on this disk{warn}. Weights are verified against the Hub's SHA-256 after download.", human_bytes=human_bytes(free), warn=warn))
        self.download_btn.setEnabled(bool(planned) and not warn)

    def _render_job(self, job: Any) -> None:
        self.download_btn.hide()
        self.reveal_btn.hide()
        self.open_page_btn.hide()
        self.progress.show()
        self.files.show()
        paused = job.status == "paused"
        self.pause_btn.setVisible(job.active)
        self.cancel_btn.setVisible(True)
        self.resume_btn.setVisible(paused)
        self.progress.setValue(int(job.fraction * 1000))
        if job.status == "planning":
            self.status.setText(tr("download.resolving_files", "Resolving files…"))
        else:
            self.status.setText(tr("download.downloading_value_0f", "Downloading · {value:.0f}%", value=job.fraction * 100))
        speed = f"{human_bytes(job.speed_bps)}/s" if job.speed_bps else "—"
        if not job.retries:
            retries = ""
        elif job.retries == 1:
            retries = " · " + tr("download_panel.one_retry", "1 retry")
        else:
            retries = " · " + tr("download_panel.retries", "{count} retries", count=job.retries)
        self.detail.setText(tr("download.human_bytes_of_human_bytes", "{human_bytes} of {human_bytes_2} · {speed} · ETA {human_duration}{retries}", human_bytes=human_bytes(job.downloaded_bytes), human_bytes_2=human_bytes(job.download_bytes), speed=speed, human_duration=human_duration(job.eta_s), retries=retries))
        self.files.clear()
        for entry in sorted(job.files.values(), key=lambda f: (f.done, -(f.size or 0))):
            if entry.cached:
                state = tr("download_panel.cached", "cached")
            elif entry.done:
                state = (tr("download_panel.verified", "✓ verified") if entry.verified else
                         (tr("download_panel.done", "✓ done") if entry.verified is None
                          else tr("download_panel.mismatch", "✗ mismatch")))
            elif entry.size:
                state = f"{entry.downloaded / entry.size * 100:.0f}%"
            else:
                state = "…"
            QTreeWidgetItem(self.files, [entry.name, human_bytes(entry.size), state])

    def _on_job(self, repo_id: str) -> None:
        if repo_id == self.repo_id:
            self.refresh()

    def _on_finished(self, repo_id: str, ok: bool) -> None:
        if repo_id == self.repo_id:
            self.refresh()
            if ok:
                self.downloaded.emit()

    def _open_lmstudio(self) -> None:
        from noelle.app.ui.widgets.external_download_dialog import ExternalDownloadDialog

        if self.repo_id:
            ExternalDownloadDialog(self.ctx, self, repo_id=self.repo_id).exec()

    def _start(self) -> None:
        if self.repo_id is None:
            return
        if getattr(self.summary, "gated", False) and not self._has_token():
            self.ctx.toast(tr("download.this_model_is_gated_accept", "This model is gated: accept its license on huggingface.co and add your token in "
                           "Settings first."), "warning")
            return
        self.ctx.downloads.start(self.repo_id, summary=self.summary)
        self.refresh()

    @staticmethod
    def _has_token() -> bool:
        from noelle.app.services import hf_client

        return bool(hf_client.get_token())

    def _open_model_page(self) -> None:
        if not self.repo_id:
            return
        job = self.ctx.downloads.job(self.repo_id)
        url = (job.error_url if job is not None and job.error_url else
               f"https://huggingface.co/{self.repo_id}")
        from noelle.app.ui.widgets.common import open_external_url

        open_external_url(url)

    def _reveal(self) -> None:
        record = self.ctx.registry.get_model(self.repo_id or "", source="hub")
        if record and record.local_path:
            QDesktopServices.openUrl(QUrl.fromLocalFile(record.local_path))
