"""Storage page: downloads, Hugging Face cache governance, Noelle data and cache relocation."""

from __future__ import annotations

import os
import threading
from pathlib import Path
from typing import Any

from PySide6.QtCore import Qt, QUrl
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import (
    QFileDialog,
    QHBoxLayout,
    QHeaderView,
    QMenu,
    QMessageBox,
    QProgressBar,
    QProgressDialog,
    QSplitter,
    QTreeWidget,
    QTreeWidgetItem,
    QVBoxLayout,
    QWidget,
)
from noelle.app.i18n import tr

from noelle import paths
from noelle.app.context import AppContext
from noelle.app.services.task_runner import runner
from noelle.app.ui.widgets.common import Banner, Panel, Spinner, StatTile, button, clear_layout, label, time_ago
from noelle.runtime.preflight import format_bytes

ROLE_KIND = Qt.ItemDataRole.UserRole
ROLE_ID = Qt.ItemDataRole.UserRole + 1
ROLE_PATH = Qt.ItemDataRole.UserRole + 2
ROLE_TYPE = Qt.ItemDataRole.UserRole + 3


class DownloadRow(QWidget):
    def __init__(self, ctx: AppContext, repo_id: str) -> None:
        super().__init__()
        self.ctx = ctx
        self.repo_id = repo_id
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 2, 0, 2)
        layout.setSpacing(10)
        job = ctx.downloads.job(repo_id)
        self.name = label(job.display_name if job is not None else repo_id)
        self.name.setMinimumWidth(240)
        layout.addWidget(self.name)
        self.bar = QProgressBar()
        self.bar.setRange(0, 1000)
        layout.addWidget(self.bar, 1)
        self.status = label("", "faint")
        self.status.setMinimumWidth(220)
        layout.addWidget(self.status)
        self.pause = button(tr("storage.pause", "Pause"), "pause", "ghost")
        self.pause.clicked.connect(lambda: ctx.downloads.pause(repo_id))
        layout.addWidget(self.pause)
        self.resume = button(tr("storage.resume", "Resume"), "play", "ghost")
        self.resume.clicked.connect(lambda: ctx.downloads.resume(repo_id))
        layout.addWidget(self.resume)
        self.cancel = button(tr("storage.cancel", "Cancel"), "x", "ghost")
        self.cancel.clicked.connect(lambda: ctx.downloads.cancel(repo_id))
        layout.addWidget(self.cancel)
        self.refresh()

    def refresh(self) -> None:
        job = self.ctx.downloads.job(self.repo_id)
        if job is None:
            return
        self.bar.setValue(int(job.fraction * 1000))
        text = {"done": tr("storage_page.download_done", "Done"),
                "error": tr("storage_page.download_failed", "Failed: {error}", error=job.error or ""),
                "paused": tr("storage_page.download_paused", "Paused"),
                "cancelled": tr("storage_page.download_cancelled", "Cancelled"),
                "queued": tr("storage_page.download_queued", "Queued"),
                "planning": tr("storage_page.download_planning", "Resolving files…")}.get(job.status)
        if text is None:
            done, total = format_bytes(job.downloaded_bytes), format_bytes(job.download_bytes)
            text = tr("storage_page.download_progress_speed", "{done} / {total} · {rate}/s", done=done, total=total,
                      rate=format_bytes(job.speed_bps)) if job.speed_bps else \
                tr("storage_page.download_progress", "{done} / {total}", done=done, total=total)
        self.status.setText(text)
        self.status.setToolTip(job.error or "")
        self.pause.setVisible(job.active)
        self.resume.setVisible(job.status in ("paused", "error", "cancelled"))
        self.cancel.setVisible(job.status not in ("done", "cancelled"))


class StoragePage(QWidget):
    def __init__(self, ctx: AppContext, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.ctx = ctx
        self.report: Any = None
        self._rows: dict[str, DownloadRow] = {}
        self._scanning = False

        root = QVBoxLayout(self)
        root.setContentsMargins(24, 18, 24, 18)
        root.setSpacing(14)
        head = QHBoxLayout()
        titles = QVBoxLayout()
        titles.setSpacing(2)
        titles.addWidget(label(tr("storage_page.system_eyebrow", "SYSTEM"), "eyebrow"))
        titles.addWidget(label(tr("storage.storage", "Storage"), "h2"))
        self.cache_path = label("", "muted", selectable=True)
        titles.addWidget(self.cache_path)
        head.addLayout(titles, 1)
        self.spinner = Spinner(16)
        head.addWidget(self.spinner)
        external_btn = button(tr("storage.ollama_lm_studio", "Ollama / LM Studio"), "download", "ghost",
                              tooltip=tr("storage.download_a_model_into_ollama", "Download a model into Ollama's or LM Studio's own model folder"))
        external_btn.clicked.connect(self._download_external)
        head.addWidget(external_btn)
        rescan = button(tr("storage.rescan", "Rescan"), "refresh", "ghost")
        rescan.clicked.connect(self.rescan)
        head.addWidget(rescan)
        maintenance = button(tr("storage.maintenance", "Maintenance"), "sliders", "ghost")
        menu = QMenu(maintenance)
        self.prune_incomplete_btn = menu.addAction(tr("storage.prune_partial_downloads", "Prune partial downloads"))
        self.prune_incomplete_btn.setToolTip(tr("storage.remove_incomplete_download_files_left", "Remove incomplete download files left in the cache"))
        self.prune_incomplete_btn.triggered.connect(self._prune_incomplete)
        self.prune_detached_btn = menu.addAction(tr("storage.prune_old_revisions", "Prune old revisions"))
        self.prune_detached_btn.setToolTip(tr("storage.remove_detached_revisions_no_model", "Remove detached revisions no model is using"))
        self.prune_detached_btn.triggered.connect(self._prune_detached)
        menu.addSeparator()
        add_cached = menu.addAction(tr("storage.add_cached_models", "Add cached models…"))
        add_cached.setToolTip(tr("storage.register_complete_models_already_in", "Register complete models already in the Hugging Face cache (offline)"))
        add_cached.triggered.connect(self._import_cached)
        external = menu.addAction(tr("storage.find_ollama_lm_studio_models", "Find Ollama / LM Studio models…"))
        external.setToolTip(tr("storage.import_gguf_models_already_installed", "Import GGUF models already installed by another app (read-only, no copying)"))
        external.triggered.connect(self._import_external)
        get_external = menu.addAction(tr("storage.download_for_ollama_lm_studio", "Download for Ollama / LM Studio…"))
        get_external.setToolTip(tr("storage.download_a_model_into_ollama", "Download a model into Ollama's or LM Studio's own model folder"))
        get_external.triggered.connect(self._download_external)
        updates = menu.addAction(tr("storage.check_model_updates", "Check model updates"))
        updates.setToolTip(tr("storage.compare_downloaded_models_with_the", "Compare downloaded models with the current Hub revision (offline-safe failures)"))
        updates.triggered.connect(self._check_model_updates)
        maintenance.setMenu(menu)
        head.addWidget(maintenance)
        relocate = button(tr("storage.relocate_cache", "Relocate cache…"), "folder", "primary")
        relocate.clicked.connect(self._relocate)
        head.addWidget(relocate)
        root.addLayout(head)

        tiles = QHBoxLayout()
        tiles.setSpacing(12)
        self.tile_cache = StatTile(tr("storage.hugging_face_cache", "Hugging Face cache"))
        self.tile_reclaim = StatTile(tr("storage.reclaimable", "Reclaimable"))
        self.tile_noelle = StatTile(tr("storage.noelle_data", "Noelle data"))
        self.tile_disk = StatTile(tr("storage.free_disk", "Free disk"))
        for tile in (self.tile_cache, self.tile_reclaim, self.tile_noelle, self.tile_disk):
            tiles.addWidget(tile)
        root.addLayout(tiles)

        self.advisor = Panel()
        advisor_layout = QVBoxLayout(self.advisor)
        advisor_layout.setContentsMargins(14, 10, 14, 10)
        advisor_layout.setSpacing(6)
        advisor_head = QHBoxLayout()
        advisor_head.addWidget(label(tr("storage.storage_advisor", "STORAGE ADVISOR"), "eyebrow"))
        advisor_head.addStretch(1)
        self.advisor_total = label("", "h3")
        advisor_head.addWidget(self.advisor_total)
        advisor_layout.addLayout(advisor_head)
        self.advisor_breakdown = label("", "muted", wrap=True)
        advisor_layout.addWidget(self.advisor_breakdown)
        self.advisor_rows = QVBoxLayout()
        self.advisor_rows.setSpacing(4)
        advisor_layout.addLayout(self.advisor_rows)
        self.advisor.hide()
        root.addWidget(self.advisor)

        self.warnings = Banner("warning", "")
        self.warnings.hide()
        root.addWidget(self.warnings)

        self.downloads_panel = Panel()
        dl_layout = QVBoxLayout(self.downloads_panel)
        dl_layout.setContentsMargins(14, 10, 14, 10)
        dl_layout.addWidget(label(tr("storage_page.downloads_eyebrow", "DOWNLOADS"), "eyebrow"))
        self.downloads_list = QVBoxLayout()
        dl_layout.addLayout(self.downloads_list)
        self.downloads_panel.hide()
        root.addWidget(self.downloads_panel)

        splitter = QSplitter(Qt.Orientation.Horizontal)
        self.tree = QTreeWidget()
        self.tree.setHeaderLabels([tr("storage.repository", "Repository"), tr("storage.size", "Size"), tr("storage.files", "Files"), tr("storage.revisions", "Revisions"), tr("storage.last_used", "Last used"), tr("storage.status", "Status")])
        self.tree.header().setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        for col, width in ((1, 90), (2, 60), (3, 80), (4, 100), (5, 190)):
            self.tree.setColumnWidth(col, width)
        self.tree.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.tree.customContextMenuRequested.connect(self._context_menu)
        self.tree.itemDoubleClicked.connect(self._open_item)
        splitter.addWidget(self.tree)
        side = Panel()
        side_layout = QVBoxLayout(side)
        side_layout.setContentsMargins(14, 12, 14, 12)
        side_layout.addWidget(label(tr("storage.noelle_data_2", "NOELLE DATA"), "eyebrow"))
        self.usage_rows = QVBoxLayout()
        side_layout.addLayout(self.usage_rows)
        side_layout.addStretch(1)
        open_home = button(tr("storage.open_data_folder", "Open data folder"), "folder", "ghost")
        open_home.clicked.connect(lambda: QDesktopServices.openUrl(QUrl.fromLocalFile(str(paths.home()))))
        side_layout.addWidget(open_home)
        splitter.addWidget(side)
        splitter.setSizes([900, 300])
        root.addWidget(splitter, 1)

        ctx.downloads.job_added.connect(self._on_download)
        ctx.downloads.job_updated.connect(self._on_download)
        ctx.downloads.job_finished.connect(lambda *_: self.rescan())

    # ------------------------------------------------------------------ scan
    def on_activated(self) -> None:
        self.rescan()

    def cache_dir(self) -> Path:
        return paths.hf_hub_cache(self.ctx.settings.get("storage.hf_home"))

    def rescan(self) -> None:
        if self._scanning:
            return
        from noelle.app.services import storage_service

        self._scanning = True
        self.spinner.start()
        cache = self.cache_dir()
        self.cache_path.setText(tr("storage.hugging_face_cache_cache", "Hugging Face cache: {cache}", cache=cache))

        def work() -> tuple[Any, dict[str, int], dict[str, int]]:
            report = storage_service.scan_hf_cache(cache)
            usage = storage_service.noelle_home_usage()
            disk = storage_service.disk_usage(cache if cache.exists() else paths.home())
            return report, usage, disk

        def done(result: tuple[Any, dict[str, int], dict[str, int]]) -> None:
            self._scanning = False
            self.spinner.stop()
            self.report, usage, disk = result
            self._render(usage, disk)

        def failed(message: str) -> None:
            self._scanning = False
            self.spinner.stop()
            self.warnings.set_text(tr("storage.could_not_scan_the_cache", "Could not scan the cache: {message}", message=message))
            self.warnings.show()

        runner().submit(work, on_result=done, on_error=failed)

    def _render(self, usage: dict[str, int], disk: dict[str, int]) -> None:
        report = self.report
        records = {r.repo_id: r for r in self.ctx.registry.list_models()}
        registered = set(records)
        active = self.ctx.downloads.active_repos()
        self.tile_cache.set(format_bytes(report.total_size),
                            tr("storage_page.cache_caption", "{count} repositories · {scanner} scan",
                               count=len(report.repos), scanner=report.scanner))
        self.tile_reclaim.set(format_bytes(report.reclaimable_bytes),
                              tr("storage_page.reclaim_caption", "{old} old revisions · {partial} partial",
                                 old=format_bytes(report.detached_bytes), partial=format_bytes(report.incomplete_bytes)))
        self.tile_noelle.set(format_bytes(usage.get("total", 0)), str(paths.home()).replace(str(Path.home()), "~"))
        self.tile_disk.set(format_bytes(disk.get("free", 0)),
                           tr("storage_page.disk_caption", "of {total}", total=format_bytes(disk.get("total", 0))))
        self.prune_incomplete_btn.setEnabled(report.incomplete_bytes > 0)
        self.prune_detached_btn.setEnabled(report.detached_bytes > 0)
        self._render_advice(usage)
        if report.warnings:
            self.warnings.set_text("<br>".join(report.warnings[:5]))
            self.warnings.show()
        else:
            self.warnings.hide()
        self.tree.clear()
        for repo in sorted(report.repos, key=lambda r: r.size_bytes, reverse=True):
            status = []
            if repo.repo_id in active:
                status.append(tr("storage_page.repo_downloading", "downloading"))
            if repo.repo_id in registered:
                status.append(tr("storage_page.repo_in_noelle", "in Noelle"))
                if (records[repo.repo_id].metadata or {}).get("update_sha"):
                    status.append(tr("storage_page.repo_update_available", "↓ update available"))
            detached = sum(1 for r in repo.revisions if r.detached)
            if detached:
                status.append(tr("storage_page.old_revisions", "{count} old revisions", count=detached) if detached > 1
                              else tr("storage_page.one_old_revision", "1 old revision"))
            if repo.incomplete:
                status.append(tr("storage_page.partial_files", "{count} partial files", count=len(repo.incomplete))
                              if len(repo.incomplete) > 1 else tr("storage_page.one_partial_file", "1 partial file"))
            if repo.corrupted:
                status.append(tr("storage_page.repo_corrupted", "corrupted"))
            item = QTreeWidgetItem([repo.repo_id, format_bytes(repo.size_bytes), str(repo.nb_files),
                                    str(len(repo.revisions)), time_ago(repo.last_accessed) if repo.last_accessed else "—",
                                    " · ".join(status)])
            item.setData(0, ROLE_KIND, "repo")
            item.setData(0, ROLE_ID, repo.repo_id)
            item.setData(0, ROLE_PATH, str(repo.path))
            item.setData(0, ROLE_TYPE, repo.repo_type)
            item.setToolTip(0, f"{repo.repo_type} · {repo.path}")
            for revision in repo.revisions:
                refs = ", ".join(revision.refs) if revision.refs else tr("storage_page.revision_detached", "detached")
                child = QTreeWidgetItem([f"{revision.commit[:10]}  ({refs})", format_bytes(revision.size_bytes),
                                         str(revision.nb_files), "",
                                         time_ago(revision.last_modified) if revision.last_modified else "",
                                         tr("storage_page.revision_frees", "frees {size}",
                                            size=format_bytes(revision.exclusive_bytes)) if revision.detached else ""])
                child.setData(0, ROLE_KIND, "revision")
                child.setData(0, ROLE_ID, revision.commit)
                child.setData(0, ROLE_PATH, str(revision.snapshot_path))
                child.setData(1, ROLE_ID, repo.repo_id)
                item.addChild(child)
            self.tree.addTopLevelItem(item)
        clear_layout(self.usage_rows)
        total = max(usage.get("total", 0), 1)
        usage_names = {"models": tr("storage_page.usage_models", "models"),
                       "environments": tr("storage_page.usage_environments", "environments"),
                       "vector_store": tr("storage_page.usage_vector_store", "vector store"),
                       "projects": tr("storage_page.usage_projects", "projects"),
                       "logs": tr("storage_page.usage_logs", "logs"),
                       "other": tr("storage_page.usage_other", "other")}
        for key in ("models", "environments", "vector_store", "projects", "logs", "other"):
            if key not in usage:
                continue
            row = QHBoxLayout()
            row.addWidget(label(usage_names[key], "muted"))
            row.addStretch(1)
            row.addWidget(label(format_bytes(usage[key]), "mono"))
            self.usage_rows.addLayout(row)
            bar = QProgressBar()
            bar.setRange(0, 1000)
            bar.setValue(int(usage[key] / total * 1000))
            self.usage_rows.addWidget(bar)

    def _render_advice(self, usage: dict[str, int]) -> None:
        from noelle.app.services.storage_advisor import advise

        advice = advise(self.report, self.ctx.registry.list_models(), usage)
        self.advisor_total.setText(tr("storage.potential_cleanup_format_bytes", "Potential cleanup: {format_bytes}", format_bytes=format_bytes(advice.potential_bytes)))
        self.advisor_breakdown.setText(
            tr("storage.active_models_format_bytes_not", "Active models {format_bytes} · not used for {unused_days}+ days {format_bytes_2} · partial downloads {format_bytes_3} · old revisions {format_bytes_4} · local builds {format_bytes_5}", format_bytes=format_bytes(advice.active_bytes), unused_days=advice.unused_days, format_bytes_2=format_bytes(advice.unused_bytes), format_bytes_3=format_bytes(advice.partial_bytes), format_bytes_4=format_bytes(advice.old_revision_bytes), format_bytes_5=format_bytes(advice.derived_bytes)))
        clear_layout(self.advisor_rows)
        for item in advice.unused[:5]:
            row = QHBoxLayout()
            row.addWidget(label(item.repo_id), 1)
            row.addWidget(label(tr("storage.format_bytes_not_used_for", "{format_bytes} · not used for {days} days", format_bytes=format_bytes(item.size_bytes), days=item.days), "faint"))
            delete = button(tr("storage.delete", "Delete…"), "trash", "ghost")
            delete.clicked.connect(lambda _=False, repo=item.repo_id: self._delete_repo(repo))
            row.addWidget(delete)
            self.advisor_rows.addLayout(row)
        self.advisor.setVisible(bool(self.report.repos))

    # -------------------------------------------------------------- downloads
    def _on_download(self, repo_id: str) -> None:
        row = self._rows.get(repo_id)
        if row is None:
            row = DownloadRow(self.ctx, repo_id)
            self._rows[repo_id] = row
            self.downloads_list.addWidget(row)
        row.refresh()
        self.downloads_panel.setVisible(bool(self._rows))

    # ---------------------------------------------------------------- actions
    def _confirm(self, title: str, text: str) -> bool:
        return QMessageBox.question(self, title, text) == QMessageBox.StandardButton.Yes

    def on_library_changed(self) -> None:
        self.rescan()

    def _run_storage_op(self, fn: Any, *args: Any, describe: Any, **kwargs: Any) -> None:
        """Run a (possibly slow) delete/prune on the thread pool, then refresh."""
        self.spinner.start()

        def done(result: Any) -> None:
            self.spinner.stop()
            warnings = [str(item) for item in (getattr(result, "warnings", None) or []) if item]
            if warnings:  # e.g. a locked file on Windows: never claim a clean deletion
                QMessageBox.warning(self, tr("storage.storage", "Storage"),
                                    tr("storage_page.finished_with_warnings",
                                       "The operation finished with warnings:\n\n{warnings}",
                                       warnings="\n".join(warnings[:10])))
                self.rescan()
                return
            self._after_delete(describe(result))

        runner().submit(fn, *args, **kwargs, on_result=done,
                        on_error=lambda message: (self.spinner.stop(),
                                                  QMessageBox.warning(self, tr("storage.storage", "Storage"), tr("storage.operation_failed_message", "Operation failed: {message}", message=message))))

    def _import_cached(self) -> None:
        from noelle.app.services.library_import import import_cached_models

        def done(added: list[str]) -> None:
            self.ctx.toast(tr("storage.added_len_cached_model_s", "Added {len} cached model(s) to the library.", len=len(added)) if added else
                           tr("storage.no_new_complete_models_found", "No new complete models found in the cache."), "success" if added else "info")
            self.rescan()

        runner().submit(import_cached_models, self.ctx.registry, self.cache_dir(), on_result=done)

    def _download_external(self) -> None:
        from noelle.app.ui.widgets.external_download_dialog import ExternalDownloadDialog

        ExternalDownloadDialog(self.ctx, self).exec()

    def _import_external(self) -> None:
        from noelle.app.services import external_models

        def work() -> list[str]:
            if not self.ctx.settings.get("library.external_sources.ollama", True) and \
                    not self.ctx.settings.get("library.external_sources.lmstudio", True):
                return []
            found = external_models.discover_external_models(
                ollama=self.ctx.settings.get("library.ollama_path") or None,
                lmstudio=self.ctx.settings.get("library.lmstudio_path") or None)
            return external_models.register_external_models(self.ctx.registry, found)

        def done(added: list[str]) -> None:
            self.ctx.toast(tr("storage.imported_len_model_s_from", "Imported {len} model(s) from Ollama / LM Studio.", len=len(added)) if added else
                           tr("storage.no_ollama_or_lm_studio", "No Ollama or LM Studio models were found."), "success" if added else "info")
            self.rescan()

        runner().submit(work, on_result=done,
                        on_error=lambda message: QMessageBox.warning(self, tr("storage.external_models", "External models"), message))

    def _check_model_updates(self) -> None:
        from noelle.app.services import update_checker

        if self.ctx.settings.get("privacy.local_only", False):
            self.ctx.toast(tr("storage.update_checks_are_disabled_in", "Update checks are disabled in Local-only mode."), "info")
            return
        records = [r for r in self.ctx.registry.list_models() if r.source == "hub"]
        self.spinner.start()

        def done(updates: list[Any]) -> None:
            self.spinner.stop()
            for update in updates:
                record = self.ctx.registry.get_model(update.repo_id)
                if record is not None:
                    record.metadata = {**(record.metadata or {}), "update_sha": update.latest_sha}
                    self.ctx.registry.upsert_model(record)
            self.ctx.toast(tr("storage.len_model_update_s_available", "{len} model update(s) available.", len=len(updates)) if updates else
                           tr("storage.all_downloaded_hub_models_are", "All downloaded Hub models are up to date."), "info")
            self.rescan()

        runner().submit(update_checker.check_models, records, api=self.ctx.hf._api(),
                        on_result=done,
                        on_error=lambda message: (self.spinner.stop(),
                                                  QMessageBox.warning(self, tr("storage.model_updates", "Model updates"), message)))

    def _after_delete(self, message: str) -> None:
        removed = self.ctx.registry.prune_missing()
        self.ctx.toast(tr("storage_page.deleted_and_removed", "{message} · {count} model(s) removed from the library",
                          message=message, count=len(removed)) if removed else message, "success")
        self.rescan()

    def _prune_incomplete(self) -> None:
        from noelle.app.services import storage_service

        if self.report is None or not self._confirm(
                tr("storage.prune_partial_downloads", "Prune partial downloads"),
                tr("storage_page.confirm_prune_partial",
                   "Delete {size} of unfinished download files (*.incomplete)? "
                   "Files from downloads that are running right now are skipped.",
                   size=format_bytes(self.report.incomplete_bytes))):
            return
        self._run_storage_op(storage_service.prune_incomplete, self.cache_dir(),
                             exclude_repos=self.ctx.downloads.active_repos(),
                             describe=lambda r: tr("storage_page.freed_partial_files", "Freed {size} ({count} partial files)",
                                                   size=format_bytes(r.freed_bytes), count=len(r.removed)))

    def _prune_detached(self) -> None:
        from noelle.app.services import storage_service

        if self.report is None or not self._confirm(
                tr("storage.prune_old_revisions", "Prune old revisions"),
                tr("storage_page.confirm_prune_revisions",
                   "Delete revisions that no branch or tag points to ({size})? "
                   "Files shared with current revisions are kept.", size=format_bytes(self.report.detached_bytes))):
            return
        self._run_storage_op(storage_service.prune_detached, self.cache_dir(),
                             exclude_repos=self.ctx.downloads.active_repos(),
                             describe=lambda r: tr("storage_page.freed_revisions", "Freed {size} ({count} revisions)",
                                                   size=format_bytes(r.freed_bytes), count=len(r.deleted)))

    def _context_menu(self, pos: Any) -> None:
        item = self.tree.itemAt(pos)
        if item is None:
            return
        menu = QMenu(self)
        kind = item.data(0, ROLE_KIND)
        menu.addAction(tr("storage.show_in_folder", "Show in folder"), lambda: self._open_item(item))
        if kind == "repo":
            repo_id = item.data(0, ROLE_ID)
            if self.ctx.registry.get_model(repo_id) is not None:
                menu.addAction(tr("storage.open_in_workspace", "Open in Workspace"), lambda: self.ctx.open_model(repo_id))
            menu.addSeparator()
            menu.addAction(tr("storage.delete_repository", "Delete repository…"), lambda: self._delete_repo(
                    repo_id, item.data(0, ROLE_TYPE) or "model"))
        else:
            menu.addSeparator()
            menu.addAction(tr("storage.delete_this_revision", "Delete this revision…"), lambda: self._delete_revision(item.data(1, ROLE_ID),
                                                                               item.data(0, ROLE_ID)))
        menu.exec(self.tree.viewport().mapToGlobal(pos))

    def _open_item(self, item: QTreeWidgetItem, *_args: Any) -> None:
        path = item.data(0, ROLE_PATH)
        if path:
            QDesktopServices.openUrl(QUrl.fromLocalFile(path))

    def _delete_repo(self, repo_id: str, repo_type: str = "model") -> None:
        from noelle.app.services import storage_service

        if repo_id in self.ctx.downloads.active_repos():
            self.ctx.toast(tr("storage.pause_or_cancel_its_download", "Pause or cancel its download first."), "warning")
            return
        repo = next((r for r in self.report.repos
                     if r.repo_id == repo_id and r.repo_type == repo_type), None) if self.report else None
        size = format_bytes(repo.size_bytes) if repo else "?"
        if not self._confirm(tr("storage_page.delete_repository_title", "Delete repository"),
                             tr("storage_page.confirm_delete_repository",
                                "Permanently delete {repo} ({size}) from the Hugging Face cache? Other tools that use "
                                "this cache will need to download it again.", repo=f"{repo_type}/{repo_id}", size=size)):
            return
        for loaded in self.ctx.runtime.loaded_models:
            if loaded.get("model_id") == repo_id:
                from noelle.runtime.protocol import Command

                self.ctx.runtime.request(Command.UNLOAD_MODEL, {"key": loaded["key"]})
        self._run_storage_op(storage_service.delete_repo, repo_id, self.cache_dir(), repo_type=repo_type,
                             describe=lambda freed: tr("storage_page.deleted_repository", "Deleted {repo} · freed {size}",
                                                       repo=f"{repo_type}/{repo_id}", size=format_bytes(freed)))

    def _delete_revision(self, repo_id: str, commit: str) -> None:
        from noelle.app.services import storage_service

        if repo_id in self.ctx.downloads.active_repos():
            self.ctx.toast(tr("storage.pause_or_cancel_its_download", "Pause or cancel its download first."), "warning")
            return
        if not self._confirm(tr("storage_page.delete_revision_title", "Delete revision"),
                             tr("storage_page.confirm_delete_revision",
                                "Delete revision {commit} of {repo}? Files shared with other revisions are kept.",
                                commit=commit[:10], repo=repo_id)):
            return
        self._run_storage_op(storage_service.delete_revisions, [commit], self.cache_dir(), repo_id=repo_id,
                             describe=lambda r: tr("storage_page.freed_size", "Freed {size}",
                                                   size=format_bytes(r.freed_bytes)))

    # ------------------------------------------------------------- relocation
    def _relocate(self) -> None:
        from noelle.app.services import storage_service

        if self.ctx.downloads.active_repos():
            self.ctx.toast(tr("storage.pause_running_downloads_before_moving", "Pause running downloads before moving the cache."), "warning")
            return
        if not self.ctx.settings.get("storage.hf_home") and os.environ.get("HF_HUB_CACHE"):
            # HF_HUB_CACHE points at the cache directory itself; its parent is not an HF_HOME.
            QMessageBox.information(
                self, tr("storage.relocate_cache_2", "Relocate cache"),
                tr("storage.this_cache_is_configured_with", "This cache is configured with the HF_HUB_CACHE environment variable, which names the cache "
                "directory itself. Move it manually, or clear HF_HUB_CACHE and set an HF_HOME folder first."))
            return
        current_home = self.cache_dir().parent
        target_parent = QFileDialog.getExistingDirectory(self, tr("storage.choose_the_drive_or_folder", "Choose the drive or folder for the model cache"))
        if not target_parent:
            return
        new_home = Path(target_parent) / "huggingface"
        size = format_bytes(self.report.total_size) if self.report else "?"
        if not self._confirm(
                tr("storage.relocate_cache_2", "Relocate cache"),
                tr("storage_page.confirm_relocate",
                   "Move the whole Hugging Face cache ({size})\n\nfrom  {source}\nto    {target}\n\n"
                   "Noelle will use the new location immediately. Other tools keep using the old path unless you set "
                   "HF_HOME for them too. The model runtime restarts afterwards.",
                   size=size, source=current_home, target=new_home)):
            return
        stop = threading.Event()
        dialog = QProgressDialog(tr("storage.moving_the_cache", "Moving the cache…"), tr("storage.cancel", "Cancel"), 0, 1000, self)
        dialog.setWindowTitle(tr("storage.relocating_cache", "Relocating cache"))
        dialog.setMinimumDuration(0)
        dialog.canceled.connect(stop.set)
        self.ctx.runtime.stop()

        def work(progress: Any) -> Any:
            return storage_service.relocate_cache(current_home, new_home, stop_event=stop,
                                                  progress=lambda done, total, name: progress((done, total, name)))

        def on_progress(data: tuple[int, int, str]) -> None:
            done, total, name = data
            dialog.setValue(int(done / total * 1000) if total else 0)
            dialog.setLabelText(tr("storage.moving_name_format_bytes_of", "Moving {name}…\n{format_bytes} of {format_bytes_2}", name=name, format_bytes=format_bytes(done), format_bytes_2=format_bytes(total)))

        def on_done(result: Any) -> None:
            dialog.close()
            old_hub = str(current_home / "hub")
            new_hub = str(Path(result.new_hf_home) / "hub")
            for record in self.ctx.registry.list_models():
                if record.local_path and record.local_path.startswith(old_hub):
                    record.local_path = new_hub + record.local_path[len(old_hub):]
                    self.ctx.registry.upsert_model(record)
            self.ctx.settings.set("storage.hf_home", str(result.new_hf_home))
            os.environ["HF_HOME"] = str(result.new_hf_home)
            os.environ.pop("HF_HUB_CACHE", None)
            self.ctx.runtime.start()
            self.ctx.toast(tr("storage.cache_moved_method_format_bytes", "Cache moved ({method}, {format_bytes}). For other tools add: {shell_export_line}", method=result.method, format_bytes=format_bytes(result.moved_bytes), shell_export_line=storage_service.shell_export_line(result.new_hf_home)), "success")
            self.rescan()

        def on_error(message: str) -> None:
            dialog.close()
            self.ctx.runtime.start()
            QMessageBox.warning(self, tr("storage.relocation_failed", "Relocation failed"), tr("storage.the_cache_was_not_moved", "The cache was not moved: {message}", message=message))

        runner().submit(work, on_progress=on_progress, on_result=on_done, on_error=on_error)
