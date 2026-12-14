"""Ask before downloading an optional component, then install it with progress."""

from __future__ import annotations

import threading
from typing import Any, Callable

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QDialog, QHBoxLayout, QLabel, QProgressBar, QVBoxLayout, QWidget

from noelle.app import icons, theme
from noelle.app.services import components
from noelle.app.services.task_runner import runner
from noelle.app.ui.widgets.common import Spinner, button, error_html, label
from noelle.runtime.preflight import format_bytes
from noelle.app.i18n import tr


class ComponentInstallDialog(QDialog):
    """Resolves the release (metadata only), shows exactly what would be downloaded and
    from where, and downloads nothing until the user presses *Download and install*."""

    def __init__(self, parent: QWidget | None = None, *, reason: str | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle(tr("component.download_llama_cpp_tools", "Download llama.cpp tools?"))
        self.setMinimumWidth(560)
        self.release: components.ComponentRelease | None = None
        self.result_info: dict[str, Any] | None = None
        self._stop = threading.Event()
        self._installing = False

        root = QVBoxLayout(self)
        root.setContentsMargins(22, 20, 22, 18)
        root.setSpacing(12)
        head = QHBoxLayout()
        art = QLabel()
        art.setPixmap(icons.pixmap("download", theme.ACCENT, 28))
        head.addWidget(art, 0, Qt.AlignmentFlag.AlignTop)
        titles = QVBoxLayout()
        titles.addWidget(label(tr("component.download_llama_cpp_tools", "Download llama.cpp tools?"), "h2"))
        titles.addWidget(label(reason or tr("component.gguf_quantization_and_gguf_models", "GGUF quantization and GGUF models need the llama.cpp tools. Noelle can "
                                         "download them for you."), "muted", wrap=True))
        head.addLayout(titles, 1)
        root.addLayout(head)
        self.details = label(tr("component.checking_the_latest_llama_cpp", "Checking the latest llama.cpp release…"), wrap=True, selectable=True)
        root.addWidget(self.details)
        self.progress = QProgressBar()
        self.progress.setRange(0, 1000)
        self.progress.hide()
        root.addWidget(self.progress)
        self.status = label("", "faint", wrap=True)
        root.addWidget(self.status)
        buttons = QHBoxLayout()
        self.spinner = Spinner(16)
        buttons.addWidget(self.spinner)
        buttons.addStretch(1)
        self.cancel_btn = button(tr("component.not_now", "Not now"), None, "ghost")
        self.cancel_btn.clicked.connect(self._cancel)
        buttons.addWidget(self.cancel_btn)
        self.install_btn = button(tr("component.download_and_install", "Download and install"), "download", "primary")
        self.install_btn.setEnabled(False)
        self.install_btn.clicked.connect(self._install)
        buttons.addWidget(self.install_btn)
        root.addLayout(buttons)
        self.spinner.start()
        runner().submit(components.resolve_llama_cpp, on_result=self._resolved, on_error=self._resolve_failed)

    def _resolved(self, release: components.ComponentRelease) -> None:
        self.spinner.stop()
        self.release = release
        self.details.setText(
            tr("component.b_what_b_llama_cpp", "<b>What:</b> llama.cpp {tag} — <code>{asset_name}</code> ({format_bytes}) plus the GGUF converter script from the same release.<br><b>From:</b> {homepage} (official releases, {license} licence)<br><b>To:</b> {install_root}<br><b>Checks:</b> binaries against the SHA-256 GitHub publishes, converter files against the release tag's git hashes; nothing outside that folder is changed.", tag=release.tag, asset_name=release.asset_name, format_bytes=format_bytes(release.asset_size), homepage=release.homepage, license=release.license, install_root=components.install_root()))
        if not release.asset_sha256:
            no_checksum = tr("component_dialog.no_checksum",
                             "GitHub did not publish a checksum for this build, so it cannot be installed.")
            self.details.setText(self.details.text() + f"<br><span style='color:{theme.DANGER}'>{no_checksum}</span>")
            return
        self.install_btn.setEnabled(True)

    def _resolve_failed(self, message: str) -> None:
        self.spinner.stop()
        self.details.setText(error_html(tr("component_dialog.lookup_failed", "Could not look up llama.cpp releases: {message}",
                                           message=message)))
        self.cancel_btn.setText(tr("component.close", "Close"))

    def _install(self) -> None:
        if self.release is None or self._installing:
            return
        self._installing = True
        self.install_btn.setEnabled(False)
        self.cancel_btn.setText(tr("component.cancel", "Cancel"))
        self.progress.show()
        self.spinner.start()

        def work(progress: Callable[[dict[str, Any]], None]) -> dict[str, Any]:
            return components.install_llama_cpp(self.release, progress=progress, stop_event=self._stop)

        runner().submit(work, on_progress=self._on_progress, on_result=self._done, on_error=self._failed)

    def _on_progress(self, data: dict[str, Any]) -> None:
        stage = data.get("stage")
        total, current = data.get("total"), data.get("current")
        if stage == "download" and total:
            self.progress.setValue(int(current / total * 1000))
            self.status.setText(tr("component.downloading_get_format_bytes_of", "Downloading {get} — {format_bytes} of {format_bytes_2}", get=data.get('file'), format_bytes=format_bytes(current), format_bytes_2=format_bytes(total)))
        elif stage == "download":
            self.progress.setRange(0, 0)
            self.status.setText(tr("component.downloading_get_format_bytes", "Downloading {get} — {format_bytes}", get=data.get('file'), format_bytes=format_bytes(current)))
        elif stage in ("verified", "downloaded"):
            self.progress.setRange(0, 1000)
            self.progress.setValue(1000)
            if stage == "verified":
                self.status.setText(tr("component_dialog.file_verified", "{file} verified (SHA-256)", file=data.get('file')))
            else:
                self.status.setText(tr("component_dialog.file_downloaded", "{file} downloaded", file=data.get('file')))
        elif stage == "extract":
            self.status.setText(tr("component.installing", "Installing…"))

    def _done(self, info: dict[str, Any]) -> None:
        from noelle.runtime import capabilities

        capabilities.detect_backends_cached.cache_clear()  # the advisor should see the new tools right away
        self.spinner.stop()
        self.result_info = info
        self.status.setText(tr("component.installed_llama_cpp_get", "Installed llama.cpp {get}.", get=info.get('tag')))
        self.accept()

    def _failed(self, message: str) -> None:
        self.spinner.stop()
        self._installing = False
        self.progress.hide()
        cancelled = self._stop.is_set()
        self.status.setText(tr("component.cancelled_nothing_was_installed", "Cancelled — nothing was installed.") if cancelled else
                            error_html(tr("component_dialog.install_failed", "Install failed: {message}", message=message)))
        self.cancel_btn.setText(tr("component.close", "Close"))
        self.install_btn.setEnabled(not cancelled and self.release is not None)
        self._stop.clear()

    def _cancel(self) -> None:
        if self._installing:
            self._stop.set()
            return
        self.reject()


def ensure_llama_cpp(parent: QWidget | None, on_ready: Callable[[], None] | None = None,
                     reason: str | None = None) -> bool:
    """Run ``on_ready`` if the tools are installed; otherwise ask the user first. Returns True if ready now."""
    if components.installed_llama_cpp() is not None:
        if on_ready:
            on_ready()
        return True
    dialog = ComponentInstallDialog(parent, reason=reason)
    if dialog.exec() == QDialog.DialogCode.Accepted and on_ready:
        on_ready()
    return False
