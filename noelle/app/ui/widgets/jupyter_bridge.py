"""Notebook tab: an embedded Jupyter console bridged to a local kernel.

The kernel is its own process (like the worker), so importing torch there never
touches the desktop shell. It is pre-seeded with ``noelle.load_model(...)`` for
the current model.
"""

from __future__ import annotations

import importlib.util
import logging
import os
from typing import Any

from PySide6.QtWidgets import QHBoxLayout, QVBoxLayout, QWidget

from noelle.app import theme
from noelle.app.context import AppContext
from noelle.app.services.task_runner import runner
from noelle.app.ui.widgets.common import Banner, EmptyState, button, label
from noelle.runtime.client import build_worker_env
from noelle.app.i18n import tr

log = logging.getLogger("noelle.notebook")


def jupyter_available() -> bool:
    return all(importlib.util.find_spec(name) is not None for name in ("qtconsole", "ipykernel", "jupyter_client"))


def _start_kernel_blocking(manager: Any, env: dict[str, str]) -> None:
    """Runs on the thread pool: starting a kernel waits for its connection file."""
    manager.start_kernel(env=env)


def _console_class() -> Any:
    from qtconsole.rich_jupyter_widget import RichJupyterWidget

    return RichJupyterWidget


def _stop_manager(manager: Any) -> None:
    if manager is None:
        return
    try:
        if getattr(manager, "has_kernel", False):
            manager.shutdown_kernel(now=True)
    except Exception:  # noqa: BLE001 - shutdown is best-effort; the kernel process may already be gone
        log.debug("Could not stop a notebook kernel", exc_info=True)


class NotebookPanel(QWidget):
    def __init__(self, ctx: AppContext, page: Any) -> None:
        super().__init__()
        self.ctx = ctx
        self.page = page
        self.kernel_manager: Any = None
        self.kernel_client: Any = None
        self.console: Any = None
        self._starting = False
        self._disposed = False
        self._pending_manager: Any = None
        root = QVBoxLayout(self)
        root.setContentsMargins(18, 14, 18, 14)
        root.setSpacing(10)
        head = QHBoxLayout()
        titles = QVBoxLayout()
        titles.addWidget(label(tr("jupyter_bridge.notebook", "Notebook"), "h2"))
        titles.addWidget(label(tr("jupyter_bridge.a_live_python_kernel_for", "A live Python kernel for cell-by-cell experiments. It runs in its own process with "
                               "its own copy of the model."), "muted", wrap=True))
        head.addLayout(titles, 1)
        self.start_btn = button(tr("jupyter_bridge.start_kernel", "Start kernel"), "play", "primary")
        self.start_btn.clicked.connect(self.start_kernel)
        head.addWidget(self.start_btn)
        self.snippet_btn = button(tr("jupyter_bridge.insert_load_snippet", "Insert load snippet"), "code", "ghost")
        self.snippet_btn.clicked.connect(self.insert_snippet)
        self.snippet_btn.setEnabled(False)
        head.addWidget(self.snippet_btn)
        self.stop_btn = button(tr("jupyter_bridge.stop", "Stop"), "stop", "ghost")
        self.stop_btn.clicked.connect(self.shutdown)
        self.stop_btn.setEnabled(False)
        head.addWidget(self.stop_btn)
        root.addLayout(head)
        self.memory_note = Banner("info", tr("jupyter_bridge.loading_the_model_in_the", "Loading the model in the notebook uses extra memory on top of the runtime. "
                                          "Unload it from the runtime first if memory is tight."))
        root.addWidget(self.memory_note)
        self.error_banner = Banner("danger", "")
        self.error_banner.hide()
        root.addWidget(self.error_banner)
        self.body = QVBoxLayout()
        root.addLayout(self.body, 1)
        if not jupyter_available():
            self.start_btn.setEnabled(False)
            self.body.addWidget(EmptyState("terminal", tr("jupyter_bridge.jupyter_is_not_installed", "Jupyter is not installed"),
                                           tr("jupyter_bridge.install_the_extra_with_pip", 'Install the extra with: pip install "noelle[jupyter]"')))

    def _snippet(self) -> str:
        payload = self.page.worker_payload() if self.page.summary else {}
        model_id = payload.get("model_id", "")
        args = [repr(model_id)]
        if payload.get("task"):
            args.append(f"task={payload['task']!r}")
        if payload.get("precision") and payload["precision"] != "auto":
            args.append(f"precision={payload['precision']!r}")
        return ("import noelle.sdk as noelle\n"
                f"model = noelle.load_model({', '.join(args)})\n"
                "model")

    def start_kernel(self) -> None:
        if self._disposed or self._starting or self.kernel_manager is not None or not jupyter_available():
            return
        try:
            from qtconsole.manager import QtKernelManager
        except Exception as exc:  # noqa: BLE001 - a broken optional dependency must not crash the page
            self._kernel_failed(None, tr("jupyter_bridge.jupyter_could_not_be_imported",
                                         "Jupyter could not be imported: {exc}", exc=exc))
            return
        env = build_worker_env(None, hf_home=self.ctx.settings.get("storage.hf_home"), offline=True)
        env["NOELLE_HOME"] = os.environ.get("NOELLE_HOME", env.get("NOELLE_HOME", ""))
        if not env["NOELLE_HOME"]:
            env.pop("NOELLE_HOME")
        manager = QtKernelManager(kernel_name="python3")
        self._starting = True
        self._pending_manager = manager
        self.error_banner.hide()
        self.start_btn.setEnabled(False)
        self.start_btn.setText(tr("jupyter_bridge.starting_kernel", "Starting kernel…"))
        runner().submit(_start_kernel_blocking, manager, env,
                        on_result=lambda _value: self._kernel_started(manager),
                        on_error=lambda message: self._kernel_failed(manager, message))

    def _kernel_started(self, manager: Any) -> None:
        self._starting = False
        if self._disposed or manager is not self._pending_manager:
            _stop_manager(manager)
            return
        self._pending_manager = None
        try:
            client = manager.client()
            client.start_channels()
            console = _console_class()()
            console.kernel_manager = manager
            console.kernel_client = client
            console.set_default_style(colors="linux" if theme.IS_DARK else "lightbg")
            console.setStyleSheet(f"background: {theme.CODE_BG};")
        except Exception as exc:  # noqa: BLE001 - surface instead of freezing on "Starting kernel…"
            log.exception("Could not attach the notebook console")
            self._kernel_failed(manager, str(exc))
            return
        self.kernel_manager, self.kernel_client, self.console = manager, client, console
        self.body.addWidget(console, 1)
        self.start_btn.setEnabled(False)
        self.start_btn.setText(tr("jupyter_bridge.start_kernel", "Start kernel"))
        self.snippet_btn.setEnabled(True)
        self.stop_btn.setEnabled(True)
        console._append_plain_text(tr("jupyter_bridge.kernel_ready",
                                      "Kernel ready. 'Insert load snippet' loads the current model.") + "\n",
                                   before_prompt=True)

    def _kernel_failed(self, manager: Any, message: str) -> None:
        self._starting = False
        if manager is self._pending_manager:
            self._pending_manager = None
        _stop_manager(manager)
        if self._disposed:
            return
        self.start_btn.setEnabled(jupyter_available())
        self.start_btn.setText(tr("jupyter_bridge.start_kernel", "Start kernel"))
        self.error_banner.set_text(
            tr("jupyter_bridge.b_the_notebook_kernel_could", "<b>The notebook kernel could not start.</b> {message} Install the Jupyter extra with: <code>pip install \"noelle[jupyter]\"</code>", message=message))
        self.error_banner.show()
        self.ctx.toast(tr("jupyter_bridge.the_notebook_kernel_could_not", "The notebook kernel could not start."), "error")

    def insert_snippet(self) -> None:
        if self.console is not None:
            self.console.input_buffer = self._snippet()

    def shutdown(self) -> None:
        self._disposed = True
        self._starting = False
        pending, self._pending_manager = self._pending_manager, None
        _stop_manager(pending)
        if self.kernel_client is not None:
            try:
                self.kernel_client.stop_channels()
            except Exception:  # noqa: BLE001 - channels may already be closed by a crashed kernel
                log.debug("Could not stop notebook channels", exc_info=True)
        if self.kernel_manager is not None:
            _stop_manager(self.kernel_manager)
        if self.console is not None:
            self.console.setParent(None)
            self.console.deleteLater()
        self.kernel_manager = self.kernel_client = self.console = None
        self.start_btn.setEnabled(jupyter_available())
        self.snippet_btn.setEnabled(False)
        self.stop_btn.setEnabled(False)

