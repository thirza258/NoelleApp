"""Primary window: navigation bar, stacked pages, crash banner and telemetry bar."""

from __future__ import annotations

import logging
import re
from typing import Any

from PySide6.QtCore import QTimer, Qt, QUrl
from PySide6.QtGui import QAction, QActionGroup, QCloseEvent, QDesktopServices, QKeySequence, QShortcut
from PySide6.QtWidgets import (
    QDockWidget,
    QHBoxLayout,
    QLineEdit,
    QMainWindow,
    QMenu,
    QMessageBox,
    QPlainTextEdit,
    QStackedWidget,
    QTreeWidget,
    QTreeWidgetItem,
    QVBoxLayout,
    QWidget,
)
from noelle.app.i18n import tr

from noelle import APP_NAME, __version__, paths
from noelle.app import icons, theme
from noelle.app.context import AppContext
from noelle.app.ui.app_bar import AppToolBar
from noelle.app.ui.inspector import InspectorPanel
from noelle.app.ui.navigation_bar import PAGES, NavigationBar
from noelle.app.ui.widgets.common import Banner, Toast, open_external_url, widget_alive
from noelle.app.ui.widgets.vram_meter import TelemetryBar

log = logging.getLogger("noelle.ui")

WORKSPACE_PROFILES: dict[str, dict[str, bool]] = {
    "Standard": {"nav": True, "inspector": False, "explorer": False, "console": False},
    "Model development": {"nav": True, "inspector": True, "explorer": True, "console": False},
    "Research & evaluation": {"nav": True, "inspector": True, "explorer": False, "console": True},
    "Monitoring": {"nav": False, "inspector": True, "explorer": False, "console": True},
    "Developer": {"nav": True, "inspector": False, "explorer": True, "console": True},
}


def _profile_name(key: str) -> str:
    """Display name of a :data:`WORKSPACE_PROFILES` key (the keys stay English: console commands use them)."""
    names = {
        "Standard": tr("main_window.profile_standard", "Standard"),
        "Model development": tr("main_window.profile_model_development", "Model development"),
        "Research & evaluation": tr("main_window.profile_research_evaluation", "Research & evaluation"),
        "Monitoring": tr("main_window.profile_monitoring", "Monitoring"),
        "Developer": tr("main_window.profile_developer", "Developer"),
    }
    return names.get(key, key)


def _field(item: Any, name: str) -> Any:
    return item.get(name) if isinstance(item, dict) else getattr(item, name, None)


class MainWindow(QMainWindow):
    def __init__(self, ctx: AppContext) -> None:
        super().__init__()
        self.ctx = ctx
        self.setWindowTitle(tr("main.app_name_ai_studio", "{app_name} — AI Studio", app_name=APP_NAME))
        self.setWindowIcon(icons.app_icon())
        self.setMinimumSize(1280, 800)
        self.resize(1440, 900)
        self._toasts: list[Toast] = []
        self._notifications: list[tuple[str, str]] = []
        self._unread = 0

        ctx.toast = self.toast
        ctx.open_model = self.open_model
        ctx.navigate = self.navigate
        ctx.open_settings = self.open_settings

        root = QWidget()
        root.setObjectName("AppRoot")
        layout = QVBoxLayout(root)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)

        self.appbar = AppToolBar()
        self.appbar.page_search_requested.connect(self._search_pages)
        self.appbar.model_selected.connect(self._open_model_by_id)
        self.appbar.settings_requested.connect(self.open_settings)
        self.appbar.notifications_requested.connect(self._show_notifications)
        self.appbar.inspector_toggled.connect(self._set_inspector_visible)
        layout.addWidget(self.appbar)

        body = QHBoxLayout()
        body.setContentsMargins(0, 0, 0, 0)
        body.setSpacing(0)

        self.nav = NavigationBar(ctx.settings)
        self.nav.page_requested.connect(self.navigate)
        self.nav.settings_requested.connect(self.open_settings)
        self.nav.downloads_requested.connect(lambda: self.navigate("storage"))
        if not bool(ctx.settings.get("ui.nav_visible", True)):
            self.nav.hide()
        body.addWidget(self.nav)

        content = QWidget()
        content_layout = QVBoxLayout(content)
        content_layout.setContentsMargins(0, 0, 0, 0)
        content_layout.setSpacing(0)

        self.crash_banner = Banner("danger", "")
        self.crash_banner.add_action(tr("diagnostics.restart_runtime", "Restart runtime"), self._restart_runtime, "primary")
        self.crash_banner.add_action(tr("main_window.show_log", "Show log"), self._show_worker_log)
        self.crash_banner.hide()
        banner_host = QWidget()
        banner_layout = QVBoxLayout(banner_host)
        banner_layout.setContentsMargins(16, 8, 16, 0)
        banner_layout.addWidget(self.crash_banner)
        self.update_banner = Banner("info", "")
        self.update_banner.hide()
        banner_layout.addWidget(self.update_banner)
        self._banner_host = banner_host
        banner_host.hide()
        content_layout.addWidget(banner_host)

        self.stack = QStackedWidget()
        content_layout.addWidget(self.stack, 1)
        body.addWidget(content, 1)

        self.inspector = InspectorPanel(ctx)
        self._inspector_visible = bool(ctx.settings.get("ui.inspector_visible", False))
        self.inspector.setVisible(self._inspector_visible)
        self.appbar.set_inspector_visible(self._inspector_visible)
        body.addWidget(self.inspector)

        layout.addLayout(body, 1)
        self.telemetry = TelemetryBar()
        self.telemetry.restart_requested.connect(self._restart_runtime)
        self.telemetry.server_clicked.connect(lambda: self.navigate("server"))
        layout.addWidget(self.telemetry)
        self.setCentralWidget(root)

        from noelle.app.ui.pages.comparative_page import ComparativePage
        from noelle.app.ui.pages.discovery_page import DiscoveryPage
        from noelle.app.ui.pages.evaluate_page import EvaluatePage
        from noelle.app.ui.pages.knowledge_page import KnowledgePage
        from noelle.app.ui.pages.labs_page import LabsPage
        from noelle.app.ui.pages.mission_page import MissionPage
        from noelle.app.ui.pages.model_detail_page import ModelDetailPage
        from noelle.app.ui.pages.server_page import ServerPage
        from noelle.app.ui.pages.storage_page import StoragePage
        from noelle.app.ui.pages.training_page import TrainingPage
        from noelle.app.ui.pages.workflow_page import WorkflowPage

        self.pages: dict[str, QWidget] = {
            "discover": DiscoveryPage(ctx),
            "mission": MissionPage(ctx),
            "workspace": ModelDetailPage(ctx),
            "knowledge": KnowledgePage(ctx),
            "evaluate": EvaluatePage(ctx),
            "labs": LabsPage(ctx),
            "training": TrainingPage(ctx),
            "workflow": WorkflowPage(ctx),
            "compare": ComparativePage(ctx),
            "storage": StoragePage(ctx),
            "server": ServerPage(ctx),
        }
        for page in self.pages.values():
            self.stack.addWidget(page)
        ctx.extras["evaluate_page"] = self.pages["evaluate"]
        self.pages["discover"].model_selected.connect(self.open_model)  # type: ignore[attr-defined]
        self.pages["knowledge"].collections_changed.connect(self._knowledge_changed)  # type: ignore[attr-defined]
        self._build_workspace_docks()

        ctx.runtime.models_changed.connect(self._record_model_use)
        ctx.runtime.state_changed.connect(self._on_runtime_state)
        ctx.runtime.worker_crashed.connect(self._on_worker_crashed)
        if hasattr(ctx.runtime, "restart_scheduled"):
            ctx.runtime.restart_scheduled.connect(self._on_restart_scheduled)
            ctx.runtime.circuit_opened.connect(self._on_circuit_opened)
        diagnostics_requested = getattr(self.telemetry, "diagnostics_requested", None)
        if diagnostics_requested is not None:
            diagnostics_requested.connect(self.open_diagnostics)
        low_disk = getattr(ctx.hardware, "low_disk", None)
        if low_disk is not None:
            low_disk.connect(self._on_low_disk)
        ctx.hardware.hardware_telemetry_updated.connect(self.telemetry.update_metrics)
        ctx.server.state_changed.connect(lambda s: self.telemetry.set_server_state(s, ctx.server.port))
        ctx.downloads.job_updated.connect(lambda _r: self._update_download_indicator())
        ctx.downloads.job_finished.connect(self._on_download_finished)
        self.telemetry.set_runtime_state(ctx.runtime.state)

        self.appbar.set_search_suggestions([text for _key, text, _icon in PAGES])
        self._refresh_model_selector()
        self._build_menus()
        for index, key in enumerate([key for key, _text, _icon in PAGES][:9], start=1):
            shortcut = QShortcut(QKeySequence(f"Ctrl+{index}"), self)
            shortcut.activated.connect(lambda k=key: self.navigate(k))
        diagnostics = QShortcut(QKeySequence("Ctrl+Shift+D"), self)
        diagnostics.activated.connect(self.open_diagnostics)
        self._restart_countdown = QTimer(self)
        self._restart_countdown.setInterval(500)
        self._restart_countdown.timeout.connect(self._update_restart_countdown)
        self.navigate("discover")

    # ----------------------------------------------------------------- API
    def start(self) -> None:
        for page in self.pages.values():
            start = getattr(page, "start", None)
            if callable(start):
                start()
        self._refresh_model_selector()
        self._start_reliability()
        QTimer.singleShot(400, self._refresh_account)
        QTimer.singleShot(2500, self._check_updates)
        if not self.ctx.registry.list_models():
            QTimer.singleShot(600, self.import_cached_models)  # first run: show models already on disk

    def import_cached_models(self) -> None:
        from noelle.app.services.library_import import import_cached_models
        from noelle.app.services.task_runner import runner

        def done(added: list[str]) -> None:
            if added:
                self.toast(tr("main.found_len_model_s_already", "Found {len} model(s) already on this machine — see Discover › Downloaded.", len=len(added)), "success")
                self._refresh_model_selector()
                for key in ("discover", "evaluate", "labs", "compare", "storage"):
                    refresh = getattr(self.pages[key], "on_library_changed", None)
                    if callable(refresh):
                        refresh()

        runner().submit(import_cached_models, self.ctx.registry, on_result=done)

    # ------------------------------------------------------------ reliability
    def _start_reliability(self) -> None:
        """Task history recovery, start-up integrity checks, stall watchdog and resource monitor."""
        tasks = getattr(self.ctx, "tasks", None)
        if tasks is not None:
            tasks.attach_downloads(self.ctx.downloads)
            tasks.attach_training(self.ctx.training)
            interrupted = tasks.start()
            if interrupted:
                names = ", ".join(sorted({r.title or r.kind for r in interrupted})[:3])
                if len(interrupted) > 3:
                    self.toast(tr("main_window.operations_interrupted_and_more", "{len} operation(s) were interrupted when Noelle last closed: {names} and {more} more. Start them again if needed.", len=len(interrupted), names=names, more=len(interrupted) - 3), "warning")
                else:
                    self.toast(tr("main.len_operation_s_were_interrupted", "{len} operation(s) were interrupted when Noelle last closed: {names}{more}. Start them again if needed.", len=len(interrupted), names=names, more=""), "warning")
        problem = getattr(self.ctx.settings, "load_problem", None)
        if problem:
            message = problem.get("message") if isinstance(problem, dict) else None
            self.toast(str(message or tr("main_window.settings_file_unreadable", "Your settings file could not be read, so defaults are in use ({problem}).", problem=problem)),
                       "error")
        self._run_integrity_checks()
        try:
            from noelle.app.services import ui_watchdog

            self._ui_watchdog = ui_watchdog.UiWatchdog.from_settings(self.ctx.settings, parent=self)
            self.ctx.extras["ui_watchdog"] = self._ui_watchdog  # the diagnostics dialog reads it
            self._ui_watchdog.start()
        except (ImportError, AttributeError):
            self._ui_watchdog = None
        except Exception:  # noqa: BLE001 - diagnostics must never stop the app
            log.exception("could not start the UI stall watchdog")
            self._ui_watchdog = None

    def _run_integrity_checks(self) -> None:
        try:
            from noelle.storage import integrity
        except ImportError:
            return
        from noelle.app.services.task_runner import runner

        def done(findings: Any) -> None:
            findings = list(findings or [])
            self.ctx.extras["integrity_findings"] = findings
            serious = [f for f in findings if _field(f, "severity") in ("warning", "error")]
            for finding in serious[:3]:
                kind = "error" if _field(finding, "severity") == "error" else "warning"
                self.toast(f"{_field(finding, 'title')}: {_field(finding, 'detail')}", kind)

        runner().submit(integrity.run_startup_checks, self.ctx.settings, on_result=done,
                        on_error=lambda message: log.warning("start-up integrity check failed: %s", message),
                        task_kind="startup.integrity", task_title="Start-up data integrity check")

    def open_diagnostics(self) -> None:
        try:
            from noelle.app.ui.diagnostics_dialog import open_diagnostics
        except ImportError:
            return
        open_diagnostics(self.ctx, self)

    def _on_restart_scheduled(self, seconds: float) -> None:
        status = self.ctx.runtime.supervisor_status()
        crash = status.get("last_crash") or {}
        self.crash_banner.set_text(tr("main.b_the_model_runtime_stopped", "<b>The model runtime stopped unexpectedly.</b> {get} Restarting it automatically in {seconds:.0f} s — your work in the app is safe.", get=crash.get('diagnosis', ''), seconds=seconds))
        self._banner_host.show()
        self._update_restart_countdown()
        self._restart_countdown.start()

    def _update_restart_countdown(self) -> None:
        remaining = self.ctx.runtime.supervisor_status().get("next_restart_in_s")
        setter = getattr(self.telemetry, "set_restart_countdown", None)
        if callable(setter):
            setter(remaining)
        if remaining is None:
            self._restart_countdown.stop()

    def _on_low_disk(self, path: str, free_bytes: Any) -> None:
        try:
            free = f"{float(free_bytes) / 1024 ** 3:.1f} GB"
        except (TypeError, ValueError):
            free = tr("main_window.little_space", "little space")
        self.toast(tr("main.low_disk_space_free_free", "Low disk space: {free} free on the drive holding {path}. Downloads, quantization and training need room; free some space in Storage.", free=free, path=path), "warning")

    def _on_circuit_opened(self, message: str) -> None:
        self._restart_countdown.stop()
        self.crash_banner.set_text(tr("main.b_automatic_restarts_paused_b", "<b>Automatic restarts paused.</b> {message}", message=message))
        self._banner_host.show()

    def navigate(self, key: str) -> None:
        page = self.pages.get(key)
        if page is None:
            return
        self._current_key = key
        self.stack.setCurrentWidget(page)
        self.nav.set_current(key)
        self.inspector.set_page(key)
        if key == "workspace":
            summary = getattr(page, "summary", None)
            if summary is not None:
                self.inspector.set_model(summary)
        activated = getattr(page, "on_activated", None)
        if callable(activated):
            activated()

    def open_model(self, model: Any) -> None:
        self.pages["workspace"].set_model(model)  # type: ignore[attr-defined]
        self.navigate("workspace")
        self.inspector.set_model(getattr(self.pages["workspace"], "summary", None))
        repo_id = getattr(model, "repo_id", None) or getattr(model, "id", None)
        if repo_id is None and isinstance(model, str):
            repo_id = model
        if repo_id:
            self.appbar.set_active_model(str(repo_id))

    def toast(self, text: str, kind: str = "info") -> None:
        # Qt deletes a faded-out toast; its Python wrapper then raises on any attribute access
        # (libshiboken: Internal C++ object already deleted). Check validity before isVisible().
        self._toasts = [t for t in self._toasts if widget_alive(t) and t.isVisible()]
        toast = Toast(self.centralWidget(), text, kind)
        toast.destroyed.connect(lambda _obj=None, t=toast: self._forget_toast(t))
        offset = sum(t.height() + 8 for t in self._toasts)
        toast.show_at_corner(offset)
        self._toasts.append(toast)
        self._notifications.append((kind, text))
        del self._notifications[:-50]
        self._unread += 1
        self.appbar.set_notification_count(self._unread)

    def _forget_toast(self, toast: Toast) -> None:
        try:
            self._toasts.remove(toast)
        except ValueError:
            pass

    def open_settings(self) -> None:
        from noelle.app.ui.settings_dialog import SettingsDialog

        dialog = SettingsDialog(self.ctx, self)
        if dialog.exec():
            self._refresh_account()
            language_changed = bool(getattr(dialog, "language_changed", False))
            if dialog.theme_changed or language_changed:
                if dialog.theme_changed and language_changed:
                    message = tr("main_window.appearance_and_language_applied_on_restart",
                                 "The new appearance and language settings are applied when Noelle restarts. "
                                 "Restart now?")
                elif dialog.theme_changed:
                    message = tr("main.the_new_appearance_settings_are", "The new appearance settings are applied when Noelle restarts. "
                                 "Restart now?")
                else:
                    message = tr("main_window.language_applied_on_restart",
                                 "The new language is applied when Noelle restarts. Restart now?")
                answer = QMessageBox.question(self, tr("main.restart_noelle", "Restart Noelle?"), message,
                                              QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No)
                if answer == QMessageBox.StandardButton.Yes:
                    self.restart_app()
                    return
            if dialog.runtime_restart_needed:
                self.toast(tr("main.runtime_settings_changed_restarting_the", "Runtime settings changed — restarting the model runtime."), "info")
                self._restart_runtime()

    # -------------------------------------------------------- workspace docks
    def _build_workspace_docks(self) -> None:
        self.explorer = QTreeWidget()
        self.explorer.setHeaderHidden(True)
        self.explorer.setMinimumWidth(190)
        self.explorer.itemDoubleClicked.connect(self._explorer_open)
        self.explorer_dock = QDockWidget(tr("main.workspace_explorer", "Workspace Explorer"), self)
        self.explorer_dock.setObjectName("WorkspaceExplorer")
        self.explorer_dock.setMinimumWidth(200)
        self.explorer_dock.setWidget(self.explorer)
        self.explorer_dock.setAllowedAreas(Qt.DockWidgetArea.LeftDockWidgetArea
                                           | Qt.DockWidgetArea.RightDockWidgetArea)
        self.addDockWidget(Qt.DockWidgetArea.LeftDockWidgetArea, self.explorer_dock)
        self.explorer_dock.visibilityChanged.connect(self._explorer_visibility_changed)

        self.console_output = QPlainTextEdit()
        self.console_output.setReadOnly(True)
        self.console_output.setProperty("code", True)
        self.console_output.setMaximumBlockCount(500)
        self.console_input = QLineEdit()
        self.console_input.setPlaceholderText(tr("main.help_navigate_discover_open_repo", "help · navigate discover · open <repo> · theme dark · inspector on"))
        self.console_input.returnPressed.connect(self._run_console_command)
        console_body = QWidget()
        console_layout = QVBoxLayout(console_body)
        console_layout.setContentsMargins(6, 6, 6, 6)
        console_layout.setSpacing(4)
        console_layout.addWidget(self.console_output, 1)
        console_layout.addWidget(self.console_input)
        self.console_dock = QDockWidget(tr("main.command_console", "Command Console"), self)
        self.console_dock.setObjectName("CommandConsole")
        self.console_dock.setMinimumHeight(110)
        self.console_dock.setWidget(console_body)
        self.console_dock.setAllowedAreas(Qt.DockWidgetArea.BottomDockWidgetArea
                                          | Qt.DockWidgetArea.RightDockWidgetArea)
        self.addDockWidget(Qt.DockWidgetArea.BottomDockWidgetArea, self.console_dock)
        self.console_dock.visibilityChanged.connect(self._console_visibility_changed)

        self._populate_explorer()
        self._set_explorer_visible(bool(self.ctx.settings.get("ui.explorer_visible", False)))
        self._set_console_visible(bool(self.ctx.settings.get("ui.console_visible", False)))

    def _populate_explorer(self) -> None:
        if not hasattr(self, "explorer"):
            return
        self.explorer.clear()
        pages_root = QTreeWidgetItem([tr("main.pages", "Pages")])
        for key, text, _icon in PAGES:
            item = QTreeWidgetItem([text])
            item.setData(0, Qt.ItemDataRole.UserRole, ("page", key))
            pages_root.addChild(item)
        models_root = QTreeWidgetItem([tr("main.models", "Models")])
        for repo_id in sorted({record.repo_id for record in self.ctx.registry.list_models()}):
            item = QTreeWidgetItem([repo_id])
            item.setData(0, Qt.ItemDataRole.UserRole, ("model", repo_id))
            models_root.addChild(item)
        self.explorer.addTopLevelItems([pages_root, models_root])
        self.explorer.expandAll()

    def _explorer_open(self, item: QTreeWidgetItem, _column: int) -> None:
        data = item.data(0, Qt.ItemDataRole.UserRole)
        if not data:
            return
        kind, value = data
        if kind == "page":
            self.navigate(str(value))
        elif kind == "model":
            self._open_model_by_id(str(value))

    def _explorer_visibility_changed(self, visible: bool) -> None:
        self.ctx.settings.set("ui.explorer_visible", bool(visible))
        action = getattr(self, "explorer_action", None)
        if action is not None:
            action.blockSignals(True)
            action.setChecked(bool(visible))
            action.blockSignals(False)
        if visible:
            self._populate_explorer()

    def _console_visibility_changed(self, visible: bool) -> None:
        self.ctx.settings.set("ui.console_visible", bool(visible))
        action = getattr(self, "console_action", None)
        if action is not None:
            action.blockSignals(True)
            action.setChecked(bool(visible))
            action.blockSignals(False)

    def _set_explorer_visible(self, visible: bool) -> None:
        self.explorer_dock.setVisible(bool(visible))
        if visible:
            self.resizeDocks([self.explorer_dock], [230], Qt.Orientation.Horizontal)

    def _set_console_visible(self, visible: bool) -> None:
        self.console_dock.setVisible(bool(visible))
        if visible:
            self.resizeDocks([self.console_dock], [180], Qt.Orientation.Vertical)

    def _console_write(self, text: str) -> None:
        self.console_output.appendPlainText(text)

    def _run_console_command(self) -> None:
        line = self.console_input.text().strip()
        self.console_input.clear()
        if not line:
            return
        self._console_write(f"› {line}")
        parts = line.split()
        command = parts[0].lower()
        argument = parts[1].lower() if len(parts) > 1 else ""
        pages = {key: text for key, text, _icon in PAGES}
        if command in ("help", "?"):
            self._console_write(tr("main_window.console_commands", "Commands: {commands}",
                                   commands="navigate <page> · open <repo_id> · pages · theme <light|dark|system> · "
                                            "inspector <on|off|toggle> · nav <on|off|toggle> · profile <name> · clear"))
        elif command == "clear":
            self.console_output.clear()
        elif command == "pages":
            self._console_write(" · ".join(pages.values()))
        elif command == "navigate" and len(parts) > 1:
            key = parts[1].lower()
            if key not in pages:  # also accept the (translated) page title that "pages" prints
                titles = {text.lower(): page_key for page_key, text in pages.items()}
                key = titles.get(" ".join(parts[1:]).lower(), key)
            if key in pages:
                self.navigate(key)
                self._console_write(tr("main_window.console_opened_page", "Opened {page}.", page=pages[key]))
            else:
                self._console_write(tr("main_window.console_unknown_page", "Unknown page “{page}”. Try: {pages}",
                                       page=parts[1], pages=', '.join(pages)))
        elif command == "open" and len(parts) > 1:
            self._open_model_by_id(parts[1])
            self._console_write(tr("main_window.console_opening", "Opening {repo_id}…", repo_id=parts[1]))
        elif command == "theme" and argument in theme.THEMES:
            self.ctx.settings.set("ui.theme", argument)
            self._console_write(tr("main_window.console_theme_set", "Theme set to {theme}. Restart Noelle to apply it.",
                                   theme=theme.theme_name(argument)))
        elif command == "inspector":
            visible = not self._inspector_visible if argument in ("", "toggle") else argument == "on"
            self._set_inspector_visible(visible)
            self._console_write(tr("main_window.console_inspector_shown", "Inspector shown.") if visible
                                else tr("main_window.console_inspector_hidden", "Inspector hidden."))
        elif command == "nav":
            visible = (not self.nav.isVisible()) if argument in ("", "toggle") else argument == "on"
            self._toggle_nav(visible)
            self._console_write(tr("main_window.console_navigation_shown", "Navigation shown.") if visible
                                else tr("main_window.console_navigation_hidden", "Navigation hidden."))
        elif command == "profile":
            name = " ".join(parts[1:])
            if name:
                self._apply_profile(name)
        else:
            self._console_write(tr("main_window.console_unknown_command", "Unknown command. Type “{help}” for the supported operations.", help="help"))

    def _apply_profile(self, name: str) -> None:
        wanted = name.strip().lower()
        match = next((key for key in WORKSPACE_PROFILES
                      if wanted in (key.lower(), _profile_name(key).lower())), None)
        if match is None:
            self._console_write(tr("main_window.console_unknown_profile", "Unknown profile “{name}”. Try: {profiles}",
                                   name=name, profiles=', '.join(_profile_name(key) for key in WORKSPACE_PROFILES)))
            return
        profile = WORKSPACE_PROFILES[match]
        self._toggle_nav(profile["nav"])
        self._set_inspector_visible(profile["inspector"])
        self._set_explorer_visible(profile["explorer"])
        self._set_console_visible(profile["console"])
        self.toast(tr("main.workspace_profile_match", "Workspace profile: {match}", match=_profile_name(match)), "info")

    # ------------------------------------------------------------- shell UI
    def _menu_action(self, menu: QMenu, text: str, slot: Any, shortcut: str | None = None, *,
                     checkable: bool = False, checked: bool = False) -> QAction:
        action = QAction(text, self)
        if shortcut:
            action.setShortcut(QKeySequence(shortcut))
        if checkable:
            action.setCheckable(True)
            action.setChecked(checked)
        action.triggered.connect(slot)
        menu.addAction(action)
        return action

    def _build_menus(self) -> None:
        bar = self.menuBar()
        file_menu = bar.addMenu(tr("main.file", "&File"))
        self._menu_action(file_menu, tr("main_window.menu_discover_models", "Discover models"), lambda: self.navigate("discover"))
        self._menu_action(file_menu, tr("main_window.menu_import_models", "Import models from disk"), self.import_cached_models)
        file_menu.addSeparator()
        self._menu_action(file_menu, tr("main_window.menu_settings", "Settings…"), self.open_settings, "Ctrl+,")
        file_menu.addSeparator()
        self._menu_action(file_menu, tr("main_window.menu_exit", "Exit"), self.close, "Ctrl+Q")

        edit_menu = bar.addMenu(tr("main.edit", "&Edit"))
        self._menu_action(edit_menu, tr("main_window.menu_find", "Find…"), self.appbar.focus_search, "Ctrl+F")

        view_menu = bar.addMenu(tr("main.view", "&View"))
        self.nav_action = self._menu_action(view_menu, tr("main_window.menu_navigation_sidebar", "Navigation sidebar"), self._toggle_nav,
                                            checkable=True, checked=self.nav.isVisible())
        self.inspector_action = self._menu_action(view_menu, tr("main_window.menu_context_inspector", "Context inspector"), self._set_inspector_visible,
                                                  checkable=True, checked=self._inspector_visible)
        self._menu_action(view_menu, tr("main_window.menu_status_bar", "Status bar"), self._toggle_status_bar, checkable=True, checked=True)
        self.explorer_action = self._menu_action(view_menu, tr("main_window.menu_workspace_explorer", "Workspace explorer"), self._set_explorer_visible,
                                                 checkable=True, checked=self.explorer_dock.isVisible())
        self.console_action = self._menu_action(view_menu, tr("main_window.menu_command_console", "Command console"), self._set_console_visible,
                                                checkable=True, checked=self.console_dock.isVisible())
        profile_menu = view_menu.addMenu(tr("main.workspace_profile", "Workspace profile"))
        for name in WORKSPACE_PROFILES:
            self._menu_action(profile_menu, _profile_name(name), lambda _checked=False, n=name: self._apply_profile(n))
        view_menu.addSeparator()
        theme_menu = view_menu.addMenu(tr("main.theme", "Theme"))
        theme_group = QActionGroup(self)
        theme_group.setExclusive(True)
        current_theme = str(self.ctx.settings.get("ui.theme") or "system")
        for key in theme.THEMES:
            action = QAction(theme.theme_name(key), self)
            action.setCheckable(True)
            action.setChecked(key == current_theme)
            action.triggered.connect(lambda _checked=False, k=key: self._set_theme(k))
            theme_group.addAction(action)
            theme_menu.addAction(action)
        view_menu.addSeparator()
        self._menu_action(view_menu, tr("main_window.menu_full_screen", "Full screen"), self._toggle_full_screen, "F11")

        models_menu = bar.addMenu(tr("main.models_2", "&Models"))
        self._menu_action(models_menu, tr("nav.discover", "Discover"), lambda: self.navigate("discover"))
        self._menu_action(models_menu, tr("main_window.menu_downloaded_library", "Downloaded library"), self._open_library)
        self._menu_action(models_menu, tr("nav.workspace", "Workspace"), lambda: self.navigate("workspace"))
        self._menu_action(models_menu, tr("nav.compare", "Compare"), lambda: self.navigate("compare"))

        runtime_menu = bar.addMenu(tr("main.runtime", "&Runtime"))
        self._menu_action(runtime_menu, tr("diagnostics.restart_runtime", "Restart runtime"), self._restart_runtime)
        self._menu_action(runtime_menu, tr("main_window.menu_api_server", "API server"), lambda: self.navigate("server"))
        self._menu_action(runtime_menu, tr("nav.storage", "Storage"), lambda: self.navigate("storage"))

        tools_menu = bar.addMenu(tr("main.tools", "&Tools"))
        for key in ("mission", "evaluate", "labs", "training", "workflow", "knowledge"):
            text = next(text for k, text, _icon in PAGES if k == key)
            self._menu_action(tools_menu, text, lambda _checked=False, k=key: self.navigate(k))

        window_menu = bar.addMenu(tr("main.window", "&Window"))
        self._menu_action(window_menu, tr("main_window.menu_next_page", "Next page"), lambda: self._cycle_page(1), "Alt+Right")
        self._menu_action(window_menu, tr("main_window.menu_previous_page", "Previous page"), lambda: self._cycle_page(-1), "Alt+Left")

        help_menu = bar.addMenu(tr("main.help", "&Help"))
        self._menu_action(help_menu, tr("main.about_app_name", "About {app_name}", app_name=APP_NAME), self._show_about)
        self._menu_action(help_menu, tr("storage.open_data_folder", "Open data folder"), self._open_data_folder)

    def _refresh_model_selector(self) -> None:
        ids = sorted({record.repo_id for record in self.ctx.registry.list_models()})
        active = self.appbar.model.currentData()
        self.appbar.set_models(ids, active=active)
        self._populate_explorer()

    def _open_model_by_id(self, repo_id: str) -> None:
        record = self.ctx.registry.get_model(repo_id)
        if record is None:
            self.toast(tr("main.repo_id_is_not_in", "{repo_id} is not in the local library yet.", repo_id=repo_id), "warning")
            return
        self.open_model(record)

    def _open_library(self) -> None:
        self.navigate("discover")
        page = self.pages["discover"]
        set_category = getattr(page, "set_category", None)
        if callable(set_category):
            set_category("library")

    def _search_pages(self, text: str) -> None:
        needle = text.strip().lower()
        if not needle:
            return
        for key, title, _icon in PAGES:
            if needle in title.lower():
                self.navigate(key)
                return
        self.toast(tr("main.no_page_matches_text", "No page matches “{text}”.", text=text), "info")

    def _show_notifications(self) -> None:
        menu = QMenu(self)
        if not self._notifications:
            empty = menu.addAction(tr("main.no_notifications_yet", "No notifications yet"))
            empty.setEnabled(False)
        else:
            kinds = {"info": tr("main_window.kind_info", "info"), "success": tr("main_window.kind_success", "success"),
                     "warning": tr("main_window.kind_warning", "warning"), "error": tr("main_window.kind_error", "error")}
            for kind, text in reversed(self._notifications[-12:]):
                action = menu.addAction(f"[{kinds.get(kind, kind)}] {re.sub(r'<[^>]+>', '', text)}")
                action.setEnabled(False)
            menu.addSeparator()
            menu.addAction(tr("main.clear_notifications", "Clear notifications"), self._clear_notifications)
        self._unread = 0
        self.appbar.set_notification_count(0)
        button = self.appbar.notify_btn
        menu.exec(button.mapToGlobal(button.rect().bottomRight()))

    def _clear_notifications(self) -> None:
        self._notifications.clear()
        self._unread = 0
        self.appbar.set_notification_count(0)

    def _set_inspector_visible(self, visible: bool) -> None:
        self._inspector_visible = bool(visible)
        self.inspector.setVisible(self._inspector_visible)
        self.appbar.set_inspector_visible(self._inspector_visible)
        self.ctx.settings.set("ui.inspector_visible", self._inspector_visible)
        action = getattr(self, "inspector_action", None)
        if action is not None:
            action.blockSignals(True)
            action.setChecked(self._inspector_visible)
            action.blockSignals(False)

    def _toggle_nav(self, visible: bool) -> None:
        self.nav.setVisible(bool(visible))
        self.ctx.settings.set("ui.nav_visible", bool(visible))
        action = getattr(self, "nav_action", None)
        if action is not None:
            action.blockSignals(True)
            action.setChecked(bool(visible))
            action.blockSignals(False)

    def _toggle_status_bar(self, visible: bool) -> None:
        self.telemetry.setVisible(bool(visible))

    def _toggle_full_screen(self) -> None:
        if self.isFullScreen():
            self.showNormal()
        else:
            self.showFullScreen()

    def _cycle_page(self, step: int) -> None:
        keys = [key for key, _text, _icon in PAGES]
        try:
            index = keys.index(getattr(self, "_current_key", "discover"))
        except ValueError:
            index = 0
        self.navigate(keys[(index + step) % len(keys)])

    def _set_theme(self, key: str) -> None:
        self.ctx.settings.set("ui.theme", key)
        answer = QMessageBox.question(self, tr("main.restart_noelle", "Restart Noelle?"),
                                      tr("main.the_theme_is_applied_when", "The theme is applied when Noelle restarts. Restart now?"),
                                      QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No)
        if answer == QMessageBox.StandardButton.Yes:
            self.restart_app()

    def _show_about(self) -> None:
        QMessageBox.about(self, tr("main.about_app_name", "About {app_name}", app_name=APP_NAME),
                          tr("main.b_app_name_b_version", "<b>{app_name}</b> {version}<br>Local-first AI engineering workstation.", app_name=APP_NAME, version=__version__))

    def _open_data_folder(self) -> None:
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(paths.home())))

    def restart_app(self) -> None:
        """Close this window (with the usual download check) and start a fresh instance."""
        self._relaunch = True
        if not self.close():
            self._relaunch = False

    # ------------------------------------------------------------ handlers
    def _check_updates(self) -> None:
        from noelle.app.services import update_checker
        from noelle.app.services.task_runner import runner

        if self.ctx.settings.get("privacy.local_only", False):
            return
        if self.ctx.settings.get("updates.check_app") is not True:
            return
        scheduler = update_checker.UpdateScheduler(self.ctx.settings)
        if not scheduler.should_check("app"):
            return

        def done(update: Any) -> None:
            scheduler.mark_checked("app")
            if update is None:
                return
            self.update_banner.set_text(tr("main.b_new_noelle_version_available", "<b>New Noelle version available:</b> {version}", version=update.version))
            self.update_banner.clear_actions()
            self.update_banner.add_action(tr("update.view", "View changes"), lambda: open_external_url(update.url), "primary")
            self.update_banner.add_action(tr("update.skip", "Skip this version"), lambda: self._skip_update(update.version))
            self.update_banner.add_action(tr("main_window.later", "Later"), self._hide_update_banner)
            self.update_banner.show()
            self._banner_host.show()

        runner().submit(update_checker.check_app,
                        skipped_version=self.ctx.settings.get("updates.skipped_version"),
                        include_prereleases=bool(self.ctx.settings.get("updates.beta", False)),
                        on_result=done, on_error=lambda _m: None)

    def _skip_update(self, version: str) -> None:
        self.ctx.settings.set("updates.skipped_version", version)
        self._hide_update_banner()

    def _hide_update_banner(self) -> None:
        self.update_banner.hide()
        if not self.crash_banner.isVisible():
            self._banner_host.hide()

    def _refresh_account(self) -> None:
        from noelle.app.services import hf_client
        from noelle.app.services.task_runner import runner

        if not hf_client.get_token():
            self.nav.set_account(None)
            return
        runner().submit(self.ctx.hf.whoami, on_result=lambda info: self.nav.set_account(info.get("name")),
                        on_error=lambda _m: self.nav.set_account(None))

    def _knowledge_changed(self) -> None:
        """Keep the Workspace chat's collection picker in step with the Knowledge page."""
        workspace = self.pages["workspace"]
        playground = getattr(workspace, "_playground", None)
        refresh = getattr(playground, "refresh_collections", None)
        if callable(refresh):
            refresh()
        knowledge_tab = getattr(workspace, "knowledge_tab", None)
        if hasattr(knowledge_tab, "refresh"):
            knowledge_tab.refresh()

    def _record_model_use(self, loaded: list[dict[str, Any]]) -> None:
        """Remember when each model was last loaded (Storage Advisor, recent models)."""
        for entry in loaded or []:
            model_id = entry.get("model_id") if isinstance(entry, dict) else None
            if model_id:
                self.ctx.registry.touch_model(model_id)

    def _on_runtime_state(self, state: str) -> None:
        self.telemetry.set_runtime_state(state)
        if state != "restarting":
            self._restart_countdown.stop()
            setter = getattr(self.telemetry, "set_restart_countdown", None)
            if callable(setter):
                setter(None)
        if state in ("ready", "warming", "starting"):
            self.crash_banner.hide()
            if not self.update_banner.isVisible():
                self._banner_host.hide()
        elif state == "unresponsive":
            self.crash_banner.set_text(tr("main.b_the_model_runtime_stopped_2", "<b>The model runtime stopped responding.</b> It may be stuck under heavy "
                                       "memory pressure. Noelle restarts it automatically if it does not recover; "
                                       "the app itself is unaffected."))
            self.crash_banner.show()
            self._banner_host.show()
        elif state == "reconnecting":
            self.crash_banner.set_text(tr("main.b_reconnecting_to_the_model", "<b>Reconnecting to the model runtime…</b> The connection was interrupted."))
            self.crash_banner.show()
            self._banner_host.show()

    def _on_worker_crashed(self, exit_code: int, diagnosis: str) -> None:
        log.error("runtime crash reported to the user (code %s): %s", exit_code, diagnosis)
        self.crash_banner.set_text(tr("main.b_the_model_runtime_stopped_3", "<b>The model runtime stopped unexpectedly.</b> {diagnosis} Your work in the app is safe — restart the runtime to continue.", diagnosis=diagnosis))
        self.crash_banner.show()
        self._banner_host.show()

    def _restart_runtime(self) -> None:
        log.info("restarting the model runtime from the UI")
        self._banner_host.hide()
        self.ctx.runtime.restart()

    def _show_worker_log(self) -> None:
        box = QMessageBox(self)
        box.setWindowTitle(tr("main.runtime_log", "Runtime log"))
        box.setText(tr("main.last_lines_written_by_the", "Last lines written by the model runtime:"))
        box.setDetailedText(self.ctx.runtime.stderr_tail() or tr("main.empty", "(empty)"))
        box.exec()

    def _update_download_indicator(self) -> None:
        jobs = [j for j in self.ctx.downloads.jobs.values() if j.active]
        if not jobs:
            self.nav.set_active_downloads(0)
            return
        total = sum(j.download_bytes for j in jobs)
        done = sum(j.downloaded_bytes for j in jobs)
        self.nav.set_active_downloads(len(jobs), (done / total) if total else None)

    def _on_download_finished(self, repo_id: str, ok: bool) -> None:
        self._update_download_indicator()
        self._refresh_model_selector()
        job = self.ctx.downloads.job(repo_id)
        name = job.display_name if job is not None else repo_id
        if ok:
            self.toast(tr("main.downloaded_name", "Downloaded {name}", name=name), "success")
        elif job is not None and job.status == "error":
            self.toast(tr("main.download_failed_value", "Download failed: {value}", value=job.error or name), "error")

    # --------------------------------------------------------------- close
    def closeEvent(self, event: QCloseEvent) -> None:  # noqa: N802
        active = self.ctx.downloads.active_repos()
        if active:
            answer = QMessageBox.question(
                self, tr("main.quit_noelle", "Quit Noelle?"),
                tr("main.len_download_s_are_in", "{len} download(s) are in progress. They will pause and can be resumed next time.", len=len(active)),
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No)
            if answer != QMessageBox.StandardButton.Yes:
                event.ignore()
                return
        training = self.ctx.training.active_runs() if self.ctx.training is not None else []
        if training:
            answer = QMessageBox.question(
                self, tr("main.stop_training_and_quit", "Stop training and quit?"),
                tr("main.len_training_run_s_are", "{len} training run(s) are active. They will be stopped after the current step and can be resumed from their last checkpoint.", len=len(training)),
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No)
            if answer != QMessageBox.StandardButton.Yes:
                event.ignore()
                return
        # The quit is confirmed: stop the stall watchdog before the (blocking) shutdown below,
        # or every quit would be reported as a UI stall.
        watchdog = getattr(self, "_ui_watchdog", None)
        if watchdog is not None:
            watchdog.stop()
        log.info("shutting down: %d active download(s), %d training run(s), server=%s, runtime=%s",
                 len(active), len(training), self.ctx.server.state, self.ctx.runtime.state)
        for page in self.pages.values():
            shutdown = getattr(page, "shutdown", None)
            if callable(shutdown):
                shutdown()
        self.ctx.downloads.shutdown()
        if self.ctx.training is not None:
            self.ctx.training.shutdown()
        self.ctx.server.stop()
        self.ctx.hardware.stop()
        self.ctx.runtime.stop()
        if getattr(self.ctx, "tasks", None) is not None:
            self.ctx.tasks.shutdown()
        log.info("shutdown complete")
        event.accept()
        if getattr(self, "_relaunch", False):
            from PySide6.QtCore import QProcess

            from noelle.runtime.client import worker_command

            command = worker_command()  # the frozen executable, or ``python -m noelle``
            QProcess.startDetached(command[0], command[1:])

