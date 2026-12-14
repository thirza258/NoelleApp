"""Global application toolbar: quick search, active model, notifications and settings."""

from __future__ import annotations

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import QComboBox, QCompleter, QFrame, QHBoxLayout, QWidget

from noelle.app.ui.widgets.common import SearchField, icon_button
from noelle.app.i18n import tr


class AppToolBar(QFrame):
    """Compact toolbar shared by every page."""

    page_search_requested = Signal(str)
    model_selected = Signal(str)
    settings_requested = Signal()
    notifications_requested = Signal()
    inspector_toggled = Signal(bool)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("TopBar")
        self.setFixedHeight(42)
        self._populating = False

        layout = QHBoxLayout(self)
        layout.setContentsMargins(12, 5, 10, 5)
        layout.setSpacing(8)

        self.search = SearchField(tr("app_bar.search_pages_and_commands", "Search pages and commands"))
        self.search.setMinimumWidth(220)
        self.search.setMaximumWidth(360)
        self.search.returnPressed.connect(self._emit_search)
        layout.addWidget(self.search, 1)

        self.model = QComboBox()
        self.model.setMinimumWidth(230)
        self.model.setMaximumWidth(340)
        self.model.setToolTip(tr("app_bar.active_model_selecting_one_opens", "Active model — selecting one opens it in the Workspace"))
        self.model.addItem(tr("app_bar.no_active_model", "No active model"), None)
        self.model.currentIndexChanged.connect(self._model_changed)
        layout.addWidget(self.model)

        layout.addStretch(1)

        self.inspector_btn = icon_button("columns", tr("app_bar.toggle_inspector", "Toggle inspector"), checkable=True)
        self.inspector_btn.toggled.connect(self.inspector_toggled)
        layout.addWidget(self.inspector_btn)

        self.notify_btn = icon_button("bell", tr("app_bar.notifications", "Notifications"))
        self.notify_btn.clicked.connect(self.notifications_requested)
        layout.addWidget(self.notify_btn)

        self.settings_btn = icon_button("sliders", tr("app_bar.settings", "Settings"))
        self.settings_btn.clicked.connect(self.settings_requested)
        layout.addWidget(self.settings_btn)

    # ----------------------------------------------------------------- API
    def set_search_suggestions(self, phrases: list[str]) -> None:
        completer = QCompleter(phrases, self)
        completer.setCaseSensitivity(Qt.CaseSensitivity.CaseInsensitive)
        completer.setFilterMode(Qt.MatchFlag.MatchContains)
        self.search.setCompleter(completer)

    def focus_search(self) -> None:
        self.search.setFocus(Qt.FocusReason.ShortcutFocusReason)
        self.search.selectAll()

    def set_models(self, repo_ids: list[str], active: str | None = None) -> None:
        self._populating = True
        try:
            self.model.clear()
            self.model.addItem(tr("app_bar.no_active_model", "No active model"), None)
            for repo_id in repo_ids:
                self.model.addItem(repo_id, repo_id)
            if active:
                index = self.model.findData(active)
                if index >= 0:
                    self.model.setCurrentIndex(index)
        finally:
            self._populating = False

    def set_active_model(self, repo_id: str | None) -> None:
        self._populating = True
        try:
            if not repo_id:
                self.model.setCurrentIndex(0)
                return
            index = self.model.findData(repo_id)
            if index < 0:
                self.model.insertItem(1, repo_id, repo_id)
                index = 1
            self.model.setCurrentIndex(index)
        finally:
            self._populating = False

    def set_inspector_visible(self, visible: bool) -> None:
        self.inspector_btn.blockSignals(True)
        self.inspector_btn.setChecked(visible)
        self.inspector_btn.blockSignals(False)

    def set_notification_count(self, count: int) -> None:
        self.notify_btn.setToolTip(tr("app_bar.notifications_count", "Notifications ({count})", count=count) if count else tr("app_bar.notifications", "Notifications"))

    # -------------------------------------------------------------- internal
    def _emit_search(self) -> None:
        text = self.search.text().strip()
        if text:
            self.page_search_requested.emit(text)

    def _model_changed(self, _index: int) -> None:
        if self._populating:
            return
        repo_id = self.model.currentData()
        if repo_id:
            self.model_selected.emit(str(repo_id))