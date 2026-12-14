"""Grouped, collapsible application navigation sidebar."""

from __future__ import annotations

from typing import Any

from PySide6.QtCore import QSize, Qt, Signal
from PySide6.QtWidgets import (
    QButtonGroup,
    QFrame,
    QHBoxLayout,
    QLabel,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)
from noelle.app.i18n import tr

from noelle.app import icons, theme
from noelle.app.ui.widgets.common import button, divider, icon_button, label

# Page titles are translated when this module is imported (after the language is set at start-up).
PAGES = [
    ("discover", tr("nav.discover", "Discover"), "compass"),
    ("mission", tr("nav.mission", "Mission"), "sparkles"),
    ("workspace", tr("nav.workspace", "Workspace"), "cpu"),
    ("knowledge", tr("nav.knowledge", "Knowledge"), "book"),
    ("evaluate", tr("nav.evaluate", "Evaluate"), "activity"),
    ("labs", tr("nav.labs", "Labs"), "gauge"),
    ("training", tr("nav.training", "Training"), "wand"),
    ("workflow", tr("nav.workflow", "Workflow"), "layers"),
    ("compare", tr("nav.compare", "Compare"), "columns"),
    ("storage", tr("nav.storage", "Storage"), "database"),
    ("server", tr("nav.api", "API"), "server"),
]

PAGE_INFO = {key: (text, icon_name) for key, text, icon_name in PAGES}

# Information architecture from the enterprise shell specification.
NAV_GROUPS: tuple[tuple[str, tuple[str, ...]], ...] = (
    (tr("navigation_bar.group_workspace", "WORKSPACE"), ("mission", "workspace")),
    (tr("navigation_bar.group_models", "MODELS"), ("discover", "compare")),
    (tr("labs.engineering_labs", "ENGINEERING LABS"), ("evaluate", "labs", "training", "workflow")),
    (tr("navigation_bar.group_knowledge", "KNOWLEDGE"), ("knowledge",)),
    (tr("server.developer_tools", "DEVELOPER TOOLS"), ("server",)),
    (tr("navigation_bar.group_system", "SYSTEM"), ("storage",)),
)

EXPANDED_WIDTH = 220
COLLAPSED_WIDTH = 52


class NavigationBar(QFrame):
    page_requested = Signal(str)
    settings_requested = Signal()
    downloads_requested = Signal()

    def __init__(self, settings: Any | None = None, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("Sidebar")
        self._settings = settings
        self._collapsed = bool(settings.get("ui.nav_collapsed", False)) if settings is not None else False
        self._group_labels: list[QLabel] = []
        self._texts: dict[str, str] = {}
        self._downloads_label = ""

        root = QVBoxLayout(self)
        root.setContentsMargins(8, 10, 8, 8)
        root.setSpacing(6)
        root.setAlignment(Qt.AlignmentFlag.AlignTop)

        brand = QHBoxLayout()
        brand.setSpacing(8)
        self.logo = QLabel()
        self.logo.setPixmap(icons.app_icon().pixmap(QSize(22, 22)))
        brand.addWidget(self.logo)
        names = QVBoxLayout()
        names.setSpacing(0)
        self.brand = label(tr("nav.noelle", "Noelle"), "h3")
        self.brand.setStyleSheet("font-weight: 700;")
        self.studio = label(tr("nav.ai_studio", "AI Studio"), "faint")
        names.addWidget(self.brand)
        names.addWidget(self.studio)
        brand.addLayout(names, 1)
        self.collapse_btn = icon_button("chevron-left", tr("nav.collapse_navigation", "Collapse navigation"), size=24, icon_size=14)
        self.collapse_btn.clicked.connect(self.toggle_collapsed)
        brand.addWidget(self.collapse_btn)
        root.addLayout(brand)
        root.addWidget(divider())

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        body = QWidget()
        body_layout = QVBoxLayout(body)
        body_layout.setContentsMargins(0, 2, 0, 0)
        body_layout.setSpacing(2)
        self._group = QButtonGroup(self)
        self._group.setExclusive(True)
        self._buttons: dict[str, Any] = {}
        for group_name, keys in NAV_GROUPS:
            group_label = label(group_name, "eyebrow")
            group_label.setContentsMargins(4, 8, 0, 2)
            body_layout.addWidget(group_label)
            self._group_labels.append(group_label)
            for key in keys:
                text, icon_name = PAGE_INFO[key]
                btn = button(text, icon_name, "nav", checkable=True)
                btn.setIcon(icons.icon(icon_name, theme.TEXT_MUTED, 16, active_color=theme.ACCENT))
                btn.clicked.connect(lambda _=False, k=key: self.page_requested.emit(k))
                self._group.addButton(btn)
                self._buttons[key] = btn
                self._texts[key] = text
                body_layout.addWidget(btn)
        body_layout.addStretch(1)
        scroll.setWidget(body)
        root.addWidget(scroll, 1)

        self.downloads_btn = button("", "download", "ghost", tooltip=tr("nav.downloads", "Downloads"))
        self.downloads_btn.clicked.connect(self.downloads_requested)
        self.downloads_btn.hide()
        root.addWidget(self.downloads_btn)

        bottom = QHBoxLayout()
        bottom.setSpacing(4)
        self.account = label("", "faint")
        bottom.addWidget(self.account, 1)
        self.settings_btn = icon_button("sliders", tr("nav.settings", "Settings"))
        self.settings_btn.clicked.connect(self.settings_requested)
        bottom.addWidget(self.settings_btn)
        root.addLayout(bottom)

        self._apply_collapsed()

    # ----------------------------------------------------------------- API
    @property
    def collapsed(self) -> bool:
        return self._collapsed

    def toggle_collapsed(self) -> None:
        self.set_collapsed(not self._collapsed)

    def set_collapsed(self, collapsed: bool) -> None:
        self._collapsed = bool(collapsed)
        self._apply_collapsed()
        if self._settings is not None:
            self._settings.set("ui.nav_collapsed", self._collapsed)

    def set_current(self, key: str) -> None:
        btn = self._buttons.get(key)
        if btn is not None:
            btn.setChecked(True)

    def set_active_downloads(self, count: int, fraction: float | None = None) -> None:
        if count <= 0:
            self._downloads_label = ""
            self.downloads_btn.hide()
            return
        if fraction is not None:
            self._downloads_label = tr("navigation_bar.downloading_count_percent", "{count} downloading · {percent:.0f}%",
                                       count=count, percent=fraction * 100)
        else:
            self._downloads_label = tr("navigation_bar.downloading_count", "{count} downloading", count=count)
        self.downloads_btn.setToolTip(self._downloads_label)
        self.downloads_btn.setText("" if self._collapsed else self._downloads_label)
        self.downloads_btn.show()

    def set_account(self, name: str | None) -> None:
        if name:
            self.account.setText(tr("nav.signed_in_as_name", "Signed in as {name}", name=name))
            self.account.setStyleSheet(f"color: {theme.TEXT_MUTED};")
        else:
            self.account.setText("")

    # -------------------------------------------------------------- internal
    def _apply_collapsed(self) -> None:
        self.setFixedWidth(COLLAPSED_WIDTH if self._collapsed else EXPANDED_WIDTH)
        for group_label in self._group_labels:
            group_label.setVisible(not self._collapsed)
        for key, btn in self._buttons.items():
            btn.setText("" if self._collapsed else self._texts[key])
            btn.setToolTip(self._texts[key])
            btn.setStyleSheet("QPushButton { padding-left: 0; padding-right: 0; }" if self._collapsed else "")
        self.logo.setVisible(not self._collapsed)
        self.brand.setVisible(not self._collapsed)
        self.studio.setVisible(not self._collapsed)
        self.account.setVisible(not self._collapsed)
        self.collapse_btn.setIcon(icons.icon("chevron-right" if self._collapsed else "chevron-left",
                                             theme.TEXT_MUTED, 14))
        self.collapse_btn.setToolTip(tr("nav.expand_navigation", "Expand navigation") if self._collapsed else tr("nav.collapse_navigation", "Collapse navigation"))
        if self.downloads_btn.isVisible():
            self.downloads_btn.setText("" if self._collapsed else self._downloads_label)

    def sizeHint(self) -> QSize:  # noqa: N802
        return QSize(EXPANDED_WIDTH, 600)