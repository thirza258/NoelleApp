"""Left-side trending showcase on the discovery page (task T-202)."""

from __future__ import annotations

from typing import Any, Callable

from PySide6.QtCore import QSize, Qt, QTimer, QUrl, Signal
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import QFrame, QHBoxLayout, QLabel, QPushButton, QSizePolicy, QVBoxLayout, QWidget

from noelle.app import icons, theme
from noelle.app.ui.widgets.common import (
    ElidedLabel,
    FlowLayout,
    Pill,
    Spinner,
    Tag,
    button,
    clear_layout,
    divider,
    human_count,
    icon_button,
    label,
    time_ago,
)
from noelle.app.i18n import tr
from noelle.runtime import tasks
from noelle.runtime.preflight import Compatibility, format_params

HERO_WIDTH = 380
_LEVEL_TITLE = {"green": tr("hero_card.level_green", "Runs natively on your hardware"),
                "yellow": tr("hero_card.level_yellow", "Needs a 4-bit build"),
                "red": tr("hero_card.level_red", "Too heavy for your accelerator"),
                "unknown": tr("hero_card.level_unknown", "Size not published")}


class HeroCard(QFrame):
    model_selected = Signal(object)  # ModelSummary

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setProperty("hero", True)
        self.setFixedWidth(HERO_WIDTH - 20)
        self.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Expanding)
        self._models: list[Any] = []
        self._index = 0
        self._compat: Callable[[Any], Compatibility] | None = None
        self._blurbs: dict[str, str] = {}
        self.fetch_blurb: Callable[[str, Callable[[str], None]], None] | None = None

        root = QVBoxLayout(self)
        root.setContentsMargins(22, 20, 22, 20)
        root.setSpacing(12)

        top = QHBoxLayout()
        flame = QLabel()
        flame.setPixmap(icons.pixmap("flame", theme.WARNING, 15))
        top.addWidget(flame)
        self.eyebrow = label(tr("hero_card.trending", "TRENDING"), "eyebrow")
        top.addWidget(self.eyebrow)
        top.addStretch(1)
        self.prev_btn = icon_button("chevron-left", tr("hero_card.previous", "Previous"), size=26, icon_size=14)
        self.next_btn = icon_button("chevron-right", tr("hero_card.next", "Next"), size=26, icon_size=14)
        self.prev_btn.clicked.connect(lambda: self.show_index(self._index - 1))
        self.next_btn.clicked.connect(lambda: self.show_index(self._index + 1))
        top.addWidget(self.prev_btn)
        top.addWidget(self.next_btn)
        root.addLayout(top)

        ident = QHBoxLayout()
        ident.setSpacing(12)
        self.task = Tag("")
        ident.addWidget(self.task)
        names = QVBoxLayout()
        names.setSpacing(2)
        self.author = label("", "muted")
        self.updated = label("", "faint")
        names.addWidget(self.author)
        names.addWidget(self.updated)
        ident.addLayout(names, 1)
        root.addLayout(ident)

        self.title = label(tr("hero_card.loading_trending_models", "Loading trending models…"), "h1", wrap=True)
        self.title.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        root.addWidget(self.title)

        self.badges_host = QWidget()
        self.badges = FlowLayout(self.badges_host, spacing=6)
        root.addWidget(self.badges_host)

        self.blurb = label("", "muted", wrap=True)
        self.blurb.setMaximumHeight(150)
        root.addWidget(self.blurb)
        root.addStretch(1)

        self.more_label = label(tr("hero_card.also_trending", "ALSO TRENDING"), "eyebrow")
        self.more_label.hide()
        root.addWidget(self.more_label)
        self.more_host = QWidget()
        self.more_host.hide()
        self.more_layout = QVBoxLayout(self.more_host)
        self.more_layout.setContentsMargins(0, 0, 0, 0)
        self.more_layout.setSpacing(2)
        root.addWidget(self.more_host)

        root.addStretch(1)
        root.addWidget(divider())

        stats = QHBoxLayout()
        stats.setSpacing(18)
        self.downloads = self._stat("arrow-down")
        self.likes = self._stat("heart")
        self.trend = self._stat("activity")
        for widget in (self.downloads, self.likes, self.trend):
            stats.addWidget(widget)
        stats.addStretch(1)
        root.addLayout(stats)

        self.compat_box = QFrame()
        compat_layout = QVBoxLayout(self.compat_box)
        compat_layout.setContentsMargins(12, 10, 12, 10)
        compat_layout.setSpacing(3)
        self.compat_title = label("", "h3")
        self.compat_detail = label("", "muted", wrap=True)
        compat_layout.addWidget(self.compat_title)
        compat_layout.addWidget(self.compat_detail)
        root.addWidget(self.compat_box)

        self.notice = label("", "faint", wrap=True)
        root.addWidget(self.notice)

        actions = QHBoxLayout()
        self.try_btn = button(tr("hero_card.try_this_model", "Try This Model"), "play", "primary")
        self.try_btn.setMinimumHeight(38)
        self.try_btn.clicked.connect(self._emit_selected)
        actions.addWidget(self.try_btn, 1)
        self.hub_btn = icon_button("external", tr("hero_card.open_on_huggingface_co", "Open on huggingface.co"), size=38)
        self.hub_btn.clicked.connect(self._open_hub)
        actions.addWidget(self.hub_btn)
        root.addLayout(actions)

        dots_row = QHBoxLayout()
        dots_row.addStretch(1)
        self.dots = QLabel()
        dots_row.addWidget(self.dots)
        self.spinner = Spinner(16)
        dots_row.addWidget(self.spinner)
        dots_row.addStretch(1)
        root.addLayout(dots_row)

        self._rotate = QTimer(self)
        self._rotate.setInterval(9000)
        self._rotate.timeout.connect(lambda: self.show_index(self._index + 1))
        self.spinner.start()

    def _stat(self, icon_name: str) -> QWidget:
        host = QWidget()
        layout = QHBoxLayout(host)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(5)
        art = QLabel()
        art.setPixmap(icons.pixmap(icon_name, theme.TEXT_MUTED, 14))
        layout.addWidget(art)
        text = label("—", "muted")
        layout.addWidget(text)
        host.text = text  # type: ignore[attr-defined]
        return host

    # ----------------------------------------------------------------- API
    def set_loading(self, loading: bool) -> None:
        if loading:
            self.spinner.start()
        else:
            self.spinner.stop()

    def set_error(self, message: str) -> None:
        self.spinner.stop()
        self.title.setText(tr("hero_card.trending_is_unavailable", "Trending is unavailable"))
        self.notice.setText(message)
        self.try_btn.setEnabled(False)
        self.more_label.setVisible(False)
        self.more_host.setVisible(False)

    def set_models(self, models: list[Any], compat: Callable[[Any], Compatibility]) -> None:
        self._models = models
        self._compat = compat
        self.spinner.stop()
        self.try_btn.setEnabled(bool(models))
        if not models:
            self.title.setText(tr("hero_card.nothing_trending_here_yet", "Nothing trending here yet"))
            self.more_label.setVisible(False)
            self.more_host.setVisible(False)
            return
        self.show_index(0)
        if len(models) > 1:
            self._rotate.start()

    def refresh_compat(self) -> None:
        if self._models:
            self.show_index(self._index)

    def current(self) -> Any | None:
        return self._models[self._index] if self._models else None

    def show_index(self, index: int) -> None:
        if not self._models:
            return
        self._index = index % len(self._models)
        model = self._models[self._index]
        self.eyebrow.setText(tr("hero_card.trending_value", "TRENDING #{value}", value=self._index + 1))
        self.author.setText(model.namespace)
        self.updated.setText(tr("hero_card.updated_time_ago", "Updated {time_ago}", time_ago=time_ago(model.last_modified)) if model.last_modified else "")
        task = tasks.task_label(model.pipeline_tag)
        self.task.set_text(task or "")
        self.task.setToolTip(model.pipeline_tag or "")
        self.title.setText(model.name)
        self.badges.clear()
        if model.param_count:
            self.badges.addWidget(Pill(tr("hero_card.params", "{params} params", params=format_params(model.param_count)),
                                       "accent"))
        if model.context_length:
            self.badges.addWidget(Pill(tr("hero_card.value_k_context", "{value}K context", value=model.context_length // 1024), "info"))
        if model.license:
            self.badges.addWidget(Pill(str(model.license)[:24], "unknown"))
        if model.library_name:
            self.badges.addWidget(Pill(model.library_name, "unknown"))
        if model.gated:
            self.badges.addWidget(Pill(tr("hero_card.gated", "gated"), "yellow", tooltip=tr("hero_card.accept_the_license_on_the", "Accept the license on the Hub and add a token")))
        if model.custom_code:
            self.badges.addWidget(Pill(tr("hero_card.custom_code", "custom code"), "yellow", tooltip=tr("hero_card.runs_python_code_from_the", "Runs Python code from the repository")))
        self.downloads.text.setText(human_count(model.downloads))  # type: ignore[attr-defined]
        self.likes.text.setText(human_count(model.likes))  # type: ignore[attr-defined]
        self.trend.text.setText(tr("hero_card.trend", "{score} trend",  # type: ignore[attr-defined]
                                   score=int(model.trending_score or 0)))
        compat = self._compat(model) if self._compat else None
        if compat is not None:
            fg, bg = theme.LEVEL_COLORS.get(compat.level, theme.LEVEL_COLORS["unknown"])
            self.compat_box.setStyleSheet(f"QFrame {{ background: {bg}; border-radius: 9px; border: none; }}"
                                          f" QLabel {{ background: transparent; }}")
            self.compat_title.setText(tr("hero_card.span_style_color_fg_span", "<span style='color:{fg}'>●</span>  {get}", fg=fg, get=_LEVEL_TITLE.get(compat.level, compat.label)))
            self.compat_detail.setText(compat.detail)
        self.blurb.setText(self._blurbs.get(model.id, ""))
        if model.id not in self._blurbs and self.fetch_blurb is not None:
            self._blurbs[model.id] = ""
            self.fetch_blurb(model.id, lambda text, repo=model.id: self._set_blurb(repo, text))
        supported = model.family is not None
        self.notice.setText("" if supported else tr("hero_card.this_task_has_no_playground", "This task has no playground in Noelle yet."))
        self.dots.setText("  ".join("●" if i == self._index else "○" for i in range(len(self._models))))
        self.dots.setStyleSheet(f"color: {theme.TEXT_FAINT}; font-size: 9px;")
        self._render_more()

    def _render_more(self) -> None:
        clear_layout(self.more_layout)
        others = [(i, model) for i, model in enumerate(self._models) if i != self._index][:4]
        self.more_label.setVisible(bool(others))
        self.more_host.setVisible(bool(others))
        for index, model in others:
            self.more_layout.addWidget(self._more_row(index, model))

    def _more_row(self, index: int, model: Any) -> QWidget:
        row = QPushButton()
        row.setProperty("variant", "ghost")
        row.setStyleSheet("QPushButton { padding: 0; text-align: left; }")
        row.setCursor(Qt.CursorShape.PointingHandCursor)
        row.setFixedHeight(42)
        row.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        row.setToolTip(f"{model.namespace} · {tasks.task_label(model.pipeline_tag) or tr('hero_card.model', 'Model')}")
        row.clicked.connect(lambda _=False, i=index: self.show_index(i))
        layout = QHBoxLayout(row)
        layout.setContentsMargins(6, 3, 6, 3)
        layout.setSpacing(8)
        rank = label(f"{index + 1:02d}", "faint")
        rank.setFixedWidth(20)
        layout.addWidget(rank)
        text = QVBoxLayout()
        text.setSpacing(0)
        name = ElidedLabel(model.name, "h3")
        text.addWidget(name)
        text.addWidget(ElidedLabel(model.namespace, "faint"))
        layout.addLayout(text, 1)
        task = tasks.task_label(model.pipeline_tag)
        if task:
            layout.addWidget(Tag(task))
        for child in row.findChildren(QLabel):
            child.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        return row

    def _set_blurb(self, repo_id: str, text: str) -> None:
        self._blurbs[repo_id] = text
        current = self.current()
        if current is not None and current.id == repo_id:
            self.blurb.setText(text)

    def _emit_selected(self) -> None:
        model = self.current()
        if model is not None:
            self.model_selected.emit(model)

    def _open_hub(self) -> None:
        model = self.current()
        if model is not None:
            QDesktopServices.openUrl(QUrl(f"https://huggingface.co/{model.id}"))

    def sizeHint(self) -> QSize:  # noqa: N802
        return QSize(HERO_WIDTH - 20, 560)


def readme_blurb(markdown: str, limit: int = 260) -> str:
    """First prose paragraph of a model card (front matter, headings, tables, HTML and images skipped)."""
    import re

    text = markdown
    if text.startswith("---"):
        end = text.find("\n---", 3)
        text = text[end + 4:] if end != -1 else text
    for block in re.split(r"\n\s*\n", text):
        block = block.strip()
        if not block or block.startswith(("#", "|", "<", "!", "```", ">", "-", "*", "[!", "+")):
            continue
        if re.match(r"^\d+[.)]\s", block):  # numbered list / table of contents
            continue
        plain = re.sub(r"!\[[^\]]*\]\([^)]*\)", "", block)
        plain = re.sub(r"\[([^\]]+)\]\([^)]*\)", r"\1", plain)
        plain = re.sub(r"[*_`]{1,3}", "", plain)
        plain = re.sub(r"<[^>]+>", "", plain)
        plain = " ".join(plain.split())
        if len(plain) < 40:
            continue
        return plain if len(plain) <= limit else plain[: limit - 1].rsplit(" ", 1)[0] + "…"
    return ""
