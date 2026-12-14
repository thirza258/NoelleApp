"""Design tokens and the application style sheet.

Two palettes: **light** (white) and **dark** (neutral grey). ``ui.theme`` in the
settings picks one, or ``"system"`` to follow the operating system's appearance.
The palette is chosen once at start-up, before any widget exists, because icons
and a few inline styles are rendered with the colours of the active palette.
"""

from __future__ import annotations

import sys
from typing import Any

from PySide6.QtGui import QColor, QFont, QPalette
from PySide6.QtWidgets import QApplication, QWidget

THEMES = {"system": "Match system", "light": "Light", "dark": "Dark"}


def theme_name(key: str) -> str:
    """The translated display name of a theme key from :data:`THEMES`."""
    from noelle.app.i18n import tr

    names = {"system": tr("theme.match_system", "Match system"), "light": tr("theme.light", "Light"),
             "dark": tr("theme.dark", "Dark")}
    return names.get(key, THEMES.get(key, key))

LIGHT: dict[str, str] = {
    "BG": "#F3F5F8", "BG_ELEV": "#E9EDF2", "SURFACE": "#FFFFFF", "SURFACE_2": "#F7F8FA", "SURFACE_3": "#EDF1F5",
    "SURFACE_4": "#E2E8F0", "BORDER": "#D5DCE5", "BORDER_STRONG": "#BCC7D4",
    "TEXT": "#202B3C", "TEXT_2": "#526174", "TEXT_MUTED": "#788597", "TEXT_FAINT": "#96A1B1",
    "ACCENT": "#245EA8", "ACCENT_HOVER": "#1B4C8A", "ACCENT_PRESSED": "#143B6B",
    "ACCENT_SOFT": "rgba(36, 94, 168, 0.10)", "ON_ACCENT": "#FFFFFF",
    "SUCCESS": "#23845B", "SUCCESS_SOFT": "rgba(35, 132, 91, 0.10)", "SUCCESS_BORDER": "rgba(35, 132, 91, 0.32)",
    "WARNING": "#B7791F", "WARNING_SOFT": "rgba(183, 121, 31, 0.12)", "WARNING_BORDER": "rgba(183, 121, 31, 0.32)",
    "DANGER": "#C23B3B", "DANGER_SOFT": "rgba(194, 59, 59, 0.10)", "DANGER_BORDER": "rgba(194, 59, 59, 0.32)",
    "INFO": "#3276B1", "INFO_SOFT": "rgba(50, 118, 177, 0.10)", "INFO_BORDER": "rgba(50, 118, 177, 0.32)",
    "UNKNOWN_SOFT": "rgba(120, 133, 151, 0.10)", "DANGER_TEXT": "#A32F2F",
    "CARD_HOVER": "#EEF2F7", "PRESSED": "#DDE4EC", "SCROLL_HOVER": "#B9C4D2", "SLIDER_HANDLE": "#FFFFFF",
    "PRIMARY_DISABLED_BG": "#CFDCEB", "PRIMARY_DISABLED_TEXT": "#7B8EA5",
    "CODE_BG": "#F5F7FA", "CODE_TEXT": "#24303F",
    "HERO_START": "#F1F5FA", "HERO_MID": "#F8FAFC", "HERO_END": "#FFFFFF", "HERO_BORDER": "#D9E2EC",
    "SYNTAX_KEYWORD": "#6F42C1", "SYNTAX_NUMBER": "#B35900", "SYNTAX_STRING": "#1F7A4D", "SYNTAX_COMMENT": "#7A8796",
    "SYNTAX_FUNCTION": "#245EA8",
}

DARK: dict[str, str] = {
    "BG": "#171C24", "BG_ELEV": "#1A222D", "SURFACE": "#1D2430", "SURFACE_2": "#242D3A", "SURFACE_3": "#2C3646",
    "SURFACE_4": "#38465A", "BORDER": "#354153", "BORDER_STRONG": "#45536A",
    "TEXT": "#E7ECF3", "TEXT_2": "#B2BDCC", "TEXT_MUTED": "#8290A3", "TEXT_FAINT": "#66758A",
    "ACCENT": "#6EA6E8", "ACCENT_HOVER": "#8ABAF0", "ACCENT_PRESSED": "#5B8FCC",
    "ACCENT_SOFT": "rgba(110, 166, 232, 0.16)", "ON_ACCENT": "#0E141D",
    "SUCCESS": "#43B581", "SUCCESS_SOFT": "rgba(67, 181, 129, 0.14)", "SUCCESS_BORDER": "rgba(67, 181, 129, 0.34)",
    "WARNING": "#E5B45C", "WARNING_SOFT": "rgba(229, 180, 92, 0.14)", "WARNING_BORDER": "rgba(229, 180, 92, 0.34)",
    "DANGER": "#E36A6A", "DANGER_SOFT": "rgba(227, 106, 106, 0.14)", "DANGER_BORDER": "rgba(227, 106, 106, 0.34)",
    "INFO": "#66A8E5", "INFO_SOFT": "rgba(102, 168, 229, 0.14)", "INFO_BORDER": "rgba(102, 168, 229, 0.34)",
    "UNKNOWN_SOFT": "rgba(130, 144, 163, 0.14)", "DANGER_TEXT": "#F09292",
    "CARD_HOVER": "#2A3545", "PRESSED": "#344256", "SCROLL_HOVER": "#5A6A80", "SLIDER_HANDLE": "#E7ECF3",
    "PRIMARY_DISABLED_BG": "#2A3A4F", "PRIMARY_DISABLED_TEXT": "#7F92A8",
    "CODE_BG": "#151A22", "CODE_TEXT": "#D7DEE8",
    "HERO_START": "#202A38", "HERO_MID": "#1B2330", "HERO_END": "#1D2430", "HERO_BORDER": "#2F3D50",
    "SYNTAX_KEYWORD": "#C792EA", "SYNTAX_NUMBER": "#F0A36B", "SYNTAX_STRING": "#8FD3A8", "SYNTAX_COMMENT": "#6F7F94",
    "SYNTAX_FUNCTION": "#82B4F0",
}

PALETTES = {"light": LIGHT, "dark": DARK}

# ---------------------------------------------------------------- tokens (replaced by use())
NAME = "dark"
IS_DARK = True
BG = BG_ELEV = SURFACE = SURFACE_2 = SURFACE_3 = SURFACE_4 = BORDER = BORDER_STRONG = ""
TEXT = TEXT_2 = TEXT_MUTED = TEXT_FAINT = ""
ACCENT = ACCENT_HOVER = ACCENT_PRESSED = ACCENT_SOFT = ON_ACCENT = ""
SUCCESS = SUCCESS_SOFT = SUCCESS_BORDER = WARNING = WARNING_SOFT = WARNING_BORDER = ""
DANGER = DANGER_SOFT = DANGER_BORDER = INFO = INFO_SOFT = INFO_BORDER = UNKNOWN_SOFT = DANGER_TEXT = ""
CARD_HOVER = PRESSED = SCROLL_HOVER = SLIDER_HANDLE = PRIMARY_DISABLED_BG = PRIMARY_DISABLED_TEXT = ""
CODE_BG = CODE_TEXT = HERO_START = HERO_MID = HERO_END = HERO_BORDER = ""
SYNTAX_KEYWORD = SYNTAX_NUMBER = SYNTAX_STRING = SYNTAX_COMMENT = SYNTAX_FUNCTION = ""
LEVEL_COLORS: dict[str, tuple[str, str]] = {}

# ---------------------------------------------------------------- typography
SANS = '"Inter", "Segoe UI", "Noto Sans", Arial, sans-serif'
MONO = '"JetBrains Mono", "Cascadia Code", Consolas, "SF Mono", Menlo, monospace'

# Base sizes are scaled by ``ui.scale`` (85 %–130 %) at start-up; see ``configure``.
BASE_FONT_BODY = 12
BASE_FONT_SECONDARY = 11
BASE_FONT_METADATA = 10
BASE_FONT_TITLE = 20
BASE_FONT_PAGE_TITLE = 18
BASE_FONT_SECTION = 14
BASE_FONT_METRIC = 18

FONT_BODY = BASE_FONT_BODY
FONT_SECONDARY = BASE_FONT_SECONDARY
FONT_METADATA = BASE_FONT_METADATA
FONT_TITLE = BASE_FONT_TITLE
FONT_PAGE_TITLE = BASE_FONT_PAGE_TITLE
FONT_SECTION = BASE_FONT_SECTION
FONT_METRIC = BASE_FONT_METRIC

# ---------------------------------------------------------------- metrics
BASE_SPACING_XS = 3
BASE_SPACING_SM = 6
BASE_SPACING_MD = 10
BASE_SPACING_LG = 14
BASE_RADIUS = 5
BASE_RADIUS_SM = 3

SPACING_XS = BASE_SPACING_XS
SPACING_SM = BASE_SPACING_SM
SPACING_MD = BASE_SPACING_MD
SPACING_LG = BASE_SPACING_LG
RADIUS = BASE_RADIUS
RADIUS_SM = BASE_RADIUS_SM
CONTROL_HEIGHT = 24
TABLE_ROW_HEIGHT = 22

UI_SCALE = 1.0
DENSITY = "compact"
PAD_Y = 3
PAD_X = 9
TABLE_PAD_Y = 4
DENSITIES = ("compact", "comfortable")
SCALES = (0.85, 1.0, 1.15, 1.30)


def _s(value: float, minimum: int = 1) -> int:
    return max(minimum, round(value * UI_SCALE))


def configure(scale: float = 1.0, density: str = "compact") -> None:
    """Apply the user's interface scale and density to every derived metric."""
    global UI_SCALE, DENSITY, PAD_Y, PAD_X, TABLE_PAD_Y
    global FONT_BODY, FONT_SECONDARY, FONT_METADATA, FONT_TITLE, FONT_PAGE_TITLE, FONT_SECTION, FONT_METRIC
    global SPACING_XS, SPACING_SM, SPACING_MD, SPACING_LG, RADIUS, RADIUS_SM, CONTROL_HEIGHT, TABLE_ROW_HEIGHT

    UI_SCALE = min(1.40, max(0.85, float(scale or 1.0)))
    DENSITY = density if density in DENSITIES else "compact"
    comfortable = DENSITY == "comfortable"

    FONT_BODY = _s(BASE_FONT_BODY, 10)
    FONT_SECONDARY = _s(BASE_FONT_SECONDARY, 9)
    FONT_METADATA = _s(BASE_FONT_METADATA, 8)
    FONT_TITLE = _s(BASE_FONT_TITLE, 15)
    FONT_PAGE_TITLE = _s(BASE_FONT_PAGE_TITLE, 14)
    FONT_SECTION = _s(BASE_FONT_SECTION, 12)
    FONT_METRIC = _s(BASE_FONT_METRIC, 14)

    SPACING_XS = _s(BASE_SPACING_XS)
    SPACING_SM = _s(BASE_SPACING_SM)
    SPACING_MD = _s(BASE_SPACING_MD)
    SPACING_LG = _s(BASE_SPACING_LG)
    RADIUS = _s(BASE_RADIUS)
    RADIUS_SM = _s(BASE_RADIUS_SM)
    CONTROL_HEIGHT = _s(22 if comfortable else 20)
    TABLE_ROW_HEIGHT = _s(26 if comfortable else 22)
    PAD_Y = _s(5 if comfortable else 3)
    PAD_X = _s(12 if comfortable else 9)
    TABLE_PAD_Y = _s(6 if comfortable else 4)

# Distinct, readable chart hues (also used by the Labs charts).
AVATAR_COLORS = ["#245EA8", "#2E7FA3", "#23845B", "#B7791F", "#8A5CA8", "#A3563B", "#3A8A6E", "#6B7FA3"]


def use(name: str) -> str:
    """Make ``name`` ("light" or "dark") the active palette. Returns the name actually used."""
    name = name if name in PALETTES else "dark"
    tokens: dict[str, Any] = dict(PALETTES[name])
    tokens["NAME"] = name
    tokens["IS_DARK"] = name == "dark"
    tokens["LEVEL_COLORS"] = {
        "green": (tokens["SUCCESS"], tokens["SUCCESS_SOFT"]),
        "yellow": (tokens["WARNING"], tokens["WARNING_SOFT"]),
        "red": (tokens["DANGER"], tokens["DANGER_SOFT"]),
        "unknown": (tokens["TEXT_MUTED"], tokens["UNKNOWN_SOFT"]),
        "info": (tokens["INFO"], tokens["INFO_SOFT"]),
        "accent": (tokens["ACCENT"], tokens["ACCENT_SOFT"]),
    }
    globals().update(tokens)
    clear = getattr(sys.modules.get("noelle.app.icons"), "clear_cache", None)
    if callable(clear):  # icons are cached per colour; drop renders made with a previous palette
        clear()
    return name


def resolve(preference: str | None, app: QApplication | None = None) -> str:
    """Map a ``ui.theme`` setting to "light" or "dark" ("system" asks the OS, light when it cannot tell)."""
    choice = (preference or "system").lower()
    if choice in PALETTES:
        return choice
    try:
        from PySide6.QtCore import Qt
        from PySide6.QtGui import QGuiApplication

        hints = (app or QGuiApplication.instance()).styleHints()  # type: ignore[union-attr]
        if hints.colorScheme() == Qt.ColorScheme.Dark:
            return "dark"
    except Exception:
        pass
    return "light"


use("dark")


def stylesheet() -> str:
    return f"""
* {{ outline: none; }}
QWidget {{ background: transparent; color: {TEXT}; font-family: {SANS}; font-size: {FONT_BODY}px; }}
QMainWindow, QDialog, #AppRoot {{ background: {BG}; }}
QToolTip {{ background: {SURFACE_3}; color: {TEXT}; border: 1px solid {BORDER_STRONG}; padding: 5px 8px;
            border-radius: 4px; }}

/* ---- text roles ---- */
QLabel[role="h1"] {{ font-size: {FONT_TITLE}px; font-weight: 650; color: {TEXT}; }}
QLabel[role="h2"] {{ font-size: {FONT_PAGE_TITLE}px; font-weight: 650; color: {TEXT}; }}
QLabel[role="h3"] {{ font-size: {FONT_SECTION}px; font-weight: 600; color: {TEXT}; }}
QLabel[role="eyebrow"] {{ font-size: {FONT_METADATA}px; font-weight: 650; color: {TEXT_MUTED};
    letter-spacing: 0.8px; }}
QLabel[role="muted"] {{ color: {TEXT_MUTED}; font-size: {FONT_SECONDARY}px; }}
QLabel[role="faint"] {{ color: {TEXT_FAINT}; font-size: {FONT_METADATA}px; }}
QLabel[role="mono"] {{ font-family: {MONO}; font-size: {FONT_SECONDARY}px; color: {TEXT_2}; }}
QLabel[role="metric"] {{ font-size: {FONT_METRIC}px; font-weight: 650; }}
QLabel[role="error"] {{ color: {DANGER}; }}
QLabel[role="link"] {{ color: {ACCENT}; }}

/* ---- surfaces ---- */
#TopBar {{ background: {BG_ELEV}; border-bottom: 1px solid {BORDER}; }}
#StatusBar {{ background: {BG_ELEV}; border-top: 1px solid {BORDER}; }}
#Sidebar {{ background: {BG_ELEV}; border-right: 1px solid {BORDER}; }}
#Inspector {{ background: {BG_ELEV}; border-left: 1px solid {BORDER}; }}
QFrame[card="true"] {{ background: {SURFACE_2}; border: 1px solid {BORDER}; border-radius: {RADIUS}px; }}
QFrame[card="true"][hover="true"] {{ border-color: {BORDER_STRONG}; background: {CARD_HOVER}; }}
QFrame[panel="true"] {{ background: {SURFACE}; border: 1px solid {BORDER}; border-radius: {RADIUS}px; }}
QFrame[hero="true"] {{ background: {HERO_START}; border: 1px solid {HERO_BORDER}; border-radius: 10px; }}
QFrame[divider="true"] {{ background: {BORDER}; max-height: 1px; min-height: 1px; border: none; }}
QFrame[banner="warning"] {{ background: {WARNING_SOFT}; border: 1px solid {WARNING_BORDER}; border-radius: 4px; }}
QFrame[banner="danger"] {{ background: {DANGER_SOFT}; border: 1px solid {DANGER_BORDER}; border-radius: 4px; }}
QFrame[banner="info"] {{ background: {INFO_SOFT}; border: 1px solid {INFO_BORDER}; border-radius: 4px; }}
QFrame[banner="success"] {{ background: {SUCCESS_SOFT}; border: 1px solid {SUCCESS_BORDER}; border-radius: 4px; }}

/* ---- buttons ---- */
QPushButton, QToolButton {{ background: {SURFACE_3}; color: {TEXT}; border: 1px solid {BORDER_STRONG};
    border-radius: {RADIUS_SM}px; padding: {PAD_Y}px {PAD_X}px; font-weight: 500; }}
QPushButton:hover, QToolButton:hover {{ background: {SURFACE_4}; }}
QPushButton:pressed, QToolButton:pressed {{ background: {PRESSED}; }}
QPushButton:focus, QToolButton:focus {{ border-color: {ACCENT}; }}
QPushButton:disabled, QToolButton:disabled {{ color: {TEXT_FAINT}; background: {SURFACE_2}; border-color: {BORDER}; }}
QPushButton[variant="primary"] {{ background: {ACCENT}; border-color: {ACCENT}; color: {ON_ACCENT}; font-weight: 600; }}
QPushButton[variant="primary"]:hover {{ background: {ACCENT_HOVER}; border-color: {ACCENT_HOVER}; }}
QPushButton[variant="primary"]:pressed {{ background: {ACCENT_PRESSED}; }}
QPushButton[variant="primary"]:disabled {{ background: {PRIMARY_DISABLED_BG}; border-color: {PRIMARY_DISABLED_BG};
    color: {PRIMARY_DISABLED_TEXT}; }}
QPushButton[variant="danger"] {{ background: {DANGER_SOFT}; border-color: {DANGER_BORDER}; color: {DANGER_TEXT}; }}
QPushButton[variant="danger"]:hover {{ border-color: {DANGER}; }}
QPushButton[variant="ghost"], QToolButton[variant="ghost"] {{ background: transparent; border-color: transparent;
    color: {TEXT_2}; }}
QPushButton[variant="ghost"]:hover, QToolButton[variant="ghost"]:hover {{ background: {SURFACE_3}; color: {TEXT}; }}
QPushButton[variant="ghost"]:checked, QToolButton[variant="ghost"]:checked {{ background: {ACCENT_SOFT};
    color: {TEXT}; }}
QPushButton[variant="ghost"]:disabled, QToolButton[variant="ghost"]:disabled {{ background: transparent;
    border-color: transparent; color: {TEXT_FAINT}; }}
QPushButton[variant="nav"] {{ background: transparent; border: none; border-radius: {RADIUS_SM}px;
    padding: {PAD_Y}px {PAD_X}px; color: {TEXT_MUTED}; font-weight: 500; text-align: left; }}
QPushButton[variant="nav"]:hover {{ background: {SURFACE_2}; color: {TEXT}; }}
QPushButton[variant="nav"]:checked {{ background: {ACCENT_SOFT}; color: {ACCENT}; }}
QPushButton[variant="segment"] {{ background: transparent; border: 1px solid transparent; border-radius: {RADIUS_SM}px;
    padding: {PAD_Y}px {PAD_X}px; color: {TEXT_MUTED}; }}
QPushButton[variant="segment"]:checked {{ background: {SURFACE_4}; color: {TEXT}; border-color: {BORDER_STRONG}; }}
QPushButton[variant="chip"] {{ background: {SURFACE_2}; border: 1px solid {BORDER}; border-radius: {RADIUS}px;
    padding: {PAD_Y}px {PAD_X}px; color: {TEXT_2}; }}
QPushButton[variant="chip"]:checked {{ background: {ACCENT_SOFT}; border-color: {ACCENT}; color: {TEXT}; }}
QPushButton[variant="link"] {{ background: transparent; border: none; padding: 0; color: {ACCENT}; text-align: left; }}
QPushButton[variant="link"]:hover {{ color: {ACCENT_HOVER}; text-decoration: underline; }}

/* ---- inputs ---- */
QLineEdit, QPlainTextEdit, QTextEdit, QSpinBox, QDoubleSpinBox, QComboBox {{
    background: {SURFACE_3}; border: 1px solid {BORDER_STRONG}; border-radius: {RADIUS_SM}px;
    padding: {PAD_Y}px 8px;
    selection-background-color: {ACCENT}; selection-color: {ON_ACCENT}; }}
QLineEdit:focus, QPlainTextEdit:focus, QTextEdit:focus, QSpinBox:focus, QDoubleSpinBox:focus, QComboBox:focus {{
    border-color: {ACCENT}; }}
QLineEdit:disabled, QComboBox:disabled, QSpinBox:disabled {{ color: {TEXT_FAINT}; }}
QLineEdit[search="true"] {{ padding-left: 28px; padding-top: 5px; padding-bottom: 5px; border-radius: 6px;
    background: {SURFACE_2}; }}
QPlainTextEdit[code="true"], QTextEdit[code="true"] {{ font-family: {MONO}; font-size: 12px; background: {CODE_BG};
    color: {CODE_TEXT}; }}
QComboBox::drop-down {{ border: none; width: 22px; }}
QComboBox QAbstractItemView {{ background: {SURFACE_2}; border: 1px solid {BORDER_STRONG}; selection-background-color:
    {ACCENT_SOFT}; selection-color: {TEXT}; padding: 4px; }}
QSpinBox::up-button, QSpinBox::down-button, QDoubleSpinBox::up-button, QDoubleSpinBox::down-button {{ width: 16px;
    border: none; }}
QCheckBox {{ spacing: 8px; color: {TEXT_2}; }}
QCheckBox::indicator {{ width: 16px; height: 16px; border-radius: 4px; border: 1px solid {BORDER_STRONG};
    background: {SURFACE_3}; }}
QCheckBox::indicator:checked {{ background: {ACCENT}; border-color: {ACCENT}; }}
QRadioButton {{ spacing: 8px; color: {TEXT_2}; }}

QSlider::groove:horizontal {{ height: 4px; background: {SURFACE_4}; border-radius: 2px; }}
QSlider::sub-page:horizontal {{ background: {ACCENT}; border-radius: 2px; }}
QSlider::handle:horizontal {{ background: {SLIDER_HANDLE}; border: 1px solid {BORDER_STRONG}; width: 14px; height: 14px;
    margin: -6px 0; border-radius: 8px; }}
QSlider::handle:horizontal:hover {{ border-color: {ACCENT}; }}

QProgressBar {{ background: {SURFACE_4}; border: none; border-radius: 3px; height: 6px; text-align: center;
    color: transparent; max-height: 6px; }}
QProgressBar::chunk {{ background: {ACCENT}; border-radius: 3px; }}
QProgressBar[level="green"]::chunk {{ background: {SUCCESS}; }}
QProgressBar[level="yellow"]::chunk {{ background: {WARNING}; }}
QProgressBar[level="red"]::chunk {{ background: {DANGER}; }}

/* ---- tabs ---- */
QTabWidget::pane {{ border: none; }}
QTabBar {{ qproperty-drawBase: 0; }}
QTabBar::tab {{ background: transparent; color: {TEXT_MUTED}; padding: {PAD_Y + 3}px {PAD_X + 2}px;
    margin-right: 2px; border-bottom: 2px solid transparent; font-weight: 500; }}
QTabBar::tab:hover {{ color: {TEXT}; }}
QTabBar::tab:selected {{ color: {TEXT}; border-bottom-color: {ACCENT}; }}

/* ---- lists & tables ---- */
QListWidget, QTreeWidget, QTableWidget, QTableView, QTreeView {{ background: {SURFACE}; border: 1px solid {BORDER};
    border-radius: {RADIUS_SM}px; alternate-background-color: {SURFACE_2}; gridline-color: {BORDER};
    selection-background-color: {ACCENT_SOFT}; selection-color: {TEXT}; }}
QTableView::item:selected, QTreeView::item:selected, QListView::item:selected {{ background: {ACCENT_SOFT};
    color: {TEXT}; }}
QListWidget::item, QTreeWidget::item {{ padding: {TABLE_PAD_Y}px 6px; border-radius: {RADIUS_SM}px; }}
QListWidget#SettingsNav {{ background: {BG_ELEV}; border: none; border-right: 1px solid {BORDER}; border-radius: 0;
    padding: 8px; }}
QListWidget#SettingsNav::item {{ padding: 7px 10px; border-radius: {RADIUS_SM}px; color: {TEXT_2}; }}
QListWidget#SettingsNav::item:hover {{ background: {SURFACE_3}; }}
QListWidget#SettingsNav::item:selected {{ background: {ACCENT_SOFT}; color: {ACCENT}; }}
QListWidget::item:selected, QTreeWidget::item:selected, QTableWidget::item:selected {{ background: {ACCENT_SOFT};
    color: {TEXT}; }}
QTableView {{ font-size: {FONT_SECONDARY}px; }}
QHeaderView::section {{ background: {SURFACE_2}; color: {TEXT_MUTED}; border: none; border-bottom: 1px solid {BORDER};
    padding: {TABLE_PAD_Y}px 8px; font-weight: 650; font-size: {FONT_METADATA}px; }}
QTableCornerButton::section {{ background: {SURFACE_2}; border: none; }}

/* ---- scrollbars ---- */
QScrollArea {{ border: none; background: transparent; }}
QScrollArea > QWidget > QWidget {{ background: transparent; }}
QScrollBar:vertical {{ background: transparent; width: 9px; margin: 2px; }}
QScrollBar::handle:vertical {{ background: {SURFACE_4}; border-radius: 2px; min-height: 28px; }}
QScrollBar::handle:vertical:hover {{ background: {SCROLL_HOVER}; }}
QScrollBar:horizontal {{ background: transparent; height: 9px; margin: 2px; }}
QScrollBar::handle:horizontal {{ background: {SURFACE_4}; border-radius: 2px; min-width: 28px; }}
QScrollBar::add-line, QScrollBar::sub-line {{ width: 0; height: 0; }}
QScrollBar::add-page, QScrollBar::sub-page {{ background: transparent; }}

QSplitter::handle {{ background: {BORDER}; }}
QSplitter::handle:horizontal {{ width: 1px; }}
QSplitter::handle:vertical {{ height: 1px; }}
QDockWidget {{ color: {TEXT}; }}
QDockWidget::title {{ background: {SURFACE_2}; color: {TEXT_MUTED}; padding: {PAD_Y + 2}px 8px;
    border-bottom: 1px solid {BORDER}; font-weight: 650; }}
QMenu {{ background: {SURFACE_2}; border: 1px solid {BORDER_STRONG}; border-radius: 4px; padding: 4px; }}
QMenu::item {{ padding: 5px 12px; border-radius: 3px; }}
QMenu::item:selected {{ background: {ACCENT_SOFT}; }}
QGroupBox {{ border: 1px solid {BORDER}; border-radius: {RADIUS}px; margin-top: 14px; padding: 12px; }}
QGroupBox::title {{ subcontrol-origin: margin; left: 10px; padding: 0 4px; color: {TEXT_MUTED}; }}
"""


def _indicator_images() -> str:
    """Render arrow/check images for combo boxes, spin boxes and check boxes.

    Qt style sheets only accept file URLs, so the PNGs are written once per run into the
    Noelle runtime folder. Returns extra QSS (empty when rendering is impossible)."""
    from noelle import paths
    from noelle.app import icons

    folder = paths.runtime_dir() / "qss"
    try:
        folder.mkdir(parents=True, exist_ok=True)
        images = {}
        for name, icon_name, color, size in (("down", "chevron-down", TEXT_MUTED, 12), ("up", "chevron-up", TEXT_MUTED, 10),
                                             ("down-small", "chevron-down", TEXT_MUTED, 10),
                                             ("check", "check", ON_ACCENT, 12)):
            target = folder / f"{name}-{NAME}.png"
            icons.pixmap(icon_name, color, size).save(str(target), "PNG")
            images[name] = target.as_posix()
    except Exception:
        return ""
    return f"""
QComboBox::down-arrow {{ image: url({images['down']}); width: 12px; height: 12px; }}
QSpinBox::up-arrow, QDoubleSpinBox::up-arrow {{ image: url({images['up']}); width: 9px; height: 9px; }}
QSpinBox::down-arrow, QDoubleSpinBox::down-arrow {{ image: url({images['down-small']}); width: 9px; height: 9px; }}
QCheckBox::indicator:checked {{ image: url({images['check']}); }}
"""


def apply(app: QApplication, preference: str | None = None) -> str:
    """Choose the palette (``preference``, else the ``ui.theme`` setting) and style the application.

    Returns the palette used ("light" or "dark"). Call it before creating windows.
    """
    scale, density = 1.0, "compact"
    try:
        from noelle.config import get_settings

        settings = get_settings()
        if preference is None:
            preference = settings.get("ui.theme", "system")
        scale = settings.get("ui.scale", 1.0)
        density = settings.get("ui.density", "compact")
    except Exception:
        if preference is None:
            preference = "system"
    configure(scale, density)
    name = use(resolve(preference, app))
    try:  # native title bars and dialogs follow the app's palette instead of the OS (Qt 6.8+)
        from PySide6.QtCore import Qt

        app.styleHints().setColorScheme(Qt.ColorScheme.Dark if IS_DARK else Qt.ColorScheme.Light)
    except Exception:
        pass
    app.setStyle("Fusion")
    from noelle.app import fonts

    fonts.register()
    font = QFont()
    font.setFamilies(list(fonts.SANS_STACK))
    font.setPixelSize(FONT_BODY)
    app.setFont(font)
    palette = QPalette()
    palette.setColor(QPalette.ColorRole.Window, QColor(BG))
    palette.setColor(QPalette.ColorRole.WindowText, QColor(TEXT))
    palette.setColor(QPalette.ColorRole.Base, QColor(SURFACE_3))
    palette.setColor(QPalette.ColorRole.AlternateBase, QColor(SURFACE_2))
    palette.setColor(QPalette.ColorRole.Text, QColor(TEXT))
    palette.setColor(QPalette.ColorRole.Button, QColor(SURFACE_3))
    palette.setColor(QPalette.ColorRole.ButtonText, QColor(TEXT))
    palette.setColor(QPalette.ColorRole.Highlight, QColor(ACCENT))
    palette.setColor(QPalette.ColorRole.HighlightedText, QColor(ON_ACCENT))
    palette.setColor(QPalette.ColorRole.PlaceholderText, QColor(TEXT_FAINT))
    palette.setColor(QPalette.ColorRole.Link, QColor(ACCENT))
    palette.setColor(QPalette.ColorRole.ToolTipBase, QColor(SURFACE_3))
    palette.setColor(QPalette.ColorRole.ToolTipText, QColor(TEXT))
    palette.setColor(QPalette.ColorRole.Light, QColor(SURFACE_4 if IS_DARK else "#FFFFFF"))
    palette.setColor(QPalette.ColorRole.Midlight, QColor(SURFACE_3))
    palette.setColor(QPalette.ColorRole.Mid, QColor(BORDER_STRONG))
    palette.setColor(QPalette.ColorRole.Dark, QColor(BG if IS_DARK else "#A0A0A5"))
    palette.setColor(QPalette.ColorRole.Shadow, QColor("#000000" if IS_DARK else "#7A7A80"))
    app.setPalette(palette)
    app.setStyleSheet(stylesheet() + _indicator_images())
    return name


def set_prop(widget: QWidget, name: str, value: object) -> None:
    """Set a dynamic property used by the style sheet and re-polish the widget."""
    widget.setProperty(name, value)
    style = widget.style()
    style.unpolish(widget)
    style.polish(widget)
    widget.update()
