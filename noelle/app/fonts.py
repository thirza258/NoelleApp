"""Register the bundled application fonts (Inter and JetBrains Mono).

The fonts are SIL Open Font License files shipped in ``noelle/app/assets/fonts``.  Qt 6
loads them straight from the package, so the desktop shell does not depend on the host
having either family installed.  The family stacks in :mod:`noelle.app.theme` still end
with platform fallbacks for the case where the assets are missing.
"""

from __future__ import annotations

import logging
from pathlib import Path

from PySide6.QtGui import QFontDatabase

logger = logging.getLogger("noelle.ui.fonts")

FONT_DIR = Path(__file__).with_name("assets") / "fonts"

SANS_STACK = ("Inter", "Segoe UI", "Noto Sans", "Arial")
MONO_STACK = ("JetBrains Mono", "Cascadia Code", "Consolas", "SF Mono", "Menlo")

_registered: list[str] | None = None


def font_files() -> list[Path]:
    """Bundled TrueType files, sorted for deterministic startup."""
    try:
        return sorted(FONT_DIR.glob("*.ttf"))
    except OSError:
        return []


def register() -> list[str]:
    """Register bundled fonts with Qt once and return the resulting family names."""
    global _registered
    if _registered is not None:
        return list(_registered)
    families: list[str] = []
    for path in font_files():
        font_id = QFontDatabase.addApplicationFont(str(path))
        if font_id < 0:
            logger.warning("Could not register bundled font %s", path.name)
            continue
        families.extend(QFontDatabase.applicationFontFamilies(font_id))
        logger.info("Registered bundled font %s", path.name)
    _registered = sorted(set(families))
    return list(_registered)


def available_families() -> set[str]:
    """Every font family Qt can currently resolve (registered + installed)."""
    return set(QFontDatabase.families())


def resolve_sans(available: set[str] | None = None) -> str:
    """First available sans family from the application stack, or an empty string."""
    available = available if available is not None else available_families()
    return next((family for family in SANS_STACK if family in available), "")


def resolve_mono(available: set[str] | None = None) -> str:
    """First available monospace family from the application stack, or an empty string."""
    available = available if available is not None else available_families()
    return next((family for family in MONO_STACK if family in available), "")