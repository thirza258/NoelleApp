"""Light and dark enterprise palettes, chosen at start-up from ``ui.theme``."""

from __future__ import annotations

import os
import re
from typing import Any, Iterator

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")


@pytest.fixture()
def restore_theme() -> Iterator[Any]:
    from noelle.app import theme

    before = theme.NAME
    yield theme
    theme.use(before)


def test_palettes_define_the_same_tokens() -> None:
    from noelle.app import theme

    assert set(theme.LIGHT) == set(theme.DARK)
    assert set(theme.THEMES) == {"system", "light", "dark"}


def test_use_switches_every_token(restore_theme: Any) -> None:
    theme = restore_theme
    assert theme.use("light") == "light"
    assert theme.BG == theme.LIGHT["BG"] and not theme.IS_DARK
    assert theme.LEVEL_COLORS["green"] == (theme.SUCCESS, theme.SUCCESS_SOFT)
    assert theme.use("dark") == "dark"
    assert theme.IS_DARK and theme.BG == theme.DARK["BG"]
    assert theme.use("bogus") == "dark"  # unknown names fall back instead of leaving tokens empty


def test_enterprise_palette_is_centralised() -> None:
    from noelle.app import theme

    assert theme.LIGHT["ACCENT"] == "#245EA8"
    assert theme.DARK["ACCENT"] == "#6EA6E8"
    assert theme.LIGHT["BG"] == "#F3F5F8"
    assert theme.DARK["BG"] == "#171C24"


@pytest.mark.parametrize("name", ["light", "dark"])
def test_stylesheet_has_no_retired_accent_or_unfilled_placeholders(restore_theme: Any, name: str) -> None:
    theme = restore_theme
    theme.use(name)
    sheet = theme.stylesheet()
    assert "#FFC700" not in sheet.upper()  # the old consumer-yellow accent is retired from the shell
    assert "{" not in re.sub(r"\{[^{}]*\}", "", sheet)  # every f-string placeholder was filled


def test_resolve_explicit_and_system(restore_theme: Any) -> None:
    theme = restore_theme
    assert theme.resolve("light") == "light"
    assert theme.resolve("dark") == "dark"
    assert theme.resolve("system") in ("light", "dark")
    assert theme.resolve(None) in ("light", "dark")


def test_apply_styles_the_application(qapp: Any, restore_theme: Any) -> None:
    from PySide6.QtGui import QPalette

    theme = restore_theme
    assert theme.apply(qapp, "light") == "light"
    assert qapp.palette().color(QPalette.ColorRole.Window).name().upper() == theme.LIGHT["BG"]
    assert f"background: {theme.LIGHT['BG']}" in qapp.styleSheet()
    assert theme.apply(qapp, "dark") == "dark"
    assert qapp.palette().color(QPalette.ColorRole.Window).name().upper() == theme.DARK["BG"]


def test_bundled_fonts_register_and_resolve(qapp: Any) -> None:
    from noelle.app import fonts

    families = fonts.register()
    assert "Inter" in families
    assert "JetBrains Mono" in families
    assert fonts.resolve_sans() == "Inter"
    assert fonts.resolve_mono() == "JetBrains Mono"


def test_typography_and_metric_tokens() -> None:
    from noelle.app import theme

    assert theme.FONT_BODY == 12 and theme.FONT_SECONDARY == 11 and theme.FONT_METADATA == 10
    assert theme.FONT_TITLE == 20 and theme.FONT_PAGE_TITLE == 18 and theme.FONT_SECTION == 14
    assert theme.RADIUS < 8 and theme.RADIUS_SM < theme.RADIUS
    assert theme.SPACING_XS < theme.SPACING_SM < theme.SPACING_MD < theme.SPACING_LG
    assert theme.DENSITY == "compact" and theme.PAD_Y == 3


def test_ui_scale_and_density_are_configurable(restore_theme: Any) -> None:
    theme = restore_theme
    try:
        theme.configure(1.15, "comfortable")
        assert theme.UI_SCALE == 1.15 and theme.DENSITY == "comfortable"
        assert theme.FONT_BODY > theme.BASE_FONT_BODY
        assert theme.PAD_Y >= 5 and theme.CONTROL_HEIGHT > 20
        theme.configure(0.85, "compact")
        assert theme.FONT_BODY < theme.BASE_FONT_BODY
        assert theme.PAD_Y == 3
    finally:
        theme.configure(1.0, "compact")


def test_theme_setting_defaults_to_system() -> None:
    from noelle.config import get_settings

    assert get_settings().get("ui.theme") == "system"


def test_no_gradients_in_design(restore_theme: Any) -> None:
    theme = restore_theme
    for name in ("light", "dark"):
        theme.use(name)
        sheet = theme.stylesheet()
        assert "gradient" not in sheet.lower(), f"Gradient found in {name} theme stylesheet"


def test_icons_follow_the_active_palette(qapp: Any, restore_theme: Any) -> None:
    from noelle.app import icons

    theme = restore_theme
    theme.use("light")
    light = icons.pixmap("check").toImage().pixelColor(18, 18)
    theme.use("dark")
    dark = icons.pixmap("check").toImage().pixelColor(18, 18)
    assert light != dark or light.alpha() == 0
