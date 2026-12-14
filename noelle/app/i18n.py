"""Small JSON-catalog localization layer.

Every ``noelle/app/i18n/<code>.json`` file is a language; English (``en.json``) is the
source catalog and the fallback. Keys are namespaced (``chat.send``). ``tr`` falls back to
English and then to the caller-supplied default, so a missing translation never shows a
raw key.

Widgets call :func:`tr` when they are built, so the language is chosen once at startup
(:func:`set_language` runs before the main window is imported) and a change in Settings
takes effect after a restart. :func:`install_qt_translators` also translates Qt's own
texts (standard dialog buttons, text-field context menus).
"""

from __future__ import annotations

import json
import locale
import logging
import os
from pathlib import Path
from typing import Any

log = logging.getLogger("noelle.i18n")

_CATALOG_DIR = Path(__file__).with_name("i18n")

#: Display order and native names; a catalog file not listed here is offered after these.
LANGUAGE_NAMES: dict[str, str] = {
    "en": "English",
    "id": "Bahasa Indonesia",
    "ja": "日本語",
    "es": "Español",
    "ru": "Русский",
    "zh": "简体中文",
}

#: Qt translation file per language (``qtbase_<name>.qm``) when it differs from the code.
_QT_CATALOG_NAMES = {"zh": "zh_CN"}


def _discover() -> tuple[str, ...]:
    try:
        found = {path.stem for path in _CATALOG_DIR.glob("*.json")}
    except OSError:
        found = set()
    found.add("en")
    ordered = [code for code in LANGUAGE_NAMES if code in found]
    return tuple(ordered + sorted(found - set(ordered)))


SUPPORTED: tuple[str, ...] = _discover()
_LANGUAGE = "en"
_CATALOG: dict[str, str] = {}
_FALLBACK: dict[str, str] = {}


def _load(language: str) -> dict[str, str]:
    path = _CATALOG_DIR / f"{language}.json"
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        log.debug("No translation catalog for %s (%s)", language, path)
        return {}
    return {str(key): str(value) for key, value in data.items() if isinstance(value, str)}


def _match(candidate: str | None) -> str | None:
    """Map a locale name such as ``id_ID``, ``zh-Hans-CN`` or ``ja`` to a supported code."""
    if not candidate:
        return None
    text = str(candidate).replace("-", "_")
    if text in SUPPORTED:
        return text
    base = text.split("_")[0].split(".")[0].lower()
    if base == "in":  # legacy ISO code for Indonesian
        base = "id"
    return base if base in SUPPORTED else None


def _system_languages() -> list[str]:
    """The user's preferred UI languages, most preferred first."""
    languages: list[str] = []
    try:
        from PySide6.QtCore import QLocale

        languages.extend(QLocale.system().uiLanguages())
    except Exception:  # noqa: BLE001 - Qt not importable (CLI, tests): fall back to the C locale
        pass
    for variable in ("LC_ALL", "LC_MESSAGES", "LANG", "LANGUAGE"):
        value = os.environ.get(variable)
        if value:
            languages.extend(value.split(":"))
    try:
        languages.append(locale.getlocale()[0] or "")
    except Exception:  # noqa: BLE001
        pass
    return [language for language in languages if language]


def resolve_language(language: str | None) -> str:
    if language and language not in ("system", "auto"):
        matched = _match(language)
        if matched:
            return matched
    for candidate in _system_languages():
        matched = _match(candidate)
        if matched:
            return matched
    return "en"


def set_language(language: str | None) -> str:
    global _LANGUAGE, _CATALOG, _FALLBACK
    _LANGUAGE = resolve_language(language)
    _FALLBACK = _load("en")
    _CATALOG = _FALLBACK if _LANGUAGE == "en" else _load(_LANGUAGE)
    return _LANGUAGE


def current_language() -> str:
    return _LANGUAGE


def tr(key: str, default: str | None = None, **kwargs: Any) -> str:
    text = _CATALOG.get(key) or _FALLBACK.get(key) or default or key
    if kwargs:
        try:
            text = text.format(**kwargs)
        except (KeyError, IndexError, ValueError):
            # A damaged translation must never hide the message: use English instead.
            fallback = _FALLBACK.get(key) or default or key
            try:
                text = fallback.format(**kwargs)
            except (KeyError, IndexError, ValueError):
                text = fallback
    return text


def available_languages() -> tuple[str, ...]:
    return SUPPORTED


def language_name(code: str) -> str:
    """The language's own name for itself (``日本語``), for the language picker."""
    return LANGUAGE_NAMES.get(code, code)


# ------------------------------------------------------------------ Qt's own texts
_QT_TRANSLATORS: list[Any] = []


def install_qt_translators(app: Any) -> None:
    """Translate Qt's built-in texts (dialog buttons, context menus) for the current language.

    Qt's own ``qtbase_<lang>.qm`` catalog is used when it exists; on top of it, the ``qt.*``
    keys of our catalog cover the most visible texts for every language (Qt ships no
    Indonesian catalog).
    """
    from PySide6.QtCore import QLibraryInfo, QTranslator

    for translator in _QT_TRANSLATORS:
        app.removeTranslator(translator)
    _QT_TRANSLATORS.clear()
    if _LANGUAGE == "en":
        return
    qt_dir = QLibraryInfo.path(QLibraryInfo.LibraryPath.TranslationsPath)
    qt_name = _QT_CATALOG_NAMES.get(_LANGUAGE, _LANGUAGE)
    base = QTranslator(app)
    if base.load(f"qtbase_{qt_name}", qt_dir):
        app.installTranslator(base)
        _QT_TRANSLATORS.append(base)

    class _CatalogTranslator(QTranslator):
        def translate(self, context: str, source: str, disambiguation: str | None = None,
                      n: int = -1) -> str:  # noqa: ARG002 - Qt signature
            value = _CATALOG.get("qt." + source)
            return value if value else ""

        def isEmpty(self) -> bool:  # noqa: N802 - Qt naming
            return False

    ours = _CatalogTranslator(app)
    app.installTranslator(ours)
    _QT_TRANSLATORS.append(ours)


# Load English at import so `tr` is usable before the app installs a language.
set_language("en")
