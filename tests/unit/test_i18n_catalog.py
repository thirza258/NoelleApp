"""Translation catalog integrity: every key used in code exists, and every language stays in sync with English."""

from __future__ import annotations

import ast
import json
import re
import string
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
CATALOG_DIR = ROOT / "noelle" / "app" / "i18n"
_FIELD = string.Formatter()


LANGUAGES = sorted(path.stem for path in CATALOG_DIR.glob("*.json"))
TRANSLATIONS = [language for language in LANGUAGES if language != "en"]


def _catalog(language: str) -> dict[str, str]:
    return json.loads((CATALOG_DIR / f"{language}.json").read_text(encoding="utf-8"))


def _placeholders(text: str) -> set[str]:
    names: set[str] = set()
    try:
        for _literal, field, _spec, _conv in _FIELD.parse(text):
            if field is not None:
                names.add(re.split(r"[.\[]", field, maxsplit=1)[0])
    except ValueError:  # a stray brace is fine for tr(): it only formats when kwargs are passed
        pass
    return names


def _tr_calls() -> list[tuple[str, str | None, str]]:
    """Every ``tr("key", "default"?)`` call with a literal key in noelle/: (key, default, place)."""
    calls: list[tuple[str, str | None, str]] = []
    for path in sorted((ROOT / "noelle").rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if not (isinstance(node, ast.Call) and node.args):
                continue
            func = node.func
            name = func.id if isinstance(func, ast.Name) else func.attr if isinstance(func, ast.Attribute) else None
            first = node.args[0]
            if name != "tr" or not (isinstance(first, ast.Constant) and isinstance(first.value, str)):
                continue
            default = node.args[1] if len(node.args) > 1 else None
            text = default.value if isinstance(default, ast.Constant) and isinstance(default.value, str) else None
            calls.append((first.value, text, f"{path.relative_to(ROOT)}:{node.lineno}"))
    return calls


def _tr_keys_in_code() -> dict[str, list[str]]:
    """Map every literal key passed to ``tr(...)`` in noelle/ to the places that use it."""
    found: dict[str, list[str]] = {}
    for path in sorted((ROOT / "noelle").rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if not (isinstance(node, ast.Call) and node.args):
                continue
            func = node.func
            name = func.id if isinstance(func, ast.Name) else func.attr if isinstance(func, ast.Attribute) else None
            if name != "tr":
                continue
            first = node.args[0]
            if isinstance(first, ast.Constant) and isinstance(first.value, str):
                found.setdefault(first.value, []).append(f"{path.relative_to(ROOT)}:{node.lineno}")
    return found


def test_the_app_ships_the_website_languages() -> None:
    assert set(LANGUAGES) >= {"en", "id", "ja", "es", "ru", "zh"}


@pytest.mark.parametrize("language", TRANSLATIONS)
def test_catalogs_have_the_same_keys(language: str) -> None:
    en, other = _catalog("en"), _catalog(language)
    missing = sorted(set(en) - set(other))
    extra = sorted(set(other) - set(en))
    assert not missing, f"untranslated keys (add them to {language}.json): {missing[:30]}"
    assert not extra, f"keys only in {language}.json (stale or misspelled): {extra[:30]}"


@pytest.mark.parametrize("language", LANGUAGES)
def test_catalog_values_are_non_empty_strings(language: str) -> None:
    for key, value in _catalog(language).items():
        assert isinstance(value, str) and value.strip(), f"{language}.json: empty value for {key!r}"


@pytest.mark.parametrize("language", TRANSLATIONS)
def test_placeholders_match_between_languages(language: str) -> None:
    en, other = _catalog("en"), _catalog(language)
    for key in sorted(set(en) & set(other)):
        assert _placeholders(en[key]) == _placeholders(other[key]), (
            f"{language}.json placeholder mismatch for {key!r}: en={sorted(_placeholders(en[key]))} "
            f"{language}={sorted(_placeholders(other[key]))}")


@pytest.mark.parametrize("language", TRANSLATIONS)
def test_translations_format_like_english(language: str) -> None:
    """A translation must accept exactly the arguments the English text gets (no stray braces)."""
    en, other = _catalog("en"), _catalog(language)
    for key, text in sorted(other.items()):
        names = _placeholders(en.get(key, ""))
        if not names:
            continue
        for value in (1, 1.5, "x"):
            sample = {name: value for name in names}
            try:
                en[key].format(**sample)
                break
            except (KeyError, IndexError, ValueError, TypeError):
                continue
        else:
            continue  # mixed format specs: the placeholder test above still covers the names
        try:
            text.format(**sample)
        except (KeyError, IndexError, ValueError) as exc:
            raise AssertionError(f"{language}.json: {key!r} does not format: {exc}") from exc


@pytest.mark.parametrize("language", TRANSLATIONS)
def test_qt_button_texts_keep_their_mnemonic_shape(language: str) -> None:
    """qt.* entries replace Qt's own texts; keep at most one '&' mnemonic so Qt can parse them."""
    for key, text in _catalog(language).items():
        if key.startswith("qt."):
            assert text.replace("&&", "").count("&") <= 1, f"{language}.json: {key!r} has several mnemonics"


def test_every_key_used_in_code_exists_in_english_catalog() -> None:
    en = _catalog("en")
    missing = {key: places for key, places in _tr_keys_in_code().items() if key not in en}
    assert not missing, "tr() keys missing from en.json: " + "; ".join(
        f"{key} ({places[0]})" for key, places in sorted(missing.items())[:30])


def test_code_defaults_match_the_english_catalog() -> None:
    """The English text in code and in en.json must not drift apart (en.json wins at runtime)."""
    en = _catalog("en")
    drift = [f"{key} ({place}): code={text!r} en.json={en[key]!r}"
             for key, text, place in _tr_calls() if text is not None and key in en and en[key] != text]
    assert not drift, "tr() defaults differ from en.json: " + "; ".join(drift[:20])


def test_tr_falls_back_to_english_when_a_translation_is_broken(monkeypatch: pytest.MonkeyPatch) -> None:
    from noelle.app import i18n

    monkeypatch.setattr(i18n, "_CATALOG", {"x.k": "rusak {wrong}"})
    monkeypatch.setattr(i18n, "_FALLBACK", {"x.k": "Fine {right}"})
    assert i18n.tr("x.k", "Fine {right}", right=1) == "Fine 1"


def test_language_resolution() -> None:
    from noelle.app import i18n

    assert i18n.resolve_language("ja") == "ja"
    assert i18n.resolve_language("zh-Hans") == "zh"
    assert i18n.resolve_language("zh_CN") == "zh"
    assert i18n.resolve_language("es-MX") == "es"
    assert i18n.resolve_language("in_ID") == "id"
    assert i18n.language_name("ja") == "日本語"
    assert i18n.available_languages()[0] == "en"
