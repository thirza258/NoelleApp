"""Translation catalog integrity: every key used in code exists, and English/Indonesian stay in sync."""

from __future__ import annotations

import ast
import json
import re
import string
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CATALOG_DIR = ROOT / "noelle" / "app" / "i18n"
_FIELD = string.Formatter()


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


def test_catalogs_have_the_same_keys() -> None:
    en, id_ = _catalog("en"), _catalog("id")
    missing_in_id = sorted(set(en) - set(id_))
    extra_in_id = sorted(set(id_) - set(en))
    assert not missing_in_id, f"untranslated keys (add them to id.json): {missing_in_id[:30]}"
    assert not extra_in_id, f"keys only in id.json (stale or misspelled): {extra_in_id[:30]}"


def test_catalog_values_are_non_empty_strings() -> None:
    for language in ("en", "id"):
        for key, value in _catalog(language).items():
            assert isinstance(value, str) and value.strip(), f"{language}.json: empty value for {key!r}"


def test_placeholders_match_between_languages() -> None:
    en, id_ = _catalog("en"), _catalog("id")
    for key in sorted(set(en) & set(id_)):
        assert _placeholders(en[key]) == _placeholders(id_[key]), (
            f"placeholder mismatch for {key!r}: en={sorted(_placeholders(en[key]))} "
            f"id={sorted(_placeholders(id_[key]))}")


def test_every_key_used_in_code_exists_in_english_catalog() -> None:
    en = _catalog("en")
    missing = {key: places for key, places in _tr_keys_in_code().items() if key not in en}
    assert not missing, "tr() keys missing from en.json: " + "; ".join(
        f"{key} ({places[0]})" for key, places in sorted(missing.items())[:30])
