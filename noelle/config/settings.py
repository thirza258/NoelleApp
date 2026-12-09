"""JSON-backed settings with packaged defaults.

Values are addressed with dotted keys (``"rag.top_k"``). User overrides are
stored in ``~/.noelle/settings.json``; anything not overridden falls back to
``default_settings.json``. Secrets (the Hugging Face token) never go here:
they live in the OS credential store, see :mod:`noelle.app.services.hf_client`.
"""

from __future__ import annotations

import copy
import json
import logging
import os
import shutil
import threading
from pathlib import Path
from typing import Any

from noelle import paths
from noelle.storage import atomic, backups

_DEFAULTS_PATH = Path(__file__).with_name("default_settings.json")
_MISSING = object()
log = logging.getLogger("noelle.settings")


def load_defaults() -> dict[str, Any]:
    with _DEFAULTS_PATH.open("r", encoding="utf-8") as fh:
        return json.load(fh)


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    merged = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = copy.deepcopy(value)
    return merged


class Settings:
    def __init__(self, path: Path | None = None) -> None:
        self._path = path or paths.settings_path()
        self._lock = threading.RLock()
        self._defaults = load_defaults()
        self._overrides: dict[str, Any] = {}
        # Set when the file on disk could not be used: {"code", "path", "message"} for the UI.
        self.load_problem: dict[str, Any] | None = None
        # True while the file on disk exists but could not be read or set aside: saving would
        # replace settings we never saw, so writes stay in memory until a reload succeeds.
        self._save_blocked = False
        self.reload()

    @property
    def path(self) -> Path:
        return self._path

    def reload(self) -> None:
        with self._lock:
            self.load_problem = None
            self._save_blocked = False
            try:
                with self._path.open("r", encoding="utf-8") as fh:
                    data = json.load(fh)
            except FileNotFoundError:
                self._overrides = {}
                log.debug("no settings file at %s yet", self._path)
                return
            except OSError as exc:
                # Permissions or I/O: the file may be perfectly fine. Never overwrite what we could not read.
                log.error("Could not read settings file %s: %s. Defaults are in use and changes will not be "
                          "saved until the file can be read.", self._path, exc)
                self._overrides = {}
                self._save_blocked = True
                self.load_problem = {"code": "STORAGE_ERROR", "path": str(self._path),
                                     "message": f"Your settings file could not be read ({exc.strerror or exc}). "
                                                "Defaults are in use and changes are not saved this session, "
                                                "so the file is left as it is."}
                return
            except ValueError as exc:  # JSONDecodeError, or bytes that are not UTF-8
                self._overrides = {}
                self._set_aside(f"it is not valid JSON ({exc})")
                return
            if not isinstance(data, dict):
                self._overrides = {}
                self._set_aside(f"it holds a {type(data).__name__}, not a settings object")
                return
            self._overrides = data

    def _set_aside(self, reason: str) -> None:
        """Copy an unusable settings file into the backups folder before anything can overwrite it."""
        # A corrupt settings file must never stop the app from starting, but it must be visible
        # in the logs and in the UI, and its content is kept in backups/.
        log.warning("Ignoring unreadable settings file %s: %s. Defaults are in use.", self._path, reason)
        try:
            backup = self._existing_copy()
            if backup is None:
                backup = backups.unique_target(self._path.name, backups.CORRUPT_REASON)
                shutil.copy2(self._path, backup)
        except OSError as exc:
            log.error("Could not copy the unreadable settings file %s aside (%s); it will not be overwritten "
                      "this session.", self._path, exc)
            self._save_blocked = True
            self.load_problem = {"code": "STORAGE_ERROR", "path": str(self._path),
                                 "message": "Your settings file is damaged and could not be backed up. Defaults "
                                            "are in use and the file was left untouched."}
            return
        log.warning("The unreadable settings file was copied to %s.", backup)
        self.load_problem = {"code": "CORRUPT_RECOVERED", "path": str(backup),
                             "message": f"Your settings file was damaged ({reason}). Defaults are in use; the "
                                        f"original was saved to {backup}."}

    def _existing_copy(self) -> Path | None:
        """The newest corrupt copy when it already holds these bytes: one copy, not one per launch."""
        try:
            current = self._path.read_bytes()
            for item in backups.list_backups(self._path.name):
                if backups.CORRUPT_REASON + "-" in item.name[len(self._path.name):]:
                    return item if item.read_bytes() == current else None
        except OSError:
            return None
        return None

    def as_dict(self) -> dict[str, Any]:
        with self._lock:
            return _deep_merge(self._defaults, self._overrides)

    def get(self, key: str, default: Any = None) -> Any:
        with self._lock:
            for source in (self._overrides, self._defaults):
                value = _lookup(source, key)
                if value is not _MISSING:
                    return copy.deepcopy(value)
            return default

    def set(self, key: str, value: Any) -> None:
        with self._lock:
            node = self._overrides
            parts = key.split(".")
            for part in parts[:-1]:
                child = node.get(part)
                if not isinstance(child, dict):
                    child = {}
                    node[part] = child
                node = child
            node[parts[-1]] = copy.deepcopy(value)
            self._save()

    def update(self, values: dict[str, Any]) -> None:
        with self._lock:
            for key, value in values.items():
                node = self._overrides
                parts = key.split(".")
                for part in parts[:-1]:
                    child = node.get(part)
                    if not isinstance(child, dict):
                        child = {}
                        node[part] = child
                    node = child
                node[parts[-1]] = copy.deepcopy(value)
            self._save()

    def reset(self, key: str) -> None:
        with self._lock:
            node = self._overrides
            parts = key.split(".")
            for part in parts[:-1]:
                node = node.get(part)
                if not isinstance(node, dict):
                    return
            node.pop(parts[-1], None)
            self._save()

    def _save(self) -> None:
        if self._save_blocked:
            log.error("Not saving settings to %s: the existing file could not be read and would be lost. "
                      "The change applies to this session only.", self._path)
            return
        # Durable before the atomic rename (fsync of the file and its folder): a crash cannot
        # leave a torn settings file.
        atomic.atomic_write_text(self._path, json.dumps(self._overrides, indent=2, sort_keys=True))
        log.debug("saved %d setting override(s) to %s (pid %d)", len(self._overrides), self._path, os.getpid())


def _lookup(source: dict[str, Any], key: str) -> Any:
    node: Any = source
    for part in key.split("."):
        if not isinstance(node, dict) or part not in node:
            return _MISSING
        node = node[part]
    return node


_instance: Settings | None = None
_instance_lock = threading.Lock()


def get_settings() -> Settings:
    """Process-wide settings singleton (recreated if NOELLE_HOME changes)."""
    global _instance
    with _instance_lock:
        if _instance is None or _instance.path != paths.settings_path():
            _instance = Settings()
        return _instance
