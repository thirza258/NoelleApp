"""Task lifecycle management (see :mod:`noelle.tasks.core`).

:func:`get_registry` returns the process-wide registry. It starts in memory only; the
desktop shell replaces it at start-up with one backed by ``tasks.db`` (see
``noelle.app.services.task_manager``), so code anywhere in the package can register
long-running work without knowing which process it runs in.
"""

from __future__ import annotations

import threading

from noelle.tasks.core import (
    ACTIVE_STATES,
    DEFAULT_LIMITS,
    TERMINAL_STATES,
    DuplicateTaskError,
    TaskRecord,
    TaskRegistry,
    TaskState,
)

__all__ = ["ACTIVE_STATES", "DEFAULT_LIMITS", "TERMINAL_STATES", "DuplicateTaskError", "TaskRecord",
           "TaskRegistry", "TaskState", "get_registry", "set_registry"]

_registry: TaskRegistry | None = None
_lock = threading.Lock()


def get_registry() -> TaskRegistry:
    global _registry
    with _lock:
        if _registry is None:
            _registry = TaskRegistry()
        return _registry


def set_registry(registry: TaskRegistry | None) -> None:
    """Install ``registry`` as the process-wide one (``None`` resets to a fresh in-memory registry)."""
    global _registry
    with _lock:
        _registry = registry
