"""Crash-safe writes: a killed writer never leaves a torn file; stale temp files are swept."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

import pytest

from noelle.storage import atomic


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX file modes")
def test_write_replaces_content_and_keeps_permissions(tmp_path: Path) -> None:
    target = tmp_path / "data.json"
    atomic.atomic_write_json(target, {"a": 1})
    os.chmod(target, 0o600)
    atomic.atomic_write_json(target, {"a": 2})
    assert json.loads(target.read_text()) == {"a": 2}
    assert target.stat().st_mode & 0o777 == 0o600
    assert not list(tmp_path.glob(f"*{atomic.TMP_SUFFIX}"))


def test_failure_mid_write_leaves_the_old_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    target = tmp_path / "settings.json"
    atomic.atomic_write_text(target, "old")

    def explode(_src: object, _dst: object) -> None:
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(atomic.os, "replace", explode)
    with pytest.raises(OSError):
        atomic.atomic_write_text(target, "new")
    assert target.read_text() == "old"
    assert not list(tmp_path.glob(f"*{atomic.TMP_SUFFIX}")), "the temporary file must be removed"


def test_killed_writer_never_leaves_a_torn_file(tmp_path: Path) -> None:
    target = tmp_path / "state.json"
    atomic.atomic_write_json(target, {"n": -1, "pad": "x" * 200_000})
    script = (
        "import sys; sys.path.insert(0, sys.argv[2]);"
        "from noelle.storage.atomic import atomic_write_json\n"
        "n = 0\n"
        "while True:\n"
        "    atomic_write_json(sys.argv[1], {'n': n, 'pad': 'x' * 200_000}, fsync=False); n += 1\n"
    )
    root = str(Path(__file__).resolve().parents[2])
    for _ in range(3):
        proc = subprocess.Popen([sys.executable, "-c", script, str(target), root])
        time.sleep(0.4)
        proc.kill()
        proc.wait()
        data = json.loads(target.read_text())  # always parses: either an old or a new complete document
        assert len(data["pad"]) == 200_000


def test_sweep_removes_only_stale_temp_files(tmp_path: Path) -> None:
    stale = tmp_path / f".x.abc{atomic.TMP_SUFFIX}"
    fresh = tmp_path / f".y.def{atomic.TMP_SUFFIX}"
    keep = tmp_path / "real.json"
    for path in (stale, fresh, keep):
        path.write_text("x")
    old = time.time() - 7200
    os.utime(stale, (old, old))
    os.utime(keep, (old, old))
    removed = atomic.sweep_temp_files([tmp_path, tmp_path / "missing"], older_than_s=3600)
    assert removed == [stale] and fresh.exists() and keep.exists()
