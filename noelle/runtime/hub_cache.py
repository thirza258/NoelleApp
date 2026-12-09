"""Read-only helpers for the Hugging Face cache layout (no network, no hub import).

huggingface_hub >= 2 refuses ``snapshot_download(local_files_only=True)`` when a
snapshot is missing files that exist upstream. Noelle downloads curated subsets
on purpose (it skips ONNX/Flax/duplicate weights), so the worker resolves cached
snapshots directly from ``refs/`` and ``snapshots/`` instead.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

from noelle.paths import hf_hub_cache

_COMMIT_RE = re.compile(r"^[0-9a-f]{40}$")


def repo_folder(repo_id: str, cache_dir: str | Path | None = None, repo_type: str = "model") -> Path:
    cache = Path(cache_dir) if cache_dir else hf_hub_cache()
    return cache / f"{repo_type}s--{repo_id.replace('/', '--')}"


def _has_entries(path: Path) -> bool:
    try:
        return path.is_dir() and any(path.iterdir())
    except OSError:  # deleted between the listing and the check, or permission denied
        return False


def cached_snapshot_path(repo_id: str, revision: str | None = None, cache_dir: str | Path | None = None,
                         repo_type: str = "model") -> Path | None:
    folder = repo_folder(repo_id, cache_dir, repo_type)
    snapshots = folder / "snapshots"
    if not snapshots.is_dir():
        return None
    rev = revision or "main"
    commit: str | None = None
    if _COMMIT_RE.match(rev):
        commit = rev
    else:
        ref = folder / "refs" / rev
        if ref.is_file():
            try:
                commit = ref.read_text(encoding="utf-8").strip() or None
            except OSError:
                return None
    if commit:
        snap = snapshots / commit
        if _has_entries(snap):
            return snap
    if revision not in (None, "main"):
        return None
    try:
        candidates = [p for p in snapshots.iterdir() if _has_entries(p)]
        if not candidates:
            return None
        return max(candidates, key=lambda p: p.stat().st_mtime)
    except OSError:
        return None


_INDEX_SUFFIXES = (".safetensors.index.json", ".bin.index.json")
_MAX_SCAN_ENTRIES = 20_000


def _index_files(root: Path) -> list[Path]:
    """Shard index files (``model.safetensors.index.json``, ``pytorch_model.bin.index.json``, also in
    diffusers component folders such as ``unet/``)."""
    found: list[Path] = []
    try:
        for entry in root.rglob("*.index.json"):
            if entry.name.endswith(_INDEX_SUFFIXES):
                found.append(entry)
    except OSError:
        pass
    return found


def _shards(index: Path) -> list[str]:
    try:
        data = json.loads(index.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []
    weight_map = data.get("weight_map") if isinstance(data, dict) else None
    if not isinstance(weight_map, dict):
        return []
    return sorted({str(name) for name in weight_map.values() if isinstance(name, str) and name})


def _repo_folder_of(snapshot: Path) -> Path | None:
    """``models--org--name`` for a path inside ``.../snapshots/<commit>``, else None."""
    if snapshot.parent.name == "snapshots" and snapshot.parent.parent.name.startswith(
            ("models--", "datasets--", "spaces--")):
        return snapshot.parent.parent
    return None


def _orphan_incomplete_blobs(repo: Path, snapshot: Path) -> list[str]:
    """Partial download files (``blobs/<etag>[.<id>].incomplete``) that belong to ``snapshot``.

    A blob belongs to it when its finished counterpart does not exist yet and it was written after
    the snapshot's last completed file was linked (the snapshot folder's mtime): a download of this
    snapshot was interrupted or is still running. Leftovers of older revisions are older than the
    snapshot and are ignored, so they never block a load.
    """
    blobs = repo / "blobs"
    try:
        snapshot_mtime = snapshot.stat().st_mtime
        entries = [entry for entry in blobs.iterdir() if entry.name.endswith(".incomplete")]
    except OSError:
        return []
    problems: list[str] = []
    for entry in entries:
        etag = entry.name[: -len(".incomplete")].split(".", 1)[0]
        try:
            if (blobs / etag).exists() or entry.stat().st_mtime + 1.0 < snapshot_mtime:
                continue
        except OSError:
            continue
        problems.append(f"partial download {entry.name}")
    return problems


def snapshot_problems(source: str | Path, *, check_incomplete_blobs: bool = True) -> list[str]:
    """Why a downloaded snapshot cannot be loaded as-is (empty when it looks complete).

    Cheap structural checks only, never hashing: every shard named in a ``*.index.json`` must
    exist (symlinks are resolved, so a link into a missing blob counts as missing), no file may be
    a dangling link, and (inside the Hugging Face cache) no unfinished download may belong to the
    snapshot.
    """
    root = Path(source)
    if not root.is_dir():
        return []
    problems: list[str] = []
    for index in _index_files(root):
        for shard in _shards(index):
            target = index.parent / shard
            if not target.exists():  # follows symlinks: a link into a missing blob is missing
                problems.append(str(target.relative_to(root)) if target.is_relative_to(root) else shard)
    seen = 0
    try:
        for entry in root.rglob("*"):
            seen += 1
            if seen > _MAX_SCAN_ENTRIES:
                break
            if entry.is_symlink() and not entry.exists():
                name = str(entry.relative_to(root))
                if name not in problems:
                    problems.append(name)
    except OSError:
        pass
    if check_incomplete_blobs:
        repo = _repo_folder_of(root)
        if repo is not None:
            problems.extend(_orphan_incomplete_blobs(repo, root))
    return problems


def is_downloaded(repo_id: str, revision: str | None = None, cache_dir: str | Path | None = None) -> bool:
    snap = cached_snapshot_path(repo_id, revision, cache_dir)
    if snap is None:
        return False
    try:
        return any((snap / name).exists() for name in ("config.json", "model_index.json", "modules.json",
                                                        "adapter_config.json")) or any(snap.glob("*.gguf"))
    except OSError:
        return False
