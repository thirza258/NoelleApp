"""Find GGUF models already installed by Ollama or LM Studio.

Read-only: the other application's files are never moved, rewritten or deleted. Imported
records reference the blob/GGUF in place and carry the source in ``metadata``. (Downloading a new
model *into* those folders is :mod:`noelle.runtime.ollama_pull` and the download manager.)
"""

from __future__ import annotations

import json
import os
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

from noelle.app.services.model_registry import ModelRecord, ModelRegistry

OLLAMA_MANIFEST = "application/vnd.ollama.image.model"
_MAX_MANIFEST_BYTES = 4_000_000


@dataclass(frozen=True)
class ExternalModel:
    source: str  # ollama | lmstudio
    name: str
    path: str  # GGUF file or directory to load
    gguf_file: str | None
    size_bytes: int | None = None
    quant: str | None = None

    @property
    def repo_id(self) -> str:
        if self.source == "ollama":
            return "ollama--" + self.name.replace(":", "--").replace("/", "--")
        return "lmstudio--" + self.name.replace("/", "--")

    def to_dict(self) -> dict[str, Any]:
        return {"source": self.source, "name": self.name, "path": self.path, "gguf_file": self.gguf_file,
                "size_bytes": self.size_bytes, "quant": self.quant, "repo_id": self.repo_id}


def _home() -> Path:
    """The user's home folder (a function so tests can point it at a temporary folder)."""
    return Path.home()


def ollama_root(override: str | Path | None = None) -> Path:
    if override:
        return Path(override).expanduser()
    if os.environ.get("OLLAMA_MODELS"):
        return Path(os.environ["OLLAMA_MODELS"]).expanduser()
    home = _home() / ".ollama" / "models"
    if sys.platform.startswith("linux") and not home.exists():
        service = Path("/usr/share/ollama/.ollama/models")  # the Linux installer runs Ollama as user "ollama"
        if service.is_dir():
            return service
    return home


def lmstudio_roots(override: str | Path | None = None) -> list[Path]:
    if override:
        return [Path(override).expanduser()]
    roots = [_home() / ".lmstudio" / "models", _home() / ".cache" / "lm-studio" / "models"]
    if sys.platform == "win32":
        roots.insert(0, _home() / ".lmstudio" / "models")
    return list(dict.fromkeys(roots))  # the Windows default was the same path twice


def quant_from_name(name: str) -> str | None:
    """``Q4_K_M`` from ``model-Q4_K_M.gguf`` (and from ``model-Q4_K_M-00001-of-00002.gguf``)."""
    stem = re.sub(r"-\d{5}-of-\d{5}$", "", Path(name).stem)
    match = re.search(r"(?:^|[-._])((?:i?q|tq)\d+(?:_[a-z0-9]+)*|f16|bf16|f32)$", stem, re.IGNORECASE)
    return match.group(1).upper() if match else None


_quant_from_name = quant_from_name


_SPLIT_PART = re.compile(r"-(\d{5})-of-(\d{5})\.gguf$", re.IGNORECASE)


def is_primary_gguf(name: str) -> bool:
    """A GGUF file that is a model on its own: not a vision projector, and the first part of a split model."""
    if Path(name).name.lower().startswith("mmproj"):
        return False
    match = _SPLIT_PART.search(name)
    return match is None or int(match.group(1)) == 1


def gguf_parts(name: str, all_names: Iterable[str]) -> list[str]:
    """Every part of a split GGUF model (``…-00001-of-00003.gguf``), in order; ``[name]`` when not split."""
    match = _SPLIT_PART.search(name)
    if match is None:
        return [name]
    prefix, count = name[:match.start()], int(match.group(2))
    wanted = {f"{prefix}-{i:05d}-of-{count:05d}.gguf".lower(): i for i in range(1, count + 1)}
    parts = sorted((n for n in all_names if n.lower() in wanted), key=lambda n: wanted[n.lower()])
    return parts if len(parts) == count else [name]


def scan_ollama(root: str | Path | None = None) -> list[ExternalModel]:
    """Models in Ollama's store: ``manifests-v2/`` (current Ollama: links to manifest blobs) and the
    legacy ``manifests/`` tree, named ``<host>/<namespace>/<model>:<tag>`` like the legacy layout."""
    base = ollama_root(root)
    blobs = base / "blobs"
    found: list[ExternalModel] = []
    seen: set[str] = set()
    for tree in (base / "manifests-v2", base / "manifests"):  # Ollama's own lookup order
        if not tree.is_dir():
            continue
        for path in sorted(tree.rglob("*")):
            relative = path.relative_to(tree).parts
            if len(relative) != 4 or not path.is_file():
                continue
            host = relative[0].replace("%3A", ":").replace("%3a", ":")
            if host.lower() == "ollama.com":
                host = "registry.ollama.ai"  # the same registry; one name for both layouts
            name = f"{host}/{relative[1]}/{relative[2]}:{relative[3]}"
            if name.lower() in seen:
                continue
            manifest = _ollama_model_manifest(_read_small_json(path), blobs)
            if manifest is None:
                continue
            digest = next((str(layer.get("digest") or "") for layer in manifest["layers"]
                           if isinstance(layer, dict) and layer.get("mediaType") == OLLAMA_MANIFEST), "")
            if not _DIGEST.fullmatch(digest):
                continue
            blob = blobs / digest.replace(":", "-")
            if not blob.is_file():
                continue
            seen.add(name.lower())
            quant = _ollama_quant(blobs, manifest.get("config")) or quant_from_name(relative[3] + ".gguf")
            found.append(ExternalModel("ollama", name, str(blob.parent), blob.name, blob.stat().st_size, quant))
    return found


_DIGEST = re.compile(r"sha256:[0-9a-f]{64}")


def _read_small_json(path: Path) -> Any:
    try:
        if path.stat().st_size > _MAX_MANIFEST_BYTES:
            return None
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def _ollama_model_manifest(data: Any, blobs: Path) -> dict[str, Any] | None:
    """The manifest with a GGUF model layer: ``data`` itself, or the first such entry of a manifest list."""
    if not isinstance(data, dict):
        return None
    if isinstance(data.get("layers"), list):
        return data
    for child in data.get("manifests") or []:  # a manifest list: one manifest per runner/format
        digest = child.get("digest") if isinstance(child, dict) else None
        if not isinstance(digest, str) or not _DIGEST.fullmatch(digest):
            continue
        inner = _read_small_json(blobs / digest.replace(":", "-"))
        if isinstance(inner, dict) and isinstance(inner.get("layers"), list) and any(
                isinstance(layer, dict) and layer.get("mediaType") == OLLAMA_MANIFEST for layer in inner["layers"]):
            return inner
    return None


def _ollama_quant(blobs: Path, config: Any) -> str | None:
    """The quantization Ollama records in the model's small config blob (``file_type``, e.g. ``Q4_K_M``)."""
    digest = config.get("digest") if isinstance(config, dict) else None
    if not isinstance(digest, str) or not re.fullmatch(r"sha256:[0-9a-f]{64}", digest):
        return None
    path = blobs / digest.replace(":", "-")
    try:
        if path.stat().st_size > 1_000_000:
            return None
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    file_type = data.get("file_type") if isinstance(data, dict) else None
    if not isinstance(file_type, str) or not 0 < len(file_type) <= 32 or file_type.lower() == "unknown":
        return None  # Hugging Face's registry writes "unknown": the tag names the quant instead
    return file_type.upper()


def scan_lmstudio(root: str | Path | None = None) -> list[ExternalModel]:
    found: list[ExternalModel] = []
    for base in lmstudio_roots(root):
        if not base.is_dir():
            continue
        for gguf in sorted(base.rglob("*.gguf")):
            if not gguf.is_file() or not is_primary_gguf(gguf.name):
                continue
            relative = gguf.relative_to(base)
            name = str(relative.with_suffix("")).replace("\\", "/")
            found.append(ExternalModel("lmstudio", name, str(gguf.parent), gguf.name, gguf.stat().st_size,
                                       _quant_from_name(gguf.name)))
    return found


def discover_external_models(*, ollama: str | Path | None = None,
                             lmstudio: str | Path | None = None) -> list[ExternalModel]:
    return [*scan_ollama(ollama), *scan_lmstudio(lmstudio)]


def register_external_models(registry: ModelRegistry, models: Iterable[ExternalModel]) -> list[str]:
    added: list[str] = []
    for model in models:
        record = ModelRecord(
            repo_id=model.repo_id, pipeline_tag="text-generation", local_path=model.path, source="local",
            engine="gguf", gguf_file=model.gguf_file, size_bytes=model.size_bytes,
            license=None, metadata={"external": model.source, "display_name": model.name,
                                    "original_path": model.path, "quant": model.quant},
        )
        registry.upsert_model(record)
        added.append(record.repo_id)
    return added