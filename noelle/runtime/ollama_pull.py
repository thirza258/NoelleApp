"""Download an Ollama model straight from its registry into Ollama's model folder.

``noelle download --source ollama <name[:tag]>`` runs this as a child process. It prints the same
JSON lines as :mod:`noelle.runtime.downloader` (``plan``, ``progress``, ``file_done``, ``verify``,
``retry``, ``done``, ``error``), so the desktop download queue handles both the same way.

The result is laid out exactly like ``ollama pull`` (legacy layout, which every Ollama release reads)::

    <models>/blobs/sha256-<hex>                              one file per layer, named by its digest
    <models>/manifests/<host>/<namespace>/<model>/<tag>     the manifest bytes as the registry sent them

Rules that keep Ollama's folder consistent:

* Layers are staged in ``<models>/.noelle-partial/`` and verified against their SHA-256 digest there.
  Nothing goes into ``blobs/`` until every layer verified: Ollama deletes files in ``blobs/`` that no
  manifest references when it starts, so a paused download must not leave layers there.
* Then the layers move into ``blobs/`` and the manifest is written last, atomically, so Ollama never
  sees a model with missing or damaged layers.
* Layers already in ``blobs/`` (shared between models and tags) are not downloaded again.
* A paused download keeps its staged bytes and resumes with an HTTP range request.

Names follow Ollama's rules: ``[host/][namespace/]model[:tag]`` with the defaults
``registry.ollama.ai``, ``library`` and ``latest``. Only Ollama's registry and Hugging Face's
Ollama-compatible registry (``hf.co/<user>/<repo>:<quant>``) are allowed. No credentials are sent.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import re
import shutil
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

log = logging.getLogger("noelle.download-child")

DEFAULT_HOST = "registry.ollama.ai"
DEFAULT_NAMESPACE = "library"
DEFAULT_TAG = "latest"
# host as written by the user -> host serving the registry API
REGISTRY_HOSTS = {"registry.ollama.ai": "registry.ollama.ai", "ollama.com": "registry.ollama.ai",
                  "hf.co": "hf.co", "huggingface.co": "huggingface.co"}
MANIFEST_ACCEPT = "application/vnd.docker.distribution.manifest.v2+json"
MODEL_MEDIA_TYPE = "application/vnd.ollama.image.model"
PARTIAL_DIR = ".noelle-partial"
MAX_MANIFEST_BYTES = 4_000_000
MAX_CONFIG_BYTES = 1_000_000
MAX_LAYERS = 64
MAX_LAYER_BYTES = 2 * 1024**4  # 2 TiB: anything larger is a malformed manifest
DISK_MARGIN_BYTES = 1_000_000_000
CHUNK = 1 << 20
PROGRESS_INTERVAL_S = 0.25

_DIGEST = re.compile(r"^sha256:[0-9a-f]{64}$")
_PART = re.compile(r"^[A-Za-z0-9_][A-Za-z0-9_.-]{0,79}$")
_NAMESPACE = re.compile(r"^[A-Za-z0-9_][A-Za-z0-9_-]{0,79}$")
_LABELS = {"application/vnd.ollama.image.model": "model", "application/vnd.ollama.image.projector": "projector",
           "application/vnd.ollama.image.adapter": "adapter", "application/vnd.ollama.image.template": "template",
           "application/vnd.ollama.image.system": "system", "application/vnd.ollama.image.params": "params",
           "application/vnd.ollama.image.license": "license", "application/vnd.ollama.image.messages": "messages",
           "application/vnd.docker.container.image.v1+json": "config"}


class PullError(Exception):
    """A failure with a download-protocol error code (``NOT_FOUND``, ``DISK_FULL``, ``INTEGRITY``, …)."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


# ------------------------------------------------------------------ names
@dataclass(frozen=True)
class OllamaRef:
    host: str
    namespace: str
    model: str
    tag: str

    @property
    def display(self) -> str:
        """The short name Ollama shows (``llama3.2:3b``, ``user/model:tag``, ``hf.co/user/repo:Q4_K_M``)."""
        if self.host != DEFAULT_HOST:
            return f"{self.host}/{self.namespace}/{self.model}:{self.tag}"
        if self.namespace != DEFAULT_NAMESPACE:
            return f"{self.namespace}/{self.model}:{self.tag}"
        return f"{self.model}:{self.tag}"

    @property
    def scan_name(self) -> str:
        """The name :func:`noelle.app.services.external_models.scan_ollama` gives this model."""
        return f"{self.host}/{self.namespace}/{self.model}:{self.tag}"

    @property
    def api_host(self) -> str:
        return REGISTRY_HOSTS[self.host]

    def manifest_url(self) -> str:
        return f"https://{self.api_host}/v2/{self.namespace}/{self.model}/manifests/{self.tag}"

    def blob_url(self, digest: str) -> str:
        return f"https://{self.api_host}/v2/{self.namespace}/{self.model}/blobs/{digest}"

    def manifest_path(self, root: Path) -> Path:
        """The legacy layout Noelle writes (every Ollama release reads it)."""
        return root / "manifests" / self.host / self.namespace / self.model / self.tag

    def v2_manifest_path(self, root: Path) -> Path:
        """Where a current Ollama keeps the model it pulled itself (a link to the manifest blob)."""
        host = "ollama.com" if self.host == DEFAULT_HOST else self.host
        return root / "manifests-v2" / host.replace(":", "%3A") / self.namespace / self.model / self.tag

    def installed(self, root: Path) -> bool:
        return self.manifest_path(root).is_file() or self.v2_manifest_path(root).is_file()

    @property
    def job_tag(self) -> str:
        """A short stable id for this reference, used to name its staged files."""
        return hashlib.sha1(self.scan_name.lower().encode("utf-8")).hexdigest()[:10]


def parse_reference(text: str) -> OllamaRef:
    """Parse ``[host/][namespace/]model[:tag]`` like Ollama does, refusing anything unsafe."""
    value = (text or "").strip()
    if value.startswith("https://"):
        value = value[len("https://"):]
    if "://" in value:
        raise ValueError("Only https registries are supported.")
    if not value or any(ch.isspace() for ch in value) or "\\" in value:
        raise ValueError("Enter a model name such as llama3.2:3b.")
    tag = DEFAULT_TAG
    if value.rfind(":") > value.rfind("/"):
        value, tag = value.rsplit(":", 1)
    parts = value.split("/")
    if len(parts) > 3 or any(not part for part in parts):
        raise ValueError(f"{text!r} is not a valid Ollama model name.")
    host, namespace = DEFAULT_HOST, DEFAULT_NAMESPACE
    if len(parts) == 3:
        host, namespace, model = parts
    elif len(parts) == 2:
        namespace, model = parts
    else:
        model = parts[0]
    host = host.lower()
    if host not in REGISTRY_HOSTS:
        raise ValueError(f"Downloads from {host} are not supported; use registry.ollama.ai or hf.co.")
    if not _NAMESPACE.match(namespace) or not _PART.match(model) or not _PART.match(tag) \
            or ".." in model or ".." in tag:
        raise ValueError(f"{text!r} is not a valid Ollama model name.")
    if host == "ollama.com":
        host = DEFAULT_HOST  # the same registry; Ollama stores both under registry.ollama.ai
    return OllamaRef(host, namespace, model, tag)


# ------------------------------------------------------------------ manifest
@dataclass(frozen=True)
class Layer:
    digest: str
    size: int
    media_type: str

    @property
    def blob_name(self) -> str:
        return self.digest.replace(":", "-")

    @property
    def label(self) -> str:
        kind = _LABELS.get(self.media_type, "layer")
        return f"{kind}:{self.digest[7:19]}"


def parse_manifest(raw: bytes) -> tuple[dict[str, Any], list[Layer]]:
    """Validate an untrusted manifest; returns it and its layers (config first)."""
    if len(raw) > MAX_MANIFEST_BYTES:
        raise PullError("BAD_MANIFEST", "The registry sent an unexpectedly large manifest.")
    try:
        data = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, ValueError) as exc:
        raise PullError("BAD_MANIFEST", f"The registry sent a manifest that is not valid JSON ({exc}).") from exc
    if not isinstance(data, dict):
        raise PullError("BAD_MANIFEST", "The registry sent a manifest that is not a JSON object.")
    if "manifests" in data and "layers" not in data:
        raise PullError("UNSUPPORTED", "This model uses a newer Ollama format (a manifest list). "
                                       "Download it with the Ollama app instead.")
    entries = [data.get("config")] + list(data.get("layers") or [])
    if not isinstance(data.get("layers"), list) or len(entries) > MAX_LAYERS + 1:
        raise PullError("BAD_MANIFEST", "The manifest has no usable layer list.")
    layers: list[Layer] = []
    seen: set[str] = set()
    for entry in entries:
        if not isinstance(entry, dict):
            raise PullError("BAD_MANIFEST", "The manifest has a malformed layer.")
        digest, size, media = entry.get("digest"), entry.get("size"), entry.get("mediaType")
        if not isinstance(digest, str) or not _DIGEST.match(digest):
            raise PullError("BAD_MANIFEST", f"The manifest has an invalid digest: {str(digest)[:80]!r}.")
        if not isinstance(size, int) or isinstance(size, bool) or not 0 <= size <= MAX_LAYER_BYTES:
            raise PullError("BAD_MANIFEST", f"The manifest has an invalid size for {digest[:19]}.")
        if digest in seen:
            continue
        seen.add(digest)
        layers.append(Layer(digest, size, str(media or "")))
    return data, layers


def model_layer(layers: list[Layer]) -> Layer | None:
    return next((layer for layer in layers if layer.media_type == MODEL_MEDIA_TYPE), None)


# ------------------------------------------------------------------ http
def make_client(timeout: float = 60.0) -> Any:
    import httpx

    from noelle import __version__

    # No credentials, ever: blobs redirect to a CDN host that must not receive any.
    return httpx.Client(follow_redirects=True, headers={"User-Agent": f"noelle/{__version__}"},
                        timeout=httpx.Timeout(timeout, connect=20.0))


def _http_failure(status: int, what: str, ref: OllamaRef) -> PullError:
    if status == 404:
        return PullError("NOT_FOUND", f"{ref.display} was not found in the registry. Check the name and tag "
                                      "(for example llama3.2:3b).")
    if status in (401, 403):
        return PullError("GATED", f"The registry refused access to {ref.display}. Private or gated models "
                                  "cannot be downloaded here.")
    if status == 429:
        return PullError("RATE_LIMITED", f"The registry is rate limiting downloads of {what}. Try again later.")
    return PullError("NETWORK", f"The registry answered HTTP {status} for {what}.")


def fetch_manifest(client: Any, ref: OllamaRef) -> tuple[bytes, dict[str, Any], list[Layer]]:
    import httpx

    try:
        response = client.get(ref.manifest_url(), headers={"Accept": MANIFEST_ACCEPT})
    except httpx.TransportError as exc:
        raise PullError("NETWORK", f"Could not reach {ref.api_host}: {exc}") from exc
    if response.status_code != 200:
        raise _http_failure(response.status_code, "the manifest", ref)
    raw = response.content
    data, layers = parse_manifest(raw)
    return raw, data, layers


def fetch_config(client: Any, ref: OllamaRef, layer: Layer) -> dict[str, Any]:
    """The small config blob (format, family, size, quantization), verified against its digest."""
    import httpx

    if layer.size > MAX_CONFIG_BYTES:
        return {}
    try:
        response = client.get(ref.blob_url(layer.digest))
    except httpx.TransportError:
        return {}
    if response.status_code != 200 or "sha256:" + hashlib.sha256(response.content).hexdigest() != layer.digest:
        return {}
    try:
        data = json.loads(response.content.decode("utf-8"))
    except (UnicodeDecodeError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


# ------------------------------------------------------------------ layout
def blobs_dir(root: Path) -> Path:
    return root / "blobs"


def partial_dir(root: Path) -> Path:
    return root / PARTIAL_DIR


def partial_path(root: Path, ref: OllamaRef, layer: Layer) -> Path:
    """Where a layer downloads to (and resumes from)."""
    return partial_dir(root) / f"{layer.blob_name}.{ref.job_tag}.partial"


def ready_path(root: Path, ref: OllamaRef, layer: Layer) -> Path:
    """A downloaded and verified layer, waiting for the rest of the model."""
    return partial_dir(root) / f"{layer.blob_name}.{ref.job_tag}.ready"


def has_blob(root: Path, layer: Layer) -> bool:
    try:
        return (blobs_dir(root) / layer.blob_name).stat().st_size == layer.size
    except OSError:
        return False


def is_ready(root: Path, ref: OllamaRef, layer: Layer) -> bool:
    try:
        return ready_path(root, ref, layer).stat().st_size == layer.size
    except OSError:
        return False


def discard_partials(root: Path, ref: OllamaRef) -> int:
    """Delete this reference's staged layers (a cancelled download). Returns how many were removed."""
    removed = 0
    for pattern in (f"*.{ref.job_tag}.partial", f"*.{ref.job_tag}.ready"):
        for path in partial_dir(root).glob(pattern):
            try:
                path.unlink()
                removed += 1
            except OSError:
                continue
    try:
        partial_dir(root).rmdir()  # only when empty
    except OSError:
        pass
    return removed


def sweep_orphans(root: Path, keep_tags: set[str], *, older_than_s: float = 86400.0) -> int:
    """Delete staged files no queued download owns (an abandoned pull), once they are older than a day."""
    folder = partial_dir(root)
    if not folder.is_dir():
        return 0
    cutoff = time.time() - older_than_s
    removed = 0
    for path in folder.iterdir():
        parts = path.name.split(".")
        if len(parts) != 3 or parts[2] not in ("partial", "ready") or parts[1] in keep_tags:
            continue
        try:
            if path.is_file() and path.stat().st_mtime < cutoff:
                path.unlink()
                removed += 1
        except OSError:
            continue
    try:
        folder.rmdir()  # only when empty
    except OSError:
        pass
    return removed


def free_bytes(path: Path) -> int | None:
    probe = path
    while not probe.exists() and probe != probe.parent:
        probe = probe.parent
    try:
        return shutil.disk_usage(probe).free
    except OSError:
        return None


# ------------------------------------------------------------------ download
def _staged_size(root: Path, ref: OllamaRef, layer: Layer) -> int:
    try:
        return min(partial_path(root, ref, layer).stat().st_size, layer.size)
    except OSError:
        return 0


def _sha256_of(path: Path) -> tuple[Any, int]:
    digest = hashlib.sha256()
    size = 0
    with path.open("rb") as handle:
        while True:
            block = handle.read(CHUNK)
            if not block:
                break
            digest.update(block)
            size += len(block)
    return digest, size


def download_layer(client: Any, ref: OllamaRef, layer: Layer, root: Path, *, retries: int,
                   emit: Callable[[dict[str, Any]], None], sleep: Callable[[float], None] = time.sleep) -> None:
    """Fetch one layer into staging (resuming from what is there) and verify it."""
    import httpx

    staged = partial_path(root, ref, layer)
    staged.parent.mkdir(parents=True, exist_ok=True)
    attempt = 0
    while True:
        try:
            digest, have = _sha256_of(staged) if staged.exists() else (hashlib.sha256(), 0)
            if have > layer.size:  # longer than the layer: not ours to trust
                staged.unlink()
                digest, have = hashlib.sha256(), 0
            if have < layer.size:
                headers = {"Range": f"bytes={have}-"} if have else {}
                with client.stream("GET", ref.blob_url(layer.digest), headers=headers) as response:
                    if response.status_code == 416 and have:
                        staged.unlink()  # the server cannot continue this file: start again
                        continue
                    if response.status_code not in (200, 206):
                        failure = _http_failure(response.status_code, layer.label, ref)
                        if response.status_code < 500 and response.status_code != 429:
                            raise failure
                        raise httpx.TransportError(failure.message)
                    if response.status_code == 200 and have:  # range ignored: the body starts at byte 0
                        digest, have = hashlib.sha256(), 0
                        mode = "wb"
                    else:
                        mode = "ab" if have else "wb"
                    last = 0.0
                    with staged.open(mode) as handle:
                        for block in response.iter_bytes(CHUNK):
                            handle.write(block)
                            digest.update(block)
                            have += len(block)
                            if have > layer.size:
                                break
                            now = time.monotonic()
                            if now - last >= PROGRESS_INTERVAL_S:
                                last = now
                                emit({"type": "progress", "file": layer.label, "downloaded": have,
                                      "total": layer.size})
                        handle.flush()
                        os.fsync(handle.fileno())
            break
        except (httpx.TransportError, httpx.StreamError) as exc:
            attempt += 1
            if attempt > retries:
                raise PullError("NETWORK", f"Downloading {layer.label} failed after {retries} retries: {exc}") from exc
            wait = min(2.0 ** attempt, 30.0)
            emit({"type": "retry", "file": layer.label, "attempt": attempt, "wait_s": wait, "error": str(exc)[:300]})
            sleep(wait)
    if have != layer.size or "sha256:" + digest.hexdigest() != layer.digest:
        staged.unlink(missing_ok=True)
        emit({"type": "verify", "file": layer.label, "ok": False})
        raise PullError("INTEGRITY", f"{layer.label} did not match its checksum and was discarded. "
                                     "Press Resume to download it again.")
    emit({"type": "verify", "file": layer.label, "ok": True})
    os.replace(staged, ready_path(root, ref, layer))
    emit({"type": "file_done", "file": layer.label, "size": layer.size})


def install_layers(root: Path, ref: OllamaRef, layers: list[Layer]) -> None:
    """Move every verified layer into ``blobs/`` (the step just before the manifest is written)."""
    target_dir = blobs_dir(root)
    target_dir.mkdir(parents=True, exist_ok=True)
    for layer in layers:
        staged = ready_path(root, ref, layer)
        if has_blob(root, layer):  # shared with a model Ollama already has, or another download won the race
            staged.unlink(missing_ok=True)
            continue
        if not is_ready(root, ref, layer):
            raise PullError("INTEGRITY", f"{layer.label} is missing after the download. Press Resume to fetch it.")
        target = target_dir / layer.blob_name
        os.replace(staged, target)
        os.utime(target)  # a fresh time: Ollama only prunes unreferenced blobs older than an hour


def write_manifest(root: Path, ref: OllamaRef, raw: bytes) -> Path:
    from noelle.storage.atomic import atomic_write_bytes

    path = ref.manifest_path(root)
    path.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_bytes(path, raw, mode=0o644)  # readable by an Ollama service running as another user
    return path


def pull(ref: OllamaRef, root: Path, *, retries: int = 5, emit: Callable[[dict[str, Any]], None],
         client: Any = None, sleep: Callable[[float], None] = time.sleep) -> dict[str, Any]:
    """Download ``ref`` into ``root`` and return the ``done`` event."""
    own_client = client is None
    client = client or make_client()
    try:
        raw, _data, layers = fetch_manifest(client, ref)
        missing = [layer for layer in layers if not has_blob(root, layer) and not is_ready(root, ref, layer)]
        total = sum(layer.size for layer in layers)
        to_fetch = sum(layer.size for layer in missing)  # progress counts each layer from its first byte
        needed = sum(layer.size - _staged_size(root, ref, layer) for layer in missing)  # still to arrive
        emit({"type": "plan", "files": [{"name": layer.label, "size": layer.size, "cached": layer not in missing}
                                        for layer in layers],
              "total_bytes": total, "download_bytes": to_fetch, "target": str(root),
              "commit": "sha256:" + hashlib.sha256(raw).hexdigest(), "mode": "ollama"})
        free = free_bytes(root)
        if needed and free is not None and needed + DISK_MARGIN_BYTES > free:
            raise PullError("DISK_FULL", f"Not enough disk space for {ref.display}: it needs about "
                                         f"{needed / 1e9:.1f} GB and only {free / 1e9:.1f} GB is free on {root}.")
        for layer in sorted(missing, key=lambda item: item.size):  # small layers first: early failures are cheap
            download_layer(client, ref, layer, root, retries=retries, emit=emit, sleep=sleep)
        install_layers(root, ref, layers)
        manifest = write_manifest(root, ref, raw)
        discard_partials(root, ref)
        model = model_layer(layers)
        return {"type": "done", "path": str(blobs_dir(root)), "files": [layer.label for layer in layers],
                "total_bytes": total, "manifest": str(manifest), "reference": ref.display,
                "model_blob": model.blob_name if model else None}
    finally:
        if own_client:
            client.close()


def describe(reference: str, *, root: Path | None = None, client: Any = None) -> dict[str, Any]:
    """What downloading ``reference`` involves: sizes, format details and what is already on disk."""
    ref = parse_reference(reference)
    own_client = client is None
    client = client or make_client(30.0)
    try:
        _raw, _data, layers = fetch_manifest(client, ref)
        config = fetch_config(client, ref, layers[0])
    finally:
        if own_client:
            client.close()
    model = model_layer(layers)
    installed = bool(root and ref.installed(root))
    missing = sum(layer.size for layer in layers if not (root and has_blob(root, layer)))
    file_type = config.get("file_type")
    if not isinstance(file_type, str) or file_type.lower() in ("", "unknown"):
        from noelle.app.services.external_models import quant_from_name

        file_type = quant_from_name(ref.tag + ".gguf")  # hf.co/<user>/<repo>:<quant> names it in the tag
    return {"reference": ref.display, "scan_name": ref.scan_name, "total_bytes": sum(l.size for l in layers),
            "download_bytes": missing, "model_bytes": model.size if model else None, "gguf": model is not None,
            "format": config.get("model_format"), "family": config.get("model_family"),
            "parameters": config.get("model_type"), "quantization": file_type if isinstance(file_type, str) else None,
            "installed": installed, "layers": [{"label": l.label, "size": l.size} for l in layers]}


# ------------------------------------------------------------------ child entry point
def main(args: argparse.Namespace) -> int:
    from noelle.runtime.downloader import emit

    try:
        ref = parse_reference(args.repo_id)
    except ValueError as exc:
        emit({"type": "error", "code": "BAD_REQUEST", "message": str(exc)})
        return 1
    from noelle.app.services.external_models import ollama_root

    root = ollama_root(args.models_dir or None)
    log.info("pulling Ollama model %s into %s", ref.scan_name, root)
    try:
        done = pull(ref, root, retries=max(0, int(args.retries)), emit=emit)
    except PullError as exc:
        log.warning("Ollama pull of %s failed (%s): %s", ref.display, exc.code, exc.message)
        emit({"type": "error", "code": exc.code, "message": exc.message})
        return 1
    except PermissionError as exc:
        emit({"type": "error", "code": "PERMISSION",
              "message": f"Noelle cannot write to Ollama's model folder ({exc.filename or root}). Choose a "
                         "writable folder in Settings › Storage, or set OLLAMA_MODELS."})
        return 1
    except OSError as exc:
        import errno

        code = "DISK_FULL" if exc.errno == errno.ENOSPC else "STORAGE_ERROR"
        emit({"type": "error", "code": code, "message": f"Writing the model failed: {exc}"})
        return 1
    emit(done)
    log.info("Ollama pull of %s finished (%d bytes)", ref.display, done["total_bytes"])
    return 0
