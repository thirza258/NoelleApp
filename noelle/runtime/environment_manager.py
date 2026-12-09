"""Isolated runtime environments (``noelle env create|list|remove|verify``).

Each environment is a plain ``python -m venv`` under
``noelle.paths.environments_dir()/<name>/`` with a ``noelle-env.json`` manifest.
Packages come from *profiles* that mirror the optional-dependency groups in
``pyproject.toml``; ``base`` is always installed. The Noelle package itself is
not installed into the environment: workers started from it find the source
tree through ``PYTHONPATH`` (see :func:`noelle.runtime.client.build_worker_env`).

pip always runs headless (``python -m pip install --disable-pip-version-check
--no-input ...``); its output is streamed line by line to a progress callback
and the process is terminated when the caller's stop event is set.

Safe to import from the desktop shell: no torch, no Qt.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterable

from noelle import __version__, paths
from noelle.runtime.errors import Cancelled

MANIFEST_NAME = "noelle-env.json"
VERIFY_MARKER = "NOELLE_VERIFY"
_NAME_RE = re.compile(r"[A-Za-z0-9_.-]{1,64}")

OnLine = Callable[[str], None]


class EnvironmentManagerError(RuntimeError):
    """A user-facing failure (bad name, unknown profile, pip error, ...)."""


@dataclass(frozen=True)
class Profile:
    name: str
    description: str
    requirements: tuple[str, ...]
    modules: tuple[str, ...]  # top-level import names checked by verify_environment
    requires: str | None = None  # None | "apple_silicon" | "cuda_platform" | "pinned_torch"
    #: False for profiles that must never be installed into Noelle's own Python (exact PyTorch pins,
    #: direct-URL packages). They have no ``pyproject.toml`` extra; the others mirror one.
    pyproject_extra: bool = True
    #: Bridge-only environment: an engine runs this environment's interpreter as a child process and
    #: the worker itself never runs from it, so the profile cannot be combined with other profiles.
    sidecar: bool = False
    #: Newest CPython the pinned wheels support (PyTorch 2.7/2.8 publish no cp314 wheels).
    python_max: tuple[int, int] | None = None
    #: Requirements that replace same-named entries on Linux/Windows machines with an NVIDIA driver.
    cuda_requirements: tuple[str, ...] = ()
    #: Extra package index that serves ``cuda_requirements`` (PyTorch's CUDA wheel index).
    cuda_index_url: str | None = None


# Stable Audio 3 is not on PyPI. Pin Stability AI's repository to a reviewed commit and install it
# from the GitHub archive, which needs no git executable (Windows rarely has one).
STABLE_AUDIO_ARCHIVE = ("https://github.com/Stability-AI/stable-audio-3/archive/"
                        "4007b6f2987bcb760626c2b4ae3e3541753984e9.zip")
TORCH_CUDA_INDEX = "https://download.pytorch.org/whl/cu128"

# Mirrors [project.optional-dependencies] in pyproject.toml (a unit test keeps them in sync), except the
# profiles with ``pyproject_extra=False``. Environment markers are resolved here instead: "mlx" is refused
# off Apple Silicon.
PROFILES: dict[str, Profile] = {
    p.name: p
    for p in (
        Profile("base", "Inference runtime: PyTorch, transformers and the worker's IPC dependencies.",
                ("torch>=2.4", "transformers>=4.50", "accelerate>=1.0", "safetensors>=0.4", "numpy>=1.26",
                 "pillow>=10", "soundfile>=0.12", "pyzmq>=26", "psutil>=5.9", "huggingface_hub>=1.0",
                 "keyring>=25", "pyyaml>=6", "httpx>=0.27",
                 "tzdata>=2024.1; sys_platform == 'win32'"),
                ("torch", "transformers", "accelerate", "safetensors", "numpy", "PIL", "soundfile", "zmq",
                 "psutil", "huggingface_hub", "keyring", "yaml", "httpx")),
        Profile("diffusion", "Text-to-image and image-to-image pipelines (diffusers).",
                ("diffusers>=0.30",), ("diffusers",)),
        Profile("rag", "Document chat: sentence embeddings, PDF/DOCX readers and the sqlite-vec index.",
                ("sentence-transformers>=3.0", "pypdf>=4.0", "python-docx>=1.1", "sqlite-vec>=0.1.6"),
                ("sentence_transformers", "pypdf", "docx", "sqlite_vec")),
        Profile("server", "OpenAI-compatible local REST server.",
                ("fastapi>=0.110", "uvicorn[standard]>=0.30", "tornado>=6.1"), ("fastapi", "uvicorn")),
        Profile("peft", "LoRA adapters.", ("peft>=0.12",), ("peft",)),
        Profile("training", "Local fine-tuning: TRL SFT with PEFT LoRA (add cuda-quant for QLoRA).",
                ("torch>=2.4", "transformers>=4.50", "datasets>=3.0", "accelerate>=1.0", "peft>=0.12",
                 "trl>=0.12", "safetensors>=0.4"),
                ("torch", "transformers", "datasets", "accelerate", "peft", "trl")),
        Profile("mlx", "Apple Silicon 4-bit inference and quantization (MLX).",
                ("mlx>=0.20", "mlx-lm>=0.20"), ("mlx", "mlx_lm"), requires="apple_silicon"),
        Profile("cuda-quant", "CUDA-only quantization backends: bitsandbytes, GPTQModel, AutoAWQ.",
                ("bitsandbytes>=0.43", "gptqmodel>=1.0", "autoawq>=0.2"), ("bitsandbytes", "gptqmodel", "awq"),
                requires="cuda_platform"),
        Profile("gguf", "GGUF models through llama.cpp (llama-cpp-python, gguf).",
                ("llama-cpp-python>=0.3", "gguf>=0.10"), ("llama_cpp", "gguf")),
        Profile("kokoro", "Kokoro text-to-speech (also needs the espeak-ng system package).",
                ("kokoro>=0.9.2", "misaki>=0.9"), ("kokoro", "misaki")),
        Profile("faster-whisper", "faster-whisper speech recognition (CTranslate2).",
                ("faster-whisper>=1.1",), ("faster_whisper",)),
        Profile("model2vec", "Model2Vec static embeddings.",
                ("model2vec>=0.3",), ("model2vec",)),
        # OmniVoice's card pins torch/torchaudio 2.8.0 (+cu128 builds on NVIDIA). It never goes into
        # Noelle's own Python: it gets a dedicated environment that only its bridge process runs.
        Profile("omnivoice", "OmniVoice zero-shot text-to-speech in its own environment (the model card pins "
                "PyTorch 2.8; the model weights are CC-BY-NC, non-commercial).",
                ("torch==2.8.0", "torchaudio==2.8.0", "omnivoice>=0.2"), ("torch", "torchaudio", "omnivoice"),
                requires="pinned_torch", pyproject_extra=False, sidecar=True, python_max=(3, 13),
                cuda_requirements=("torch==2.8.0+cu128", "torchaudio==2.8.0+cu128"),
                cuda_index_url=TORCH_CUDA_INDEX),
        # stable-audio-3 pins torch==2.7.1 and is only published on GitHub: a worker environment of its
        # own (like kokoro), never an extra of Noelle itself.
        Profile("stable-audio", "Stable Audio 3 text-to-audio sound effects (Stability AI's stable-audio-3 "
                "library, which pins PyTorch 2.7.1).",
                (f"stable-audio-3 @ {STABLE_AUDIO_ARCHIVE}", "torch==2.7.1", "torchaudio==2.7.1"),
                ("stable_audio_3",), requires="pinned_torch", pyproject_extra=False, python_max=(3, 13),
                cuda_requirements=("torch==2.7.1+cu128", "torchaudio==2.7.1+cu128"),
                cuda_index_url=TORCH_CUDA_INDEX),
    )
}


# ---------------------------------------------------------------------------
# names, profiles, paths
# ---------------------------------------------------------------------------


def validate_name(name: str) -> str:
    """Return ``name`` if it is a safe folder name (``^[A-Za-z0-9_.-]{1,64}$``, not only dots)."""
    if not isinstance(name, str) or not _NAME_RE.fullmatch(name) or set(name) == {"."}:
        raise EnvironmentManagerError(
            f"Invalid environment name {name!r}: use 1-64 letters, digits, '.', '_' or '-'.")
    return name


def is_apple_silicon() -> bool:
    return sys.platform == "darwin" and platform.machine() == "arm64"


def has_pinned_torch_wheels() -> bool:
    """True where PyTorch 2.7/2.8 publish wheels: Apple Silicon, Linux x86-64/arm64, Windows x86-64."""
    machine = platform.machine().lower()
    if sys.platform == "darwin":
        return machine == "arm64"
    if sys.platform == "win32":
        return machine in ("amd64", "x86_64")
    if sys.platform.startswith("linux"):
        return machine in ("x86_64", "amd64", "aarch64", "arm64")
    return False


def cuda_wheels_wanted() -> bool:
    """Install PyTorch's CUDA builds: x86-64 Linux/Windows with an NVIDIA driver (``nvidia-smi`` on PATH).

    The ``+cu128`` builds the pinned profiles name exist for x86-64 only; arm64 Linux uses PyPI's wheels.
    """
    if not (sys.platform == "win32" or sys.platform.startswith("linux")):
        return False
    if platform.machine().lower() not in ("x86_64", "amd64"):
        return False
    return shutil.which("nvidia-smi") is not None


def _profile_supported(profile: Profile) -> str | None:
    """Return why ``profile`` cannot be installed on this machine, or None."""
    if profile.requires == "apple_silicon" and not is_apple_silicon():
        return f"The '{profile.name}' profile needs an Apple Silicon Mac."
    if profile.requires == "cuda_platform" and sys.platform == "darwin":
        return f"The '{profile.name}' profile needs an NVIDIA CUDA GPU (Linux or Windows); macOS has no CUDA."
    if profile.requires == "pinned_torch" and not has_pinned_torch_wheels():
        return (f"The '{profile.name}' profile pins a PyTorch release that has no wheels for this machine: it "
                "needs an Apple Silicon Mac, a 64-bit Linux PC or a 64-bit Intel/AMD Windows PC.")
    return None


def resolve_profiles(names: Iterable[str] | None) -> list[str]:
    """Validate profile names, always include ``base`` and return them in canonical order."""
    wanted = {"base"}
    for raw in names or ():
        for name in str(raw).split(","):
            name = name.strip()
            if not name:
                continue
            if name not in PROFILES:
                raise EnvironmentManagerError(
                    f"Unknown profile '{name}'. Choose from: {', '.join(PROFILES)}.")
            wanted.add(name)
    for name in wanted:
        reason = _profile_supported(PROFILES[name])
        if reason:
            raise EnvironmentManagerError(reason)
    sidecars = [name for name in PROFILES if name in wanted and PROFILES[name].sidecar]
    if sidecars and len(wanted - {"base"}) > 1:
        name = sidecars[0]
        raise EnvironmentManagerError(
            f"The '{name}' profile builds a dedicated engine environment and cannot be combined with other "
            f"profiles. Create it on its own: noelle env create {name} --profile {name}")
    return [name for name in PROFILES if name in wanted]


def requirement_name(requirement: str) -> str:
    """Normalised project name of a requirement string (``torch==2.8.0+cu128`` -> ``torch``)."""
    match = re.match(r"\s*([A-Za-z0-9][A-Za-z0-9._-]*)", requirement)
    name = match.group(1) if match else requirement.strip()
    return re.sub(r"[-_.]+", "-", name).lower()


def _profile_requirements(profile: Profile, cuda: bool) -> list[str]:
    if not (cuda and profile.cuda_requirements):
        return list(profile.requirements)
    replacements = {requirement_name(req): req for req in profile.cuda_requirements}
    reqs = [replacements.pop(requirement_name(req), req) for req in profile.requirements]
    return reqs + list(replacements.values())


def requirements_for(profiles: Iterable[str], *, cuda: bool | None = None) -> list[str]:
    """Requirements of ``profiles`` (plus ``base``), one entry per project.

    A later profile's entry replaces an earlier one in place, so an exact pin such as
    ``torch==2.8.0`` supersedes base's ``torch>=2.4`` instead of reaching pip twice.
    ``cuda`` (default: :func:`cuda_wheels_wanted`) swaps in the profiles' CUDA builds.
    """
    use_cuda = cuda_wheels_wanted() if cuda is None else cuda
    reqs: list[str] = []
    positions: dict[str, int] = {}
    for name in resolve_profiles(profiles):
        for req in _profile_requirements(PROFILES[name], use_cuda):
            key = requirement_name(req)
            if key in positions:
                reqs[positions[key]] = req
            else:
                positions[key] = len(reqs)
                reqs.append(req)
    return reqs


def extra_index_urls_for(profiles: Iterable[str], *, cuda: bool | None = None) -> list[str]:
    """Package indexes the profiles' CUDA builds come from (empty without an NVIDIA GPU)."""
    use_cuda = cuda_wheels_wanted() if cuda is None else cuda
    urls: list[str] = []
    if not use_cuda:
        return urls
    for name in resolve_profiles(profiles):
        url = PROFILES[name].cuda_index_url
        if url and PROFILES[name].cuda_requirements and url not in urls:
            urls.append(url)
    return urls


def python_cap_for(profiles: Iterable[str]) -> tuple[int, int] | None:
    """The newest CPython every chosen profile supports, or None when any version works."""
    caps = [PROFILES[name].python_max for name in resolve_profiles(profiles) if PROFILES[name].python_max]
    return min(caps) if caps else None


def modules_for(profiles: Iterable[str]) -> list[str]:
    mods: list[str] = []
    for name in profiles:
        profile = PROFILES.get(name)
        for mod in profile.modules if profile else ():
            if mod not in mods:
                mods.append(mod)
    return mods


def env_dir(name: str) -> Path:
    return paths.environments_dir() / validate_name(name)


def python_path(env_root: Path) -> Path:
    """Interpreter inside a venv folder (``bin/python`` or ``Scripts/python.exe``)."""
    if os.name == "nt":
        return env_root / "Scripts" / "python.exe"
    return env_root / "bin" / "python"


def python_for(name: str) -> Path:
    """Interpreter of environment ``name``; raises if the environment does not exist."""
    root = env_dir(name)
    python = python_path(root)
    if not root.is_dir():
        raise EnvironmentManagerError(f"Environment '{name}' does not exist.")
    if not python.exists():
        raise EnvironmentManagerError(f"Environment '{name}' has no Python interpreter at {python}.")
    return python


def default_base_python() -> str:
    """Interpreter used for ``-m venv`` when none is given."""
    if not getattr(sys, "frozen", False):
        return sys.executable
    for candidate in ("python3.13", "python3.12", "python3.11", "python3"):
        found = shutil.which(candidate)
        if found:
            return found
    raise EnvironmentManagerError("No Python 3.11+ interpreter found on PATH; pass --python.")


# ---------------------------------------------------------------------------
# manifests
# ---------------------------------------------------------------------------


def read_manifest(env_root: Path) -> dict[str, Any] | None:
    try:
        data = json.loads((env_root / MANIFEST_NAME).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def write_manifest(env_root: Path, manifest: dict[str, Any]) -> None:
    from noelle.storage import atomic

    # A unique temporary name per writer (two writers used to share ".noelle-env.json.tmp"), fsynced.
    atomic.atomic_write_text(env_root / MANIFEST_NAME, json.dumps(manifest, indent=2, sort_keys=True))


def _describe(env_root: Path, manifest: dict[str, Any] | None) -> dict[str, Any]:
    data = manifest or {}
    return {
        "name": env_root.name,
        "path": str(env_root),
        "python": str(python_path(env_root)),
        "profiles": list(data.get("profiles") or []),
        "created_at": data.get("created_at"),
        "verified": bool(data.get("verified", False)),
        "torch_version": data.get("torch_version"),
        "device": data.get("device"),
        "status": "ready" if manifest else "incomplete",
    }


def list_environments() -> list[dict[str, Any]]:
    """Every environment folder, including incomplete ones (``status == "incomplete"``)."""
    root = paths.environments_dir()
    if not root.is_dir():
        return []
    out = []
    for child in sorted(root.iterdir(), key=lambda p: p.name.lower()):
        if not child.is_dir() or not _NAME_RE.fullmatch(child.name):
            continue
        out.append(_describe(child, read_manifest(child)))
    return out


def find_profile_environment(profile: str) -> dict[str, Any] | None:
    """The environment an engine should use for ``profile``: ready, with an interpreter, matched by profile.

    Environments are matched by the profiles in their manifest, never by name (the UI names them
    ``auto-<engine>``; the CLI lets users pick any name). Verified environments win, then the newest.
    Verification is not required: frozen builds cannot import Noelle inside an environment.
    """
    try:
        rows = list_environments()
    except OSError:
        return None
    candidates = [row for row in rows if row["status"] == "ready" and profile in row["profiles"]
                  and Path(row["python"]).is_file()]
    if not candidates:
        return None
    candidates.sort(key=lambda row: (bool(row.get("verified")), float(row.get("created_at") or 0.0)),
                    reverse=True)
    return candidates[0]


def sidecar_python(profile: str) -> Path | None:
    """Interpreter of the dedicated environment for ``profile``, or None when it has not been built."""
    row = find_profile_environment(profile)
    return Path(row["python"]) if row else None


def remove_environment(name: str) -> bool:
    """Delete environment ``name``; False if it does not exist."""
    root = paths.environments_dir()
    target = env_dir(name)
    if not target.exists() and not target.is_symlink():
        return False
    if target.is_symlink() or target.resolve().parent != root.resolve():
        raise EnvironmentManagerError(f"Refusing to remove {target}: it is not inside {root}.")
    if not ((target / MANIFEST_NAME).is_file() or (target / "pyvenv.cfg").is_file()):
        raise EnvironmentManagerError(f"Refusing to remove {target}: it is not a Noelle environment.")
    shutil.rmtree(target)
    return True


# ---------------------------------------------------------------------------
# subprocesses
# ---------------------------------------------------------------------------


def _terminate(proc: subprocess.Popen[str], grace: float = 5.0) -> None:
    """Terminate ``proc`` and its process group (pip spawns build helpers)."""
    if proc.poll() is not None:
        return
    try:
        if os.name == "posix":
            os.killpg(proc.pid, signal.SIGTERM)
        else:
            proc.terminate()
    except OSError:
        pass
    try:
        proc.wait(timeout=grace)
    except subprocess.TimeoutExpired:
        try:
            if os.name == "posix":
                os.killpg(proc.pid, signal.SIGKILL)
            else:
                proc.kill()
        except OSError:
            pass
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            pass  # it is out of our hands (e.g. uninterruptible I/O); do not mask the caller's error


def run_streaming(cmd: list[str], *, on_line: OnLine | None = None, stop_event: threading.Event | None = None,
                  env: dict[str, str] | None = None, cwd: str | os.PathLike[str] | None = None,
                  tail_lines: int = 40) -> tuple[int, list[str]]:
    """Run ``cmd`` headless and stream its merged stdout/stderr lines to ``on_line``.

    ``\\r``-terminated progress-bar updates count as lines. When ``stop_event`` is
    set the process group is terminated and :class:`Cancelled` is raised; any
    other exception (including KeyboardInterrupt) also terminates the process.
    Returns ``(exit_code, last_lines)``.
    """
    extra: dict[str, Any] = {"start_new_session": True} if os.name == "posix" else {}
    if sys.platform == "win32":
        extra["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000)
    proc = subprocess.Popen([str(part) for part in cmd], stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            stdin=subprocess.DEVNULL, text=True, encoding="utf-8", errors="replace", bufsize=1,
                            env=env, cwd=cwd, **extra)
    tail: deque[str] = deque(maxlen=tail_lines)
    finished = threading.Event()
    stopped = threading.Event()

    def watch() -> None:
        assert stop_event is not None
        while not finished.is_set():
            if stop_event.wait(0.1):
                stopped.set()
                _terminate(proc)
                return

    watcher = threading.Thread(target=watch, name="noelle-proc-watch", daemon=True) if stop_event else None
    if watcher:
        watcher.start()
    try:
        assert proc.stdout is not None
        for raw in proc.stdout:
            line = raw.rstrip("\r\n")
            tail.append(line)
            if on_line is not None:
                on_line(line)
        code = proc.wait()
    finally:
        finished.set()
        if proc.poll() is None:
            _terminate(proc)
        if proc.stdout is not None:
            proc.stdout.close()
        if watcher:
            watcher.join(timeout=10)
    if stopped.is_set():
        raise Cancelled("Stopped by the user.")
    return code, list(tail)


def pip_install_command(python: str | os.PathLike[str], requirements: Iterable[str], *,
                        extra_index_urls: Iterable[str] = ()) -> list[str]:
    """Headless ``pip install`` invocation for the environment's interpreter."""
    cmd = [str(python), "-m", "pip", "install", "--disable-pip-version-check", "--no-input",
           "--progress-bar", "off"]
    for url in extra_index_urls:
        cmd += ["--extra-index-url", str(url)]
    return cmd + list(requirements)


def _interpreter_version(python: str) -> tuple[int, int] | None:
    """``(major, minor)`` of an interpreter, or None when it cannot be asked."""
    kwargs: dict[str, Any] = {}
    if sys.platform == "win32":
        kwargs["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000)
    try:
        result = subprocess.run([str(python), "-c", "import sys; print(sys.version_info[0], sys.version_info[1])"],
                                capture_output=True, text=True, timeout=60, stdin=subprocess.DEVNULL,
                                env=_pip_env(), **kwargs)
        major, minor = result.stdout.split()[:2]
        return int(major), int(minor)
    except Exception:  # noqa: BLE001 - an unknown version must not block creation; pip reports the real error
        return None


def _py_launcher(major: int, minor: int) -> str | None:
    """Interpreter path the Windows ``py`` launcher picks for ``-major.minor``."""
    launcher = shutil.which("py")
    if not launcher:
        return None
    kwargs: dict[str, Any] = {}
    if sys.platform == "win32":
        kwargs["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000)
    try:
        result = subprocess.run([launcher, f"-{major}.{minor}", "-c", "import sys; print(sys.executable)"],
                                capture_output=True, text=True, timeout=60, stdin=subprocess.DEVNULL, **kwargs)
    except Exception:  # noqa: BLE001 - no launcher, no such version
        return None
    path = result.stdout.strip()
    return path if result.returncode == 0 and path and Path(path).exists() else None


def _compatible_python(cap: tuple[int, int]) -> str | None:
    """The newest Python 3.11+ on PATH that is no newer than ``cap`` (pinned wheels stop there)."""
    for minor in range(cap[1], 10, -1):
        candidates = [shutil.which(f"python{cap[0]}.{minor}")]
        if sys.platform == "win32":
            candidates.append(_py_launcher(cap[0], minor))
        for candidate in candidates:
            if candidate and _interpreter_version(candidate) == (cap[0], minor):
                return candidate
    return None


def venv_command(python: str | os.PathLike[str], target: Path, *, with_pip: bool = True) -> list[str]:
    cmd = [str(python), "-m", "venv", str(target)]
    if not with_pip:
        cmd.append("--without-pip")
    return cmd


def _pip_env() -> dict[str, str]:
    env = dict(os.environ)
    for key in ("PIP_USER", "PIP_TARGET", "PIP_PREFIX", "PYTHONHOME", "PYTHONPATH", "VIRTUAL_ENV"):
        env.pop(key, None)
    env.update(PIP_NO_INPUT="1", PIP_DISABLE_PIP_VERSION_CHECK="1", PYTHONUNBUFFERED="1")
    return env


def create_venv(target: Path, *, python: str | None = None, with_pip: bool = True, on_line: OnLine | None = None,
                stop_event: threading.Event | None = None) -> Path:
    """``python -m venv target``; returns the new interpreter path."""
    base = python or default_base_python()
    code, tail = run_streaming(venv_command(base, target, with_pip=with_pip), on_line=on_line,
                               stop_event=stop_event, env=_pip_env())
    if code != 0:
        raise EnvironmentManagerError(f"python -m venv failed (exit code {code}): {_last(tail)}")
    interpreter = python_path(target)
    if not interpreter.exists():
        raise EnvironmentManagerError(f"python -m venv did not create {interpreter}.")
    return interpreter


def _last(lines: list[str]) -> str:
    return next((line.strip() for line in reversed(lines) if line.strip()), "no output")


# ---------------------------------------------------------------------------
# create / verify
# ---------------------------------------------------------------------------


def create_environment(name: str, profiles: Iterable[str] | None, *, python: str | None = None,
                       progress: OnLine | None = None, stop_event: threading.Event | None = None) -> dict[str, Any]:
    """Create a venv named ``name`` and pip-install the requested profiles into it.

    A failed or cancelled creation removes the half-built folder.
    """
    name = validate_name(name)
    chosen = resolve_profiles(profiles)
    cuda = cuda_wheels_wanted()
    requirements = requirements_for(chosen, cuda=cuda)
    indexes = extra_index_urls_for(chosen, cuda=cuda)
    root = paths.environments_dir()
    target = root / name
    if target.exists() or target.is_symlink():
        raise EnvironmentManagerError(f"Environment '{name}' already exists at {target}.")
    base = python or default_base_python()
    if os.sep not in base and not Path(base).exists():
        base = shutil.which(base) or base
    if not Path(base).exists():
        raise EnvironmentManagerError(f"Python interpreter not found: {base}")
    say = progress or (lambda _line: None)
    cap = python_cap_for(chosen)
    if cap is not None:
        version = _interpreter_version(base)
        if version is not None and version > cap and python is None:
            alternative = _compatible_python(cap)  # the default interpreter is too new: look for one that fits
            if alternative:
                say(f"Python {version[0]}.{version[1]} is too new for the pinned PyTorch wheels; using {alternative}")
                base, version = alternative, _interpreter_version(alternative)
        if version is not None and version > cap:
            raise EnvironmentManagerError(
                f"The {', '.join(p for p in chosen if PROFILES[p].python_max)} profile needs Python "
                f"{cap[0]}.{cap[1]} or older (its pinned PyTorch has no wheels for Python {version[0]}.{version[1]}). "
                f"Install Python {cap[0]}.{cap[1]}, or pass an older interpreter with --python.")
    root.mkdir(parents=True, exist_ok=True)
    started = time.time()
    try:
        say(f"Creating virtual environment '{name}' with {base}")
        interpreter = create_venv(target, python=base, on_line=say, stop_event=stop_event)
        say(f"Installing profiles {', '.join(chosen)}: {' '.join(requirements)}")
        if indexes:
            say(f"Using the extra package index {', '.join(indexes)} for PyTorch's CUDA builds")
            command = pip_install_command(interpreter, requirements, extra_index_urls=indexes)
        else:
            command = pip_install_command(interpreter, requirements)
        code, tail = run_streaming(command, on_line=say, stop_event=stop_event, env=_pip_env())
        if code != 0:
            raise EnvironmentManagerError(f"pip install failed (exit code {code}): {_last(tail)}")
        manifest = {
            "name": name,
            "path": str(target),
            "python": str(interpreter),
            "base_python": base,
            "profiles": chosen,
            "requirements": requirements,
            "extra_index_urls": indexes,
            "sidecar": any(PROFILES[profile].sidecar for profile in chosen),
            "created_at": started,
            "install_seconds": round(time.time() - started, 1),
            "verified": False,
            "verified_at": None,
            "torch_version": None,
            "device": None,
            "noelle_version": __version__,
            "platform": f"{sys.platform}-{platform.machine()}",
        }
        write_manifest(target, manifest)
    except BaseException:
        shutil.rmtree(target, ignore_errors=True)
        raise
    say(f"Environment '{name}' is ready at {target}")
    return _describe(target, manifest)


# ---------------------------------------------------------------------------
# lockfiles: export an environment exactly, rebuild it elsewhere
# ---------------------------------------------------------------------------

LOCK_FORMAT = 1


def freeze(python: str | os.PathLike[str], timeout: float = 120.0) -> list[str]:
    """``pip freeze`` of an interpreter, without editable/local installs of Noelle itself."""
    kwargs: dict[str, Any] = {}
    if sys.platform == "win32":
        kwargs["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000)
    result = subprocess.run([str(python), "-m", "pip", "freeze", "--disable-pip-version-check"], capture_output=True,
                            text=True, timeout=timeout, env=_pip_env(), **kwargs)
    if result.returncode != 0:
        raise EnvironmentManagerError(f"pip freeze failed: {_last(result.stderr.splitlines())}")
    pins = []
    for line in result.stdout.splitlines():
        line = line.strip()
        if not line or line.startswith(("#", "-e ", "--")):
            continue
        if line.lower().split("==")[0].split(" @ ")[0].strip() in ("noelle", "noelle-studio"):
            continue  # the app ships with the environment's runner; never pin it from a local checkout
        pins.append(line)
    return pins


def export_environment(name: str) -> dict[str, Any]:
    """A lock document (``noelle-env.yaml``): Python, platform, profiles and every pinned package."""
    name = validate_name(name)
    root = env_dir(name)
    manifest = read_manifest(root)
    if manifest is None:
        raise EnvironmentManagerError(f"No environment named '{name}'.")
    interpreter = python_for(name)
    kwargs: dict[str, Any] = {}
    if sys.platform == "win32":
        kwargs["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000)
    version = subprocess.run([str(interpreter), "-c", "import sys; print(sys.version.split()[0])"],
                             capture_output=True, text=True, timeout=60, **kwargs).stdout.strip()
    return {
        "noelle_environment": LOCK_FORMAT,
        "name": name,
        "python": version or None,
        "platform": manifest.get("platform"),
        "profiles": manifest.get("profiles") or [],
        "torch": manifest.get("torch_version"),
        "device": manifest.get("device"),
        "noelle": __version__,
        "exported_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "packages": freeze(interpreter),
    }


def lock_text(lock: dict[str, Any]) -> str:
    import yaml

    return "# Noelle runtime environment lockfile — rebuild with: noelle env import <this file>\n" + yaml.safe_dump(
        lock, sort_keys=False, allow_unicode=True)


def read_lock(path: str | os.PathLike[str]) -> dict[str, Any]:
    import yaml

    data = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, dict) or data.get("noelle_environment") != LOCK_FORMAT:
        raise EnvironmentManagerError(f"{path} is not a Noelle environment lockfile.")
    packages = data.get("packages")
    if not isinstance(packages, list) or not all(isinstance(p, str) for p in packages):
        raise EnvironmentManagerError("The lockfile has no valid 'packages' list.")
    for package in packages:
        if package.startswith(("-", "git+", "http:", "https:", "file:")) or " @ " in package:
            raise EnvironmentManagerError(f"Refusing a non-index requirement in the lockfile: {package!r}")
    return data


def create_from_lock(path: str | os.PathLike[str], *, name: str | None = None, python: str | None = None,
                     progress: OnLine | None = None, stop_event: threading.Event | None = None) -> dict[str, Any]:
    """Create an environment with exactly the packages pinned in a lockfile."""
    lock = read_lock(path)
    name = validate_name(name or str(lock.get("name") or "imported"))
    target = paths.environments_dir() / name
    if target.exists() or target.is_symlink():
        raise EnvironmentManagerError(f"Environment '{name}' already exists at {target}.")
    current = f"{sys.platform}-{platform.machine()}"
    say = progress or (lambda _line: None)
    if lock.get("platform") and lock["platform"] != current:
        say(f"Note: the lockfile was exported on {lock['platform']}; this machine is {current}.")
    base = python or default_base_python()
    paths.environments_dir().mkdir(parents=True, exist_ok=True)
    started = time.time()
    try:
        say(f"Creating virtual environment '{name}' with {base}")
        interpreter = create_venv(target, python=base, on_line=say, stop_event=stop_event)
        requirements = target / "noelle-lock-requirements.txt"
        requirements.write_text("\n".join(lock["packages"]) + "\n", encoding="utf-8")
        say(f"Installing {len(lock['packages'])} pinned packages")
        code, tail = run_streaming([str(interpreter), "-m", "pip", "install", "--disable-pip-version-check",
                                    "--no-input", "-r", str(requirements)], on_line=say, stop_event=stop_event,
                                   env=_pip_env())
        if code != 0:
            raise EnvironmentManagerError(f"pip install failed (exit code {code}): {_last(tail)}")
        manifest = {"name": name, "path": str(target), "python": str(interpreter), "base_python": base,
                    "profiles": list(lock.get("profiles") or []), "requirements": list(lock["packages"]),
                    "created_at": started, "install_seconds": round(time.time() - started, 1), "verified": False,
                    "verified_at": None, "torch_version": None, "device": None, "noelle_version": __version__,
                    "platform": current, "imported_from": str(path)}
        write_manifest(target, manifest)
    except BaseException:
        shutil.rmtree(target, ignore_errors=True)
        raise
    say(f"Environment '{name}' is ready at {target}")
    return _describe(target, manifest)


_VERIFY_SCRIPT = r"""
import importlib.util, json, sys
report = {"python_version": sys.version.split()[0], "executable": sys.executable, "errors": []}
modules = json.loads(sys.argv[1]) if len(sys.argv) > 1 else []
report["missing_modules"] = [m for m in modules if importlib.util.find_spec(m) is None]
try:
    import torch
    report["torch_version"] = torch.__version__
    if torch.cuda.is_available():
        device = "cuda"
    elif getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        device = "mps"
    else:
        device = "cpu"
    x = torch.ones((64, 64), device=device)
    value = float((x @ x).sum().item())
    report["device"] = device
    report["tensor_ok"] = abs(value - 64.0 ** 3) < 1e-3
except Exception as exc:
    report["tensor_ok"] = False
    report["errors"].append("torch: %s: %s" % (type(exc).__name__, exc))
try:
    import noelle
    import noelle.runtime.protocol
    report["noelle_version"] = getattr(noelle, "__version__", None)
    report["noelle_ok"] = True
except Exception as exc:
    report["noelle_ok"] = False
    report["errors"].append("noelle: %s: %s" % (type(exc).__name__, exc))
print("NOELLE_VERIFY " + json.dumps(report), flush=True)
"""


def verify_environment(name: str, *, timeout: float = 600.0) -> dict[str, Any]:
    """Run the environment's interpreter: import torch, allocate a tensor, import noelle.

    Updates the manifest (``verified``, ``torch_version``, ``device``) and returns
    the report: ``{name, verified, python_version, torch_version, device,
    tensor_ok, noelle_ok, missing_modules, errors, verified_at}``.
    """
    from noelle.runtime.client import build_worker_env

    interpreter = python_for(name)
    root = env_dir(name)
    manifest = read_manifest(root)
    modules = modules_for((manifest or {}).get("profiles") or ["base"])
    env = build_worker_env(None, offline=True)
    kwargs: dict[str, Any] = {}
    if sys.platform == "win32":
        kwargs["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000)
    try:
        proc = subprocess.run([str(interpreter), "-c", _VERIFY_SCRIPT, json.dumps(modules)], capture_output=True,
                              text=True, encoding="utf-8", errors="replace", timeout=timeout, env=env,
                              stdin=subprocess.DEVNULL, **kwargs)
        stdout, stderr, code = proc.stdout, proc.stderr, proc.returncode
    except subprocess.TimeoutExpired:
        stdout, stderr, code = "", f"verification timed out after {timeout:.0f}s", -1
    except OSError as exc:
        stdout, stderr, code = "", f"could not run {interpreter}: {exc}", -1
    report: dict[str, Any] = {}
    for line in stdout.splitlines():
        if line.startswith(VERIFY_MARKER + " "):
            try:
                report = json.loads(line[len(VERIFY_MARKER) + 1:])
            except ValueError:
                report = {}
    errors = list(report.get("errors") or [])
    if not report:
        errors.append(f"verification script failed (exit code {code}): {_last(stderr.splitlines())}")
    missing = list(report.get("missing_modules") or [])
    if missing:
        errors.append(f"missing modules: {', '.join(missing)}")
    verified = bool(report.get("tensor_ok")) and bool(report.get("noelle_ok")) and not missing
    result = {
        "name": name,
        "verified": verified,
        "python_version": report.get("python_version"),
        "torch_version": report.get("torch_version"),
        "device": report.get("device"),
        "tensor_ok": bool(report.get("tensor_ok")),
        "noelle_ok": bool(report.get("noelle_ok")),
        "missing_modules": missing,
        "errors": errors,
        "verified_at": time.time(),
    }
    if manifest is not None:
        manifest.update(verified=verified, verified_at=result["verified_at"], torch_version=result["torch_version"],
                        device=result["device"], python_version=result["python_version"])
        write_manifest(root, manifest)
    return result


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _format_table(rows: list[dict[str, Any]]) -> str:
    headers = ("NAME", "PROFILES", "STATUS", "VERIFIED", "TORCH", "DEVICE", "PATH")
    table = [headers] + [(
        row["name"], ",".join(row["profiles"]) or "-", row["status"], "yes" if row["verified"] else "no",
        row["torch_version"] or "-", row["device"] or "-", row["path"]) for row in rows]
    widths = [max(len(str(r[i])) for r in table) for i in range(len(headers))]
    return "\n".join("  ".join(str(cell).ljust(widths[i]) for i, cell in enumerate(r)).rstrip() for r in table)


def main(args: argparse.Namespace) -> int:
    """Entry point for ``noelle env``; returns a process exit code."""
    command = getattr(args, "env_command", None)
    try:
        if command == "create":
            profiles = getattr(args, "profile", None) or ["base"]
            info = create_environment(args.name, profiles, python=getattr(args, "python", None),
                                      progress=lambda line: print(line, flush=True))
            print(f"Created '{info['name']}' ({', '.join(info['profiles'])}). "
                  f"Check it with: noelle env verify {info['name']}")
            return 0
        if command == "list":
            rows = list_environments()
            if not rows:
                print("No environments yet. Create one with: noelle env create <name> --profile base")
            else:
                print(_format_table(rows))
            return 0
        if command == "remove":
            if remove_environment(args.name):
                print(f"Removed environment '{args.name}'.")
                return 0
            print(f"No environment named '{args.name}'.", file=sys.stderr)
            return 1
        if command == "export":
            text = lock_text(export_environment(args.name))
            if getattr(args, "output", None):
                Path(args.output).write_text(text, encoding="utf-8")
                print(f"Wrote {args.output}")
            else:
                print(text, end="")
            return 0
        if command == "import":
            info = create_from_lock(args.file, name=getattr(args, "name", None), python=getattr(args, "python", None),
                                    progress=lambda line: print(line, flush=True))
            print(f"Created '{info['name']}' from {args.file}. Check it with: noelle env verify {info['name']}")
            return 0
        if command == "verify":
            result = verify_environment(args.name)
            state = "OK" if result["verified"] else "FAILED"
            print(f"{args.name}: {state}  python {result['python_version'] or '?'}  "
                  f"torch {result['torch_version'] or '-'}  device {result['device'] or '-'}  "
                  f"noelle import {'ok' if result['noelle_ok'] else 'failed'}")
            for error in result["errors"]:
                print(f"  - {error}")
            return 0 if result["verified"] else 1
    except KeyboardInterrupt:
        print("Cancelled.", file=sys.stderr)
        return 130
    except (EnvironmentManagerError, Cancelled) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    print("usage: noelle env {create,list,remove,verify,export,import} ...", file=sys.stderr)
    return 2
