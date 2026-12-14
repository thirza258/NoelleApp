"""One runnability verdict per model, shared by the desktop shell and the worker.

Pure Python (no torch, no Qt) so both processes import exactly the same rules.
The shell has no ``transformers``: the worker publishes the model types its
bundled libraries understand (``RUNTIME_CAPS`` in the ``HELLO`` result), and the
shell evaluates the same :func:`assess` rules with those facts.

Verdicts:

``RUNNABLE``             an engine exists and the repository layout matches
``NEEDS_COMPONENT``      the engine exists but its package/tool is not installed
``NEEDS_NEWER_RUNTIME``  ``model_type`` is unknown to the bundled transformers
``REMOTE_CODE``          ``auto_map`` is present (existing consent flow applies)
``UNSUPPORTED_LIBRARY``  library/layout belongs to a library Noelle has no engine for
``GATED_NO_ACCESS``      gated and the account has not been approved
``UNKNOWN``              not enough metadata (list view without config)
"""

from __future__ import annotations

import dataclasses
import importlib.metadata
import json
import os
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any, Iterable, Mapping

from noelle.app.i18n import tr
from noelle.runtime import tasks

RUNNABLE = "RUNNABLE"
NEEDS_COMPONENT = "NEEDS_COMPONENT"
NEEDS_NEWER_RUNTIME = "NEEDS_NEWER_RUNTIME"
REMOTE_CODE = "REMOTE_CODE"
UNSUPPORTED_LIBRARY = "UNSUPPORTED_LIBRARY"
GATED_NO_ACCESS = "GATED_NO_ACCESS"
UNKNOWN = "UNKNOWN"

SUPPORTED_VERDICTS = frozenset({RUNNABLE, NEEDS_COMPONENT, REMOTE_CODE, UNKNOWN})
BLOCKED_VERDICTS = frozenset({UNSUPPORTED_LIBRARY, NEEDS_NEWER_RUNTIME, GATED_NO_ACCESS})

_WEIGHT_SUFFIXES = (".safetensors", ".bin", ".pt", ".pth", ".ckpt", ".nemo", ".onnx", ".npz", ".gguf",
                    ".h5", ".msgpack", ".mlmodel")
_GGUF_SUFFIX = ".gguf"
_MLX_SUFFIX = ".npz"

# ``library_name`` values that map to a real Noelle engine, per family.
_LIBRARY_ENGINES: dict[str, dict[str, str]] = {
    tasks.TEXT: {"transformers": "transformers", "gguf": "llama.cpp", "mlx": "mlx", "peft": "peft"},
    tasks.VISION: {"transformers": "transformers"},
    tasks.DETECTION: {"transformers": "transformers"},
    tasks.CLASSIFICATION: {"transformers": "transformers"},
    tasks.ASR: {"transformers": "transformers", "faster-whisper": "faster-whisper", "ctranslate2": "faster-whisper"},
    tasks.TTS: {"transformers": "transformers", "kokoro": "kokoro", "omnivoice": "omnivoice",
                "stable-audio-3": "stable-audio"},
    tasks.DIFFUSION: {"diffusers": "diffusers"},
    tasks.EMBEDDING: {"sentence-transformers": "sentence-transformers", "transformers": "transformers",
                      "model2vec": "model2vec", "peft": "peft"},
}

# Config ``model_type`` values owned by a native engine, for snapshots without a ``library_name``.
_MODEL_TYPE_ENGINES: dict[str, dict[str, str]] = {
    tasks.TTS: {"omnivoice": "omnivoice"},
}

# Engines with their own package (not transformers/diffusers/sentence-transformers layouts).
_NATIVE_ENGINES = ("kokoro", "faster-whisper", "model2vec", "omnivoice", "stable-audio")

#: Engines that never run inside Noelle's own Python: engine -> environment profile whose interpreter
#: the engine runs as a child process. Their availability is that environment existing.
ISOLATED_ENGINES: dict[str, str] = {"omnivoice": "omnivoice"}

#: Licence notices shown with the verdict and on the model page (engine -> text).
LICENSE_NOTICES: dict[str, str] = {
    "omnivoice": "License: OmniVoice's model weights are CC-BY-NC — non-commercial use only "
                 "(the OmniVoice code is Apache-2.0).",
    "stable-audio": "License: Stable Audio 3 is released under the Stability AI Community License and "
                    "includes Gemma components under the Gemma Terms of Use; check stability.ai/license "
                    "before any commercial use.",
}

# engine -> backend key reported by ``capabilities.detect_backends`` (plus the native registry)
_ENGINE_BACKENDS = {
    "transformers": "transformers",
    "diffusers": "diffusers",
    "sentence-transformers": "sentence-transformers",
    "llama.cpp": "llama.cpp",
    "mlx": "mlx",
    "peft": "transformers",
    "kokoro": "kokoro",
    "faster-whisper": "faster-whisper",
    "model2vec": "model2vec",
    "diffusion-single-file": "diffusion-single-file",
    "omnivoice": "omnivoice",
    "stable-audio": "stable-audio",
}

_MODEL_TYPE_FAMILIES = (tasks.TEXT, tasks.VISION, tasks.DETECTION, tasks.CLASSIFICATION, tasks.ASR, tasks.TTS,
                        tasks.EMBEDDING)
_LAYOUT_FAMILIES = (tasks.TEXT, tasks.VISION, tasks.DETECTION, tasks.CLASSIFICATION, tasks.ASR, tasks.TTS)


@dataclass(frozen=True)
class RuntimeFacts:
    """What the worker's bundled libraries can load. Empty when the libraries are absent."""

    versions: dict[str, str] = field(default_factory=dict)
    model_types: dict[str, tuple[str, ...]] = field(default_factory=dict)
    all_model_types: tuple[str, ...] = ()
    backends: dict[str, bool] = field(default_factory=dict)

    @classmethod
    def from_payload(cls, data: Any) -> RuntimeFacts | None:
        if isinstance(data, cls):
            return data
        if not isinstance(data, Mapping):
            return None
        versions = {str(k): str(v) for k, v in (data.get("versions") or {}).items() if v}
        model_types = {str(k): tuple(str(t) for t in (v or ())) for k, v in (data.get("model_types") or {}).items()
                       if isinstance(v, (list, tuple))}
        all_types = tuple(str(t) for t in (data.get("all_model_types") or ()) if isinstance(t, str))
        backends = {str(k): bool(v) for k, v in (data.get("backends") or {}).items()}
        return cls(versions, model_types, all_types, backends)

    def to_payload(self) -> dict[str, Any]:
        return {"versions": dict(self.versions),
                "model_types": {key: list(value) for key, value in self.model_types.items()},
                "all_model_types": list(self.all_model_types),
                "backends": dict(self.backends)}


@dataclass(frozen=True)
class RunnabilityResult:
    verdict: str
    family: str | None = None
    engine: str | None = None
    library: str | None = None
    model_type: str | None = None
    reason: str = ""
    hint: str | None = None
    gated: bool = False
    #: Licence notice the model page shows whatever the verdict (e.g. OmniVoice's CC-BY-NC weights).
    license_notice: str | None = None

    @property
    def supported(self) -> bool:
        return self.verdict in SUPPORTED_VERDICTS

    @property
    def remediation(self) -> dict[str, Any] | None:
        """Machine-readable fix for the Agent Runtime (environment planning / consent / browser)."""
        if self.verdict == NEEDS_COMPONENT:
            profile = ISOLATED_ENGINES.get(self.engine or "")
            if profile:
                # A dedicated environment run by the engine's bridge: the worker keeps its own environment.
                return {"action": "install_component", "engine": self.engine, "environment": profile,
                        "switch_worker": False}
            return {"action": "install_component", "engine": self.engine}
        if self.verdict == NEEDS_NEWER_RUNTIME:
            return {"action": "update_runtime", "package": "transformers",
                    "reason": f"model_type '{self.model_type}' is newer than the bundled transformers"}
        if self.verdict == REMOTE_CODE:
            return {"action": "allow_remote_code"}
        if self.verdict == GATED_NO_ACCESS:
            return {"action": "open_model_page"}
        return None

    @property
    def label(self) -> str:
        return {
            RUNNABLE: tr("runnability.label_runnable", "Runs in Noelle"),
            NEEDS_COMPONENT: tr("runnability.label_needs_component", "Needs a component"),
            NEEDS_NEWER_RUNTIME: tr("runnability.label_needs_newer_runtime", "Needs newer runtime"),
            REMOTE_CODE: tr("runnability.label_remote_code", "Needs remote-code consent"),
            UNSUPPORTED_LIBRARY: tr("runnability.label_unsupported_library", "Not supported in Noelle"),
            GATED_NO_ACCESS: tr("runnability.label_gated_no_access", "Gated — access not approved"),
            UNKNOWN: tr("runnability.label_unknown", "Runnability unknown"),
        }.get(self.verdict, self.verdict)

    def to_dict(self) -> dict[str, Any]:
        return {"verdict": self.verdict, "family": self.family, "engine": self.engine, "library": self.library,
                "model_type": self.model_type, "reason": self.reason, "hint": self.hint,
                "gated": self.gated, "supported": self.supported, "label": self.label,
                "remediation": self.remediation, "license_notice": self.license_notice}


def _result(verdict: str, family: str | None, *, engine: str | None = None, library: str | None = None,
            model_type: str | None = None, reason: str = "", hint: str | None = None,
            gated: bool = False) -> RunnabilityResult:
    return RunnabilityResult(verdict, family, engine, library, model_type, reason, hint, gated)


def supported(verdict: str) -> bool:
    return verdict in SUPPORTED_VERDICTS


def known_libraries() -> frozenset[str]:
    """Every ``library_name`` some family maps to a Noelle engine (the nightly canary reports the rest)."""
    return frozenset(library for engines in _LIBRARY_ENGINES.values() for library in engines)


def native_engine(family: str | None, library: str | None = None, model_type: str | None = None) -> str | None:
    """The native engine a repository needs, from its ``library_name`` or (without one) its ``model_type``."""
    if family is None:
        return None
    lib = str(library).strip().lower() if library else ""
    engine = _LIBRARY_ENGINES.get(family, {}).get(lib) if lib else None
    if engine is None and not lib and model_type:
        engine = _MODEL_TYPE_ENGINES.get(family, {}).get(str(model_type))
    return engine if engine in _NATIVE_ENGINES else None


def license_notice(engine: str | None) -> str | None:
    """The engine's licence notice for display (translated in the desktop app; the table stays English)."""
    key = engine or ""
    if key not in LICENSE_NOTICES:
        return None
    return {
        "omnivoice": tr("runnability.license_omnivoice",
                        "License: OmniVoice's model weights are CC-BY-NC — non-commercial use only "
                        "(the OmniVoice code is Apache-2.0)."),
        "stable-audio": tr("runnability.license_stable_audio",
                           "License: Stable Audio 3 is released under the Stability AI Community License and "
                           "includes Gemma components under the Gemma Terms of Use; check stability.ai/license "
                           "before any commercial use."),
    }.get(key, LICENSE_NOTICES[key])


def isolated_environment_ready(engine: str) -> bool:
    """True when the dedicated environment of an out-of-process engine exists (checked live, not cached).

    Worker facts are collected once at worker start; a freshly built environment must count without
    restarting the worker, so this reads the environments folder directly.
    """
    profile = ISOLATED_ENGINES.get(engine)
    if not profile:
        return False
    try:
        from noelle.runtime import environment_manager

        return environment_manager.find_profile_environment(profile) is not None
    except Exception:  # noqa: BLE001 - an unreadable environments folder means "not installed"
        return False


def _normalise_names(files: Iterable[Any]) -> list[str]:
    names: list[str] = []
    for item in files or ():
        name = str(item).replace("\\", "/").strip("/")
        if name:
            names.append(name)
    return names


def _has_config(names: list[str], config: Mapping[str, Any]) -> bool:
    return "config.json" in names or bool(config)


def _has_weights(names: list[str]) -> bool:
    return any(name.lower().endswith(_WEIGHT_SUFFIXES) for name in names)


def _has_gguf(names: list[str]) -> bool:
    return any(name.lower().endswith(_GGUF_SUFFIX) for name in names)


def _has_mlx(names: list[str], library: str | None, config: Mapping[str, Any]) -> bool:
    if library == "mlx":
        return True
    if any(name.lower().endswith(_MLX_SUFFIX) for name in names):
        return True
    return _mlx_quantized(config)


def _mlx_quantized(config: Mapping[str, Any]) -> bool:
    quant = config.get("quantization")
    return isinstance(quant, Mapping) and "bits" in quant and "group_size" in quant


def _backend_available(engine: str | None, facts: RuntimeFacts | None, backends: Mapping[str, bool] | None) -> bool | None:
    """True/False when a backend report is known, None when nobody reported it."""
    if engine is None:
        return None
    key = _ENGINE_BACKENDS.get(engine)
    if not key:
        return True
    available: Mapping[str, bool] | None = None
    if facts is not None and facts.backends:
        available = facts.backends
    elif backends is not None:
        available = backends
    return None if available is None else bool(available.get(key))


def _component(engine: str, family: str | None, facts: RuntimeFacts | None, backends: Mapping[str, bool] | None,
               *, library: str | None, model_type: str | None, gated: bool) -> RunnabilityResult:
    if engine in ISOLATED_ENGINES:
        profile = ISOLATED_ENGINES[engine]
        if isolated_environment_ready(engine):
            return _result(RUNNABLE, family, engine=engine, library=library, model_type=model_type, gated=gated)
        return _result(NEEDS_COMPONENT, family, engine=engine, library=library, model_type=model_type,
                       reason=tr("runnability.omnivoice_env_missing",
                                 "OmniVoice runs in its own runtime environment (its model card pins PyTorch 2.8), "
                                 "which has not been created yet.") if engine == "omnivoice" else
                              tr("runnability.engine_env_missing",
                                 "The '{engine}' engine runs in its own runtime environment, which has not been "
                                 "created yet.", engine=engine),
                       hint=tr("runnability.fix_isolated_env_hint",
                               "Use 'Fix runtime environment…' to build the isolated '{profile}' environment "
                               "(or run: noelle env create {profile} --profile {profile}); Noelle's own Python "
                               "stays untouched. Then load the model again.", profile=profile),
                       gated=gated)
    available = _backend_available(engine, facts, backends)
    if available is False:
        hint = (tr("runnability.fix_stable_audio_env_hint",
                   "Use 'Fix runtime environment…' to build a 'stable-audio' runtime environment, then load the "
                   "model again.") if engine == "stable-audio" else
                tr("runnability.install_component_hint",
                   "Install the component from Noelle's component dialog, then load the model again."))
        return _result(NEEDS_COMPONENT, family, engine=engine, library=library, model_type=model_type,
                       reason=_missing_component_reason(engine), hint=hint, gated=gated)
    return _result(RUNNABLE, family, engine=engine, library=library, model_type=model_type, gated=gated)


def _missing_component_reason(engine: str) -> str:
    if engine == "llama.cpp":
        return tr("runnability.needs_llama_tools",
                  "Loading this model needs the llama.cpp tools, which is not installed in the runtime.")
    if engine == "mlx":
        return tr("runnability.needs_mlx_runtime",
                  "Loading this model needs the MLX runtime, which is not installed in the runtime.")
    if engine == "diffusion-single-file":
        return tr("runnability.needs_diffusers",
                  "Loading this model needs the diffusers package, which is not installed in the runtime.")
    if engine == "stable-audio":
        return tr("runnability.needs_stable_audio",
                  "Loading this model needs Stability AI's 'stable-audio-3' package, which is not installed in the "
                  "runtime.")
    return tr("runnability.needs_engine_package",
              "Loading this model needs the '{engine}' package, which is not installed in the runtime.",
              engine=engine)


def assess(*, family: str | None, library: str | None = None, files: Iterable[Any] = (), config: Any = None,
           gated: bool = False, has_access: bool | None = None, facts: RuntimeFacts | None = None,
           backends: Mapping[str, bool] | None = None) -> RunnabilityResult:
    """Return one verdict for a model. ``facts`` comes from the worker (see module docstring)."""
    result = _assess(family=family, library=library, files=files, config=config, gated=gated,
                     has_access=has_access, facts=facts, backends=backends)
    cfg: Mapping[str, Any] = config if isinstance(config, Mapping) else {}
    model_type = cfg.get("model_type") if isinstance(cfg.get("model_type"), str) else None
    notice = license_notice(result.engine) or license_notice(native_engine(family, library, model_type))
    if notice and not result.license_notice:
        result = dataclasses.replace(result, license_notice=notice,
                                     hint=f"{result.hint} {notice}" if result.hint else notice)
    return result


def _assess(*, family: str | None, library: str | None, files: Iterable[Any], config: Any, gated: bool,
            has_access: bool | None, facts: RuntimeFacts | None,
            backends: Mapping[str, bool] | None) -> RunnabilityResult:
    names = _normalise_names(files)
    cfg: Mapping[str, Any] = config if isinstance(config, Mapping) else {}
    lib = str(library).strip().lower() or None if library else None
    model_type = cfg.get("model_type") if isinstance(cfg.get("model_type"), str) else None
    auto_map = cfg.get("auto_map")
    remote_code = bool(auto_map)
    gated = bool(gated)

    if gated and has_access is False:
        return _result(GATED_NO_ACCESS, family, library=lib, model_type=model_type,
                       reason=tr("runnability.gated_not_accepted",
                                 "This gated model's licence has not been accepted for your account."),
                       hint=tr("runnability.gated_hint",
                               "Open the model page on huggingface.co, accept the licence, then try again."),
                       gated=True)

    if family is None:
        return _result(UNSUPPORTED_LIBRARY, family, library=lib, model_type=model_type, gated=gated,
                       reason=tr("runnability.no_engine_for_family",
                                 "Noelle has no playground or engine for this task family."))

    allowed = _LIBRARY_ENGINES.get(family, {})
    engine = allowed.get(lib or "")
    if lib and engine is None:
        return _result(UNSUPPORTED_LIBRARY, family, library=lib, model_type=model_type, gated=gated,
                       reason=tr("runnability.library_no_engine",
                                 "This model is published for the '{library}' library, which Noelle has no engine "
                                 "for.", library=lib),
                       hint=tr("runnability.can_download_not_run",
                               "You can still download it, but Noelle cannot run it yet."))
    if engine is None and lib is None and model_type:
        # A snapshot registered without its library_name (e.g. OmniVoice: model_type "omnivoice").
        engine = _MODEL_TYPE_ENGINES.get(family, {}).get(model_type)

    has_config = _has_config(names, cfg)
    has_gguf = _has_gguf(names)
    has_mlx = _has_mlx(names, lib, cfg)
    has_index = "model_index.json" in names
    has_modules = "modules.json" in names

    # Explicit formats win over the family's generic engine.
    if lib == "gguf" or (family == tasks.TEXT and not has_config and has_gguf):
        return _component("llama.cpp", family, facts, backends, library=lib, model_type=model_type, gated=gated)
    if lib == "mlx" or (family == tasks.TEXT and not has_config and has_mlx):
        return _component("mlx", family, facts, backends, library=lib, model_type=model_type, gated=gated)
    if lib == "peft":
        return _component("peft", family, facts, backends, library=lib, model_type=model_type, gated=gated)
    if engine in _NATIVE_ENGINES:
        if engine == "faster-whisper" and names and not any(
                name.lower().endswith((".bin", ".ct2", ".safetensors")) for name in names):
            return _result(UNSUPPORTED_LIBRARY, family, engine=engine, library=lib, model_type=model_type,
                           gated=gated, reason=tr("runnability.no_ct2_file",
                                                  "No CTranslate2/faster-whisper model file was found."))
        return _component(engine, family, facts, backends, library=lib, model_type=model_type, gated=gated)

    if family == tasks.DIFFUSION:
        if not has_index:
            if not names:
                return _result(UNKNOWN, family, library=lib, model_type=model_type, gated=gated,
                               reason=tr("runnability.layout_unknown",
                                         "The repository's file layout is not known yet."))
            if any(name.lower().endswith((".safetensors", ".ckpt")) for name in names):
                return _component("diffusion-single-file", family, facts, backends, library=lib,
                                  model_type=model_type, gated=gated)
            return _result(UNSUPPORTED_LIBRARY, family, library=lib, model_type=model_type, gated=gated,
                           reason=tr("runnability.not_diffusers",
                                     "This is not a diffusers pipeline: no model_index.json or checkpoint file."))
        return _component("diffusers", family, facts, backends, library=lib, model_type=model_type, gated=gated)

    if family == tasks.EMBEDDING:
        if has_modules:
            return _component("sentence-transformers", family, facts, backends, library=lib,
                              model_type=model_type, gated=gated)
        if not has_config:
            if not names:
                return _result(UNKNOWN, family, library=lib, model_type=model_type, gated=gated,
                               reason=tr("runnability.layout_unknown",
                                         "The repository's file layout is not known yet."))
            return _result(UNSUPPORTED_LIBRARY, family, library=lib, model_type=model_type, gated=gated,
                           reason=tr("runnability.not_sentence_transformers",
                                     "This is not a sentence-transformers repository (no modules.json/config.json)."),
                           hint=tr("runnability.embedding_layouts_hint",
                                   "ONNX-only, Model2Vec and multi-vector embedding layouts are not supported yet."))
        engine = engine or "sentence-transformers"

    elif family in _LAYOUT_FAMILIES:
        if not has_config:
            if not names:
                return _result(UNKNOWN, family, library=lib, model_type=model_type, gated=gated,
                               reason=tr("runnability.layout_unknown",
                                         "The repository's file layout is not known yet."))
            return _result(UNSUPPORTED_LIBRARY, family, library=lib, model_type=model_type, gated=gated,
                           reason=tr("runnability.not_transformers_checkpoint",
                                     "This repository is not a transformers checkpoint (no config.json)."),
                           hint=tr("runnability.supported_layouts_hint",
                                   "PyTorch/transformers checkpoints, GGUF and MLX repositories are supported."))
        engine = engine or "transformers"

    if engine not in ("transformers", "sentence-transformers"):
        return _result(UNSUPPORTED_LIBRARY, family, engine=engine, library=lib, model_type=model_type, gated=gated,
                       reason=tr("runnability.no_engine_for_layout",
                                 "Noelle has no engine for this repository layout."))

    if remote_code:
        return _result(REMOTE_CODE, family, engine=engine, library=lib, model_type=model_type, gated=gated,
                       reason=tr("runnability.ships_custom_code",
                                 "This repository ships custom Python code (auto_map)."),
                       hint=tr("runnability.allow_remote_code_hint",
                               "Review the repository, then allow remote code for this model."))

    if not model_type:
        # A quantization_config without a model_type is still a transformers checkpoint
        # (the test fixtures and some pre-quantized repos omit model_type).
        if isinstance(cfg.get("quantization_config"), Mapping):
            return _component("transformers", family, facts, backends, library=lib, model_type=None,
                              gated=gated)
        return _result(UNSUPPORTED_LIBRARY, family, engine=engine, library=lib, gated=gated,
                       reason=tr("runnability.no_model_type",
                                 "The config has no model_type, so this is not a standard transformers checkpoint."),
                       hint=tr("runnability.no_model_type_hint",
                               "Repositories that need their own package (such as Kokoro) are recognised by their "
                               "Hugging Face library name, which this copy does not declare."))

    family_types = set(facts.model_types.get(family, ())) if facts is not None else set()
    all_types = set(facts.all_model_types) if facts is not None else set()
    if not family_types and facts is not None:
        # The worker reported its libraries but not this loader: the package is missing.
        return _component(engine, family, facts, backends, library=lib, model_type=model_type, gated=gated)

    if facts is None or (not family_types and not all_types):
        return _result(UNKNOWN, family, engine=engine, library=lib, model_type=model_type, gated=gated,
                       reason=tr("runnability.types_not_reported",
                                 "The runtime has not reported which model types it supports yet."))

    if model_type in family_types:
        return _component(engine, family, facts, backends, library=lib, model_type=model_type, gated=gated)

    if model_type in all_types:
        return _result(UNSUPPORTED_LIBRARY, family, engine=engine, library=lib, model_type=model_type, gated=gated,
                       reason=tr("runnability.type_not_for_task",
                                 "'{model_type}' is a transformers model type, but not one this task's loader "
                                 "can run.", model_type=model_type),
                       hint=tr("runnability.pipeline_tag_mismatch_hint",
                               "The repository's pipeline tag may not match its actual architecture."))

    if lib in ("transformers", "sentence-transformers"):
        version = facts.versions["transformers"] if "transformers" in facts.versions else tr("runnability.bundled",
                                                                                            "bundled")
        return _result(NEEDS_NEWER_RUNTIME, family, engine=engine, library=lib, model_type=model_type, gated=gated,
                       reason=tr("runnability.type_needs_newer_transformers",
                                 "The model type '{model_type}' is not supported by the bundled transformers "
                                 "({version}).", model_type=model_type, version=version),
                       hint=tr("runnability.newer_noelle_hint", "A newer version of Noelle may support it."))
    return _result(UNSUPPORTED_LIBRARY, family, engine=engine, library=lib, model_type=model_type, gated=gated,
                   reason=tr("runnability.not_a_transformers_type",
                             "'{model_type}' is not a transformers model type; this repository needs its own "
                             "library.", model_type=model_type),
                   hint=tr("runnability.future_transformers_hint",
                           "A future transformers release might add it, but Noelle cannot run it today."))


# ---------------------------------------------------------------------------
# convenience wrappers for Hub summaries and local snapshots
# ---------------------------------------------------------------------------

def _summary_names(model: Any) -> list[str]:
    names: list[str] = []
    for item in getattr(model, "siblings", None) or ():
        name = item.get("name") if isinstance(item, Mapping) else getattr(item, "name", None)
        if name:
            names.append(str(name))
    return names


def assess_model(model: Any, *, config: Any = None, facts: RuntimeFacts | None = None,
                 has_access: bool | None = None, backends: Mapping[str, bool] | None = None) -> RunnabilityResult:
    """Assess a Hub summary / registry record / capability input object."""
    cfg = config or getattr(model, "config", None) or {}
    gated_value = getattr(model, "gated", False)
    gated = bool(gated_value) and gated_value not in ("false", "False")
    return assess(family=tasks.task_family(getattr(model, "pipeline_tag", None)),
                  library=getattr(model, "library_name", None), files=_summary_names(model), config=cfg,
                  gated=gated, has_access=has_access, facts=facts, backends=backends)


def file_names(source: str | Path, *, limit: int = 50_000) -> list[str]:
    """Relative file names in a model folder (or the file's own name)."""
    root = Path(source).expanduser()
    if root.is_file():
        return [root.name]
    if not root.is_dir():
        return []
    names: list[str] = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [name for name in dirnames if name not in (".git", ".cache")]
        relative = Path(dirpath).relative_to(root)
        for filename in filenames:
            names.append(filename if str(relative) == "." else str(relative / filename))
            if len(names) >= limit:
                return names
    return names


def read_config(source: str | Path) -> dict[str, Any]:
    path = Path(source).expanduser()
    if path.is_file():
        path = path.parent
    try:
        data = json.loads((path / "config.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def assess_local(source: str | Path, *, family: str | None, library: str | None = None,
                 facts: RuntimeFacts | None = None, gated: bool = False,
                 has_access: bool | None = None) -> RunnabilityResult:
    return assess(family=family, library=library, files=file_names(source), config=read_config(source),
                  gated=gated, has_access=has_access, facts=facts)


# ---------------------------------------------------------------------------
# worker-side facts
# ---------------------------------------------------------------------------

def _mapping_keys(module: Any, *names: str) -> set[str]:
    keys: set[str] = set()
    for name in names:
        value = getattr(module, name, None)
        if isinstance(value, Mapping):
            keys.update(str(key) for key in value)
    return keys


@lru_cache(maxsize=1)
def collect_runtime_facts() -> RuntimeFacts:
    """Detect the worker's libraries and the model types they can load (cached)."""
    versions: dict[str, str] = {}
    for distribution, key in (("transformers", "transformers"), ("diffusers", "diffusers"),
                              ("sentence-transformers", "sentence-transformers"), ("torch", "torch"),
                              ("huggingface_hub", "huggingface_hub")):
        try:
            versions[key] = importlib.metadata.version(distribution)
        except importlib.metadata.PackageNotFoundError:
            continue
        except Exception:  # noqa: BLE001 - broken metadata must not break runnability
            continue

    model_types: dict[str, tuple[str, ...]] = {}
    all_types: set[str] = set()
    try:
        from transformers.models.auto import modeling_auto as auto

        text = _mapping_keys(auto, "MODEL_FOR_CAUSAL_LM_MAPPING_NAMES", "MODEL_FOR_SEQ_TO_SEQ_CAUSAL_LM_MAPPING_NAMES")
        vision = _mapping_keys(auto, "MODEL_FOR_IMAGE_TEXT_TO_TEXT_MAPPING_NAMES") | {"vision-encoder-decoder"}
        detection = _mapping_keys(auto, "MODEL_FOR_OBJECT_DETECTION_MAPPING_NAMES")
        classification = _mapping_keys(auto, "MODEL_FOR_IMAGE_CLASSIFICATION_MAPPING_NAMES")
        asr = _mapping_keys(auto, "MODEL_FOR_SPEECH_SEQ_2_SEQ_MAPPING_NAMES", "MODEL_FOR_CTC_MAPPING_NAMES")
        tts = _mapping_keys(auto, "MODEL_FOR_TEXT_TO_SPECTROGRAM_MAPPING_NAMES",
                            "MODEL_FOR_TEXT_TO_WAVEFORM_MAPPING_NAMES")
        embedding = _mapping_keys(auto, "MODEL_MAPPING_NAMES")
        model_types = {tasks.TEXT: tuple(sorted(text)), tasks.VISION: tuple(sorted(vision)),
                       tasks.DETECTION: tuple(sorted(detection)),
                       tasks.CLASSIFICATION: tuple(sorted(classification)), tasks.ASR: tuple(sorted(asr)),
                       tasks.TTS: tuple(sorted(tts)), tasks.EMBEDDING: tuple(sorted(embedding))}
        all_types = set().union(*model_types.values())
        # Keep the full configuration registry too: a type can be loadable by an auto class that
        # lives outside the task mappings above.
        from transformers.models.auto import configuration_auto
        all_types |= _mapping_keys(configuration_auto, "CONFIG_MAPPING", "CONFIG_MAPPING_NAMES")
        model_types[tasks.EMBEDDING] = tuple(sorted(set(model_types[tasks.EMBEDDING]) | all_types))
    except Exception:  # noqa: BLE001 - transformers may be missing in the shell/CI
        model_types = {}
        all_types = set()

    backends: dict[str, bool] = {}
    try:
        from noelle.runtime.capabilities import detect_backends

        backends = detect_backends()
    except Exception:  # noqa: BLE001
        backends = {}
    try:
        # Native engines the capability probe does not know yet (e.g. "stable-audio", "omnivoice").
        from noelle.runtime.native.registry import native_backends

        for key, value in native_backends().items():
            backends.setdefault(key, value)
    except Exception:  # noqa: BLE001 - the registry never imports engines, but must not break facts
        pass

    return RuntimeFacts(versions=versions, model_types=model_types, all_model_types=tuple(sorted(all_types)),
                        backends=backends)


def clear_runtime_facts_cache() -> None:
    collect_runtime_facts.cache_clear()