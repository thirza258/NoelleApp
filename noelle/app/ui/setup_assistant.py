"""First-run setup assistant (also: Settings › About › Run setup assistant, or `noelle setup`).

Steps: welcome -> Hugging Face token -> hardware check -> optional downloads -> install -> done.
Nothing is downloaded unless the user ticks it on the "Optional downloads" step.
The token goes to the OS credential store, never to a file.
"""

from __future__ import annotations

import logging
import shutil
import threading
from typing import Any

from PySide6.QtCore import QSize, Qt, QUrl
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import (
    QCheckBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QProgressBar,
    QVBoxLayout,
    QWidget,
    QWizard,
    QWizardPage,
)
from noelle.app.i18n import tr

from noelle import __version__, paths
from noelle.app import icons, theme
from noelle.app.context import AppContext
from noelle.app.services import components, hf_client
from noelle.app.services.task_runner import runner
from noelle.app.ui.widgets.common import Banner, Panel, button, label
from noelle.runtime.preflight import MemoryBudget, assess_compatibility, format_bytes, format_params

STARTER_MODEL = "HuggingFaceTB/SmolLM2-360M-Instruct"
STARTER_SIZE = "≈ 724 MB"
log = logging.getLogger("noelle.setup")


class WelcomePage(QWizardPage):
    def __init__(self) -> None:
        super().__init__()
        self.setTitle(tr("setup.welcome_to_noelle", "Welcome to Noelle"))
        self.setSubTitle(tr("setup.a_few_quick_steps_and", "A few quick steps and you're ready to run open models on this computer."))
        layout = QVBoxLayout(self)
        layout.setSpacing(14)
        row = QHBoxLayout()
        art = QLabel()
        art.setPixmap(icons.app_icon().pixmap(QSize(72, 72)))
        row.addWidget(art, 0, Qt.AlignmentFlag.AlignTop)
        text = label(tr("setup.noelle_discovers_models_on_the", "Noelle discovers models on the Hugging Face Hub, checks whether they fit your hardware, "
                     "downloads them with checksum verification and runs them locally — chat, vision, speech, "
                     "image generation and embeddings. Your prompts, documents and outputs stay on this "
                     "computer."), wrap=True)
        row.addWidget(text, 1)
        layout.addLayout(row)
        steps = Panel()
        steps_layout = QVBoxLayout(steps)
        steps_layout.setContentsMargins(16, 12, 16, 12)
        for line in (tr("setup_assistant.step_1", "1.  Connect your Hugging Face account (optional)"),
                     tr("setup_assistant.step_2", "2.  Check what your hardware can run"),
                     tr("setup_assistant.step_3", "3.  Choose optional downloads — nothing downloads unless you tick it"),
                     tr("setup_assistant.step_4", "4.  Start exploring")):
            steps_layout.addWidget(label(line, "muted"))
        layout.addWidget(steps)
        layout.addStretch(1)


class AccountPage(QWizardPage):
    def __init__(self, ctx: AppContext) -> None:
        super().__init__()
        self.ctx = ctx
        self.setTitle(tr("setup.hugging_face_account_optional", "Hugging Face account (optional)"))
        self.setSubTitle(tr("setup.a_token_lets_noelle_download", "A token lets Noelle download gated or private models. Public models work without one."))
        layout = QVBoxLayout(self)
        layout.setSpacing(12)
        self.existing = hf_client.get_token() is not None
        self.banner = Banner("info", tr("setup.your_token_is_kept_locally", "Your token is kept locally on this computer and is never transferred to any "
                                     "third party other than Hugging Face."))
        layout.addWidget(self.banner)
        layout.addWidget(label(tr("setup.stored_in_this_computer_s", "Stored in this computer's credential vault (macOS Keychain, Windows "
                               "Credential Manager or Secret Service). It is only sent to huggingface.co and never "
                               "to model processes."), "muted", wrap=True))
        row = QHBoxLayout()
        self.token = QLineEdit()
        self.token.setEchoMode(QLineEdit.EchoMode.Password)
        self.token.setPlaceholderText(tr("setup.hf_a_token_is_already", "hf_…  (a token is already saved — leave empty to keep it)") if self.existing
                                      else tr("setup.hf_optional_leave_empty_to", "hf_…  (optional — leave empty to skip)"))
        self.token.textChanged.connect(lambda _t: self.status.setText(""))
        row.addWidget(self.token, 1)
        verify = button(tr("setup.verify", "Verify"), "check")
        verify.clicked.connect(self._verify)
        row.addWidget(verify)
        layout.addLayout(row)
        self.status = label(tr("setup.a_token_is_already_saved", "A token is already saved.") if self.existing else "", "faint", wrap=True)
        layout.addWidget(self.status)
        create = button(tr("setup.create_a_read_token_on", "Create a read token on huggingface.co"), "external", "link")
        create.clicked.connect(lambda: QDesktopServices.openUrl(QUrl("https://huggingface.co/settings/tokens")))
        layout.addWidget(create)
        layout.addStretch(1)

    def _verify(self) -> None:
        token = self.token.text().strip()
        if not token:
            self.status.setText(tr("setup.enter_a_token_to_verify", "Enter a token to verify.") if not self.existing else tr("setup.using_the_saved_token", "Using the saved token."))
            return
        self.status.setText(tr("setup.checking_with_huggingface_co", "Checking with huggingface.co…"))
        runner().submit(self.ctx.hf.whoami, token,
                        on_result=lambda info: self.status.setText(tr("setup.valid_signed_in_as_get", "✓ Valid — signed in as {get}", get=info.get('name'))),
                        on_error=lambda msg: self.status.setText(tr("setup.this_token_was_rejected_msg", "✗ This token was rejected: {msg}", msg=msg)))

    def validatePage(self) -> bool:  # noqa: N802
        token = self.token.text().strip()
        if not token:
            return True
        try:
            hf_client.set_token(token)
        except Exception as exc:
            log.warning("the setup assistant could not save the Hugging Face token: %s", exc)
            self.status.setText(tr("setup.could_not_save_the_token", "Could not save the token in the credential store: {exc}", exc=exc))
            return False
        log.info("a Hugging Face token was saved from the setup assistant")
        return True


class HardwarePage(QWizardPage):
    def __init__(self, ctx: AppContext) -> None:
        super().__init__()
        self.ctx = ctx
        self.setTitle(tr("setup.your_hardware", "Your hardware"))
        self.setSubTitle(tr("setup.noelle_sizes_every_model_against", "Noelle sizes every model against this machine before you download it."))
        layout = QVBoxLayout(self)
        layout.setSpacing(10)
        self.summary = label("", wrap=True)
        layout.addWidget(self.summary)
        self.advice = Banner("info", "")
        layout.addWidget(self.advice)
        self.storage = label("", "muted", wrap=True)
        layout.addWidget(self.storage)
        layout.addStretch(1)

    def initializePage(self) -> None:  # noqa: N802
        hardware = self.ctx.hardware
        budget = hardware.memory_budget(float(self.ctx.settings.get("runtime.safety_headroom", 0.15)))
        gpu = hardware.gpu
        kind = {"cuda": tr("setup_assistant.gpu_cuda", "NVIDIA GPU (CUDA)"), "mps": tr("setup_assistant.gpu_mps", "Apple GPU (Metal)"),
                "cpu": tr("setup_assistant.gpu_cpu_only", "CPU only")}.get(gpu.kind, gpu.kind)
        self.summary.setText(tr("setup.b_name_b_kind_br", "<b>{name}</b> — {kind}<br>Memory available to models: {format_bytes} (after a {int}% safety margin)", name=gpu.name, kind=kind, format_bytes=format_bytes(budget.usable_bytes), int=int(budget.headroom * 100)))
        native, four_bit = largest_models(budget)
        self.advice.set_text(tr("setup.models_up_to_about_b", "Models up to about <b>{format_params}</b> parameters run natively here; up to about <b>{format_params_2}</b> with a 4-bit build. Larger models are marked red in Discover.", format_params=format_params(native), format_params_2=format_params(four_bit)) if native else
                             tr("setup.this_machine_can_run_small", "This machine can run small models; larger ones will be marked in Discover."))
        cache = paths.hf_hub_cache(self.ctx.settings.get("storage.hf_home"))
        target = cache if cache.exists() else paths.home()
        try:
            free = shutil.disk_usage(target).free
        except OSError:
            free = 0
        self.storage.setText(tr("setup.models_are_stored_in_cache", "Models are stored in {cache} ({format_bytes} free). You can move this later from Storage › Relocate cache.", cache=cache, format_bytes=format_bytes(free)))


def largest_models(budget: MemoryBudget) -> tuple[int, int]:
    """Largest parameter counts that are green (native) and at least yellow (4-bit) for this budget."""
    native = four_bit = 0
    count = int(0.1e9)
    while count <= int(400e9):
        level = assess_compatibility(count, budget).level
        if level == "green":
            native = count
        if level in ("green", "yellow"):
            four_bit = count
        elif level == "red":
            break
        count += int(0.1e9) if count < int(10e9) else int(1e9)
    return native, four_bit


class DownloadsPage(QWizardPage):
    def __init__(self, ctx: AppContext) -> None:
        super().__init__()
        self.ctx = ctx
        self.setTitle(tr("setup.optional_downloads", "Optional downloads"))
        self.setSubTitle(tr("setup.nothing_is_downloaded_unless_you", "Nothing is downloaded unless you tick it. You can add these later at any time."))
        layout = QVBoxLayout(self)
        layout.setSpacing(14)
        self.release: components.ComponentRelease | None = None
        installed = components.installed_llama_cpp()
        self.llama = QCheckBox(tr("setup.llama_cpp_tools_create_and", "llama.cpp tools — create and run GGUF models"))
        self.llama.setEnabled(installed is None)
        layout.addWidget(self.llama)
        self.llama_info = label(tr("setup.already_installed", "Already installed.") if installed else tr("setup.checking_the_latest_release", "Checking the latest release…"), "faint",
                                wrap=True)
        layout.addWidget(self.llama_info)
        self.starter = QCheckBox(tr("setup.starter_chat_model_value_starter", "Starter chat model — {value} ({starter_size})", value=STARTER_MODEL.split('/')[-1], starter_size=STARTER_SIZE))
        already = self.ctx.registry.is_downloaded(STARTER_MODEL)
        self.starter.setEnabled(not already)
        layout.addWidget(self.starter)
        layout.addWidget(label(tr("setup.already_downloaded", "Already downloaded.") if already else
                               tr("setup.a_small_instruction_tuned_model", "A small instruction-tuned model from huggingface.co so you can chat right away."),
                               "faint", wrap=True))
        layout.addStretch(1)
        if installed is None:
            runner().submit(components.resolve_llama_cpp, on_result=self._resolved,
                            on_error=lambda msg: self.llama_info.setText(tr("setup.release_lookup_failed_msg_you", "Release lookup failed ({msg}); you can install it later from Settings.", msg=msg)))

    def _resolved(self, release: components.ComponentRelease) -> None:
        self.release = release
        self.llama_info.setText(tr("setup.tag_format_bytes_from_homepage", "{tag} · {format_bytes} from {homepage} ({license}) · stored in {install_root}", tag=release.tag, format_bytes=format_bytes(release.asset_size), homepage=release.homepage, license=release.license, install_root=components.install_root()))

    def wants_llama(self) -> bool:
        return self.llama.isChecked() and self.llama.isEnabled()

    def wants_starter(self) -> bool:
        return self.starter.isChecked() and self.starter.isEnabled()

    def nextId(self) -> int:  # noqa: N802
        wizard = self.wizard()
        if self.wants_llama() or self.wants_starter():
            return wizard.INSTALL
        return wizard.FINISH


class InstallPage(QWizardPage):
    def __init__(self, ctx: AppContext, downloads: DownloadsPage) -> None:
        super().__init__()
        self.ctx = ctx
        self.downloads = downloads
        self.setTitle(tr("setup.downloading", "Downloading"))
        self.setSubTitle(tr("setup.you_can_keep_this_open", "You can keep this open or finish — model downloads continue in the background."))
        layout = QVBoxLayout(self)
        layout.setSpacing(10)
        self.llama_label = label(tr("setup.llama_cpp_tools", "llama.cpp tools"), "h3")
        self.llama_bar = QProgressBar()
        self.llama_bar.setRange(0, 1000)
        self.llama_status = label("", "faint", wrap=True)
        for widget in (self.llama_label, self.llama_bar, self.llama_status):
            layout.addWidget(widget)
        self.starter_label = label(STARTER_MODEL, "h3")
        self.starter_bar = QProgressBar()
        self.starter_bar.setRange(0, 1000)
        self.starter_status = label("", "faint", wrap=True)
        for widget in (self.starter_label, self.starter_bar, self.starter_status):
            layout.addWidget(widget)
        layout.addStretch(1)
        self._stop = threading.Event()
        self._llama_done = True
        ctx.downloads.job_updated.connect(self._on_job)
        ctx.downloads.job_finished.connect(self._on_job)

    def initializePage(self) -> None:  # noqa: N802
        want_llama = self.downloads.wants_llama()
        want_starter = self.downloads.wants_starter()
        for widget in (self.llama_label, self.llama_bar, self.llama_status):
            widget.setVisible(want_llama)
        for widget in (self.starter_label, self.starter_bar, self.starter_status):
            widget.setVisible(want_starter)
        if want_starter:
            self.ctx.downloads.start(STARTER_MODEL, summary=hf_client.ModelSummary(
                id=STARTER_MODEL, pipeline_tag="text-generation", license="apache-2.0", param_count=361_821_120))
            self.starter_status.setText(tr("setup.starting", "Starting…"))
        if want_llama:
            self._llama_done = False
            self.llama_status.setText(tr("setup.starting", "Starting…"))

            def work(progress: Any) -> dict[str, Any]:
                release = self.downloads.release or components.resolve_llama_cpp()
                return components.install_llama_cpp(release, progress=progress, stop_event=self._stop)

            runner().submit(work, on_progress=self._llama_progress, on_result=self._llama_ok,
                            on_error=self._llama_failed)

    def _llama_progress(self, data: dict[str, Any]) -> None:
        if data.get("stage") == "download" and data.get("total"):
            self.llama_bar.setValue(int(data["current"] / data["total"] * 1000))
            self.llama_status.setText(tr("setup.get_format_bytes_of_format", "{get} — {format_bytes} of {format_bytes_2}", get=data.get('file'), format_bytes=format_bytes(data['current']), format_bytes_2=format_bytes(data['total'])))
        elif data.get("stage") in ("verified", "extract"):
            self.llama_status.setText(tr("setup.verified_installing", "Verified, installing…") if data["stage"] == "extract" else
                                      tr("setup_assistant.file_verified", "{file} verified", file=data.get('file')))

    def _llama_ok(self, info: dict[str, Any]) -> None:
        self._llama_done = True
        self.llama_bar.setValue(1000)
        self.llama_status.setText(tr("setup.installed_llama_cpp_get", "✓ Installed llama.cpp {get}", get=info.get('tag')))
        self.completeChanged.emit()

    def _llama_failed(self, message: str) -> None:
        self._llama_done = True
        self.llama_status.setText(tr("setup.message_you_can_retry_from", "✗ {message} — you can retry from Settings › Components.", message=message))
        self.completeChanged.emit()

    def _on_job(self, repo_id: str, *_args: Any) -> None:
        if repo_id != STARTER_MODEL:
            return
        job = self.ctx.downloads.job(repo_id)
        if job is None:
            return
        self.starter_bar.setValue(int(job.fraction * 1000))
        text = {"done": tr("setup_assistant.downloaded", "✓ Downloaded"), "error": f"✗ {job.error}",
                "planning": tr("download.resolving_files", "Resolving files…")}.get(job.status)
        self.starter_status.setText(text or tr("setup_assistant.bytes_of_total", "{done} of {total}",
                                               done=format_bytes(job.downloaded_bytes),
                                               total=format_bytes(job.download_bytes)))

    def isComplete(self) -> bool:  # noqa: N802
        return self._llama_done  # model downloads may continue in the background

    def cleanupPage(self) -> None:  # noqa: N802
        self._stop.set()


class FinishPage(QWizardPage):
    def __init__(self) -> None:
        super().__init__()
        self.setTitle(tr("setup.you_re_all_set", "You're all set"))
        self.setSubTitle(tr("setup.noelle_is_ready", "Noelle is ready."))
        layout = QVBoxLayout(self)
        layout.addWidget(label(tr("setup.start_in_discover_to_find", "Start in Discover to find a model — every card shows whether it fits this "
                               "computer. Downloaded models appear under Discover › Downloaded and in Compare."),
                               wrap=True))
        layout.addWidget(label(tr("setup.you_can_change_your_token", "You can change your token, downloads and runtime options any time in Settings, "
                               "and run this assistant again from Settings › About."), "muted", wrap=True))
        layout.addStretch(1)


class SetupAssistant(QWizard):
    WELCOME, ACCOUNT, HARDWARE, DOWNLOADS, INSTALL, FINISH = range(6)

    def __init__(self, ctx: AppContext, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.ctx = ctx
        self.setWindowTitle(tr("setup.noelle_setup", "Noelle Setup"))
        self.setWizardStyle(QWizard.WizardStyle.ModernStyle)
        self.setMinimumSize(680, 520)
        self.setOption(QWizard.WizardOption.NoBackButtonOnLastPage, True)
        self.setPixmap(QWizard.WizardPixmap.LogoPixmap, icons.app_icon().pixmap(QSize(48, 48)))
        self.setStyleSheet(f"QWizard, QWizardPage {{ background: {theme.BG}; }}")
        self.downloads_page = DownloadsPage(ctx)
        self.setPage(self.WELCOME, WelcomePage())
        self.setPage(self.ACCOUNT, AccountPage(ctx))
        self.setPage(self.HARDWARE, HardwarePage(ctx))
        self.setPage(self.DOWNLOADS, self.downloads_page)
        self.setPage(self.INSTALL, InstallPage(ctx, self.downloads_page))
        self.setPage(self.FINISH, FinishPage())
        # An installer can import the token before launching the app. In that case do not present
        # the empty token form again: start at the hardware check. The token can be replaced in Settings.
        self.setStartId(self.HARDWARE if hf_client.get_token() else self.WELCOME)
        self.finished.connect(self._on_finished)

    def _on_finished(self, result: int) -> None:
        if result == QWizard.DialogCode.Accepted:
            log.info("setup assistant completed")
            self.ctx.settings.update({"setup.completed": True, "setup.version": __version__})
        else:
            log.info("setup assistant closed without completing")


def should_run(settings: Any) -> bool:
    return not settings.get("setup.completed", False)


def run_assistant(ctx: AppContext, parent: QWidget | None = None) -> int:
    wizard = SetupAssistant(ctx, parent)
    return wizard.exec()

