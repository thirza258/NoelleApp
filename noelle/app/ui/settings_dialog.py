"""Settings: Hugging Face account, storage, runtime and environments, grounding."""

from __future__ import annotations

import os
import threading
from pathlib import Path
from typing import Any

from PySide6.QtCore import Qt, QUrl
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QScrollArea,
    QSpinBox,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from noelle import __version__, paths
from noelle.app import theme
from noelle.app.context import AppContext
from noelle.app.services import hf_client
from noelle.app.services.task_runner import runner
from noelle.app.ui.widgets.common import Banner, button, divider, label

RUNTIME_KEYS = ("runtime.device", "runtime.memory_budget_gb", "runtime.safety_headroom", "runtime.keep_models_loaded",
                "runtime.offline", "runtime.environment")

# Settings › AI Providers: provider id, section title, key placeholder, status shown while a key exists.
CLOUD_KEY_SECTIONS = (
    ("openai", "OpenAI Direct API", "sk-…  (leave empty to keep current)", "● Connected"),
    ("openrouter", "OpenRouter Gateway", "sk-or-…  (leave empty to keep current)", "● Connected (100+ models)"),
    ("anthropic", "Anthropic Claude API", "sk-ant-…  (leave empty to keep current)", "● Connected"),
    ("gemini", "Google Gemini API", "AIza…  (leave empty to keep current)", "● Connected"),
)
PROVIDER_NAMES = {"openai": "OpenAI", "openrouter": "OpenRouter", "anthropic": "Anthropic", "gemini": "Gemini"}


class SettingsDialog(QDialog):
    def __init__(self, ctx: AppContext, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.ctx = ctx
        self.runtime_restart_needed = False
        self.theme_changed = False
        self._before = {key: ctx.settings.get(key) for key in RUNTIME_KEYS}
        self._env_stop: threading.Event | None = None
        self.setWindowTitle("Settings")
        self.setMinimumSize(880, 600)
        self.resize(960, 720)
        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        body = QHBoxLayout()
        body.setContentsMargins(0, 0, 0, 0)
        body.setSpacing(0)
        self.category_list = QListWidget()
        self.category_list.setObjectName("SettingsNav")
        self.category_list.setFixedWidth(190)
        self.category_pages = QStackedWidget()
        for builder, title in (
            (self._general_tab, "General"),
            (self._appearance_tab, "Appearance"),
            (self._ai_providers_tab, "Providers"),
            (self._account_tab, "Account"),
            (self._security_tab, "Security"),
            (self._runtime_tab, "Runtime"),
            (self._environments_tab, "Environments"),
            (self._storage_tab, "Storage"),
            (self._grounding_tab, "Grounding"),
            (self._chat_voice_tab, "Assistant"),
            (self._components_tab, "Components"),
            (self._about_tab, "About"),
        ):
            self.category_pages.addWidget(builder())
            self.category_list.addItem(QListWidgetItem(title))
        self.category_list.currentRowChanged.connect(self.category_pages.setCurrentIndex)
        self.category_list.setCurrentRow(0)
        body.addWidget(self.category_list)
        body.addWidget(self.category_pages, 1)
        root.addLayout(body, 1)
        footer = QWidget()
        footer_layout = QHBoxLayout(footer)
        footer_layout.setContentsMargins(16, 10, 16, 12)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Save | QDialogButtonBox.StandardButton.Cancel)
        buttons.accepted.connect(self._save)
        buttons.rejected.connect(self.reject)
        footer_layout.addWidget(buttons)
        root.addWidget(footer)

    # ---------------------------------------------------------------- tabs
    def _page(self) -> tuple[QWidget, QVBoxLayout]:
        content = QWidget()
        layout = QVBoxLayout(content)
        layout.setContentsMargins(18, 16, 16, 10)
        layout.setSpacing(12)
        page = QScrollArea()
        page.setWidgetResizable(True)
        page.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        page.setWidget(content)
        return page, layout

    def _account_tab(self) -> QWidget:
        page, layout = self._page()
        layout.addWidget(label("Hugging Face access token", "h3"))
        layout.addWidget(label("Needed for gated or private repositories. It is stored in your operating system's "
                               "credential vault (Keychain / Credential Manager / Secret Service), sent only to the "
                               "Hub for metadata and downloads, and never passed to inference workers or prompts.",
                               "muted", wrap=True))
        row = QHBoxLayout()
        self.token = QLineEdit()
        self.token.setEchoMode(QLineEdit.EchoMode.Password)
        self.token.setPlaceholderText("hf_…  (leave empty to keep the current token)")
        row.addWidget(self.token, 1)
        verify = button("Verify", "check")
        verify.clicked.connect(self._verify_token)
        row.addWidget(verify)
        remove = button("Remove", "trash", "danger")
        remove.clicked.connect(self._remove_token)
        row.addWidget(remove)
        layout.addLayout(row)
        self.token_status = label("A token is stored." if hf_client.get_token() else "No token stored.", "faint")
        layout.addWidget(self.token_status)
        create = button("Create a token on huggingface.co", "external", "link")
        create.clicked.connect(lambda: QDesktopServices.openUrl(QUrl("https://huggingface.co/settings/tokens")))
        layout.addWidget(create)
        layout.addStretch(1)
        return page

    def _ai_providers_tab(self) -> QWidget:
        page, layout = self._page()
        layout.addWidget(label("AI Cloud Providers & Gateways", "h3"))
        layout.addWidget(label("Connect OpenAI, OpenRouter, Anthropic or Google Gemini to compose and benchmark "
                               "hybrid workflows. Keys are stored securely in your OS credential vault and never "
                               "logged.", "muted", wrap=True))
        self.key_inputs: dict[str, QLineEdit] = {}
        self.key_status: dict[str, QLabel] = {}
        self.key_buttons: dict[str, dict[str, QPushButton]] = {}
        for index, (provider_id, title, placeholder, connected) in enumerate(CLOUD_KEY_SECTIONS):
            if index:
                layout.addSpacing(10)
            layout.addWidget(label(title, "strong"))
            row = QHBoxLayout()
            field = QLineEdit()
            field.setEchoMode(QLineEdit.EchoMode.Password)
            field.setPlaceholderText(placeholder)
            row.addWidget(field, 1)
            save = button("Save", "check")
            save.clicked.connect(lambda _checked=False, pid=provider_id: self._save_key(
                pid, self.key_inputs[pid], self.key_status[pid]))
            row.addWidget(save)
            remove = button("Remove", "trash", "danger")
            remove.clicked.connect(lambda _checked=False, pid=provider_id: self._delete_key(
                pid, self.key_inputs[pid], self.key_status[pid]))
            row.addWidget(remove)
            test = button("Test", "plug", tooltip="Check the stored key with a free list-models request")
            test.clicked.connect(lambda _checked=False, pid=provider_id: self._test_key(pid))
            row.addWidget(test)
            layout.addLayout(row)
            status = label(self._key_status_text(provider_id, connected), "faint")
            layout.addWidget(status)
            self.key_inputs[provider_id] = field
            self.key_status[provider_id] = status
            self.key_buttons[provider_id] = {"save": save, "remove": remove, "test": test}
        self._ollama_section(layout)
        self.openai_token, self.openai_status = self.key_inputs["openai"], self.key_status["openai"]
        self.openrouter_token, self.openrouter_status = self.key_inputs["openrouter"], self.key_status["openrouter"]
        self.anthropic_token, self.anthropic_status = self.key_inputs["anthropic"], self.key_status["anthropic"]
        self.gemini_token, self.gemini_status = self.key_inputs["gemini"], self.key_status["gemini"]
        layout.addStretch(1)
        return page

    # ---------------------------------------------------------------- Ollama (local server)
    def _ollama_section(self, layout: QVBoxLayout) -> None:
        from noelle.providers.ollama_provider import DEFAULT_BASE_URL, configured_base_url

        layout.addSpacing(10)
        layout.addWidget(label("Ollama (local server)", "strong"))
        layout.addWidget(label("Use models served by Ollama on this computer or on your local network. Addresses "
                               "on the internet are not allowed. A server on another computer counts as sending "
                               "data off this device.", "faint", wrap=True))
        row = QHBoxLayout()
        self.ollama_url = QLineEdit()
        self.ollama_url.setPlaceholderText(DEFAULT_BASE_URL)
        self.ollama_url.setText(configured_base_url(self.ctx.settings))
        row.addWidget(self.ollama_url, 1)
        self.ollama_test = button("Test", "plug", tooltip="Check that Ollama is running at this address and count "
                                                          "its models")
        self.ollama_test.clicked.connect(self._test_ollama)
        row.addWidget(self.ollama_test)
        layout.addLayout(row)
        self.ollama_status = label("Not checked yet.", "faint")
        layout.addWidget(self.ollama_status)

    def _test_ollama(self) -> None:
        """Probe the Ollama server off the GUI thread; the result goes to the status line."""
        from noelle.providers.ollama_provider import (
            DEFAULT_BASE_URL,
            OllamaProvider,
            is_loopback_url,
            normalize_base_url,
        )
        from noelle.providers.provider import ProviderError

        url = self.ollama_url.text().strip() or DEFAULT_BASE_URL
        try:
            url = normalize_base_url(url)
        except ProviderError as exc:
            self.ollama_status.setText("✕ " + exc.info.message)
            return
        if not is_loopback_url(url) and self._local_only_active():
            self.ollama_status.setText("○ Local-only mode is on; a server on another computer cannot be tested.")
            return
        provider = OllamaProvider(base_url=url, local_only=self._local_only_active)
        self.ollama_test.setEnabled(False)
        self.ollama_status.setText("… Checking Ollama")

        def done(result: Any) -> None:
            ok, message = result
            self.ollama_status.setText(("● " if ok else "✕ ") + str(message))
            self.ollama_test.setEnabled(True)

        def failed(message: str) -> None:
            self.ollama_status.setText("✕ " + str(message))
            self.ollama_test.setEnabled(True)

        runner().submit(provider.test_connection, on_result=done, on_error=failed)

    def _ollama_url_to_save(self) -> str | None:
        """The validated address to store, or ``None`` after telling the user why it is invalid."""
        from noelle.providers.ollama_provider import DEFAULT_BASE_URL, normalize_base_url
        from noelle.providers.provider import ProviderError

        try:
            return normalize_base_url(self.ollama_url.text().strip() or DEFAULT_BASE_URL)
        except ProviderError as exc:
            QMessageBox.warning(self, "Ollama address not saved", exc.info.message)
            return None

    @staticmethod
    def _key_status_text(provider_id: str, connected: str = "● Connected") -> str:
        """Status line for a provider key; the key itself is never shown back."""
        from noelle.providers.credentials import env_var_names, get_api_key

        if not get_api_key(provider_id):
            return "○ No API key configured"
        env = next((name for name in env_var_names(provider_id) if os.environ.get(name, "").strip()), None)
        return f"● Connected (using {env} from the environment)" if env else connected

    def _local_only_active(self) -> bool:
        checkbox = getattr(self, "local_only", None)
        if checkbox is not None and checkbox.isChecked():
            return True
        return bool(self.ctx.settings.get("privacy.local_only", False))

    def _save_key(self, provider_id: str, input_widget: QLineEdit, status_label: QLabel) -> None:
        from noelle.providers.credentials import set_api_key
        key = input_widget.text().strip()
        if key:
            saved = set_api_key(provider_id, key)
            input_widget.clear()
            status_label.setText(self._key_status_text(provider_id))
            name = PROVIDER_NAMES.get(provider_id, provider_id.upper())
            if saved:
                QMessageBox.information(self, "Key Saved", f"{name} API key stored securely in OS vault.")
            else:
                QMessageBox.warning(
                    self, "Key not saved to the vault",
                    f"The operating system's credential vault refused the {name} API key. It works until Noelle "
                    "closes, but you will need to enter it again next time. Check that your keychain is unlocked.")

    def _delete_key(self, provider_id: str, input_widget: QLineEdit, status_label: QLabel) -> None:
        from noelle.providers.credentials import delete_api_key
        delete_api_key(provider_id)
        input_widget.clear()
        status_label.setText(self._key_status_text(provider_id))
        name = PROVIDER_NAMES.get(provider_id, provider_id.upper())
        QMessageBox.information(self, "Key Removed", f"{name} API key removed from vault.")

    def _test_key(self, provider_id: str) -> None:
        """Validate the stored key off the GUI thread; the result goes to the status line."""
        status = self.key_status[provider_id]
        if self._local_only_active():
            status.setText("○ Local-only mode is on; connection tests are disabled.")
            return
        from noelle.app.services.provider_manager import check_connection

        test_button = self.key_buttons[provider_id]["test"]
        test_button.setEnabled(False)
        status.setText("… Testing the connection")

        def done(result: Any) -> None:
            ok, message = result
            status.setText(("● " if ok else "✕ ") + str(message))
            test_button.setEnabled(True)

        def failed(message: str) -> None:
            status.setText("✕ " + str(message))
            test_button.setEnabled(True)

        runner().submit(check_connection, provider_id, on_result=done, on_error=failed)

    def _appearance_tab(self) -> QWidget:
        page, layout = self._page()
        layout.addWidget(label("Theme", "h3"))
        layout.addWidget(label("Light uses a white window; Dark uses neutral greys. “Match system” follows your "
                               "operating system's appearance each time Noelle starts.", "muted", wrap=True))
        form = QFormLayout()
        self.theme_choice = QComboBox()
        for key, text in theme.THEMES.items():
            self.theme_choice.addItem(text, key)
        current = str(self.ctx.settings.get("ui.theme") or "system")
        self.theme_choice.setCurrentIndex(max(self.theme_choice.findData(current), 0))
        form.addRow("Theme", self.theme_choice)
        layout.addLayout(form)

        layout.addWidget(divider())
        layout.addWidget(label("Display", "h3"))
        layout.addWidget(label("Scale the entire interface and choose how dense controls, tables and spacing are.",
                               "muted", wrap=True))
        display_form = QFormLayout()
        self.ui_scale = QComboBox()
        for text, value in (("85% — most compact", 0.85), ("100% — default", 1.0),
                            ("115% — larger", 1.15), ("130% — largest", 1.30)):
            self.ui_scale.addItem(text, value)
        current_scale = float(self.ctx.settings.get("ui.scale", 1.0) or 1.0)
        best = min(range(self.ui_scale.count()), key=lambda i: abs(float(self.ui_scale.itemData(i)) - current_scale))
        self.ui_scale.setCurrentIndex(best)
        display_form.addRow("Interface scale", self.ui_scale)
        self.density_choice = QComboBox()
        self.density_choice.addItem("Compact", "compact")
        self.density_choice.addItem("Comfortable", "comfortable")
        density = str(self.ctx.settings.get("ui.density") or "compact")
        self.density_choice.setCurrentIndex(max(self.density_choice.findData(density), 0))
        display_form.addRow("Density", self.density_choice)
        layout.addLayout(display_form)
        self.reduced_motion = QCheckBox("Reduce animations (hero collapse and panel transitions)")
        self.reduced_motion.setChecked(bool(self.ctx.settings.get("ui.reduced_motion", False)))
        layout.addWidget(self.reduced_motion)
        layout.addWidget(Banner("info", "Theme, scale and density apply after Noelle restarts. Downloads in progress "
                                        "pause and resume afterwards."))
        layout.addStretch(1)
        return page

    def _runtime_tab(self) -> QWidget:
        page, layout = self._page()
        form = QFormLayout()
        form.setVerticalSpacing(10)
        self.device = QComboBox()
        for text, value in (("Auto", "auto"), ("NVIDIA CUDA", "cuda"), ("Apple Metal (MPS)", "mps"), ("CPU only", "cpu")):
            self.device.addItem(text, value)
        self.device.setCurrentIndex(max(self.device.findData(self.ctx.settings.get("runtime.device", "auto")), 0))
        form.addRow("Preferred device", self.device)
        self.budget = QDoubleSpinBox()
        self.budget.setRange(0, 1024)
        self.budget.setDecimals(1)
        self.budget.setSuffix(" GB")
        self.budget.setSpecialValueText("Auto (detected)")
        self.budget.setValue(float(self.ctx.settings.get("runtime.memory_budget_gb") or 0))
        form.addRow("Memory budget override", self.budget)
        self.headroom = QSpinBox()
        self.headroom.setRange(5, 50)
        self.headroom.setSuffix(" %")
        self.headroom.setValue(int(float(self.ctx.settings.get("runtime.safety_headroom", 0.15)) * 100))
        form.addRow("Safety headroom", self.headroom)
        self.keep_loaded = QCheckBox("Keep models resident between requests (LRU eviction when memory is needed)")
        self.keep_loaded.setChecked(bool(self.ctx.settings.get("runtime.keep_models_loaded", True)))
        form.addRow("", self.keep_loaded)
        self.offline = QCheckBox("Inference runtime never contacts the Hub (HF_HUB_OFFLINE)")
        self.offline.setChecked(bool(self.ctx.settings.get("runtime.offline", True)))
        form.addRow("", self.offline)
        layout.addLayout(form)
        layout.addWidget(Banner("info", "Changing these restarts the model runtime; loaded models are unloaded."))
        layout.addStretch(1)
        return page

    def _environments_tab(self) -> QWidget:
        page, layout = self._page()
        layout.addWidget(label("Isolated runtime environments", "h3"))
        layout.addWidget(label("Create separate virtual environments (under ~/.noelle/environments) when model families "
                               "need conflicting dependencies. The runtime can run from any verified environment.",
                               "muted", wrap=True))
        row = QHBoxLayout()
        row.addWidget(label("Run the runtime from", "muted"))
        self.environment = QComboBox()
        row.addWidget(self.environment, 1)
        layout.addLayout(row)
        self.env_list = QListWidget()
        self.env_list.setMaximumHeight(130)
        layout.addWidget(self.env_list)
        buttons = QHBoxLayout()
        create = button("Create…", "plus")
        create.clicked.connect(self._create_env)
        buttons.addWidget(create)
        verify = button("Verify", "check")
        verify.clicked.connect(self._verify_env)
        buttons.addWidget(verify)
        remove = button("Remove", "trash", "danger")
        remove.clicked.connect(self._remove_env)
        buttons.addWidget(remove)
        self.env_cancel = button("Cancel install", "x", "ghost")
        self.env_cancel.clicked.connect(lambda: self._env_stop and self._env_stop.set())
        self.env_cancel.hide()
        buttons.addWidget(self.env_cancel)
        buttons.addStretch(1)
        layout.addLayout(buttons)
        self.env_log = QPlainTextEdit()
        self.env_log.setReadOnly(True)
        self.env_log.setProperty("code", True)
        self.env_log.setMaximumBlockCount(2000)
        layout.addWidget(self.env_log, 1)
        self._refresh_envs()
        return page

    def _storage_tab(self) -> QWidget:
        page, layout = self._page()
        form = QFormLayout()
        form.setVerticalSpacing(10)
        hf_home = self.ctx.settings.get("storage.hf_home")
        form.addRow("Hugging Face cache", label(str(paths.hf_hub_cache(hf_home)), "mono", selectable=True))
        form.addRow("Noelle data", label(str(paths.home()), "mono", selectable=True))
        self.download_mode = QComboBox()
        self.download_mode.addItem("Hugging Face cache (deduplicated, shared with other tools)", "hf_cache")
        self.download_mode.addItem("Explicit folders under ~/.noelle/models", "local_dir")
        self.download_mode.setCurrentIndex(max(self.download_mode.findData(self.ctx.settings.get("storage.download_mode")), 0))
        form.addRow("Download into", self.download_mode)
        self.workers = QSpinBox()
        self.workers.setRange(1, 16)
        self.workers.setValue(int(self.ctx.settings.get("storage.max_download_workers", 8)))
        form.addRow("Parallel file downloads", self.workers)
        self.verify = QCheckBox("Verify SHA-256 of every downloaded weight file")
        self.verify.setChecked(bool(self.ctx.settings.get("storage.verify_checksums", True)))
        form.addRow("", self.verify)
        layout.addLayout(form)
        layout.addWidget(label("To move the cache to another drive, use Storage › Relocate cache.", "faint"))
        layout.addStretch(1)
        return page

    def _grounding_tab(self) -> QWidget:
        page, layout = self._page()
        form = QFormLayout()
        form.setVerticalSpacing(10)
        self.searxng = QLineEdit(str(self.ctx.settings.get("web_search.searxng_url") or ""))
        self.searxng.setPlaceholderText("http://127.0.0.1:8888 (a SearXNG instance with JSON output enabled)")
        form.addRow("Web search (SearXNG)", self.searxng)
        self.embed_model = QLineEdit(str(self.ctx.settings.get("rag.embedding_model")))
        form.addRow("Embedding model", self.embed_model)
        self.top_k = QSpinBox()
        self.top_k.setRange(1, 20)
        self.top_k.setValue(int(self.ctx.settings.get("rag.top_k", 4)))
        form.addRow("Passages per answer", self.top_k)
        self.chunk = QSpinBox()
        self.chunk.setRange(64, 2048)
        self.chunk.setSingleStep(64)
        self.chunk.setValue(int(self.ctx.settings.get("rag.chunk_tokens", 512)))
        form.addRow("Chunk size (tokens)", self.chunk)
        self.overlap = QSpinBox()
        self.overlap.setRange(0, 512)
        self.overlap.setValue(int(self.ctx.settings.get("rag.chunk_overlap", 64)))
        form.addRow("Chunk overlap (tokens)", self.overlap)
        self.web_budget = QSpinBox()
        self.web_budget.setRange(1000, 32000)
        self.web_budget.setSingleStep(1000)
        self.web_budget.setValue(int(self.ctx.settings.get("web_search.context_chars", 8000)))
        form.addRow("Web context budget (chars)", self.web_budget)
        layout.addLayout(form)
        layout.addWidget(label("Document grounding never leaves this machine. Web search sends only the generated "
                               "search queries to your configured search provider.", "faint", wrap=True))
        layout.addStretch(1)
        return page

    def _components_tab(self) -> QWidget:
        page, layout = self._page()
        layout.addWidget(label("llama.cpp tools", "h3"))
        layout.addWidget(label("Needed to create GGUF builds (Optimize › GGUF) and to run GGUF models. Downloaded "
                               "from the official llama.cpp releases only when you ask for it.", "muted", wrap=True))
        self.component_status = label("", "faint", wrap=True)
        layout.addWidget(self.component_status)
        row = QHBoxLayout()
        self.component_install = button("Download…", "download", "primary")
        self.component_install.clicked.connect(self._install_component)
        row.addWidget(self.component_install)
        self.component_remove = button("Remove", "trash", "danger")
        self.component_remove.clicked.connect(self._remove_component)
        row.addWidget(self.component_remove)
        row.addStretch(1)
        layout.addLayout(row)
        layout.addStretch(1)
        self._refresh_component()
        return page

    def _refresh_component(self) -> None:
        from noelle.app.services import components

        info = components.installed_llama_cpp()
        if info:
            self.component_status.setText(f"Installed: llama.cpp {info.get('tag')} in {info.get('path')}")
        else:
            server = components.llama_server_binary()
            self.component_status.setText(f"Not installed by Noelle{f' (found {server} on PATH)' if server else ''}.")
        self.component_install.setText("Update…" if info else "Download…")
        self.component_remove.setEnabled(info is not None)

    def _install_component(self) -> None:
        from noelle.app.ui.component_dialog import ComponentInstallDialog

        ComponentInstallDialog(self).exec()
        self._refresh_component()

    def _remove_component(self) -> None:
        from noelle.app.services import components

        if QMessageBox.question(self, "Remove llama.cpp tools", "Delete the downloaded llama.cpp tools? GGUF builds "
                                "you created are kept.") == QMessageBox.StandardButton.Yes:
            components.remove_llama_cpp()
            self._refresh_component()

    def _general_tab(self) -> QWidget:
        page, layout = self._page()
        s = self.ctx.settings
        layout.addWidget(label("Language", "h3"))
        layout.addWidget(label("Application language for menus, labels and messages.", "muted", wrap=True))
        self.ui_language = QComboBox()
        for text, value in (("System default", "system"), ("English", "en"), ("Bahasa Indonesia", "id")):
            self.ui_language.addItem(text, value)
        self.ui_language.setCurrentIndex(max(self.ui_language.findData(s.get("ui.language", "system")), 0))
        layout.addWidget(self.ui_language)

        layout.addWidget(divider())
        layout.addWidget(label("Updates & notifications", "h3"))
        self.check_app_updates = QComboBox()
        self.check_app_updates.addItem("Ask at first run", None)
        self.check_app_updates.addItem("Check automatically", True)
        self.check_app_updates.addItem("Never check", False)
        self.check_app_updates.setCurrentIndex(max(self.check_app_updates.findData(s.get("updates.check_app")), 0))
        layout.addWidget(self.check_app_updates)
        self.check_model_updates = QCheckBox("Check downloaded models for new Hub revisions")
        self.check_model_updates.setChecked(bool(s.get("updates.check_models", True)))
        layout.addWidget(self.check_model_updates)
        layout.addWidget(label("Background work (downloads, training, evaluations) reports completion through "
                               "notifications and the bell menu in the toolbar.", "faint", wrap=True))
        layout.addStretch(1)
        return page

    def _security_tab(self) -> QWidget:
        page, layout = self._page()
        s = self.ctx.settings
        layout.addWidget(label("Privacy", "h3"))
        layout.addWidget(label("Noelle keeps inference, indexing and training on this machine. These switches control "
                               "the optional network paths.", "muted", wrap=True))
        self.local_only = QCheckBox("Local-only mode: no optional network calls (search, updates, cloud fallback)")
        self.local_only.setChecked(bool(s.get("privacy.local_only", False)))
        layout.addWidget(self.local_only)
        self.cloud_fallback = QCheckBox("Allow cloud fallback when the local model cannot run")
        self.cloud_fallback.setChecked(bool(s.get("cloud_fallback.enabled", False)))
        layout.addWidget(self.cloud_fallback)

        layout.addWidget(divider())
        layout.addWidget(label("Routing", "h3"))
        self.provider_chat = QComboBox()
        self.provider_chat.addItem("Local first (cloud fallback allowed)", "local")
        self.provider_chat.addItem("Cloud first", "cloud")
        self.provider_chat.setCurrentIndex(max(self.provider_chat.findData(s.get("providers.chat", "local")), 0))
        layout.addWidget(self.provider_chat)
        layout.addWidget(label("Cloud providers are configured in the Providers tab. API keys live in the operating "
                               "system credential store, never in the settings file.", "faint", wrap=True))
        layout.addStretch(1)
        return page

    def _chat_voice_tab(self) -> QWidget:
        page, layout = self._page()
        s = self.ctx.settings
        layout.addWidget(label("Conversations", "eyebrow"))
        self.chats_save = QCheckBox("Save chats on this machine")
        self.chats_save.setChecked(bool(s.get("chats.save", True)))
        layout.addWidget(self.chats_save)
        self.chats_audio = QCheckBox("Keep voice recordings with saved chats")
        self.chats_audio.setChecked(bool(s.get("chats.save_audio", False)))
        layout.addWidget(self.chats_audio)

        layout.addWidget(divider())
        layout.addWidget(label("Voice", "eyebrow"))
        form = QFormLayout()
        self.voice_asr = QComboBox()
        self.voice_tts = QComboBox()
        for combo, family, key in ((self.voice_asr, "asr", "voice.asr_model"),
                                   (self.voice_tts, "tts", "voice.tts_model")):
            combo.addItem("Auto (first downloaded)", None)
            try:
                for record in self.ctx.registry.list_models(family=family):
                    if record.exists_on_disk():
                        combo.addItem(record.repo_id, record.repo_id)
            except Exception:  # noqa: BLE001
                pass
            index = combo.findData(s.get(key))
            combo.setCurrentIndex(max(index, 0))
        form.addRow(label("Speech recognition", "muted"), self.voice_asr)
        form.addRow(label("Speech synthesis", "muted"), self.voice_tts)
        self.voice_language = QComboBox()
        for text, value in (("Auto-detect", "auto"), ("English", "en"), ("Indonesian", "id"), ("Japanese", "ja")):
            self.voice_language.addItem(text, value)
        self.voice_language.setCurrentIndex(max(self.voice_language.findData(s.get("voice.language", "auto")), 0))
        form.addRow(label("Language", "muted"), self.voice_language)
        layout.addLayout(form)
        self.voice_silence = QCheckBox("Stop recording automatically after silence (headphones recommended)")
        self.voice_silence.setChecked(bool(s.get("voice.auto_send_on_silence", False)))
        layout.addWidget(self.voice_silence)

        layout.addWidget(divider())
        layout.addWidget(label("Tools", "eyebrow"))
        self.tool_checks: dict[str, QCheckBox] = {}
        enabled = set(s.get("tools.enabled") or [])
        for name, text in (("calculator", "Calculator"), ("current_datetime", "Date & time"),
                           ("knowledge_search", "Knowledge base search"), ("web_search", "Web search (network)")):
            check = QCheckBox(text)
            check.setChecked(name in enabled)
            self.tool_checks[name] = check
            layout.addWidget(check)

        layout.addStretch(1)
        return page

    def _about_tab(self) -> QWidget:
        page, layout = self._page()
        layout.addWidget(label(f"Noelle Desktop AI Studio {__version__}", "h3"))
        layout.addWidget(label("Local-first workbench for open-weight models. Inference, document indexing and the "
                               "API server run on this machine.", "muted", wrap=True))
        rerun = button("Run setup assistant…", "wand")
        rerun.clicked.connect(self._run_assistant)
        layout.addWidget(rerun)
        report = button("Report a problem…", "alert")
        report.setToolTip("Builds a redacted diagnostics zip locally; nothing is uploaded")
        report.clicked.connect(self._report_problem)
        layout.addWidget(report)
        check = button("Check for updates now", "refresh")
        check.clicked.connect(self._check_updates)
        layout.addWidget(check)
        for caption, path in (("Data folder", paths.home()), ("Logs", paths.logs_dir()),
                              ("Exports", paths.exports_dir())):
            btn = button(f"Open {caption.lower()} — {path}", "folder", "link")
            btn.clicked.connect(lambda _=False, p=path: QDesktopServices.openUrl(QUrl.fromLocalFile(str(p))))
            layout.addWidget(btn)
        layout.addStretch(1)
        return page

    def _run_assistant(self) -> None:
        from noelle.app.ui.setup_assistant import run_assistant

        run_assistant(self.ctx, self)

    def _check_updates(self) -> None:
        from noelle.app.services import update_checker

        if self.ctx.settings.get("privacy.local_only", False):
            QMessageBox.information(self, "Local-only mode",
                                    "Update checks are disabled while Local-only mode is on.")
            return

        def work() -> Any:
            return update_checker.check_app()

        def done(update: Any) -> None:
            if update is None:
                QMessageBox.information(self, "No updates", "You are running the latest stable version.")
            else:
                QMessageBox.information(self, "Update available",
                                        f"Noelle {update.version} is available.\n\n{update.notes[:600]}\n\n"
                                        f"{update.url}")

        runner().submit(work, on_result=done, on_error=lambda message: QMessageBox.warning(
            self, "Update check failed", message))

    def _report_problem(self) -> None:
        from noelle.app.services import diagnostics

        description, ok = QInputDialog.getMultiLineText(
            self, "Report a problem",
            "What happened? (paths and credentials are removed from the report)")
        if not ok:
            return
        target, _ = QFileDialog.getSaveFileName(self, "Save diagnostics report",
                                                str(Path.home() / "noelle-report.zip"), "Zip (*.zip)")
        if not target:
            return

        def work() -> Any:
            return diagnostics.build_report(
                target, description=description, settings=self.ctx.settings,
                loaded_models=getattr(self.ctx.runtime, "loaded_models", []),
                runtime_caps=getattr(self.ctx.runtime, "runtime_caps", {}),
                log_dir=paths.logs_dir())

        runner().submit(
            work,
            on_result=lambda path: QMessageBox.information(
                self, "Report saved",
                f"Saved to:\n{path}\n\nReview the zip before sharing it. Noelle did not upload anything."),
            on_error=lambda message: QMessageBox.warning(self, "Report not saved", message))

    # --------------------------------------------------------------- token
    def _verify_token(self) -> None:
        token = self.token.text().strip() or hf_client.get_token()
        if not token:
            self.token_status.setText("Enter a token first.")
            return
        self.token_status.setText("Checking…")
        runner().submit(self.ctx.hf.whoami, token,
                        on_result=lambda info: self.token_status.setText(f"Valid — signed in as {info.get('name')}"),
                        on_error=lambda msg: self.token_status.setText(f"Token rejected: {msg}"))

    def _remove_token(self) -> None:
        if not hf_client.clear_token():
            QMessageBox.warning(self, "Token not removed",
                                "The credential store refused to delete the token. Unlock it and try again.")
            return
        self.token.clear()
        self.token_status.setText("Token removed from the credential store.")

    # -------------------------------------------------------- environments
    def _refresh_envs(self) -> None:
        from noelle.runtime import environment_manager

        current = self.ctx.settings.get("runtime.environment")
        self.environment.clear()
        self.environment.addItem("This application's Python", None)
        self.env_list.clear()
        for env in environment_manager.list_environments():
            verified = "verified" if env.get("verified") else "not verified"
            item = QListWidgetItem(f"{env['name']} · {', '.join(env.get('profiles') or [])} · {verified}"
                                   + (f" · torch {env['torch_version']} on {env.get('device')}" if env.get("torch_version")
                                      else ""))
            item.setData(256, env["name"])
            self.env_list.addItem(item)
            self.environment.addItem(env["name"], env["name"])
        self.environment.setCurrentIndex(max(self.environment.findData(current), 0))

    def _selected_env(self) -> str | None:
        item = self.env_list.currentItem()
        return item.data(256) if item else None

    def _create_env(self) -> None:
        from noelle.runtime import environment_manager

        name, ok = QInputDialog.getText(self, "New environment", "Name (letters, digits, - _ .):")
        if not ok or not name.strip():
            return
        options = sorted(environment_manager.PROFILES)
        profiles, ok = QInputDialog.getText(self, "Profiles", f"Profiles to install ({', '.join(options)}):",
                                            text="base,rag")
        if not ok:
            return
        chosen = [p.strip() for p in profiles.split(",") if p.strip()]
        self._env_stop = threading.Event()
        self.env_cancel.show()
        self.env_log.appendPlainText(f"$ creating {name} with {', '.join(chosen)}")

        def work(progress: Any) -> dict[str, Any]:
            return environment_manager.create_environment(name.strip(), chosen, progress=progress,
                                                          stop_event=self._env_stop)

        runner().submit(work, on_progress=lambda line: self.env_log.appendPlainText(str(line)),
                        on_result=lambda _r: (self.env_log.appendPlainText("✓ environment ready"), self._refresh_envs()),
                        on_error=lambda msg: self.env_log.appendPlainText(f"✗ {msg}"),
                        on_finished=self.env_cancel.hide)

    def _verify_env(self) -> None:
        from noelle.runtime import environment_manager

        name = self._selected_env()
        if not name:
            return
        self.env_log.appendPlainText(f"$ verifying {name}")
        runner().submit(environment_manager.verify_environment, name,
                        on_result=lambda r: (self.env_log.appendPlainText(str(r)), self._refresh_envs()),
                        on_error=lambda msg: self.env_log.appendPlainText(f"✗ {msg}"))

    def _remove_env(self) -> None:
        from noelle.runtime import environment_manager

        name = self._selected_env()
        if not name:
            return
        if QMessageBox.question(self, "Remove environment", f"Delete the environment '{name}' and its packages?") \
                != QMessageBox.StandardButton.Yes:
            return
        environment_manager.remove_environment(name)
        self._refresh_envs()

    # ---------------------------------------------------------------- save
    def _save(self) -> None:
        token = self.token.text().strip()
        if token:
            try:
                hf_client.set_token(token)
            except Exception as exc:
                QMessageBox.warning(self, "Token not saved", f"The credential store refused the token: {exc}")
                return
        ollama_url = self._ollama_url_to_save()
        if ollama_url is None:
            return
        s = self.ctx.settings
        s.update({
            "ollama.base_url": ollama_url,
            "runtime.device": self.device.currentData(),
            "runtime.memory_budget_gb": self.budget.value() or None,
            "runtime.safety_headroom": self.headroom.value() / 100,
            "runtime.keep_models_loaded": self.keep_loaded.isChecked(),
            "runtime.offline": self.offline.isChecked(),
            "runtime.environment": self.environment.currentData(),
            "storage.download_mode": self.download_mode.currentData(),
            "storage.max_download_workers": self.workers.value(),
            "storage.verify_checksums": self.verify.isChecked(),
            "web_search.searxng_url": self.searxng.text().strip() or None,
            "web_search.context_chars": self.web_budget.value(),
            "rag.embedding_model": self.embed_model.text().strip(),
            "rag.top_k": self.top_k.value(),
            "rag.chunk_tokens": self.chunk.value(),
            "rag.chunk_overlap": self.overlap.value(),
            "chats.save": self.chats_save.isChecked(),
            "chats.save_audio": self.chats_audio.isChecked(),
            "voice.asr_model": self.voice_asr.currentData(),
            "voice.tts_model": self.voice_tts.currentData(),
            "voice.language": self.voice_language.currentData(),
            "voice.auto_send_on_silence": self.voice_silence.isChecked(),
            "tools.enabled": [name for name, check in self.tool_checks.items() if check.isChecked()],
            "providers.chat": self.provider_chat.currentData(),
            "cloud_fallback.enabled": self.cloud_fallback.isChecked(),
            "privacy.local_only": self.local_only.isChecked(),
            "updates.check_app": self.check_app_updates.currentData(),
            "updates.check_models": self.check_model_updates.isChecked(),
            "ui.language": self.ui_language.currentData(),
        })
        theme_choice = self.theme_choice.currentData() or "system"
        scale_choice = float(self.ui_scale.currentData() or 1.0)
        density_choice = str(self.density_choice.currentData() or "compact")
        display_changed = (scale_choice != float(s.get("ui.scale", 1.0) or 1.0)
                           or density_choice != str(s.get("ui.density") or "compact")
                           or self.reduced_motion.isChecked() != bool(s.get("ui.reduced_motion", False)))
        self.theme_changed = theme_choice != (s.get("ui.theme") or "system") or display_changed
        s.set("ui.theme", theme_choice)
        s.set("ui.scale", scale_choice)
        s.set("ui.density", density_choice)
        s.set("ui.reduced_motion", self.reduced_motion.isChecked())
        from noelle.app import i18n

        i18n.set_language(s.get("ui.language"))
        self.runtime_restart_needed = any(s.get(k) != v for k, v in self._before.items())
        self.accept()
