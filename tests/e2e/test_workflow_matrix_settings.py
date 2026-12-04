"""Settings › AI Providers › Ollama: address validation, test connection and saving (offscreen, no network)."""

from __future__ import annotations

import os
from typing import Any

import pytest
from PySide6.QtWidgets import QMessageBox

from noelle.providers.ollama_provider import DEFAULT_BASE_URL, OllamaProvider

pytestmark = pytest.mark.e2e
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")


@pytest.fixture()
def dialog(qapp: Any, qtbot: Any) -> Any:
    from noelle.app import main as appmain
    from noelle.app.ui.settings_dialog import SettingsDialog

    widget = SettingsDialog(appmain.build_context())
    qtbot.addWidget(widget)
    return widget


def test_ollama_section_defaults_to_the_local_server(dialog: Any) -> None:
    assert dialog.ollama_url.text() == DEFAULT_BASE_URL
    assert dialog.ollama_status.text() == "Not checked yet."


def test_test_button_reports_model_count_or_not_running(dialog: Any, qtbot: Any,
                                                        monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[str] = []

    def running(self: OllamaProvider) -> tuple[bool, str]:
        seen.append(self.base_url)
        return True, "Ollama 0.12.3 is running (2 models installed)."

    monkeypatch.setattr(OllamaProvider, "test_connection", running)
    dialog.ollama_url.setText("localhost:11434")
    dialog.ollama_test.click()
    qtbot.waitUntil(lambda: dialog.ollama_status.text().startswith("●"), timeout=10_000)
    assert "2 models installed" in dialog.ollama_status.text() and dialog.ollama_test.isEnabled()
    assert seen == ["http://localhost:11434"]

    monkeypatch.setattr(OllamaProvider, "test_connection",
                        lambda self: (False, f"Ollama is not running at {self.base_url}."))
    dialog.ollama_test.click()
    qtbot.waitUntil(lambda: dialog.ollama_status.text().startswith("✕"), timeout=10_000)
    assert "Ollama is not running" in dialog.ollama_status.text()


def test_public_addresses_are_refused_and_lan_tests_respect_local_only(dialog: Any,
                                                                       monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(OllamaProvider, "test_connection", lambda self: pytest.fail("must not probe"))
    dialog.ollama_url.setText("https://ollama.example.com")
    dialog.ollama_test.click()
    assert dialog.ollama_status.text().startswith("✕") and "local network" in dialog.ollama_status.text()

    dialog.local_only.setChecked(True)
    dialog.ollama_url.setText("http://192.168.1.10:11434")
    dialog.ollama_test.click()
    assert dialog.ollama_status.text().startswith("○ Local-only mode is on")


def test_saving_validates_and_stores_the_address(dialog: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    warnings: list[str] = []
    monkeypatch.setattr(QMessageBox, "warning", lambda *args, **_kw: warnings.append(str(args[2])))
    before = dialog.ctx.settings.get("ollama.base_url")
    dialog.ollama_url.setText("http://8.8.8.8:11434")
    dialog._save()
    assert warnings and "not a local address" in warnings[0]
    assert dialog.ctx.settings.get("ollama.base_url") == before and dialog.result() == 0

    dialog.ollama_url.setText("192.168.1.10:11434/")
    dialog._save()
    assert dialog.ctx.settings.get("ollama.base_url") == "http://192.168.1.10:11434"
