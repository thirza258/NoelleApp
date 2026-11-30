"""Settings › AI Providers: Anthropic and Gemini sections save, remove and test keys safely."""

from __future__ import annotations

import os
from typing import Any

import pytest
from PySide6.QtWidgets import QLabel, QLineEdit

from noelle.providers import credentials

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

KEY_ENV_VARS = ("OPENAI_API_KEY", "OPENROUTER_API_KEY", "ANTHROPIC_API_KEY", "GEMINI_API_KEY", "GOOGLE_API_KEY")


class _SyncRunner:
    """Runs submitted work inline so the test needs no event-loop polling."""

    def submit(self, fn: Any, *args: Any, on_result: Any = None, on_error: Any = None, **_kwargs: Any) -> None:
        try:
            result = fn(*args)
        except Exception as exc:  # noqa: BLE001
            if on_error:
                on_error(str(exc))
            return
        if on_result:
            on_result(result)


@pytest.fixture()
def dialog(qapp: Any, qtbot: Any, monkeypatch: pytest.MonkeyPatch, memory_keyring: Any) -> Any:
    from PySide6.QtWidgets import QMessageBox

    from noelle.app import main as appmain
    from noelle.app.ui import settings_dialog

    for name in KEY_ENV_VARS:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(credentials, "_memory_keys", {})
    shown: list[str] = []
    monkeypatch.setattr(QMessageBox, "information", lambda *args, **_kw: shown.append(str(args[2])))
    monkeypatch.setattr(QMessageBox, "warning", lambda *args, **_kw: shown.append(str(args[2])))
    monkeypatch.setattr(settings_dialog, "runner", lambda: _SyncRunner())
    widget = settings_dialog.SettingsDialog(appmain.build_context())
    qtbot.addWidget(widget)
    widget.shown_messages = shown
    return widget


def _labels(widget: Any) -> str:
    return "\n".join(label.text() for label in widget.findChildren(QLabel))


def test_sections_exist_and_keys_are_masked(dialog: Any) -> None:
    assert list(dialog.key_inputs) == ["openai", "openrouter", "anthropic", "gemini"]
    text = _labels(dialog)
    assert "Anthropic Claude API" in text and "Google Gemini API" in text
    for provider_id in ("anthropic", "gemini"):
        field = dialog.key_inputs[provider_id]
        assert isinstance(field, QLineEdit) and field.echoMode() == QLineEdit.EchoMode.Password
        assert dialog.key_status[provider_id].text() == "○ No API key configured"
        assert set(dialog.key_buttons[provider_id]) == {"save", "remove", "test"}
    assert dialog.anthropic_token is dialog.key_inputs["anthropic"]
    assert dialog.gemini_status is dialog.key_status["gemini"]
    assert dialog.openai_token is dialog.key_inputs["openai"]  # existing attribute names still work


def test_save_and_remove_go_through_the_credential_store(dialog: Any, memory_keyring: Any) -> None:
    secret = "sk-ant-api03-" + "s" * 40
    dialog.anthropic_token.setText(secret)
    dialog.key_buttons["anthropic"]["save"].click()
    assert memory_keyring.get_password(credentials.KEYRING_SERVICE, "anthropic") == secret
    assert dialog.anthropic_token.text() == ""  # never shown back
    assert dialog.anthropic_status.text() == "● Connected"
    assert secret not in _labels(dialog) and all(secret not in message for message in dialog.shown_messages)
    assert dialog.shown_messages[-1] == "Anthropic API key stored securely in OS vault."

    gemini_key = "AIza" + "q" * 35
    dialog.gemini_token.setText(gemini_key)
    dialog.key_buttons["gemini"]["save"].click()
    assert memory_keyring.get_password(credentials.KEYRING_SERVICE, "gemini") == gemini_key

    dialog.key_buttons["anthropic"]["remove"].click()
    assert memory_keyring.get_password(credentials.KEYRING_SERVICE, "anthropic") is None
    assert not credentials.has_api_key("anthropic")
    assert dialog.anthropic_status.text() == "○ No API key configured"
    assert dialog.shown_messages[-1] == "Anthropic API key removed from vault."

    dialog.anthropic_token.setText("   ")  # blank input keeps the current state
    dialog.key_buttons["anthropic"]["save"].click()
    assert memory_keyring.get_password(credentials.KEYRING_SERVICE, "anthropic") is None


def test_connection_test_reports_on_the_status_line(dialog: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    from noelle.app.services import provider_manager

    calls: list[str] = []

    def fake_check(provider_id: str, **_kwargs: Any) -> tuple[bool, str]:
        calls.append(provider_id)
        return (provider_id == "gemini", "Authenticated (3 models available)" if provider_id == "gemini"
                else "Anthropic rejected the API key (HTTP 401).")

    monkeypatch.setattr(provider_manager, "check_connection", fake_check)
    dialog.key_buttons["gemini"]["test"].click()
    assert dialog.gemini_status.text() == "● Authenticated (3 models available)"
    dialog.key_buttons["anthropic"]["test"].click()
    assert dialog.anthropic_status.text() == "✕ Anthropic rejected the API key (HTTP 401)."
    assert calls == ["gemini", "anthropic"] and dialog.key_buttons["gemini"]["test"].isEnabled()

    dialog.local_only.setChecked(True)  # not saved yet: the dialog still honours it
    dialog.key_buttons["gemini"]["test"].click()
    assert "Local-only mode is on" in dialog.gemini_status.text() and calls == ["gemini", "anthropic"]


def test_environment_keys_are_explained_not_shown(qapp: Any, qtbot: Any, monkeypatch: pytest.MonkeyPatch,
                                                  memory_keyring: Any) -> None:
    from noelle.app import main as appmain
    from noelle.app.ui.settings_dialog import SettingsDialog

    for name in KEY_ENV_VARS:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(credentials, "_memory_keys", {})
    monkeypatch.setenv("GOOGLE_API_KEY", "AIza" + "e" * 35)
    widget = SettingsDialog(appmain.build_context())
    qtbot.addWidget(widget)
    assert widget.gemini_status.text() == "● Connected (using GOOGLE_API_KEY from the environment)"
    assert "AIza" + "e" * 35 not in _labels(widget)
    assert widget.anthropic_status.text() == "○ No API key configured"
