"""MCP servers: add, edit and remove external Model Context Protocol servers whose tools the chat may use.

Saved to the ``mcp.servers`` setting. "Test" starts the server once (off the GUI thread), lists its
tools and stops it; each tool can be turned on or off. Nothing runs in Local-only mode.
"""

from __future__ import annotations

from typing import Any

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QCheckBox,
    QDialog,
    QFormLayout,
    QHBoxLayout,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMessageBox,
    QPlainTextEdit,
    QVBoxLayout,
    QWidget,
)
from noelle.app.i18n import tr

from noelle.app.services import mcp_client
from noelle.app.ui.widgets.common import Banner, button, label


def parse_args(text: str) -> list[str]:
    """One argument per line (no shell quoting rules, the same on every OS)."""
    return [line.strip() for line in text.splitlines() if line.strip()]


def parse_env(text: str) -> dict[str, str]:
    """``KEY=value`` lines; blank lines and lines without ``=`` are ignored."""
    env: dict[str, str] = {}
    for line in text.splitlines():
        key, sep, value = line.partition("=")
        if sep and key.strip():
            env[key.strip()] = value.strip()
    return env


class McpServersDialog(QDialog):
    def __init__(self, settings: Any, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.settings = settings
        self.setWindowTitle(tr("mcp_servers.mcp_servers", "MCP servers"))
        self.setMinimumSize(760, 520)
        self._servers: list[dict[str, Any]] = [config.to_dict() for config in mcp_client.load_configs(settings)]
        self._row = -1
        self._loading = False
        self._testing = False

        root = QVBoxLayout(self)
        root.setContentsMargins(20, 18, 20, 16)
        root.setSpacing(10)
        root.addWidget(label(tr("mcp_servers.mcp_servers", "MCP servers"), "h2"))
        root.addWidget(label(tr("mcp_servers.connect_tools_from_external_model", "Connect tools from external Model Context Protocol servers to the chat. Noelle runs "
                             "only the commands you enter here and asks before a tool is used for the first time in "
                             "a chat."), "muted", wrap=True))
        self.local_only = bool(settings.get("privacy.local_only", False))
        self.banner = Banner("warning", tr("mcp_servers.mcp_servers_are_turned_off", "MCP servers are turned off in Local-only mode: they are external programs "
                                        "that may use the network. Turn off Local-only to test or use them."))
        self.banner.setVisible(self.local_only)
        root.addWidget(self.banner)

        body = QHBoxLayout()
        body.setSpacing(14)
        left = QVBoxLayout()
        self.list = QListWidget()
        self.list.setMinimumWidth(190)
        self.list.currentRowChanged.connect(self._select)
        left.addWidget(self.list, 1)
        actions = QHBoxLayout()
        self.add_btn = button(tr("mcp_servers.add", "Add"), "plus", "ghost")
        self.add_btn.clicked.connect(self._add)
        actions.addWidget(self.add_btn)
        self.remove_btn = button(tr("mcp_servers.remove", "Remove"), "trash", "ghost")
        self.remove_btn.clicked.connect(self._remove)
        actions.addWidget(self.remove_btn)
        left.addLayout(actions)
        body.addLayout(left)

        self.editor = QWidget()
        form = QFormLayout(self.editor)
        form.setContentsMargins(0, 0, 0, 0)
        self.name = QLineEdit()
        self.name.setPlaceholderText("files")
        self.name.setToolTip(tr("mcp_servers.letters_digits_or_tools_appear", "Letters, digits, '.', '_' or '-'. Tools appear as mcp:<name>:<tool>."))
        form.addRow(tr("mcp_servers.name", "Name"), self.name)
        self.command = QLineEdit()
        self.command.setPlaceholderText(tr("mcp_servers.npx_uvx_python_or_a", "npx, uvx, python or a full path"))
        form.addRow(tr("mcp_servers.command", "Command"), self.command)
        self.args = QPlainTextEdit()
        self.args.setPlaceholderText(tr("mcp_servers.one_argument_per_line_e", "One argument per line, e.g.\n-y\n@modelcontextprotocol/server-filesystem\n/path"))
        self.args.setFixedHeight(84)
        form.addRow(tr("mcp_servers.arguments", "Arguments"), self.args)
        self.env = QPlainTextEdit()
        self.env.setPlaceholderText(tr("mcp_servers.key_value_one_per_line", "KEY=value, one per line (only these variables and the basics such as PATH "
                                    "are passed on)"))
        self.env.setFixedHeight(64)
        form.addRow(tr("mcp_servers.environment", "Environment"), self.env)
        self.enabled = QCheckBox(tr("mcp_servers.enabled", "Enabled"))
        form.addRow("", self.enabled)
        test_row = QHBoxLayout()
        self.test_btn = button(tr("mcp_servers.test", "Test"), "play", "ghost", tooltip=tr("mcp_servers.start_the_server_list_its", "Start the server, list its tools and stop it"))
        self.test_btn.clicked.connect(self._test)
        test_row.addWidget(self.test_btn)
        self.status = label("", "faint", wrap=True)
        test_row.addWidget(self.status, 1)
        form.addRow(tr("mcp_servers.tools", "Tools"), test_row)
        self.tools = QListWidget()
        self.tools.setToolTip(tr("mcp_servers.turn_individual_tools_on_or", "Turn individual tools on or off. Run Test to list them."))
        self.tools.itemChanged.connect(self._tool_toggled)
        form.addRow("", self.tools)
        body.addWidget(self.editor, 1)
        root.addLayout(body, 1)

        for widget in (self.name, self.command):
            widget.textChanged.connect(self._store)
        for editor in (self.args, self.env):
            editor.textChanged.connect(self._store)
        self.enabled.toggled.connect(self._store)

        buttons = QHBoxLayout()
        buttons.addStretch(1)
        cancel = button(tr("mcp_servers.cancel", "Cancel"), None, "ghost")
        cancel.clicked.connect(self.reject)
        buttons.addWidget(cancel)
        self.save_btn = button(tr("mcp_servers.save", "Save"), "save", "primary")
        self.save_btn.clicked.connect(self._save)
        buttons.addWidget(self.save_btn)
        root.addLayout(buttons)

        self._reload_list()
        self.list.setCurrentRow(0 if self._servers else -1)
        self._sync_editor()

    # ----------------------------------------------------------- list
    def _reload_list(self) -> None:
        self.list.blockSignals(True)
        self.list.clear()
        for server in self._servers:
            item = QListWidgetItem(server.get("name") or tr("mcp_servers.unnamed", "(unnamed)"))
            if not server.get("enabled", True):
                item.setToolTip(tr("mcp_servers.disabled", "Disabled"))
            self.list.addItem(item)
        self.list.blockSignals(False)

    def _add(self) -> None:
        base, index = "server", 1
        names = {server.get("name") for server in self._servers}
        while f"{base}{index}" in names:
            index += 1
        self._servers.append({"name": f"{base}{index}", "command": "", "args": [], "env": {}, "enabled": True,
                              "allowed_tools": None})
        self._reload_list()
        self.list.setCurrentRow(len(self._servers) - 1)

    def _remove(self) -> None:
        row = self.list.currentRow()
        if 0 <= row < len(self._servers):
            del self._servers[row]
            self._row = -1
            self._reload_list()
            self.list.setCurrentRow(min(row, len(self._servers) - 1))
            self._sync_editor()

    def _select(self, row: int) -> None:
        self._row = row
        self._sync_editor()

    def _current(self) -> dict[str, Any] | None:
        return self._servers[self._row] if 0 <= self._row < len(self._servers) else None

    def _sync_editor(self) -> None:
        server = self._current()
        self.editor.setEnabled(server is not None)
        self.remove_btn.setEnabled(server is not None)
        self.test_btn.setEnabled(server is not None and not self.local_only and not self._testing)
        self._loading = True
        try:
            self.name.setText(str((server or {}).get("name") or ""))
            self.command.setText(str((server or {}).get("command") or ""))
            self.args.setPlainText("\n".join((server or {}).get("args") or []))
            self.env.setPlainText("\n".join(f"{k}={v}" for k, v in ((server or {}).get("env") or {}).items()))
            self.enabled.setChecked(bool((server or {}).get("enabled", True)))
            self.status.setText("")
            self._show_tools(server, (server or {}).get("_tools"))
        finally:
            self._loading = False

    def _store(self, *_args: Any) -> None:
        server = self._current()
        if server is None or self._loading:
            return
        server["name"] = self.name.text().strip()
        server["command"] = self.command.text().strip()
        server["args"] = parse_args(self.args.toPlainText())
        server["env"] = parse_env(self.env.toPlainText())
        server["enabled"] = self.enabled.isChecked()
        item = self.list.item(self._row)
        if item is not None:
            item.setText(server["name"] or tr("mcp_servers.unnamed", "(unnamed)"))

    # ----------------------------------------------------------- tools
    def _show_tools(self, server: dict[str, Any] | None, tools: list[mcp_client.McpTool] | None) -> None:
        self.tools.blockSignals(True)
        self.tools.clear()
        allowed = (server or {}).get("allowed_tools")
        names = [tool.name for tool in tools] if tools else list(allowed or [])
        for name in names:
            item = QListWidgetItem(name)
            item.setFlags(item.flags() | Qt.ItemFlag.ItemIsUserCheckable)
            item.setCheckState(Qt.CheckState.Checked if allowed is None or name in allowed
                               else Qt.CheckState.Unchecked)
            tool = next((t for t in tools or [] if t.name == name), None)
            if tool is not None and tool.description:
                item.setToolTip(tool.description[:500])
            self.tools.addItem(item)
        self.tools.blockSignals(False)
        if not names:
            self.status.setText(tr("mcp_servers.all_tools_are_on_run", "All tools are on. Run Test to see them.") if allowed is None else "")

    def _tool_toggled(self, _item: QListWidgetItem) -> None:
        server = self._current()
        if server is None:
            return
        server["allowed_tools"] = [self.tools.item(i).text() for i in range(self.tools.count())
                                   if self.tools.item(i).checkState() == Qt.CheckState.Checked]

    def _test(self) -> None:
        server = self._current()
        if server is None or self.local_only or self._testing:
            return
        config = mcp_client.McpServerConfig.from_dict(server)
        if config is None:
            self.status.setText(tr("mcp_servers.enter_a_valid_name_letters", "Enter a valid name (letters, digits, '.', '_', '-') and a command first."))
            return
        self._testing = True
        self.test_btn.setEnabled(False)
        self.status.setText(tr("mcp_servers.starting_the_server", "Starting the server…"))
        target = server
        from noelle.app.services.task_runner import runner

        runner().submit(mcp_client.probe_server, config, self.settings,
                        on_result=lambda tools: self._tested(target, tools),
                        on_error=lambda message: self._test_failed(target, message))

    def _tested(self, server: dict[str, Any], tools: list[mcp_client.McpTool]) -> None:
        self._testing = False
        server["_tools"] = list(tools)
        if server.get("allowed_tools") is None:  # a first test: everything it lists starts on
            server["allowed_tools"] = [tool.name for tool in tools]
        if server is self._current():
            self._show_tools(server, server["_tools"])
            self.status.setText(tr("mcp_servers.len_tool_s_turn_off", "{len} tool(s). Turn off the ones the chat should not use.", len=len(tools)))
        self.test_btn.setEnabled(not self.local_only and self._current() is not None)

    def _test_failed(self, server: dict[str, Any], message: str) -> None:
        self._testing = False
        if server is self._current():
            self.status.setText(tr("mcp_servers.test_failed_message", "Test failed: {message}", message=message))
        self.test_btn.setEnabled(not self.local_only and self._current() is not None)

    # ----------------------------------------------------------- save
    def servers(self) -> list[dict[str, Any]]:
        return [{key: value for key, value in server.items() if not key.startswith("_")} for server in self._servers]

    def validate(self) -> str | None:
        seen: set[str] = set()
        for server in self._servers:
            name = str(server.get("name") or "")
            if not mcp_client.SERVER_NAME_RE.fullmatch(name):
                return tr("mcp_servers_dialog.invalid_name",
                          "'{name}' is not a valid name: use letters, digits, '.', '_' or '-'.",
                          name=name or tr("mcp_servers.unnamed", "(unnamed)"))
            if name in seen:
                return tr("mcp_servers_dialog.duplicate_name", "Two servers are called '{name}'.", name=name)
            seen.add(name)
            if not str(server.get("command") or "").strip():
                return tr("mcp_servers_dialog.no_command", "The server '{name}' has no command.", name=name)
        return None

    def _save(self) -> None:
        problem = self.validate()
        if problem:
            QMessageBox.warning(self, tr("mcp_servers.mcp_servers", "MCP servers"), problem)
            return
        self.settings.set("mcp.servers", self.servers())
        self.accept()
