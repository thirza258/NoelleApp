"""Text playground: chat with streaming, sampling controls, document/web grounding, tools and citations.

Tools: when the model's chat template supports them, the tool schemas travel with the request
(``tools``) and the worker reports each call as ``TOOL_CALL``; otherwise the prompt-based
instructions are used and the reply text is parsed. Either way the shell runs the tool (built-in
tools through the worker's ``RUN_TOOL``, MCP tools through :mod:`noelle.app.services.mcp_client`
after the user's consent), shows a tool card and continues with a ``role: "tool"`` message.
"""

from __future__ import annotations

import json
import re
import threading
import time
from typing import Any, Callable

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QKeyEvent
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QInputDialog,
    QListWidget,
    QListWidgetItem,
    QMessageBox,
    QPlainTextEdit,
    QScrollArea,
    QSplitter,
    QVBoxLayout,
    QWidget,
)

from noelle import paths
from noelle.app import theme
from noelle.app.context import AppContext
from noelle.app.i18n import tr
from noelle.app.services.provider_stream import ConsentGate, ProviderStream
from noelle.app.services.voice_session import VoiceSession
from noelle.app.ui.widgets.audio_visualizer import MicRecorder, request_microphone
from noelle.app.ui.widgets.chat_canvas import ChatCanvas, MessageView
from noelle.app.ui.widgets.common import SearchField, button, divider, label, open_external_url
from noelle.app.ui.widgets.param_panel import ParamPanel
from noelle.runtime import tools as tool_registry
from noelle.runtime.protocol import Command

_TOOL_CALL_ROW = re.compile(r"tool_call (\S+) (\{.*\})\s*\Z", re.DOTALL)
_TOOL_RESULT_ROW = re.compile(r"tool_(result|error) (\S+): (.*)\Z", re.DOTALL)


def web_sources(results: Any, start_index: int = 1) -> list[dict[str, Any]]:
    """Numbered citation entries for ``web_search`` results (``SourcesPanel``'s web shape)."""
    sources: list[dict[str, Any]] = []
    for item in results if isinstance(results, list) else []:
        if not isinstance(item, dict):
            continue
        url = str(item.get("url") or "").strip()
        if not url:
            continue
        sources.append({"index": start_index + len(sources), "kind": "web",
                        "title": str(item.get("title") or url), "url": url,
                        "snippet": str(item.get("snippet") or "")})
    return sources


def _group_label(timestamp: float) -> str:
    from datetime import datetime

    moment = datetime.fromtimestamp(timestamp or time.time()).date()
    today = datetime.now().date()
    age = (today - moment).days
    if age <= 0:
        return tr("text_playground.today", "Today")
    if age == 1:
        return tr("text_playground.yesterday", "Yesterday")
    if age < 7:
        return tr("text_playground.last_7_days", "Last 7 days")
    return tr("text_playground.older", "Older")


class Composer(QPlainTextEdit):
    submitted = Signal()

    def __init__(self) -> None:
        super().__init__()
        self.setPlaceholderText(tr("text.message_the_model_enter_to", "Message the model…  (Enter to send, Shift+Enter for a new line)"))
        self.setFixedHeight(76)

    def keyPressEvent(self, event: QKeyEvent) -> None:  # noqa: N802
        if event.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter) and not event.modifiers() & Qt.KeyboardModifier.ShiftModifier:
            self.submitted.emit()
            return
        super().keyPressEvent(event)


class SourcesPanel(QWidget):
    """Citation inspector: file name / URL, chunk id, page and similarity score."""

    def __init__(self) -> None:
        super().__init__()
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(6)
        layout.addWidget(label(tr("text_playground.sources", "SOURCES"), "eyebrow"))
        self.empty = label(tr("text.turn_on_documents_or_web", "Turn on Documents or Web search to ground answers. Retrieved sources appear here."),
                           "faint", wrap=True)
        layout.addWidget(self.empty)
        self.list = QListWidget()
        self.list.setWordWrap(True)
        self.list.itemDoubleClicked.connect(self._open)
        self.list.hide()
        layout.addWidget(self.list, 1)

    def set_sources(self, sources: list[dict[str, Any]]) -> None:
        self.list.clear()
        for source in sources:
            index = source.get("index", "?")
            if source.get("kind") == "web":
                title = source.get("title") or source.get("url")
                text = f"[{index}] {title}\n{source.get('url', '')}"
            else:
                page = (" · " + tr("text_playground.source_page", "p. {page}", page=source["page"])
                        if source.get("page") else "")
                score = (" · " + tr("text_playground.source_score", "score {score:.2f}", score=source["score"])
                         if isinstance(source.get("score"), (int, float)) else "")
                snippet = " ".join(str(source.get("text", "")).split())[:180]
                text = tr("text_playground.source_entry", "[{index}] {source}{page}\nchunk {chunk}{score}\n{snippet}…",
                          index=index, source=source.get("source", tr("text_playground.document", "document")),
                          page=page, chunk=source.get("chunk_id", "?"), score=score, snippet=snippet)
            item = QListWidgetItem(text)
            item.setData(Qt.ItemDataRole.UserRole, source.get("url"))
            item.setToolTip(str(source.get("text") or source.get("snippet") or "")[:800])
            self.list.addItem(item)
        has = bool(sources)
        self.list.setVisible(has)
        self.empty.setVisible(not has)

    def _open(self, item: QListWidgetItem) -> None:
        url = item.data(Qt.ItemDataRole.UserRole)
        if url:
            open_external_url(url)


class TextPlayground(QWidget):
    def __init__(self, ctx: AppContext, payload: Callable[[], dict[str, Any]], display_name: Callable[[], str]) -> None:
        super().__init__()
        self.ctx = ctx
        self.payload = payload
        self.display_name = display_name
        # OpenAI-shaped turns: {role, content}, assistant turns with "tool_calls", {"role": "tool", ...} results.
        self.history: list[dict[str, Any]] = []
        self._current: MessageView | None = None
        # Chat history (F2): a separate chats.db; private mode never touches it.
        self._store: Any = None
        self._conversation_id: int | None = None
        self._restored = False
        self._last_sources: list[dict[str, Any]] = []
        self._stream: ProviderStream | None = None
        self._tool_rounds = 0
        self._tool_running = False
        self._pending_tools = False
        self._native_tools = False  # the running request carried tool schemas
        self._turn_tool_calls: list[dict[str, Any]] = []  # TOOL_CALL events of the running request
        self._tool_queue: list[tool_registry.ToolCall] = []  # calls of this round still to run
        self._tool_inflight: tool_registry.ToolCall | None = None
        self._tool_cancel: threading.Event | None = None
        self._tool_support: dict[tuple[Any, ...], bool | None] = {}
        self._mcp_manager: Any = None
        self._mcp_tools: dict[str, Any] = {}  # mcp:<server>:<tool> -> McpTool
        self._mcp_errors: dict[str, str] = {}
        self._mcp_refreshing = False
        self._mcp_allowed: set[str] = set()  # "Allow for this chat"
        self._voice_view: MessageView | None = None
        self._silence_frames = 0
        self._heard_sound = False
        self._voice_started = 0.0

        splitter = QSplitter(Qt.Orientation.Horizontal)
        root = QHBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.addWidget(splitter)

        # ---------------------------------------------------- chat column
        chat = QWidget()
        column = QVBoxLayout(chat)
        column.setContentsMargins(18, 14, 14, 14)
        column.setSpacing(10)

        top = QHBoxLayout()
        self.system_toggle = button(tr("chat.system_prompt"), "chevron-down", "ghost", checkable=True)
        self.system_toggle.toggled.connect(lambda on: self.system_prompt.setVisible(on))
        top.addWidget(self.system_toggle)
        top.addStretch(1)
        self.route_label = label(f"● {tr('provider.local')}", "faint")
        self.route_label.setToolTip(tr("text.which_provider_answered_the_last", "Which provider answered the last message"))
        top.addWidget(self.route_label)
        self.export_btn = button(tr("chat.export"), "save", "ghost")
        self.export_btn.clicked.connect(self.export_chat)
        top.addWidget(self.export_btn)
        self.clear_btn = button(tr("chat.new"), "plus", "ghost")
        self.clear_btn.clicked.connect(self.new_chat)
        top.addWidget(self.clear_btn)
        column.addLayout(top)

        self.system_prompt = QPlainTextEdit(str(ctx.settings.get("generation.system_prompt", "")))
        self.system_prompt.setFixedHeight(70)
        self.system_prompt.setPlaceholderText(tr("text.system_prompt_optional", "System prompt (optional)"))
        self.system_prompt.hide()
        column.addWidget(self.system_prompt)

        self.canvas = ChatCanvas()
        self.canvas.set_placeholder(tr("text_playground.chat_placeholder",
                                       "Load the model and say hello. Everything runs on this machine."))
        column.addWidget(self.canvas, 1)

        grounding = QHBoxLayout()
        grounding.setSpacing(10)
        self.use_docs = QCheckBox(tr("text.documents", "Documents"))
        self.use_docs.setToolTip(tr("text.retrieve_passages_from_a_local", "Retrieve passages from a local document collection (RAG)"))
        grounding.addWidget(self.use_docs)
        self.collection = QComboBox()
        self.collection.setMinimumWidth(170)
        self.collection.setPlaceholderText(tr("text.no_collections", "No collections"))
        grounding.addWidget(self.collection)
        self.use_web = QCheckBox(tr("text.web_search", "Web search"))
        self.use_web.setToolTip(tr("text.search_the_web_through_your", "Search the web through your configured SearXNG instance and cite pages"))
        grounding.addWidget(self.use_web)
        self.use_tools = QCheckBox(tr("chat.tools"))
        self.use_tools.setToolTip(tr("text.let_the_model_call_read", "Let the model call read-only tools (calculator, date, knowledge/web search)"))
        self.use_tools.setChecked(bool(ctx.settings.get("tools.enabled") or []))
        grounding.addWidget(self.use_tools)
        self.mcp_btn = button("MCP", "plug", "ghost", tooltip=tr("text.connect_tools_from_external_mcp", "Connect tools from external MCP servers"))
        self.mcp_btn.clicked.connect(self._open_mcp_dialog)
        grounding.addWidget(self.mcp_btn)
        self.mcp_label = label("", "faint")
        grounding.addWidget(self.mcp_label)
        self.use_tools.toggled.connect(lambda _on: self._refresh_mcp_tools())
        grounding.addStretch(1)
        self.voice_status = label("", "faint")
        grounding.addWidget(self.voice_status)
        self.adapter_label = label("", "faint")
        grounding.addWidget(self.adapter_label)
        column.addLayout(grounding)

        composer_row = QHBoxLayout()
        composer_row.setSpacing(8)
        self.composer = Composer()
        self.composer.submitted.connect(self.send)
        composer_row.addWidget(self.composer, 1)
        self.voice_btn = button("", "mic", "ghost", tooltip=tr("voice.input"))
        self.voice_btn.setFixedHeight(76)
        self.voice_btn.setMinimumWidth(52)
        self.voice_btn.setCheckable(True)
        self.voice_btn.clicked.connect(self._toggle_voice)
        composer_row.addWidget(self.voice_btn)
        self.send_btn = button(tr("chat.send"), "send", "primary")
        self.send_btn.setFixedHeight(76)
        self.send_btn.setMinimumWidth(96)
        self.send_btn.clicked.connect(self._send_or_stop)
        composer_row.addWidget(self.send_btn)
        column.addLayout(composer_row)
        splitter.addWidget(chat)

        # ---------------------------------------------------- conversation sidebar
        sidebar = QFrame()
        sidebar.setObjectName("ChatSidebar")
        sidebar.setStyleSheet(f"QFrame#ChatSidebar {{ background: {theme.BG_ELEV};"
                              f" border-right: 1px solid {theme.BORDER}; }}")
        side_box = QVBoxLayout(sidebar)
        side_box.setContentsMargins(12, 14, 12, 12)
        side_box.setSpacing(8)
        heading = QHBoxLayout()
        heading.addWidget(label(tr("chat.title").upper(), "eyebrow"))
        heading.addStretch(1)
        new_btn = button("", "plus", "ghost", tooltip=tr("chat.new"))
        new_btn.clicked.connect(self.new_chat)
        heading.addWidget(new_btn)
        side_box.addLayout(heading)
        self.conv_search = SearchField(tr("chat.search"))
        self.conv_search.textChanged.connect(lambda _text: self._refresh_conversations())
        side_box.addWidget(self.conv_search)
        self.conv_list = QListWidget()
        self.conv_list.setWordWrap(True)
        self.conv_list.currentItemChanged.connect(self._on_conversation_selected)
        side_box.addWidget(self.conv_list, 1)
        conv_actions = QHBoxLayout()
        rename = button(tr("chat.rename"), "save", "ghost")
        rename.clicked.connect(self._rename_conversation)
        conv_actions.addWidget(rename)
        pin = button(tr("chat.pin"), "check", "ghost")
        pin.clicked.connect(self._toggle_pin)
        conv_actions.addWidget(pin)
        delete = button(tr("chat.delete"), "trash", "ghost")
        delete.clicked.connect(self._delete_conversation)
        conv_actions.addWidget(delete)
        side_box.addLayout(conv_actions)
        splitter.insertWidget(0, sidebar)
        splitter.setStretchFactor(1, 1)

        # ---------------------------------------------------- side panel
        side_scroll = QScrollArea()
        side_scroll.setWidgetResizable(True)
        side_scroll.setMinimumWidth(270)
        side_scroll.setMaximumWidth(360)
        side = QFrame()
        side.setStyleSheet(f"QFrame#ParamSide {{ background: {theme.BG_ELEV}; border-left: 1px solid {theme.BORDER}; }}")
        side.setObjectName("ParamSide")
        side_layout = QVBoxLayout(side)
        side_layout.setContentsMargins(16, 16, 16, 16)
        side_layout.setSpacing(12)
        side_layout.addWidget(label(tr("text_playground.sampling", "SAMPLING"), "eyebrow"))
        defaults = {k: ctx.settings.get(f"generation.{k}") for k in
                    ("temperature", "top_p", "top_k", "repetition_penalty", "max_new_tokens")}
        self.params = ParamPanel(defaults)
        side_layout.addWidget(self.params)
        side_layout.addWidget(divider())
        side_layout.addWidget(label(tr("text.speed_up", "SPEED-UP"), "eyebrow"))
        self.speedup = QComboBox()
        for text, value in ((tr("text_playground.speedup_off", "Off"), "off"),
                            (tr("text_playground.prompt_lookup", "Prompt lookup"), "prompt_lookup"),
                            (tr("text_playground.draft_model", "Draft model"), "draft")):
            self.speedup.addItem(text, value)
        current_mode = str(ctx.settings.get("generation.speculative.mode", "off"))
        self.speedup.setCurrentIndex(max(self.speedup.findData(current_mode), 0))
        side_layout.addWidget(self.speedup)
        self.draft_model = QComboBox()
        self.draft_model.addItem(tr("text.no_draft_model", "No draft model"), None)
        try:
            for record in ctx.registry.list_models(family="text"):
                if record.exists_on_disk():
                    self.draft_model.addItem(record.repo_id, record.repo_id)
        except Exception:  # noqa: BLE001
            pass
        self.draft_model.setCurrentIndex(max(self.draft_model.findData(
            ctx.settings.get("generation.speculative.draft_model")), 0))
        self.draft_model.setVisible(current_mode == "draft")
        self.speedup.currentIndexChanged.connect(
            lambda _i: self.draft_model.setVisible(self.speedup.currentData() == "draft"))
        side_layout.addWidget(self.draft_model)
        side_layout.addWidget(divider())
        self.sources = SourcesPanel()
        side_layout.addWidget(self.sources, 1)
        side_scroll.setWidget(side)
        splitter.addWidget(side_scroll)
        splitter.setStretchFactor(2, 1)
        splitter.setSizes([260, 900, 300])

        self.recorder = MicRecorder(self)
        self.recorder.error.connect(lambda message: self.ctx.toast(message, "error"))
        self.recorder.level.connect(self._on_mic_level)
        self.consent_gate = ConsentGate(self)
        self.consent_gate.requested.connect(self._ask_cloud_consent)
        self.voice = VoiceSession(ctx, self)
        self.voice.state_changed.connect(self._on_voice_state)
        self.voice.transcript.connect(self._on_voice_transcript)
        self.voice.token.connect(self._on_voice_token)
        self.voice.finished.connect(self._on_voice_finished)
        self.voice.failed.connect(self._on_voice_failed)
        self._update_mcp_label()

    # ---------------------------------------------------------- lifecycle
    def on_activated(self) -> None:
        self.refresh_collections()
        self._restore_last_conversation()
        self._refresh_conversations()
        self._refresh_mcp_tools()

    # ---------------------------------------------------------- chat history
    def _saving(self) -> bool:
        return bool(self.ctx.settings.get("chats.save", True))

    def _conversations(self) -> Any:
        if self._store is None:
            from noelle.app.services.conversation_store import ConversationStore

            self._store = ConversationStore()
        return self._store

    def _restore_last_conversation(self) -> None:
        if self._restored or not self._saving() or self.history:
            self._restored = True
            return
        self._restored = True
        try:
            recent = self._conversations().list_conversations(limit=1)
        except Exception:  # noqa: BLE001 - history is a convenience, never a startup blocker
            return
        if recent:
            self._load_conversation(recent[0]["id"])

    def _refresh_conversations(self) -> None:
        if not self._saving():
            self.conv_list.clear()
            return
        try:
            rows = self._conversations().list_conversations(search=self.conv_search.text().strip() or None)
        except Exception:  # noqa: BLE001
            return
        self.conv_list.blockSignals(True)
        self.conv_list.clear()
        last_group = None
        for row in rows:
            moment = row.get("updated_at") or 0
            group = time.strftime("%Y-%m-%d", time.localtime(moment))
            if group != last_group:
                header = QListWidgetItem(_group_label(moment))
                header.setFlags(Qt.ItemFlag.NoItemFlags)
                header.setForeground(theme.TEXT_FAINT)
                self.conv_list.addItem(header)
                last_group = group
            title = ("📌 " if row.get("pinned") else "") + str(row.get("title") or tr("text_playground.untitled", "Untitled"))
            item = QListWidgetItem(title)
            item.setData(Qt.ItemDataRole.UserRole, row["id"])
            item.setToolTip(tr("text.get_messages_value", "{get} messages · {value}", get=row.get('message_count', 0), value=row.get('model_id') or tr("text_playground.model_unknown", "model unknown")))
            self.conv_list.addItem(item)
            if row["id"] == self._conversation_id:
                self.conv_list.setCurrentItem(item)
        self.conv_list.blockSignals(False)

    def _load_conversation(self, conversation_id: int) -> None:
        if self._stream is not None:
            self._stream.cancel()
        if self.voice.state != "idle":
            self.voice.stop()
        self._voice_view = None
        self._reset_tool_state()
        self._current = None
        try:
            data = self._conversations().get_conversation(conversation_id)
        except Exception:  # noqa: BLE001
            return
        if not data:
            return
        self._conversation_id = conversation_id
        self.history.clear()
        self.canvas.clear()
        self.sources.set_sources([])
        self.system_prompt.setPlainText(str(data.get("system_prompt") or ""))
        pending: list[tuple[str, str]] = []  # (call id, tool name) of restored calls waiting for their result
        for message in data.get("messages") or []:
            role = message.get("role")
            if role == "tool":
                self._restore_tool_row(str(message.get("content") or ""), pending)
                continue
            if role not in ("user", "assistant") or not message.get("content"):
                continue
            self.history.append({"role": role, "content": message["content"]})
            view = self.canvas.add_message(role, message["content"], "" if role == "user" else self.display_name())
            if message.get("sources"):
                view.set_sources(message["sources"])
                self._last_sources = message["sources"]
            if message.get("metrics"):
                view.set_metrics(message["metrics"])
        self._drop_unanswered_calls({call_id for call_id, _name in pending})
        self._set_running(False)

    def _restore_tool_row(self, text: str, pending: list[tuple[str, str]]) -> None:
        """Rebuild tool turns from saved ``tool_call <name> <json>`` / ``tool_result|tool_error <name>: …`` rows
        (chats saved before native tool calling use the same rows)."""
        call = _TOOL_CALL_ROW.match(text)
        if call is not None:
            try:
                arguments = json.loads(call.group(2))
            except ValueError:
                arguments = {}
            restored = sum(len(turn.get("tool_calls") or []) for turn in self.history)
            call_id = f"r{restored:08d}"  # nine alphanumeric characters, unique within the chat
            entry = {"id": call_id, "type": "function", "function": {
                "name": call.group(1), "arguments": json.dumps(arguments if isinstance(arguments, dict) else {})}}
            last = self.history[-1] if self.history else None
            if last is not None and last.get("role") == "assistant":
                if "tool_calls" not in last:
                    last["content"] = tool_registry.strip_tool_call_markup(str(last.get("content") or ""),
                                                                         allowed={call.group(1)})
                    last["tool_calls"] = []
                last["tool_calls"].append(entry)
            else:
                self.history.append({"role": "assistant", "content": "", "tool_calls": [entry]})
            pending.append((call_id, call.group(1)))
            return
        result = _TOOL_RESULT_ROW.match(text)
        if result is None:
            return
        ok = result.group(1) == "result"
        name, summary = result.group(2), result.group(3)
        match = next((item for item in pending if item[1] == name), None)
        if match is not None:
            pending.remove(match)
            turn: dict[str, Any] = {"role": "tool", "tool_call_id": match[0], "name": name, "content": summary}
            if not ok:
                turn["is_error"] = True
            self.history.append(turn)
        else:  # a result without its call row: keep it as the plain turn older chats used
            self.history.append({"role": "user", "content": tool_registry.tool_result_text(name, summary, ok=ok)})
        self.canvas.add_message("assistant", f"🔧 **{name}**\n\n{'✓' if ok else '✗'} {summary}")

    def _drop_unanswered_calls(self, call_ids: set[str]) -> None:
        """Tool calls without a result (the app closed while a tool ran) would break the next request."""
        if not call_ids:
            return
        kept: list[dict[str, Any]] = []
        for turn in self.history:
            if turn.get("tool_calls"):
                calls = [c for c in turn["tool_calls"] if c.get("id") not in call_ids]
                turn = {**turn, "tool_calls": calls} if calls else {k: v for k, v in turn.items() if k != "tool_calls"}
                if not calls and not str(turn.get("content") or "").strip():
                    continue
            kept.append(turn)
        self.history[:] = kept

    def _on_conversation_selected(self, current: QListWidgetItem | None, _previous: Any = None) -> None:
        if current is None or current.data(Qt.ItemDataRole.UserRole) is None:
            return
        conversation_id = int(current.data(Qt.ItemDataRole.UserRole))
        if conversation_id != self._conversation_id:
            self._load_conversation(conversation_id)

    def _selected_conversation(self) -> int | None:
        item = self.conv_list.currentItem()
        value = item.data(Qt.ItemDataRole.UserRole) if item else None
        return int(value) if value is not None else None

    def _rename_conversation(self) -> None:
        conversation_id = self._selected_conversation()
        if conversation_id is None:
            return
        current = self.conv_list.currentItem().text().removeprefix("📌 ")
        title, ok = QInputDialog.getText(self, tr("text.rename_chat", "Rename chat"), tr("text.title", "Title:"), text=current)
        if ok and title.strip():
            self._conversations().rename_conversation(conversation_id, title.strip())
            self._refresh_conversations()

    def _toggle_pin(self) -> None:
        conversation_id = self._selected_conversation()
        if conversation_id is None:
            return
        data = self._conversations().get_conversation(conversation_id)
        if data:
            self._conversations().pin_conversation(conversation_id, not data.get("pinned"))
            self._refresh_conversations()

    def _delete_conversation(self) -> None:
        conversation_id = self._selected_conversation()
        if conversation_id is None:
            return
        if QMessageBox.question(self, tr("text.delete_chat", "Delete chat"), tr("text.delete_this_conversation_and_its", "Delete this conversation and its messages?")) != \
                QMessageBox.StandardButton.Yes:
            return
        self._conversations().delete_conversation(conversation_id)
        if conversation_id == self._conversation_id:
            self._conversation_id = None
            self.history.clear()
            self.canvas.clear()
        self._refresh_conversations()

    def refresh_collections(self) -> None:
        handle = self.ctx.runtime.request(Command.RAG_LIST_COLLECTIONS)
        handle.finished.connect(self._set_collections)

    def _set_collections(self, payload: dict[str, Any]) -> None:
        current = self.collection.currentData()
        self.collection.clear()
        for item in payload.get("collections", []):
            self.collection.addItem(tr("text.name_get_docs", "{name} ({get} docs)", name=item['name'], get=item.get('documents', 0)), item["name"])
        index = self.collection.findData(current) if current is not None else -1
        if index >= 0:
            self.collection.setCurrentIndex(index)
        self.use_docs.setEnabled(self.collection.count() > 0)

    def set_adapter(self, name: str | None) -> None:
        self.adapter_label.setText(tr("text.lora_name", "LoRA: {name}", name=name) if name else "")

    def export_config(self) -> dict[str, Any]:
        return {"system_prompt": self.system_prompt.toPlainText().strip() or None, "params": self.params.values()}

    # -------------------------------------------------------------- chat
    def new_chat(self) -> None:
        if self._stream is not None:
            self._stream.cancel()
        if self.recorder.recording:
            self.recorder.stop()
            self.voice_btn.setChecked(False)
        if self.voice.state != "idle":
            self.voice.stop()
            self.voice_btn.setChecked(False)
        self._voice_view = None
        self.history.clear()
        self.canvas.clear()
        self.sources.set_sources([])
        self._conversation_id = None
        self._restored = True
        self._last_sources = []
        self._tool_rounds = 0
        self._reset_tool_state()
        self.conv_list.blockSignals(True)
        self.conv_list.clearSelection()
        self.conv_list.blockSignals(False)

    def _reset_tool_state(self) -> None:
        """Forget the running tool round (new or other chat); a tool still running is cancelled and ignored."""
        if self._tool_cancel is not None:
            self._tool_cancel.set()
        self._tool_cancel = None
        self._tool_running = False
        self._tool_inflight = None
        self._tool_queue = []
        self._turn_tool_calls = []
        self._mcp_allowed.clear()

    def _stop_tools(self) -> None:
        """Stop pressed while a tool runs: cancel it and record the unanswered calls so the chat stays valid."""
        for call in ([self._tool_inflight] if self._tool_inflight else []) + list(self._tool_queue):
            self._record_tool(call, ok=False, summary="Cancelled by the user.")
        allowed = set(self._mcp_allowed)
        self._reset_tool_state()
        self._mcp_allowed |= allowed  # stopping one call does not revoke "Allow for this chat"
        self._done()

    def _send_or_stop(self) -> None:
        if self._tool_running:
            self._stop_tools()
            return
        if self._stream is not None and self._stream.running:
            view = self._current
            if view is not None:
                view.set_busy(False)
                if view.text:
                    self.history.append({"role": "assistant", "content": view.text})
                    self._persist("assistant", view.text)
            self._current = None
            self._stream.cancel()
            self._set_running(False)
        else:
            self.send()

    def _toggle_voice(self) -> None:
        if self._tool_running:
            self.voice_btn.setChecked(False)
            self.ctx.toast(tr("text.wait_for_the_running_tool", "Wait for the running tool to finish."), "info")
            return
        if self.voice.state not in ("idle", "recording"):
            self.voice.stop()
            self.voice_btn.setChecked(False)
            view, self._voice_view = self._voice_view, None
            if view is not None:
                view.set_busy(False)
                text = view.text or self.voice.partial_text
                if text:
                    view.set_text(text)
                    self.history.append({"role": "assistant", "content": text})
                    self._persist("assistant", text)
            self.voice_status.setText("")
            return
        if self.recorder.recording:
            path = self.recorder.stop()
            self.voice_btn.setChecked(False)
            if not path:
                self.ctx.toast(tr("text.no_audio_was_recorded", "No audio was recorded."), "warning")
                return
            if self._stream is not None and self._stream.running:
                self._send_or_stop()
            self._stream_messages_voice(path)
            return

        def granted(ok: bool) -> None:
            if not ok:
                self.voice_btn.setChecked(False)
                self.ctx.toast(tr("text.microphone_access_is_blocked_allow", "Microphone access is blocked. Allow it in the system privacy settings."), "error")
                return
            self._silence_frames = 0
            self._heard_sound = False
            self._voice_started = time.monotonic()
            self.recorder.start()
            if self.recorder.recording:
                self.voice_btn.setChecked(True)
                self.voice.set_recording(True)
                self.voice_status.setText(tr("voice.listening"))
            else:
                self.voice_btn.setChecked(False)

        request_microphone(granted)

    def _on_mic_level(self, level: float) -> None:
        if not self.recorder.recording or not self.ctx.settings.get("voice.auto_send_on_silence", False):
            return
        if level >= 0.02:
            self._heard_sound = True
            self._silence_frames = 0
            return
        if not self._heard_sound or time.monotonic() - self._voice_started < 1.0:
            return
        self._silence_frames += 1
        # The recorder emits several buffers per second; ~12 quiet buffers is roughly a second.
        if self._silence_frames >= 12:
            self._silence_frames = 0
            self._toggle_voice()

    def _stream_messages_voice(self, audio_path: str) -> None:
        self._last_sources = []
        self.sources.set_sources([])
        self.voice_status.setText(tr("voice.transcribing"))
        system_prompt = self.system_prompt.toPlainText().strip() or None
        history = tool_registry.normalize_tool_messages(self.history, native=False)  # voice runs without tools
        if not self.voice.start_turn(audio_path, history, llm_payload=self.payload(),
                                     system_prompt=system_prompt, params=self.params.values(),
                                     language=None if self.ctx.settings.get("voice.language") in (None, "auto")
                                     else str(self.ctx.settings.get("voice.language"))):
            self.voice_status.setText("")

    def _on_voice_state(self, state: str) -> None:
        labels = {"idle": "", "recording": tr("voice.listening"),
                  "transcribing": tr("voice.transcribing"), "generating": tr("voice.generating"),
                  "speaking": tr("voice.speaking")}
        self.voice_status.setText(labels.get(state, ""))
        if state == "recording":
            self.voice_btn.setChecked(True)
        elif state == "idle":
            self.voice_btn.setChecked(False)

    def _on_voice_transcript(self, text: str) -> None:
        if not text.strip():
            return
        self.canvas.add_message("user", text)
        self.history.append({"role": "user", "content": text})
        if self._saving():
            try:
                store = self._conversations()
                if self._conversation_id is None:
                    self._conversation_id = store.create_conversation(
                        model_id=str(self.payload().get("model_id") or ""),
                        system_prompt=self.system_prompt.toPlainText().strip() or None,
                        params=self.params.values())
                store.add_message(self._conversation_id, "user", text, audio_path=None)
                self._refresh_conversations()
            except Exception:  # noqa: BLE001
                pass
        self._voice_view = self.canvas.add_message("assistant", "", self.display_name())
        self._voice_view.set_busy(True, tr("text_playground.thinking", "thinking…"))

    def _on_voice_token(self, text: str) -> None:
        if self._voice_view is not None:
            if self._voice_view.spinner.isVisible():
                self._voice_view.set_busy(False, "")
            self._voice_view.append_text(text)

    def _on_voice_finished(self, payload: dict[str, Any]) -> None:
        text = str(payload.get("text") or "")
        if self._voice_view is not None:
            self._voice_view.set_busy(False)
            self._voice_view.set_text(text)
            self._voice_view.set_metrics(payload.get("metrics") or {})
        if text:
            self.history.append({"role": "assistant", "content": text})
            self._persist("assistant", text, metrics=payload.get("metrics"))
        self._voice_view = None

    def _on_voice_failed(self, payload: dict[str, Any]) -> None:
        if payload.get("code") == "CANCELLED":
            self._voice_view = None
            self.voice_status.setText("")
            return
        message = str(payload.get("message") or tr("text_playground.voice_turn_failed", "Voice turn failed."))
        hint = payload.get("hint")
        if self._voice_view is not None:
            self._voice_view.set_error(message, hint)
            self._voice_view = None
        else:
            self.ctx.toast(message + (f" — {hint}" if hint else ""), "error")
        self.voice_status.setText("")

    def send(self) -> None:
        if self.voice.state not in ("idle",):
            self.ctx.toast(tr("text.stop_the_voice_turn_before", "Stop the voice turn before typing."), "info")
            return
        if self._tool_running:
            self.ctx.toast(tr("text.wait_for_the_running_tool", "Wait for the running tool to finish."), "info")
            return
        if self._stream is not None and self._stream.running:
            return
        text = self.composer.toPlainText().strip()
        if not text:
            return
        self._last_sources = []  # citations belong to one answer; a new turn starts a fresh list
        self.sources.set_sources([])
        self.composer.clear()
        self.canvas.add_message("user", text)
        self.history.append({"role": "user", "content": text})
        self._tool_rounds = 0
        if self._saving():
            try:
                store = self._conversations()
                if self._conversation_id is None:
                    self._conversation_id = store.create_conversation(
                        model_id=str(self.payload().get("model_id") or ""),
                        system_prompt=self.system_prompt.toPlainText().strip() or None,
                        params=self.params.values())
                store.add_message(self._conversation_id, "user", text)
                self._refresh_conversations()
            except Exception:  # noqa: BLE001 - saving must not block sending
                self._conversation_id = None
        self._stream_messages()

    def _enabled_tools(self) -> list[str]:
        names: list[str] = []
        if self.use_tools.isChecked():
            names += ["calculator", "current_datetime"]
        if self.use_docs.isChecked() and self.collection.currentData():
            names.append("knowledge_search")
        if self.use_web.isChecked() and not self.ctx.settings.get("privacy.local_only", False):
            names.append("web_search")
        if self.use_tools.isChecked() and self._mcp_available():
            names += sorted(self._mcp_tools)
        return names

    def _tool_specs(self, names: list[str]) -> list[dict[str, Any]]:
        specs: list[dict[str, Any]] = []
        for name in names:
            if name in tool_registry.TOOLS:
                specs.append(tool_registry.TOOLS[name].to_dict())
            elif name in self._mcp_tools:
                specs.append(self._mcp_tools[name].schema())
        return specs

    def _model_tool_support(self) -> bool | None:
        """Whether the model's chat template handles tools: True / False from its local files, None when
        unknown (GGUF, not on disk) — then the worker decides (and falls back to prompt instructions)."""
        payload = self.payload()
        key = (payload.get("model_id"), payload.get("local_path"), payload.get("gguf_file"))
        if key in self._tool_support:
            return self._tool_support[key]
        support: bool | None = None
        if not payload.get("gguf_file"):
            folder = payload.get("local_path")
            if not folder and payload.get("model_id"):
                try:
                    from noelle.runtime.hub_cache import cached_snapshot_path

                    folder = cached_snapshot_path(str(payload["model_id"]))
                except Exception:  # noqa: BLE001
                    folder = None
            template = tool_registry.read_chat_template(folder) if folder else None
            if template is not None:
                support = tool_registry.template_supports_tools(template)
        self._tool_support[key] = support
        return support

    # ---------------------------------------------------------------- MCP
    def _mcp_available(self) -> bool:
        return not self.ctx.settings.get("privacy.local_only", False)  # MCP servers may use the network

    def _mcp(self) -> Any:
        if self._mcp_manager is None:
            from noelle.app.services import mcp_client

            self._mcp_manager = mcp_client.manager(self.ctx.settings)
        return self._mcp_manager

    def _refresh_mcp_tools(self) -> None:
        """List the enabled MCP tools in the background (starts the configured servers; never in Local-only)."""
        from noelle.app.services import mcp_client

        if not self._mcp_available():
            self._mcp_tools, self._mcp_errors = {}, {}
            self._update_mcp_label()
            return
        configs = [c for c in mcp_client.load_configs(self.ctx.settings) if c.enabled]
        if not configs:
            self._mcp_tools, self._mcp_errors = {}, {}
        if not configs or not self.use_tools.isChecked() or self._mcp_refreshing:
            self._update_mcp_label()
            return
        self._mcp_refreshing = True
        self._update_mcp_label()
        manager = self._mcp()

        def done(result: Any) -> None:
            self._mcp_refreshing = False
            tools, errors = result
            self._mcp_tools = {tool.qualified_name: tool for tool in tools}
            self._mcp_errors = dict(errors)
            self._update_mcp_label()

        def failed(message: str) -> None:
            self._mcp_refreshing = False
            self._mcp_tools, self._mcp_errors = {}, {"mcp": message}
            self._update_mcp_label()

        from noelle.app.services.task_runner import runner

        runner().submit(manager.list_tools, on_result=done, on_error=failed)

    def _update_mcp_label(self) -> None:
        available = self._mcp_available()
        self.mcp_btn.setVisible(available)
        self.mcp_label.setVisible(available)
        if not available:
            return
        names = sorted(self._mcp_tools)
        problems = [f"{server}: {message}" for server, message in sorted(self._mcp_errors.items())]
        if self._mcp_refreshing:
            text = tr("text_playground.mcp_connecting", "MCP: connecting…")
        elif names and self.use_tools.isChecked():
            text = (tr("text_playground.mcp_one_tool", "MCP: 1 tool") if len(names) == 1
                    else tr("text_playground.mcp_tools", "MCP: {count} tools", count=len(names)))
        elif problems:
            text = tr("text_playground.mcp_error", "MCP: error")
        else:
            text = ""
        self.mcp_label.setText(text)
        self.mcp_label.setToolTip("\n".join(names + problems))

    def _open_mcp_dialog(self) -> None:
        from noelle.app.ui.widgets.mcp_servers_dialog import McpServersDialog

        dialog = McpServersDialog(self.ctx.settings, self)
        if dialog.exec():
            self._refresh_mcp_tools()

    def _ask_mcp_consent(self, server: str, tool: str, arguments: dict[str, Any]) -> str:
        """First use of an MCP tool in this chat: "once", "chat" or "deny" (asked on the GUI thread)."""
        shown = json.dumps(arguments, indent=2, ensure_ascii=False)
        box = QMessageBox(self)
        box.setIcon(QMessageBox.Icon.Question)
        box.setWindowTitle(tr("text.allow_mcp_tool", "Allow MCP tool?"))
        box.setTextFormat(Qt.TextFormat.PlainText)
        box.setText(tr("text.the_model_wants_to_use", "The model wants to use the tool “{tool}” of the MCP server “{server}”.", tool=tool, server=server))
        box.setInformativeText(tr("text_playground.mcp_consent_details",
                                  "MCP servers are external programs. Allow it only if you trust the server with "
                                  "these arguments:\n\n{arguments}",
                                  arguments=shown if len(shown) <= 800 else shown[:800] + "\n…"))
        if len(shown) > 800:
            box.setDetailedText(shown[:20000])
        once = box.addButton(tr("text.allow_once", "Allow once"), QMessageBox.ButtonRole.AcceptRole)
        chat = box.addButton(tr("text.allow_for_this_chat", "Allow for this chat"), QMessageBox.ButtonRole.YesRole)
        deny = box.addButton(tr("text.deny", "Deny"), QMessageBox.ButtonRole.RejectRole)
        box.setDefaultButton(deny)
        box.setEscapeButton(deny)
        box.exec()
        clicked = box.clickedButton()
        return "once" if clicked is once else "chat" if clicked is chat else "deny"

    def _ask_cloud_consent(self, reason: str, destination: str) -> None:
        self.consent_gate.answer(self._cloud_consent(reason, destination))

    def _cloud_consent(self, reason: str, destination: str) -> bool:
        if self.ctx.settings.get("privacy.local_only", False):
            return False
        answer = QMessageBox.question(
            self, tr("text.use_the_cloud_instead", "Use the cloud instead?"),
            tr("text_playground.cloud_permission",
               "Noelle needs your permission before sending this request to the cloud:\n\n{reason}\n\n{confirm}",
               reason=reason, confirm=tr("provider.cloud_confirm", destination=destination)),
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No)
        return answer == QMessageBox.StandardButton.Yes

    def _stream_messages(self) -> None:
        view = self.canvas.add_message("assistant", "", self.display_name())
        view.set_busy(True, tr("text_playground.waiting_for_runtime", "waiting for the runtime…"))
        self._current = view
        provider = self.ctx.hybrid_provider(consent=self.consent_gate.decide)
        system_prompt = self.system_prompt.toPlainText().strip() or None
        enabled = self._enabled_tools()
        # Native tool calling unless the model's template certainly has no tool support; the worker still
        # falls back to prompt instructions when the template rejects or ignores the schemas.
        native = bool(enabled) and self._model_tool_support() is not False
        if enabled and not native:
            system_prompt = tool_registry.with_tool_instructions(system_prompt, self._tool_specs(enabled))
        options = {key: value for key, value in self.payload().items() if key not in ("model_id", "task")}
        if native:
            options["tools"] = tool_registry.normalize_tool_schemas(self._tool_specs(enabled))
        self._native_tools = native
        self._turn_tool_calls = []
        mode = self.speedup.currentData() or "off"
        if mode != "off":
            options["speculative"] = {"mode": mode, "draft_model": self.draft_model.currentData(),
                                      "draft_tokens": 10}
        self.ctx.settings.update({"generation.speculative.mode": mode,
                                  "generation.speculative.draft_model": self.draft_model.currentData()})
        if self._stream is None:
            self._stream = ProviderStream(self)
            self._stream.token.connect(self._on_token)
            self._stream.tool_call.connect(self._on_tool_call)
            self._stream.finished.connect(self._on_finished)
            self._stream.failed.connect(self._on_failed)
        self.route_label.setText("…")
        messages = tool_registry.normalize_tool_messages(self.history, native=native, arguments="json")
        self._stream.start(provider, messages, model=self.payload().get("model_id"),
                           system_prompt=system_prompt, params=self.params.values(),
                           task=self.payload().get("task") or "text-generation", **options)
        self._set_running(True)

    def _on_tool_call(self, call: dict[str, Any]) -> None:
        if self._current is not None and isinstance(call.get("name"), str):
            self._turn_tool_calls.append(call)

    def _on_token(self, text: str) -> None:
        if self._current is not None:
            if self._current.spinner.isVisible():
                self._current.set_busy(False, "")
            self._current.append_text(text)

    def _on_finished(self, text: str, metrics: dict[str, Any]) -> None:
        view = self._current
        if view is None:  # the conversation changed while this request was running
            self._done()
            return
        if view is not None:
            view.set_busy(False)
            view.set_text(text)
            view.set_metrics(metrics or {})
        provider = self._stream.provider if self._stream is not None else None
        route = getattr(provider, "last_route", "local")
        reason = getattr(provider, "last_reason", "")
        self.route_label.setText(f"☁ {tr('provider.cloud')}" if route == "cloud" else f"● {tr('provider.local')}")
        self.route_label.setToolTip(reason or tr("text.answered_by_the_local_runtime", "Answered by the local runtime"))
        enabled = self._enabled_tools()
        calls = self._requested_calls(text, enabled)
        max_rounds = int(self.ctx.settings.get("tools.max_rounds", 5))
        if calls and self._tool_rounds >= max_rounds:
            self.ctx.toast(tr("tools.limit"), "warning")
            calls = []
        if calls:
            allowed = set(tool_registry.TOOLS) | set(enabled) | {call.name for call in calls}
            self.history.append({"role": "assistant",
                                 "content": tool_registry.strip_tool_call_markup(text, allowed=allowed),
                                 "tool_calls": [{"id": call.id, "type": "function", "function": {
                                     "name": call.name, "arguments": json.dumps(call.arguments, ensure_ascii=False)}}
                                     for call in calls]})
            if not text.strip():
                view.hide()  # a pure tool call: the tool card says it all
        else:
            self.history.append({"role": "assistant", "content": text})
        self._persist("assistant", text, metrics=metrics)
        if calls:
            self._tool_rounds += 1
            self._tool_queue = list(calls)
            self._run_next_tool()
            return
        self._last_sources = []
        self._done()

    def _requested_calls(self, text: str, enabled: list[str]) -> list[tool_registry.ToolCall]:
        """The worker's TOOL_CALL events of this turn, else tool calls written in the text (prompt fallback)."""
        events, self._turn_tool_calls = self._turn_tool_calls, []
        if events:
            return [tool_registry.ToolCall(str(e["name"]), dict(e.get("arguments") or {}),
                                           str(e.get("id") or "") or tool_registry.new_call_id())
                    for e in events if isinstance(e.get("name"), str)]
        if not enabled:
            return []
        allowed = set(tool_registry.TOOLS) | {name for name in enabled if name.startswith("mcp:")}
        return [tool_registry.ToolCall(call.name, call.arguments, call.id or tool_registry.new_call_id())
                for call in tool_registry.parse_tool_calls(text, allowed)]

    def _persist(self, role: str, text: str, *, sources: Any = None, metrics: Any = None) -> None:
        if not self._saving() or self._conversation_id is None or not text:
            return
        try:
            self._conversations().add_message(self._conversation_id, role, text, sources=sources,
                                              metrics=metrics)
            self._refresh_conversations()
        except Exception:  # noqa: BLE001
            pass

    def _run_next_tool(self) -> None:
        """Run the round's calls one after another; when all have answered, let the model continue."""
        if self._current is None:  # another conversation was opened meanwhile
            return
        if self._tool_queue:
            self._run_tool(self._tool_queue.pop(0))
        else:
            self._stream_messages()

    def _record_tool(self, call: tool_registry.ToolCall, *, ok: bool, summary: str) -> None:
        """The tool message answering ``call`` (history and saved chat)."""
        turn: dict[str, Any] = {"role": "tool", "tool_call_id": call.id or "", "name": call.name, "content": summary}
        if not ok:
            turn["is_error"] = True
        self.history.append(turn)
        self._persist("tool", f"tool_{'result' if ok else 'error'} {call.name}: {summary}")

    def _run_tool(self, call: tool_registry.ToolCall) -> None:
        self._persist("tool", f"tool_call {call.name} {json.dumps(call.arguments)}")
        enabled = self._enabled_tools()
        is_mcp = call.name.startswith("mcp:")
        try:
            if is_mcp and call.name not in self._mcp_tools:
                raise tool_registry.ToolError(f"Unknown tool: {call.name}")
            tool_registry.validate_call(call, self._mcp_tools[call.name].schema() if is_mcp else None)
        except tool_registry.ToolError as exc:
            self.canvas.add_message("assistant", tr("text_playground.tool_call_unusable",
                                                    "🔧 Tool call could not be used: {error}", error=exc))
            self._record_tool(call, ok=False, summary=f"Invalid tool call: {exc}")
            self._run_next_tool()
            return
        if call.name not in enabled:
            self.canvas.add_message("assistant", tr("text_playground.tool_not_enabled",
                                                    "🔧 Tool **{name}** is not enabled for this chat.", name=call.name))
            self._record_tool(call, ok=False, summary="This tool is not enabled for this chat.")
            self._run_next_tool()
            return
        arguments = dict(call.arguments)
        if call.name == "knowledge_search" and not arguments.get("collection") and self.collection.currentData():
            arguments["collection"] = self.collection.currentData()
        if is_mcp and call.name not in self._mcp_allowed:
            from noelle.app.services.mcp_client import split_qualified

            server, tool = split_qualified(call.name) or ("?", call.name)
            decision = self._ask_mcp_consent(server, tool, arguments)
            if self._current is None:  # the chat changed while the question was open
                return
            if decision == "deny":
                self.canvas.add_message("assistant", tr("text_playground.tool_denied", "🔧 You did not allow **{name}**.",
                                                        name=call.name))
                self._record_tool(call, ok=False, summary="The user denied this tool call.")
                self._run_next_tool()
                return
            if decision == "chat":
                self._mcp_allowed.add(call.name)
        provider = self._stream.provider if self._stream is not None else None
        if not is_mcp and provider is None:
            self._done()
            return
        cancel = threading.Event()
        self._tool_cancel = cancel
        self._tool_inflight = call
        self._tool_running = True
        card = self.canvas.add_message("assistant", tr("text_playground.calling_tool", "🔧 Calling **{name}**…",
                                                       name=call.name))
        if is_mcp:
            manager = self._mcp()

            def work() -> Any:
                return manager.call_tool(call.name, arguments, cancel_event=cancel)
        else:
            def work() -> Any:
                return provider.execute_tool(call.name, arguments)

        def finish() -> bool:
            if cancel is not self._tool_cancel:  # stopped, or another chat opened, meanwhile
                return False
            self._tool_cancel = None
            self._tool_inflight = None
            self._tool_running = False
            return self._current is not None

        def done(result: Any) -> None:
            if not finish():
                return
            data = result if isinstance(result, dict) else {"summary": getattr(result, "summary", str(result)),
                                                           "ok": getattr(result, "ok", True),
                                                           "error": getattr(result, "error", None)}
            ok = bool(data.get("ok", True))
            summary = str((data.get("summary") if ok else data.get("error")) or data.get("summary")
                          or ("done" if ok else "The tool failed."))
            card.set_text(f"🔧 **{call.name}** {self._tool_arguments(arguments)}\n\n"
                          f"{'✓' if ok else '✗'} {summary}")
            payload_data = data.get("data") if isinstance(data.get("data"), dict) else {}
            hits = payload_data.get("hits") if isinstance(payload_data, dict) else None
            results = payload_data.get("results") if isinstance(payload_data, dict) else None
            start = max((int(source.get("index") or 0) for source in self._last_sources
                         if isinstance(source, dict)), default=0) + 1
            if call.name == "knowledge_search" and hits:
                numbered = [{**hit, "index": start + offset}
                            for offset, hit in enumerate(item for item in hits if isinstance(item, dict))]
                self._last_sources.extend(numbered)
                self.sources.set_sources(self._last_sources)
                card.set_sources(numbered)
            elif call.name == "web_search":
                found = web_sources(results, start)
                if found:
                    self._last_sources.extend(found)
                    self.sources.set_sources(self._last_sources)
                    card.set_sources(found)
            self._record_tool(call, ok=ok, summary=summary)
            self._run_next_tool()

        def failed(message: str) -> None:
            if not finish():
                return
            card.set_text(tr("text.name_failed_message", "🔧 **{name}** failed: {message}", name=call.name, message=message))
            self._record_tool(call, ok=False, summary=message)
            self._run_next_tool()

        from noelle.app.services.task_runner import runner

        runner().submit(work, on_result=done, on_error=failed)

    @staticmethod
    def _tool_arguments(arguments: dict[str, Any]) -> str:
        return " · ".join(f"{key}={value}" for key, value in arguments.items())[:200]

    def _on_failed(self, payload: dict[str, Any]) -> None:
        view = self._current
        if view is None:  # a request from a conversation that is no longer open
            self._done()
            return
        code = payload.get("code")
        if code == "CANCELLED" and view is not None:
            view.set_busy(False)
            if view.text:
                self.history.append({"role": "assistant", "content": view.text})
                self._persist("assistant", view.text)
        elif view is not None:
            message = payload.get("message", tr("text_playground.generation_failed", "Generation failed."))
            hint = payload.get("hint") or ""
            actions = payload.get("suggested_actions") or []
            if code == "OOM":
                hint = (hint + "\n\n" if hint else "") + tr("text_playground.oom_hint",
                                                             "Open **Optimize** to build a 4-bit version that fits.")
            if actions:
                hint = (hint + "\n\n" if hint else "") + tr(
                    "text_playground.try_actions", "Try: {actions}",
                    actions=", ".join(str(a).replace("_", " ") for a in actions))
            view.set_error(message, hint or None)
            if self.history and self.history[-1]["role"] == "user":
                self.history.pop()
            if payload.get("component") == "llama.cpp":
                from noelle.app.ui.component_dialog import ensure_llama_cpp

                ensure_llama_cpp(self, lambda: self.ctx.toast(tr("text.llama_cpp_tools_installed_send", "llama.cpp tools installed — send your message again."),
                                                              "success"), reason=message)
        self._done()

    def _done(self) -> None:
        self._current = None
        self._set_running(False)

    def _set_running(self, running: bool) -> None:
        self.send_btn.setEnabled(True)
        if running:
            self.send_btn.setText(tr("chat.stop"))
            self.send_btn.setProperty("variant", "danger")
        else:
            self.send_btn.setText(tr("chat.send"))
            self.send_btn.setProperty("variant", "primary")
        theme.set_prop(self.send_btn, "variant", self.send_btn.property("variant"))

    def export_chat(self) -> None:
        if not self.history:
            self.ctx.toast(tr("text.nothing_to_export_yet", "Nothing to export yet."), "info")
            return
        default = str(paths.exports_dir() / f"chat-{time.strftime('%Y%m%d-%H%M%S')}.md")
        path, _ = QFileDialog.getSaveFileName(self, tr("text.export_chat", "Export chat"), default, "Markdown (*.md);;JSON (*.json)")
        if not path:
            return
        if path.endswith(".json"):
            data = {"model": self.payload().get("model_id"), "system_prompt": self.system_prompt.toPlainText(),
                    "params": self.params.values(), "messages": self.history}
            with open(path, "w", encoding="utf-8") as fh:
                json.dump(data, fh, indent=2, ensure_ascii=False)
        else:
            lines = [tr("text_playground.export_heading", "# Chat with {model}", model=self.payload().get("model_id")), ""]
            role_names = {"user": tr("text_playground.role_user", "User"),
                          "assistant": tr("chat_canvas.assistant", "Assistant"),
                          "tool": tr("text_playground.role_tool", "Tool")}
            for turn in self.history:
                lines += [f"**{role_names.get(turn['role'], turn['role'].capitalize())}:**", "", turn["content"], ""]
            with open(path, "w", encoding="utf-8") as fh:
                fh.write("\n".join(lines))
        self.ctx.toast(tr("text.saved_path", "Saved {path}", path=path), "success")

    def shutdown(self) -> None:
        if self.recorder.recording:
            self.recorder.stop()
        self.voice.shutdown()
        if self._stream is not None:
            self._stream.cancel()
        if self._tool_cancel is not None:
            self._tool_cancel.set()  # MCP servers themselves are stopped by mcp_client at exit

