"""Read-only chat tools, tool schemas for chat templates and a tolerant tool-call parser.

No tool in this milestone writes files, runs shell commands or executes model output.
``calculator`` accepts numeric literals/operators only; ``current_datetime`` is stdlib;
knowledge/web search are injected by the worker. Tools with side effects can be added
later behind the confirmation flow, but are deliberately absent here.

Native tool calling: :func:`normalize_tool_schemas` turns tool specs into the OpenAI
``{"type": "function", "function": {...}}`` shape that chat templates (``tools=``) and
llama-server expect, and :func:`normalize_tool_messages` renders a conversation that holds
assistant ``tool_calls`` and ``role: "tool"`` results either natively or, for templates
without a tool role, as the plain turns used by the prompt-based fallback
(:func:`tool_instructions`).
"""

from __future__ import annotations

import ast
import json
import math
import operator
import re
import uuid
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping

TOOL_CALL_RE = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.DOTALL | re.IGNORECASE)
MISTRAL_RE = re.compile(r"\[TOOL_CALLS\]\s*(\[.*?\])", re.DOTALL | re.IGNORECASE)
FENCE_RE = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.DOTALL | re.IGNORECASE)
JSON_OBJECT_RE = re.compile(r"\{[^{}]*\"(?:name|tool)\"[^{}]*\}", re.DOTALL)
TOOLS_WORD_RE = re.compile(r"\btools\b")
MAX_TOOL_SCHEMAS = 64
MAX_TOOL_NAME = 128


@dataclass(frozen=True)
class ToolSpec:
    name: str
    description: str
    parameters: dict[str, Any]
    risk: str = "read"
    network: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {"name": self.name, "description": self.description, "parameters": self.parameters,
                "risk": self.risk, "network": self.network}


@dataclass(frozen=True)
class ToolCall:
    name: str
    arguments: dict[str, Any]
    id: str | None = field(default=None, compare=False)  # native tool-call id; not part of equality

    def to_dict(self) -> dict[str, Any]:
        data: dict[str, Any] = {"name": self.name, "arguments": self.arguments}
        if self.id:
            data["id"] = self.id
        return data


@dataclass
class ToolResult:
    name: str
    ok: bool
    summary: str
    data: Any = None
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {"name": self.name, "ok": self.ok, "summary": self.summary, "data": self.data, "error": self.error}

    def as_message(self) -> str:
        if not self.ok:
            return f"Tool {self.name} failed: {self.error}"
        return f"Tool {self.name} result: {self.summary}"


class ToolError(ValueError):
    pass


TOOLS: dict[str, ToolSpec] = {
    "calculator": ToolSpec(
        "calculator", "Evaluate an arithmetic expression exactly.",
        {"type": "object", "properties": {"expression": {"type": "string"}}, "required": ["expression"]}),
    "current_datetime": ToolSpec(
        "current_datetime", "Return the current date and time, optionally in an IANA timezone.",
        {"type": "object", "properties": {"timezone": {"type": "string"}}, "required": []}),
    "knowledge_search": ToolSpec(
        "knowledge_search", "Search the user's local knowledge base for relevant passages.",
        {"type": "object", "properties": {"query": {"type": "string"}, "collection": {"type": "string"}},
         "required": ["query"]}),
    "web_search": ToolSpec(
        "web_search", "Search the web through the configured SearXNG instance.",
        {"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"]},
        risk="read", network=True),
}

_BIN_OPS: dict[type[ast.operator], Callable[[Any, Any], Any]] = {
    ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv, ast.Mod: operator.mod, ast.Pow: operator.pow,
}
_UNARY_OPS: dict[type[ast.unaryop], Callable[[Any], Any]] = {ast.UAdd: operator.pos, ast.USub: operator.neg}
_MAX_EXPONENT = 12


def _safe_number(node: ast.AST) -> float:
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
        return float(node.value)
    if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY_OPS:
        return _UNARY_OPS[type(node.op)](_safe_number(node.operand))
    if isinstance(node, ast.BinOp) and type(node.op) in _BIN_OPS:
        left, right = _safe_number(node.left), _safe_number(node.right)
        if isinstance(node.op, ast.Pow) and abs(right) > _MAX_EXPONENT:
            raise ToolError("Exponent is too large.")
        value = _BIN_OPS[type(node.op)](left, right)
        if isinstance(value, complex) or not isinstance(value, (int, float)):
            raise ToolError("Result is not a real number.")
        if not math.isfinite(value):
            raise ToolError("Result is not a finite number.")
        return value
    raise ToolError("Only numbers, parentheses and arithmetic operators are allowed.")


def calculator(expression: str) -> ToolResult:
    try:
        tree = ast.parse(str(expression), mode="eval")
        value = _safe_number(tree.body)
        text = f"{value:g}" if value != int(value) else str(int(value))
        return ToolResult("calculator", True, text, value)
    except (SyntaxError, ZeroDivisionError, OverflowError, ToolError) as exc:
        return ToolResult("calculator", False, "", error=str(exc))


_FIXED_OFFSETS = {"Asia/Jakarta": 7, "Asia/Makassar": 8, "Asia/Jayapura": 9, "UTC": 0, "Etc/UTC": 0}


def current_datetime(timezone: str | None = None) -> ToolResult:
    try:
        if timezone:
            from zoneinfo import ZoneInfo

            try:
                moment = datetime.now(ZoneInfo(timezone))
            except Exception:
                # Windows Python has no IANA database unless "tzdata" is installed; keep the
                # common Indonesian zones usable with their fixed offsets.
                offset = _FIXED_OFFSETS.get(timezone)
                if offset is None:
                    raise
                from datetime import timedelta, timezone as dt_timezone

                moment = datetime.now(dt_timezone(timedelta(hours=offset), timezone))
        else:
            moment = datetime.now().astimezone()
    except Exception as exc:  # noqa: BLE001
        return ToolResult("current_datetime", False, "", error=f"Unknown timezone: {exc}")
    text = moment.isoformat(timespec="seconds")
    return ToolResult("current_datetime", True, text, {"iso": text, "timezone": str(moment.tzinfo)})


def execute_tool(name: str, arguments: Mapping[str, Any] | None = None, *, rag: Any = None, web: Any = None,
                 collection: str | None = None) -> ToolResult:
    arguments = dict(arguments or {})
    if name == "calculator":
        return calculator(str(arguments.get("expression") or ""))
    if name == "current_datetime":
        return current_datetime(arguments.get("timezone") or None)
    if name == "knowledge_search":
        if rag is None:
            return ToolResult(name, False, "", error="No knowledge base is available.")
        query = str(arguments.get("query") or "").strip()
        target = str(arguments.get("collection") or collection or "").strip()
        if not query or not target:
            return ToolResult(name, False, "", error="query and collection are required.")
        try:
            result = rag.query(target, query, top_k=4)
        except Exception as exc:  # noqa: BLE001
            return ToolResult(name, False, "", error=str(exc))
        hits = result.get("hits") or []
        summary = "\n".join(f"[{hit.get('source')}] {' '.join(str(hit.get('text', '')).split())[:400]}"
                            for hit in hits[:4]) or "No matches."
        return ToolResult(name, True, summary, result)
    if name == "web_search":
        if web is None:
            return ToolResult(name, False, "", error="Web search is not configured.")
        query = str(arguments.get("query") or "").strip()
        if not query:
            return ToolResult(name, False, "", error="query is required.")
        try:
            result = web.search(query)
        except Exception as exc:  # noqa: BLE001
            return ToolResult(name, False, "", error=str(exc))
        summary = "\n".join(f"{item.get('title')}: {item.get('url')}" for item in (result.get("results") or [])[:4])
        return ToolResult(name, True, summary or "No results.", result)
    return ToolResult(name, False, "", error=f"Unknown tool: {name}")


def tool_instructions(enabled: list[str] | tuple[str, ...] | None = None) -> str:
    names = list(enabled) if enabled else [name for name in TOOLS]
    specs = [TOOLS[name].to_dict() for name in names if name in TOOLS]
    return ("You can call tools. To use one, reply with exactly one JSON object inside "
            "<tool_call></tool_call>, for example:\n"
            '<tool_call>{"name":"calculator","arguments":{"expression":"1234*5678"}}</tool_call>\n'
            "Available tools:\n" + json.dumps(specs, indent=2) +
            "\nAfter a tool call, wait for the tool result before answering normally.")


def tool_instructions_for_specs(specs: Iterable[Mapping[str, Any]] | None) -> str:
    """Prompt-based fallback for any tool schemas (built-in or external, e.g. MCP tools)."""
    entries = [schema["function"] for schema in normalize_tool_schemas(list(specs or []))]
    if any(entry["name"] == "calculator" for entry in entries):
        example = '<tool_call>{"name":"calculator","arguments":{"expression":"1234*5678"}}</tool_call>'
    else:
        first = entries[0]["name"] if entries else "tool_name"
        example = "<tool_call>" + json.dumps({"name": first, "arguments": {}}, ensure_ascii=False) + "</tool_call>"
    return ("You can call tools. To use one, reply with exactly one JSON object inside "
            "<tool_call></tool_call>, for example:\n" + example + "\n"
            "Available tools:\n" + json.dumps(entries, indent=2, ensure_ascii=False) +
            "\nAfter a tool call, wait for the tool result before answering normally.")


def with_tool_instructions(system_prompt: str | None, specs: Iterable[Mapping[str, Any]] | None) -> str:
    instructions = tool_instructions_for_specs(specs)
    return f"{system_prompt}\n\n{instructions}" if system_prompt else instructions


# ---------------------------------------------------------------------------
# schemas, templates and conversations
# ---------------------------------------------------------------------------


def normalize_tool_schemas(raw: Any) -> list[dict[str, Any]]:
    """Tool specs -> OpenAI ``{"type": "function", "function": {name, description, parameters}}`` entries.

    Accepts that shape, bare ``{name, description, parameters}`` specs (``ToolSpec.to_dict()``) and MCP
    ``inputSchema``. Malformed entries and duplicate names are dropped; at most :data:`MAX_TOOL_SCHEMAS`.
    """
    if not isinstance(raw, (list, tuple)):
        return []
    out: list[dict[str, Any]] = []
    seen: set[str] = set()
    for item in raw:
        if len(out) >= MAX_TOOL_SCHEMAS:
            break
        if not isinstance(item, Mapping):
            continue
        function = item.get("function") if isinstance(item.get("function"), Mapping) else item
        name = function.get("name")
        if not isinstance(name, str) or not name.strip() or len(name) > MAX_TOOL_NAME or name in seen:
            continue
        parameters = function.get("parameters")
        if not isinstance(parameters, Mapping):
            parameters = function.get("inputSchema") or function.get("input_schema")
        if not isinstance(parameters, Mapping):
            parameters = {"type": "object", "properties": {}}
        description = function.get("description")
        out.append({"type": "function", "function": {
            "name": name, "description": str(description or "")[:4000], "parameters": dict(parameters)}})
        seen.add(name)
    return out


def builtin_tool_schemas(names: Iterable[str]) -> list[dict[str, Any]]:
    return normalize_tool_schemas([TOOLS[name].to_dict() for name in names if name in TOOLS])


def schema_names(schemas: Iterable[Mapping[str, Any]]) -> set[str]:
    return {schema["function"]["name"] for schema in normalize_tool_schemas(list(schemas))}


def template_supports_tools(template: str | None) -> bool:
    """A chat template that mentions ``tools`` renders tool schemas and tool-role messages."""
    return bool(template) and TOOLS_WORD_RE.search(str(template)) is not None


def chat_template_text(template: Any) -> str:
    """The text of a ``chat_template`` value: a string, a {name: template} dict or a list of named templates."""
    if isinstance(template, str):
        return template
    if isinstance(template, Mapping):
        return "\n".join(str(value) for value in template.values() if isinstance(value, str))
    if isinstance(template, (list, tuple)):
        parts = [entry.get("template") for entry in template if isinstance(entry, Mapping)]
        return "\n".join(part for part in parts if isinstance(part, str))
    return ""


def read_chat_template(folder: str | Path | None) -> str | None:
    """The chat template stored with a local model (``chat_template.jinja``, ``chat_template.json`` or
    ``tokenizer_config.json``); ``""`` when the folder has none, None when the folder does not exist."""
    if not folder:
        return None
    root = Path(folder).expanduser()
    if root.is_file():
        root = root.parent
    if not root.is_dir():
        return None
    jinja = root / "chat_template.jinja"
    if jinja.is_file():
        try:
            return jinja.read_text(encoding="utf-8")
        except OSError:
            pass
    for name in ("chat_template.json", "tokenizer_config.json"):
        try:
            data = json.loads((root / name).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        text = chat_template_text(data.get("chat_template")) if isinstance(data, Mapping) else ""
        if text:
            return text
    return ""


def new_call_id() -> str:
    # Nine alphanumeric characters: the strictest templates (Mistral) reject any other shape.
    return uuid.uuid4().hex[:9]


def render_call_text(name: str, arguments: Mapping[str, Any] | None) -> str:
    return "<tool_call>" + json.dumps({"name": name, "arguments": dict(arguments or {})},
                                      ensure_ascii=False) + "</tool_call>"


def tool_result_text(name: str, content: str, *, ok: bool = True) -> str:
    """The user-turn form of a tool result, for templates without a tool role."""
    return f"Tool {'result' if ok else 'error'} ({name}): {content}"


def _text(content: Any) -> str:
    if content is None:
        return ""
    if isinstance(content, list):  # OpenAI-style content parts: keep the text
        return "".join(part.get("text", "") for part in content if isinstance(part, dict))
    return str(content)


def _call_entry(raw: Any) -> dict[str, Any] | None:
    if not isinstance(raw, Mapping):
        return None
    function = raw.get("function") if isinstance(raw.get("function"), Mapping) else raw
    name = function.get("name")
    if not isinstance(name, str) or not name:
        return None
    arguments = function.get("arguments")
    if isinstance(arguments, str):
        try:
            arguments = json.loads(arguments) if arguments.strip() else {}
        except ValueError:
            arguments = {}
    if not isinstance(arguments, Mapping):
        arguments = {}
    call_id = raw.get("id")
    return {"id": str(call_id) if call_id else "", "name": name, "arguments": dict(arguments)}


def normalize_tool_messages(messages: Iterable[Any], *, native: bool, arguments: str = "json") -> list[dict[str, Any]]:
    """Render a conversation for a chat template.

    ``native=True`` keeps assistant ``tool_calls`` (OpenAI shape; ``arguments`` as a JSON string when
    ``arguments="json"``, as a dict for Jinja templates when ``"dict"``) and ``role: "tool"`` results.
    ``native=False`` rewrites them for templates without a tool role: the call becomes ``<tool_call>`` text in
    the assistant turn and the result a user turn ``"Tool result (name): …"`` (consecutive results are merged
    so user/assistant turns keep alternating). Other messages keep only ``role`` and text ``content``;
    messages without content are dropped.
    """
    out: list[dict[str, Any]] = []
    names_by_id: dict[str, str] = {}
    unanswered: list[str] = []  # generated ids of calls that carried none, paired with id-less results in order
    merged_result = False
    for message in messages:
        if not isinstance(message, Mapping):
            continue
        role = str(message.get("role") or "user")
        content = message.get("content")
        calls = message.get("tool_calls") if role == "assistant" else None
        if calls and isinstance(calls, (list, tuple)):
            entries = [entry for entry in (_call_entry(call) for call in calls) if entry]
            for entry in entries:
                if not entry["id"]:
                    entry["id"] = new_call_id()
                    unanswered.append(entry["id"])
                names_by_id[entry["id"]] = entry["name"]
            text = _text(content)
            if native:
                rendered = [{"id": entry["id"], "type": "function", "function": {
                    "name": entry["name"],
                    "arguments": (json.dumps(entry["arguments"], ensure_ascii=False) if arguments == "json"
                                  else entry["arguments"])}} for entry in entries]
                out.append({"role": "assistant", "content": text, "tool_calls": rendered})
            else:
                calls_text = "\n".join(render_call_text(entry["name"], entry["arguments"]) for entry in entries)
                out.append({"role": "assistant",
                            "content": f"{text.rstrip()}\n{calls_text}".strip() if text.strip() else calls_text})
            merged_result = False
            continue
        if role == "tool":
            call_id = str(message.get("tool_call_id") or "")
            if not call_id and unanswered:
                call_id = unanswered.pop(0)
            elif call_id in unanswered:
                unanswered.remove(call_id)
            name = str(message.get("name") or names_by_id.get(call_id) or "tool")
            text = _text(content)
            if native:
                item: dict[str, Any] = {"role": "tool", "content": text, "name": name}
                if call_id:
                    item["tool_call_id"] = call_id
                out.append(item)
            else:
                line = tool_result_text(name, text, ok=not message.get("is_error"))
                if merged_result and out and out[-1]["role"] == "user":
                    out[-1] = {"role": "user", "content": f"{out[-1]['content']}\n\n{line}"}
                else:
                    out.append({"role": "user", "content": line})
                merged_result = True
            continue
        merged_result = False
        if content is None:
            continue
        out.append({"role": role, "content": _text(content)})
    return out


def has_tool_messages(messages: Iterable[Any]) -> bool:
    return any(isinstance(m, Mapping) and (m.get("role") == "tool" or m.get("tool_calls")) for m in messages)


# ---------------------------------------------------------------------------
# parsing
# ---------------------------------------------------------------------------


def _coerce_calls(raw: Any, allowed: set[str] | frozenset[str] | None = None) -> list[ToolCall]:
    if isinstance(raw, list):
        found: list[ToolCall] = []
        for item in raw:
            if isinstance(item, Mapping):
                found.extend(_coerce_calls(item, allowed))
        return found
    if not isinstance(raw, Mapping):
        return []
    function = raw.get("function")
    source = {**raw, **function} if isinstance(function, Mapping) else raw  # OpenAI {"function": {...}} shape
    name = source.get("name") or source.get("tool") or source.get("tool_name")
    arguments = source.get("arguments") or source.get("parameters") or source.get("input") or {}
    if isinstance(arguments, str):
        try:
            arguments = json.loads(arguments)
        except ValueError:
            arguments = {}
    known = TOOLS if allowed is None else allowed
    if not isinstance(name, str) or name not in known or not isinstance(arguments, Mapping):
        return []
    call_id = raw.get("id") if isinstance(raw.get("id"), str) and raw.get("id") else None
    return [ToolCall(name, dict(arguments), call_id)]


def _coerce_call(raw: Any, allowed: set[str] | frozenset[str] | None = None) -> ToolCall | None:
    if isinstance(raw, list):
        raw = raw[0] if raw else None
    calls = _coerce_calls(raw, allowed)
    return calls[0] if calls else None


def _find_calls(text: str, allowed: set[str] | frozenset[str] | None) -> list[tuple[int, int, list[ToolCall]]]:
    """``(start, end, calls)`` for every tool call in ``text``, in order of appearance."""
    found: list[tuple[int, int, list[ToolCall]]] = []
    for pattern in (TOOL_CALL_RE, FENCE_RE, MISTRAL_RE):
        for match in pattern.finditer(text):
            if any(start <= match.start() < end for start, end, _calls in found):
                continue
            try:
                raw = json.loads(match.group(1))
            except ValueError:
                continue
            calls = _coerce_calls(raw, allowed)
            if calls:
                found.append((match.start(), match.end(), calls))
    if found:
        return sorted(found, key=lambda item: item[0])
    stripped = text.strip()
    if (stripped.startswith("{") and stripped.endswith("}")) or (stripped.startswith("[") and stripped.endswith("]")):
        try:
            calls = _coerce_calls(json.loads(stripped), allowed)
        except ValueError:
            calls = []
        if calls:
            start = text.find(stripped)
            return [(start, start + len(stripped), calls)]
    # Embedded JSON objects surrounded by prose (the model may add a sentence first).
    decoder = json.JSONDecoder()
    position = 0
    for match in re.finditer(r"\{", text):
        if match.start() < position:
            continue
        try:
            raw, end = decoder.raw_decode(text, match.start())
        except ValueError:
            continue
        calls = _coerce_calls(raw, allowed)
        if calls:
            found.append((match.start(), end, calls))
            position = end
    return found


def parse_tool_calls(text: str, allowed: Iterable[str] | None = None) -> list[ToolCall]:
    """Every tool call in a model response (``<tool_call>`` blocks, fenced JSON, ``[TOOL_CALLS]``, bare JSON).

    ``allowed`` limits the accepted names (default: the built-in :data:`TOOLS`).
    """
    if not text:
        return []
    names = None if allowed is None else frozenset(allowed)
    return [call for _start, _end, calls in _find_calls(text, names) for call in calls]


def parse_tool_call(text: str, allowed: Iterable[str] | None = None) -> ToolCall | None:
    """Detect the common tool-call formats in a model response; return the first valid call."""
    calls = parse_tool_calls(text, allowed)
    return calls[0] if calls else None


def strip_tool_call_markup(text: str, allowed: Iterable[str] | None = None) -> str:
    """``text`` without the tool calls :func:`parse_tool_calls` finds (the prose around them stays)."""
    if not text:
        return ""
    names = None if allowed is None else frozenset(allowed)
    pieces: list[str] = []
    cursor = 0
    for start, end, _calls in _find_calls(text, names):
        pieces.append(text[cursor:start])
        cursor = end
    pieces.append(text[cursor:])
    return re.sub(r"\n{3,}", "\n\n", "".join(pieces)).strip()


def validate_call(call: ToolCall, spec: Mapping[str, Any] | None = None) -> None:
    """Check required arguments against a built-in tool, or against ``spec`` (a schema) for external tools."""
    if spec is None:
        builtin = TOOLS.get(call.name)
        if builtin is None:
            raise ToolError(f"Unknown tool: {call.name}")
        parameters: Any = builtin.parameters
    else:
        function = spec.get("function") if isinstance(spec.get("function"), Mapping) else spec
        parameters = function.get("parameters") or function.get("inputSchema") or {}
    required = parameters.get("required") if isinstance(parameters, Mapping) else None
    missing = [key for key in (required if isinstance(required, list) else [])
               if isinstance(key, str) and call.arguments.get(key) in (None, "")]
    if missing:
        raise ToolError(f"Missing required argument(s): {', '.join(missing)}")