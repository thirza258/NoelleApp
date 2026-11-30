"""Minimal Model Context Protocol client: tools of external MCP servers in Noelle's chat.

Each configured server (settings key ``mcp.servers``: a list of ``{name, command, args, env,
enabled, allowed_tools}``) runs as a child process speaking JSON-RPC 2.0 over stdio, one
message per line — the transport :mod:`noelle.runtime.mcp_server` implements on the server
side. Only ``initialize`` (+ ``notifications/initialized``), ``tools/list`` and
``tools/call`` are used; server requests other than ``ping`` are declined.

Safety:

* Only commands the user configured are started (command + args + env, from settings or the
  MCP servers dialog). Nothing a model or a tool returns is ever executed.
* MCP servers may reach the network, so nothing is started while ``privacy.local_only`` is on.
* Children get a minimal environment (no Noelle tokens or API keys) plus the configured ``env``.
  They are stopped with their whole process tree when a server is closed, when a call times out
  and when the app exits. Their stderr is drained into ``logs/mcp-client.log``; protocol
  traffic (tool arguments and results) is never logged.
* Every call blocks: use it off the GUI thread (``task_runner.runner().submit``).

Tools are exposed to the chat as ``mcp:<server>:<tool>``.
"""

from __future__ import annotations

import atexit
import itertools
import json
import logging
import os
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
import weakref
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping

from noelle import __version__

log = logging.getLogger("noelle.mcp-client")

# Newest revision first; noelle.runtime.mcp_server (the server side) speaks the same three.
PROTOCOL_VERSION = "2025-06-18"
KNOWN_PROTOCOL_VERSIONS = ("2025-06-18", "2025-03-26", "2024-11-05")
START_TIMEOUT_S = 30.0
LIST_TIMEOUT_S = 20.0
CALL_TIMEOUT_S = 60.0
MAX_LINE_BYTES = 16 * 1024 * 1024
MAX_RESULT_CHARS = 8000
MAX_STDERR_LINE = 500
SERVER_NAME_RE = re.compile(r"[A-Za-z0-9_.-]{1,40}")
TOOL_PREFIX = "mcp:"
_POLL_S = 0.05

_POSIX_ENV = ("HOME", "LOGNAME", "PATH", "SHELL", "TERM", "USER", "LANG", "LC_ALL", "LC_CTYPE", "TMPDIR")
_WINDOWS_ENV = ("APPDATA", "COMSPEC", "HOMEDRIVE", "HOMEPATH", "LOCALAPPDATA", "PATH", "PATHEXT",
                "PROCESSOR_ARCHITECTURE", "PROGRAMDATA", "PROGRAMFILES", "PROGRAMFILES(X86)", "SYSTEMDRIVE",
                "SYSTEMROOT", "TEMP", "TMP", "USERNAME", "USERPROFILE", "WINDIR")
_MAC_TOOL_DIRS = ("/opt/homebrew/bin", "/usr/local/bin")  # npx/uvx from Homebrew; Finder-launched apps lack them


class McpError(Exception):
    """An MCP server could not be started or reported a failure; the message is shown to the user."""


class McpTimeout(McpError):
    pass


class McpCancelled(McpError):
    pass


class McpDisabled(McpError):
    pass


# ---------------------------------------------------------------------------
# configuration
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class McpServerConfig:
    name: str
    command: str
    args: tuple[str, ...] = ()
    env: tuple[tuple[str, str], ...] = ()
    enabled: bool = True
    allowed_tools: tuple[str, ...] | None = None  # None: every tool the server lists

    @classmethod
    def from_dict(cls, data: Any) -> McpServerConfig | None:
        """A valid entry of ``mcp.servers``, or None (bad name, no command)."""
        if not isinstance(data, Mapping):
            return None
        name = str(data.get("name") or "").strip()
        command = str(data.get("command") or "").strip()
        if not SERVER_NAME_RE.fullmatch(name) or not command:
            return None
        raw_args = data.get("args") or []
        if isinstance(raw_args, str):
            raw_args = [raw_args]
        args = tuple(str(arg) for arg in raw_args if isinstance(arg, (str, int, float)) and not isinstance(arg, bool)) \
            if isinstance(raw_args, (list, tuple)) else ()
        raw_env = data.get("env") or {}
        env = tuple(sorted((str(key), str(value)) for key, value in raw_env.items()
                           if isinstance(key, str) and key.strip() and "=" not in key and value is not None)) \
            if isinstance(raw_env, Mapping) else ()
        allowed = data.get("allowed_tools")
        allowed_tools = tuple(str(tool) for tool in allowed if isinstance(tool, str)) \
            if isinstance(allowed, (list, tuple)) else None
        return cls(name, command, args, env, bool(data.get("enabled", True)), allowed_tools)

    def to_dict(self) -> dict[str, Any]:
        return {"name": self.name, "command": self.command, "args": list(self.args), "env": dict(self.env),
                "enabled": self.enabled,
                "allowed_tools": list(self.allowed_tools) if self.allowed_tools is not None else None}

    def allows(self, tool: str) -> bool:
        return self.allowed_tools is None or tool in self.allowed_tools


def load_configs(settings: Any) -> list[McpServerConfig]:
    """``mcp.servers`` (default ``[]``) without malformed or duplicate entries."""
    raw = settings.get("mcp.servers", [])
    if not isinstance(raw, list):
        return []
    configs: list[McpServerConfig] = []
    seen: set[str] = set()
    for item in raw:
        config = McpServerConfig.from_dict(item)
        if config is not None and config.name not in seen:
            configs.append(config)
            seen.add(config.name)
    return configs


def mcp_allowed(settings: Any) -> bool:
    """MCP counts as network-capable: disabled entirely in Local-only mode."""
    return not bool(settings.get("privacy.local_only", False))


def qualified_name(server: str, tool: str) -> str:
    return f"{TOOL_PREFIX}{server}:{tool}"


def split_qualified(name: str) -> tuple[str, str] | None:
    """``mcp:<server>:<tool>`` -> ``(server, tool)``."""
    if not isinstance(name, str) or not name.startswith(TOOL_PREFIX):
        return None
    server, sep, tool = name[len(TOOL_PREFIX):].partition(":")
    return (server, tool) if sep and server and tool else None


@dataclass(frozen=True)
class McpTool:
    server: str
    name: str
    description: str = ""
    input_schema: dict[str, Any] = field(default_factory=dict, compare=False, hash=False)

    @property
    def qualified_name(self) -> str:
        return qualified_name(self.server, self.name)

    def schema(self) -> dict[str, Any]:
        """A tool spec for the chat (``name``, ``description``, ``parameters``)."""
        parameters = self.input_schema if isinstance(self.input_schema, dict) and self.input_schema else \
            {"type": "object", "properties": {}}
        return {"name": self.qualified_name, "description": self.description[:1000], "parameters": parameters}


# ---------------------------------------------------------------------------
# processes
# ---------------------------------------------------------------------------


def child_environment(extra: Mapping[str, str] | None = None) -> dict[str, str]:
    """A minimal environment for an MCP server plus its configured variables."""
    keys = _WINDOWS_ENV if sys.platform == "win32" else _POSIX_ENV
    env = {key: os.environ[key] for key in keys if key in os.environ}
    if sys.platform == "darwin":
        parts = [part for part in env.get("PATH", "/usr/bin:/bin:/usr/sbin:/sbin").split(os.pathsep) if part]
        env["PATH"] = os.pathsep.join(parts + [d for d in _MAC_TOOL_DIRS if d not in parts])
    env.update({str(key): str(value) for key, value in (extra or {}).items()})
    return env


def resolve_command(command: str, env: Mapping[str, str]) -> str:
    """The executable for a configured command: an existing path, or a name found on the child's PATH."""
    candidate = Path(command).expanduser()
    if candidate.is_absolute() or os.sep in command or (os.altsep and os.altsep in command):
        if candidate.is_file():
            return str(candidate)
        raise McpError(f"The MCP server command was not found: {command}")
    found = shutil.which(command, path=env.get("PATH"))
    if not found:
        raise McpError(f"The MCP server command '{command}' was not found on PATH. Enter its full path.")
    return found


def _signal_group(pid: int, sig: int) -> None:
    if sys.platform == "win32":
        return
    try:
        os.killpg(pid, sig)  # started with start_new_session: the group id is the child's pid
    except (ProcessLookupError, PermissionError, OSError):
        pass


def terminate_process_tree(process: subprocess.Popen, *, grace: float = 1.0, wait: float = 3.0) -> None:
    """Stop an MCP server like the MCP spec suggests (close stdin, then SIGTERM, then SIGKILL), including the
    processes it started (``npx``/``uvx`` launch the real server as a grandchild)."""
    import psutil

    children: list[Any] = []
    if process.poll() is None:
        try:
            children = psutil.Process(process.pid).children(recursive=True)
        except psutil.Error:
            children = []
    try:
        if process.stdin is not None:
            process.stdin.close()
    except (OSError, ValueError):
        pass
    try:
        process.wait(timeout=grace)
    except subprocess.TimeoutExpired:
        pass
    _signal_group(process.pid, signal.SIGTERM)
    if process.poll() is None:
        try:
            process.terminate()
        except OSError:
            pass
    for child in children:
        try:
            child.terminate()
        except psutil.Error:
            pass
    _gone, alive = psutil.wait_procs(children, timeout=wait) if children else ([], [])
    try:
        process.wait(timeout=wait)
    except subprocess.TimeoutExpired:
        _signal_group(process.pid, getattr(signal, "SIGKILL", signal.SIGTERM))
        try:
            process.kill()
            process.wait(timeout=5)
        except (OSError, subprocess.TimeoutExpired):
            pass
    _signal_group(process.pid, getattr(signal, "SIGKILL", signal.SIGTERM))  # stragglers of the group
    for child in alive:
        try:
            child.kill()
        except psutil.Error:
            pass
    for stream in (process.stdout, process.stderr):
        try:
            if stream is not None:
                stream.close()
        except (OSError, ValueError):
            pass


# ---------------------------------------------------------------------------
# logging and exit hooks
# ---------------------------------------------------------------------------

_LIVE: weakref.WeakSet[McpSession] = weakref.WeakSet()
_hooks_lock = threading.Lock()
_hooks_installed = False


def _install_hooks() -> None:
    """Kill every MCP child at exit; attach ``logs/mcp-client.log`` once."""
    global _hooks_installed
    with _hooks_lock:
        if _hooks_installed:
            return
        _hooks_installed = True
    atexit.register(shutdown_all)
    try:
        from PySide6.QtCore import QCoreApplication

        app = QCoreApplication.instance()
        if app is not None:
            app.aboutToQuit.connect(shutdown_all)
    except Exception:  # noqa: BLE001 - no Qt (CLI, tests): atexit is enough
        pass
    try:
        from noelle import logging_setup

        handler = logging_setup._file_handler("mcp-client.log", logging.DEBUG)
        if handler is not None:
            logging_setup._attach("noelle.mcp-client", handler)
            log.setLevel(logging.DEBUG)  # server stderr is DEBUG: in this file, not in app.log
    except Exception:  # noqa: BLE001 - logging must never block a tool
        pass


def shutdown_all() -> None:
    """Stop every running MCP server (app exit)."""
    for session in list(_LIVE):
        try:
            session.close()
        except Exception:  # noqa: BLE001
            log.debug("closing an MCP server failed", exc_info=True)


# ---------------------------------------------------------------------------
# one server
# ---------------------------------------------------------------------------


class _Pending:
    def __init__(self) -> None:
        self.event = threading.Event()
        self.result: Any = None
        self.error: McpError | None = None

    def resolve(self, result: Any) -> None:
        self.result = result
        self.event.set()

    def fail(self, error: McpError) -> None:
        self.error = error
        self.event.set()


def _rpc_error_text(error: Any) -> str:
    if isinstance(error, Mapping):
        message = str(error.get("message") or "error")
        return f"{message} (code {error.get('code')})" if error.get("code") is not None else message
    return str(error)


class McpSession:
    """One MCP server child process and its JSON-RPC connection (thread-safe; calls block)."""

    def __init__(self, config: McpServerConfig) -> None:
        self.config = config
        self.server_info: dict[str, Any] = {}
        self.protocol_version: str | None = None
        self.stderr_tail: deque[str] = deque(maxlen=20)
        self._process: subprocess.Popen | None = None
        self._start_lock = threading.Lock()
        self._write_lock = threading.Lock()
        self._pending_lock = threading.Lock()
        self._pending: dict[int, _Pending] = {}
        self._ids = itertools.count(1)
        self._ready = False
        self._closed = False
        _install_hooks()
        _LIVE.add(self)

    @property
    def name(self) -> str:
        return self.config.name

    @property
    def alive(self) -> bool:
        process = self._process
        return process is not None and process.poll() is None

    @property
    def closed(self) -> bool:
        return self._closed

    @property
    def pid(self) -> int | None:
        process = self._process
        return process.pid if process is not None else None

    # -- lifecycle ---------------------------------------------------------
    def start(self, timeout: float = START_TIMEOUT_S) -> None:
        with self._start_lock:
            if self._closed:
                raise McpError(f"The MCP server '{self.name}' was stopped.")
            if self._ready and self.alive:
                return
            if self._process is not None:  # it died: start again
                self._discard_process()
            self._spawn()
            try:
                result = self._request("initialize", {
                    "protocolVersion": PROTOCOL_VERSION, "capabilities": {},
                    "clientInfo": {"name": "Noelle", "version": __version__}}, timeout, cancellable=False)
                if not isinstance(result, Mapping) or not isinstance(result.get("protocolVersion"), str):
                    raise McpError(f"The MCP server '{self.name}' sent an invalid initialize response.")
                self.protocol_version = result["protocolVersion"]
                info = result.get("serverInfo")
                self.server_info = dict(info) if isinstance(info, Mapping) else {}
                if self.protocol_version not in KNOWN_PROTOCOL_VERSIONS:
                    log.warning("MCP server %s uses protocol %s; trying anyway", self.name,
                                self.protocol_version[:20])
                self._notify("notifications/initialized")
                self._ready = True
                log.info("MCP server %s ready (protocol %s)", self.name, self.protocol_version)
            except BaseException:
                self._discard_process()
                raise

    def close(self) -> None:
        self._closed = True
        with self._start_lock:
            self._discard_process()
        _LIVE.discard(self)

    def _discard_process(self) -> None:
        self._ready = False
        process, self._process = self._process, None
        if process is not None:
            terminate_process_tree(process)
            log.info("stopped MCP server %s", self.name)
        self._fail_pending(McpError(f"The MCP server '{self.name}' was stopped."))

    def _spawn(self) -> None:
        env = child_environment(dict(self.config.env))
        executable = resolve_command(self.config.command, env)
        kwargs: dict[str, Any] = {"stdin": subprocess.PIPE, "stdout": subprocess.PIPE, "stderr": subprocess.PIPE,
                                  "env": env, "bufsize": 0}
        home = Path.home()
        if home.is_dir():
            kwargs["cwd"] = str(home)
        if sys.platform == "win32":
            kwargs["creationflags"] = (getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000)
                                       | getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0x00000200))
        else:
            kwargs["start_new_session"] = True  # its own process group, so the whole tree can be stopped
        log.info("starting MCP server %s (%s)", self.name, Path(executable).name)  # never the args or env
        try:
            process = subprocess.Popen([executable, *self.config.args], **kwargs)
        except OSError as exc:
            raise McpError(f"Could not start the MCP server '{self.name}': {exc.strerror or exc}") from exc
        self._process = process
        threading.Thread(target=self._read_stdout, args=(process,), name=f"mcp-{self.name}-out",
                         daemon=True).start()
        threading.Thread(target=self._read_stderr, args=(process,), name=f"mcp-{self.name}-err",
                         daemon=True).start()

    # -- requests ------------------------------------------------------------
    def list_tools(self, timeout: float = LIST_TIMEOUT_S) -> list[McpTool]:
        self.start()
        tools: list[McpTool] = []
        cursor: str | None = None
        for _page in range(50):
            result = self._request("tools/list", {"cursor": cursor} if cursor else {}, timeout)
            if not isinstance(result, Mapping):
                raise McpError(f"The MCP server '{self.name}' sent an invalid tools/list response.")
            for item in result.get("tools") or []:
                if isinstance(item, Mapping) and isinstance(item.get("name"), str) and item["name"].strip():
                    schema = item.get("inputSchema")
                    tools.append(McpTool(self.name, item["name"], str(item.get("description") or ""),
                                         dict(schema) if isinstance(schema, Mapping) else {}))
            cursor = result.get("nextCursor") if isinstance(result.get("nextCursor"), str) else None
            if not cursor:
                break
        return tools

    def call_tool(self, tool: str, arguments: Mapping[str, Any] | None, *, timeout: float = CALL_TIMEOUT_S,
                  cancel_event: threading.Event | None = None) -> dict[str, Any]:
        self.start()
        result = self._request("tools/call", {"name": tool, "arguments": dict(arguments or {})}, timeout,
                               cancel_event=cancel_event)
        if not isinstance(result, Mapping):
            raise McpError(f"The MCP server '{self.name}' sent an invalid tools/call response.")
        return dict(result)

    def _request(self, method: str, params: dict[str, Any], timeout: float, *,
                 cancel_event: threading.Event | None = None, cancellable: bool = True) -> Any:
        request_id = next(self._ids)
        pending = _Pending()
        with self._pending_lock:
            self._pending[request_id] = pending
        try:
            self._send({"jsonrpc": "2.0", "id": request_id, "method": method, "params": params})
            deadline = time.monotonic() + max(float(timeout), 0.1)
            while not pending.event.wait(_POLL_S):
                if cancel_event is not None and cancel_event.is_set():
                    if cancellable:
                        self._cancel_request(request_id, "Cancelled by the user.")
                    raise McpCancelled("The tool call was cancelled.")
                if time.monotonic() >= deadline:
                    if cancellable:
                        self._cancel_request(request_id, "Timed out.")
                    raise McpTimeout(f"The MCP server '{self.name}' did not answer {method} within {timeout:.0f} s.")
            if pending.error is not None:
                raise pending.error
            return pending.result
        finally:
            with self._pending_lock:
                self._pending.pop(request_id, None)

    def _cancel_request(self, request_id: int, reason: str) -> None:
        try:
            self._notify("notifications/cancelled", {"requestId": request_id, "reason": reason})
        except McpError:
            pass

    def _notify(self, method: str, params: dict[str, Any] | None = None) -> None:
        message: dict[str, Any] = {"jsonrpc": "2.0", "method": method}
        if params is not None:
            message["params"] = params
        self._send(message)

    def _send(self, message: dict[str, Any]) -> None:
        process = self._process
        if process is None or process.stdin is None:
            raise McpError(f"The MCP server '{self.name}' is not running.")
        data = (json.dumps(message, ensure_ascii=False, separators=(",", ":")) + "\n").encode("utf-8")
        with self._write_lock:
            try:
                process.stdin.write(data)
                process.stdin.flush()
            except (OSError, ValueError) as exc:
                raise McpError(f"The MCP server '{self.name}' stopped accepting input.") from exc

    # -- reader threads ----------------------------------------------------------
    def _read_stdout(self, process: subprocess.Popen) -> None:
        stream = process.stdout
        try:
            while stream is not None:
                line = stream.readline(MAX_LINE_BYTES + 1)
                if not line:
                    break
                if len(line) > MAX_LINE_BYTES and not line.endswith(b"\n"):
                    log.warning("MCP server %s sent a message over %d MB; dropped", self.name, MAX_LINE_BYTES >> 20)
                    while line and not line.endswith(b"\n"):
                        line = stream.readline(MAX_LINE_BYTES)
                    continue
                text = line.strip()
                if not text:
                    continue
                try:
                    message = json.loads(text)
                except ValueError:
                    log.debug("MCP server %s wrote a non-JSON line on stdout", self.name)
                    continue
                for item in message if isinstance(message, list) else [message]:
                    self._dispatch(item)
        except (OSError, ValueError):
            pass
        finally:
            if self._process is process or self._process is None:
                code = process.poll()
                detail = f" (exit code {code})" if code is not None else ""
                tail = f": {self.stderr_tail[-1]}" if self.stderr_tail else ""
                self._fail_pending(McpError(f"The MCP server '{self.name}' closed the connection{detail}{tail}"))

    def _read_stderr(self, process: subprocess.Popen) -> None:
        stream = process.stderr
        try:
            while stream is not None:
                line = stream.readline(64 * 1024)
                if not line:
                    break
                text = line.decode("utf-8", "replace").rstrip()
                if text:
                    clipped = text[:MAX_STDERR_LINE]
                    self.stderr_tail.append(clipped)
                    log.debug("[%s] %s", self.name, clipped)
        except (OSError, ValueError):
            pass

    def _dispatch(self, message: Any) -> None:
        if not isinstance(message, Mapping):
            return
        if "method" in message:
            method = message.get("method")
            if message.get("id") is not None:  # a request from the server
                if method == "ping":
                    reply: dict[str, Any] = {"jsonrpc": "2.0", "id": message["id"], "result": {}}
                else:
                    reply = {"jsonrpc": "2.0", "id": message["id"],
                             "error": {"code": -32601, "message": "Method not supported by this client."}}
                try:
                    self._send(reply)
                except McpError:
                    pass
            return  # notifications (log messages, list_changed) are not needed
        message_id = message.get("id")
        if isinstance(message_id, str) and message_id.isdigit():
            message_id = int(message_id)
        with self._pending_lock:
            pending = self._pending.get(message_id) if isinstance(message_id, int) else None
        if pending is None:
            return
        if "error" in message:
            pending.fail(McpError(f"The MCP server '{self.name}' reported an error: "
                                  f"{_rpc_error_text(message.get('error'))}"))
        else:
            pending.resolve(message.get("result"))

    def _fail_pending(self, error: McpError) -> None:
        with self._pending_lock:
            pending = list(self._pending.values())
        for item in pending:
            if not item.event.is_set():
                item.fail(error)


# ---------------------------------------------------------------------------
# results
# ---------------------------------------------------------------------------


def tool_result(name: str, result: Mapping[str, Any]) -> dict[str, Any]:
    """A ``tools/call`` result as a chat tool result: ``{name, ok, summary, data, error}``."""
    texts: list[str] = []
    for part in result.get("content") or []:
        if not isinstance(part, Mapping):
            continue
        kind = part.get("type")
        if kind == "text":
            texts.append(str(part.get("text") or ""))
        elif kind == "resource":
            resource = part.get("resource") if isinstance(part.get("resource"), Mapping) else {}
            texts.append(str(resource.get("text") or f"[resource {resource.get('uri', '')}]"))
        elif kind == "resource_link":
            texts.append(f"[resource {part.get('uri', '')}]")
        elif kind in ("image", "audio"):
            texts.append(f"[{kind} {part.get('mimeType', '')}]".replace(" ]", "]"))
    structured = result.get("structuredContent")
    summary = "\n".join(text for text in texts if text).strip()
    if not summary and structured is not None:
        summary = json.dumps(structured, ensure_ascii=False)
    if len(summary) > MAX_RESULT_CHARS:
        summary = summary[:MAX_RESULT_CHARS] + "…"
    ok = not bool(result.get("isError"))
    data = structured if structured is not None else {"content": result.get("content") or []}
    if ok:
        return {"name": name, "ok": True, "summary": summary or "(no output)", "data": data, "error": None}
    return {"name": name, "ok": False, "summary": "", "data": data, "error": summary or "The tool reported an error."}


# ---------------------------------------------------------------------------
# all servers
# ---------------------------------------------------------------------------


class McpManager:
    """The configured MCP servers: started on first use, restarted when their settings change."""

    def __init__(self, settings: Any = None) -> None:
        self._settings = settings
        self._sessions: dict[str, McpSession] = {}
        self._lock = threading.Lock()

    def settings(self) -> Any:
        if self._settings is not None:
            return self._settings
        from noelle.config import get_settings

        return get_settings()

    def use_settings(self, settings: Any) -> None:
        self._settings = settings

    def enabled(self) -> bool:
        return mcp_allowed(self.settings())

    def configs(self) -> list[McpServerConfig]:
        """Enabled servers; none in Local-only mode."""
        if not self.enabled():
            return []
        return [config for config in load_configs(self.settings()) if config.enabled]

    def _session(self, config: McpServerConfig) -> McpSession:
        stale: McpSession | None = None
        with self._lock:
            session = self._sessions.get(config.name)
            if session is not None and (session.config != config or session.closed):
                stale, session = session, None
            if session is None:
                session = McpSession(config)
                self._sessions[config.name] = session
        if stale is not None:
            stale.close()
        return session

    def _prune(self, configs: list[McpServerConfig]) -> None:
        names = {config.name for config in configs}
        with self._lock:
            removed = [self._sessions.pop(name) for name in list(self._sessions) if name not in names]
        for session in removed:
            session.close()

    def list_tools(self, *, timeout: float | None = None) -> tuple[list[McpTool], dict[str, str]]:
        """The enabled tools of every enabled server, and the error per server that could not be reached."""
        if not self.enabled():
            self.shutdown()
            return [], {}
        configs = self.configs()
        self._prune(configs)
        tools: list[McpTool] = []
        errors: dict[str, str] = {}
        for config in configs:
            try:
                found = self._session(config).list_tools(timeout or LIST_TIMEOUT_S)
            except McpError as exc:
                errors[config.name] = str(exc)
                log.warning("MCP server %s: %s", config.name, type(exc).__name__)
                continue
            tools.extend(tool for tool in found if config.allows(tool.name))
        return tools, errors

    def call_tool(self, name: str, arguments: Mapping[str, Any] | None, *, timeout: float | None = None,
                  cancel_event: threading.Event | None = None) -> dict[str, Any]:
        """Run ``mcp:<server>:<tool>``; a server that times out is stopped (and restarted on the next call)."""
        settings = self.settings()
        if not mcp_allowed(settings):
            self.shutdown()
            raise McpDisabled("MCP tools are disabled in Local-only mode.")
        parsed = split_qualified(name)
        if parsed is None:
            raise McpError(f"'{name}' is not an MCP tool.")
        server, tool = parsed
        config = next((c for c in self.configs() if c.name == server), None)
        if config is None:
            raise McpError(f"The MCP server '{server}' is not configured or is turned off.")
        if not config.allows(tool):
            raise McpError(f"The tool '{tool}' is turned off for the MCP server '{server}'.")
        limit = timeout if timeout is not None else float(settings.get("mcp.call_timeout_s", CALL_TIMEOUT_S))
        session = self._session(config)
        started = time.perf_counter()
        try:
            raw = session.call_tool(tool, arguments, timeout=limit, cancel_event=cancel_event)
        except McpTimeout:
            log.warning("MCP tool %s timed out after %.0f s; stopping the server", name, limit)
            self.close_server(server)
            raise
        result = tool_result(name, raw)
        log.info("MCP tool %s finished in %.0f ms (ok=%s)", name, (time.perf_counter() - started) * 1000.0,
                 result["ok"])
        return result

    def close_server(self, name: str) -> None:
        with self._lock:
            session = self._sessions.pop(name, None)
        if session is not None:
            session.close()

    def shutdown(self) -> None:
        with self._lock:
            sessions = list(self._sessions.values())
            self._sessions.clear()
        for session in sessions:
            session.close()


def probe_server(config: McpServerConfig, settings: Any = None, *, timeout: float = LIST_TIMEOUT_S) -> list[McpTool]:
    """Start a server once, list its tools and stop it (the MCP servers dialog's "Test")."""
    if settings is None:
        from noelle.config import get_settings

        settings = get_settings()
    if not mcp_allowed(settings):
        raise McpDisabled("MCP servers are disabled in Local-only mode.")
    session = McpSession(config)
    try:
        return session.list_tools(timeout)
    finally:
        session.close()


_manager: McpManager | None = None
_manager_lock = threading.Lock()


def manager(settings: Any = None) -> McpManager:
    """The app-wide manager (one process per configured server, shared by every chat)."""
    global _manager
    with _manager_lock:
        if _manager is None:
            _manager = McpManager(settings)
        elif settings is not None:
            _manager.use_settings(settings)
        return _manager
