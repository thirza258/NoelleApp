"""Retries, circuit breakers, rejected-key memory and cancellation for provider adapters.

* :class:`RetryPolicy` - bounded exponential backoff with jitter and a total time budget.
  Only transient failures are retried (429, 529/overloaded, 500/502/503/504, timeouts and
  network errors); authentication, quota, bad-request and unknown-model errors never are.
  A ``Retry-After`` hint is honoured, but when the server asks to wait longer than the
  remaining budget the call fails at once (the error carries the hint).
* :class:`ProviderHealth` - a thread-safe, in-memory circuit breaker per provider plus a
  memory of API keys the provider rejected (stored as a hash, never the key itself).
* :class:`CallHandle` - one logical call; ``cancel()`` (any thread) wakes a backoff wait
  and interrupts a blocked read by shutting down the socket (or closing the response).
* :class:`Resilience` - the per-adapter runner tying them together: :meth:`Resilience.call`
  for one request, :meth:`Resilience.stream` for a stream (retried only until the first
  piece of content was yielded) and :meth:`Resilience.probe` for connection tests.

Nothing here logs prompts, responses or keys: a retry is logged with the provider,
attempt number, delay and error code only.
"""

from __future__ import annotations

import _socket
import contextlib
import hashlib
import logging
import math
import random
import socket
import sys
import threading
import time
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Callable, Iterator, Mapping, TypeVar

from noelle.providers.provider import ProviderError

log = logging.getLogger("noelle.providers.resilience")

T = TypeVar("T")

#: Codes worth another attempt (CLOUD_ERROR only for a 5xx status or none at all).
RETRYABLE_CODES = frozenset({"RATE_LIMITED", "OVERLOADED", "CLOUD_ERROR", "TIMEOUT", "NETWORK_ERROR"})
RETRYABLE_STATUS = frozenset({429, 500, 502, 503, 504, 529})
#: HTTP statuses after which the key is remembered as rejected.
KEY_REJECTED_STATUS = frozenset({401, 403})
#: Raised before (or instead of) a server answer: they never change the breaker state.
NEUTRAL_CODES = frozenset({"CANCELLED", "CIRCUIT_OPEN", "MISSING_API_KEY", "LOCAL_ONLY", "CONSENT_DENIED",
                           "UNSUPPORTED_TASK", "MODEL_REQUIRED", "OLLAMA_URL_NOT_ALLOWED", "OLLAMA_NOT_RUNNING"})

DEFAULT_MAX_ATTEMPTS = 3
DEFAULT_BASE_DELAY_S = 1.0
DEFAULT_FACTOR = 2.0
DEFAULT_MAX_DELAY_S = 20.0
DEFAULT_BUDGET_S = 60.0
DEFAULT_FAILURE_THRESHOLD = 5
DEFAULT_COOLDOWN_S = 60.0


def is_retryable(error: BaseException) -> bool:
    """A transient provider failure (see :data:`RETRYABLE_CODES`)."""
    code = getattr(error, "code", None)
    if code not in RETRYABLE_CODES:
        return False
    if code == "CLOUD_ERROR":
        status = getattr(error, "http_status", None)
        return status is None or status in RETRYABLE_STATUS
    return True


def cancelled_error(provider_id: str | None = None, model: str | None = None) -> ProviderError:
    return ProviderError("CANCELLED", "Generation stopped.", category="runtime", recoverable=True,
                         provider_id=provider_id, model_id=model)


def _setting(key: str, default: float) -> float:
    try:
        from noelle.config.settings import get_settings

        value = float(get_settings().get(key, default))
    except Exception:  # noqa: BLE001 - unreadable settings fall back to the built-in default
        return default
    return value if math.isfinite(value) else default


# --------------------------------------------------------------------------- policy
@dataclass(frozen=True)
class RetryPolicy:
    """Exponential backoff with jitter inside a total time budget.

    The delay before retry ``n`` (1-based) is ``min(max_delay_s, base_delay_s * factor**(n-1))``
    reduced by up to ``jitter`` (a fraction) at random. ``budget_s`` bounds the whole call
    from the start of the first attempt: no attempt starts and no wait ends after it.
    """

    max_attempts: int = DEFAULT_MAX_ATTEMPTS
    base_delay_s: float = DEFAULT_BASE_DELAY_S
    factor: float = DEFAULT_FACTOR
    max_delay_s: float = DEFAULT_MAX_DELAY_S
    budget_s: float = DEFAULT_BUDGET_S
    jitter: float = 0.5
    retryable: Callable[[BaseException], bool] = field(default=is_retryable, compare=False)

    @classmethod
    def disabled(cls) -> RetryPolicy:
        """One attempt only (connection tests, callers that retry themselves)."""
        return cls(max_attempts=1)

    @classmethod
    def from_settings(cls, **overrides: Any) -> RetryPolicy:
        """Defaults overridable with ``providers.retry.*`` settings (see the module docstring)."""
        values: dict[str, Any] = {
            "max_attempts": max(int(_setting("providers.retry.max_attempts", DEFAULT_MAX_ATTEMPTS)), 1),
            "base_delay_s": max(_setting("providers.retry.base_delay_s", DEFAULT_BASE_DELAY_S), 0.0),
            "max_delay_s": max(_setting("providers.retry.max_delay_s", DEFAULT_MAX_DELAY_S), 0.0),
            "budget_s": max(_setting("providers.retry.budget_s", DEFAULT_BUDGET_S), 0.0),
        }
        values.update(overrides)
        return cls(**values)

    def backoff(self, retry: int, rng: Callable[[], float] = random.random) -> float:
        raw = min(self.max_delay_s, self.base_delay_s * self.factor ** max(retry - 1, 0))
        spread = min(max(self.jitter, 0.0), 1.0)
        return max(raw * (1.0 - spread * rng()), 0.0)

    def next_delay(self, error: BaseException, *, attempt: int, elapsed: float,
                   rng: Callable[[], float] = random.random) -> float | None:
        """Seconds to wait before attempt ``attempt + 1``; ``None`` means give up and raise."""
        if attempt >= self.max_attempts or not self.retryable(error):
            return None
        remaining = self.budget_s - elapsed
        hint = getattr(error, "retry_after", None)
        if isinstance(hint, (int, float)) and not isinstance(hint, bool) and hint > 0:
            # The server said when to come back; when that is past the budget, fail now
            # (the error message already names the Retry-After value).
            delay = float(hint)
        else:
            delay = self.backoff(attempt, rng)
        if delay >= remaining:
            return None
        return delay


# --------------------------------------------------------------------------- health
def key_fingerprint(provider_id: str, key: str) -> str:
    """Stable, non-reversible id for a key (the key itself is never stored)."""
    return hashlib.sha256(f"{provider_id}\0{key.strip()}".encode("utf-8")).hexdigest()[:32]


class ProviderHealth:
    """Circuit breaker and rejected-key memory for one provider (thread-safe, in memory).

    The breaker counts logical calls (after their retries), not attempts: after
    ``failure_threshold`` consecutive calls that ended in a retryable failure it opens for
    ``cooldown_s``; calls then fail fast with ``CIRCUIT_OPEN``. After the cool-down one
    probe call is let through (half-open): success closes the circuit, a retryable failure
    re-opens it. Authentication, quota and request errors neither count nor reset the
    streak (the server answered); in the half-open state they close the circuit.
    ``failure_threshold <= 0`` disables the breaker.
    """

    CLOSED = "closed"
    OPEN = "open"
    HALF_OPEN = "half_open"

    def __init__(self, provider_id: str, name: str | None = None, *,
                 failure_threshold: int = DEFAULT_FAILURE_THRESHOLD, cooldown_s: float = DEFAULT_COOLDOWN_S,
                 clock: Callable[[], float] = time.monotonic, wall_clock: Callable[[], float] = time.time) -> None:
        self.provider_id = provider_id
        self.name = name or provider_id
        self.failure_threshold = int(failure_threshold)
        self.cooldown_s = float(cooldown_s)
        self._clock = clock
        self._wall = wall_clock
        self._lock = threading.Lock()
        self._state = self.CLOSED
        self._failures = 0
        self._opened_mono: float | None = None
        self._opened_wall: float | None = None
        self._last_error: str | None = None
        self._probe = False
        self._rejected: dict[str, int] = {}

    # ------------------------------------------------------------ breaker
    @property
    def enabled(self) -> bool:
        return self.failure_threshold > 0

    def _refresh(self) -> None:
        if self._state == self.OPEN and self._opened_mono is not None \
                and self._clock() - self._opened_mono >= self.cooldown_s:
            self._state = self.HALF_OPEN
            self._probe = False

    @property
    def state(self) -> str:
        with self._lock:
            self._refresh()
            return self._state

    def before_call(self) -> bool:
        """Admit a call; raises ``CIRCUIT_OPEN`` when it must fail fast. True = this call is the probe."""
        if not self.enabled:
            return False
        with self._lock:
            self._refresh()
            if self._state == self.CLOSED:
                return False
            if self._state == self.HALF_OPEN and not self._probe:
                self._probe = True
                return True
            error = self._open_error()
        raise error

    def allows(self) -> bool:
        """True when a further attempt of an admitted call may go out (the circuit did not open meanwhile)."""
        with self._lock:
            return not self.enabled or self._state != self.OPEN

    def _open_error(self) -> ProviderError:
        from noelle.providers.cloud_common import CloudProviderError

        remaining = 0.0
        if self._opened_mono is not None:
            remaining = max(self.cooldown_s - (self._clock() - self._opened_mono), 0.0)
        if self._state == self.HALF_OPEN:
            message = (f"{self.name} failed repeatedly; Noelle is checking whether it works again. "
                       "Try again in a moment.")
        else:
            until = datetime.fromtimestamp((self._opened_wall or self._wall()) + self.cooldown_s)
            message = (f"{self.name} failed {self._failures} requests in a row, so Noelle paused requests to it "
                       f"until {until:%H:%M:%S} (about {math.ceil(remaining)} s). Try again then, or use another "
                       "provider or a local model.")
        return CloudProviderError("CIRCUIT_OPEN", message, category="cloud", recoverable=True,
                                  suggested_actions=("retry_later", "use_other_provider", "use_local_model"),
                                  provider_id=self.provider_id, retry_after=round(remaining, 1) or None)

    def record(self, error: BaseException | None, *, probe: bool = False) -> None:
        """Account the outcome of one admitted call (``None`` = success)."""
        if not self.enabled:
            return
        with self._lock:
            if error is None:
                self._close()
            elif is_retryable(error):
                self._failures += 1
                self._last_error = str(getattr(error, "code", "") or type(error).__name__)
                if self._state == self.HALF_OPEN or self._failures >= self.failure_threshold:
                    self._open()
            elif isinstance(error, ProviderError) and error.code not in NEUTRAL_CODES:
                self._last_error = error.code
                if probe:
                    self._close()  # the provider answered: it is reachable again
            if probe and self._state == self.HALF_OPEN:
                self._probe = False  # cancelled or local failure: let the next call probe

    def _open(self) -> None:
        was_open = self._state == self.OPEN
        self._state = self.OPEN
        self._opened_mono = self._clock()
        self._opened_wall = self._wall()
        self._probe = False
        if not was_open:
            log.warning("%s circuit opened after %d consecutive failures (last: %s); pausing for %.0f s",
                        self.provider_id, self._failures, self._last_error, self.cooldown_s)

    def _close(self) -> None:
        if self._state != self.CLOSED:
            log.info("%s circuit closed", self.provider_id)
        self._state = self.CLOSED
        self._failures = 0
        self._opened_mono = None
        self._opened_wall = None
        self._probe = False

    def reset(self) -> None:
        with self._lock:
            self._close()

    # ------------------------------------------------------------ keys
    def reject_key(self, key: str, status: int) -> None:
        if key and key.strip():
            with self._lock:
                self._rejected[key_fingerprint(self.provider_id, key)] = int(status)
            log.warning("%s rejected the configured API key (HTTP %s); further calls fail fast until the key "
                        "changes or Test connection succeeds", self.provider_id, status)

    def rejected_status(self, key: str | None) -> int | None:
        if not key or not key.strip():
            return None
        with self._lock:
            return self._rejected.get(key_fingerprint(self.provider_id, key))

    def forget_rejected_keys(self) -> None:
        with self._lock:
            self._rejected.clear()

    def rejected_key_error(self, status: int) -> ProviderError:
        return ProviderError("UNAUTHORIZED", f"{self.name} rejected this API key (HTTP {status}). Update the key, "
                             "or run Test connection in Settings › AI Providers.", category="auth",
                             recoverable=False, suggested_actions=("configure_api_key", "test_connection"),
                             provider_id=self.provider_id)

    # ------------------------------------------------------------ diagnostics
    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            self._refresh()
            opened = (datetime.fromtimestamp(self._opened_wall).isoformat(timespec="seconds")
                      if self._opened_wall is not None else None)
            reopens = None
            if self._state == self.OPEN and self._opened_mono is not None:
                reopens = round(max(self.cooldown_s - (self._clock() - self._opened_mono), 0.0), 1)
            return {"provider_id": self.provider_id, "enabled": self.enabled, "state": self._state,
                    "consecutive_failures": self._failures, "opened_at": opened, "reopens_in_s": reopens,
                    "last_error_code": self._last_error, "key_rejected": bool(self._rejected)}


_shared: dict[str, ProviderHealth] = {}
_shared_lock = threading.Lock()


def shared_health(provider_id: str, name: str | None = None) -> ProviderHealth:
    """The process-wide health record of ``provider_id`` (thresholds from ``providers.circuit.*``)."""
    with _shared_lock:
        health = _shared.get(provider_id)
        if health is None:
            health = ProviderHealth(
                provider_id, name,
                failure_threshold=int(_setting("providers.circuit.failure_threshold", DEFAULT_FAILURE_THRESHOLD)),
                cooldown_s=max(_setting("providers.circuit.cooldown_s", DEFAULT_COOLDOWN_S), 0.0))
            _shared[provider_id] = health
        elif name and health.name == provider_id:
            health.name = name
        return health


def health_report() -> dict[str, dict[str, Any]]:
    """Snapshots of every shared provider health record (for diagnostics)."""
    with _shared_lock:
        records = list(_shared.values())
    return {record.provider_id: record.snapshot() for record in records}


def reset_shared_health(provider_id: str | None = None) -> None:
    """Forget breaker state and rejected keys (all providers, or one).

    Records are reset in place, so adapters that already hold one (the registry
    singletons) stay attached to the shared record.
    """
    with _shared_lock:
        records = [record for pid, record in _shared.items() if provider_id is None or pid == provider_id]
    for record in records:
        record.reset()
        record.forget_rejected_keys()
        with record._lock:
            record._last_error = None


# --------------------------------------------------------------------------- calls
def _interrupt_stream(stream: Any) -> bool:
    """Shut the socket down so a read blocked in another thread returns at once."""
    getter = getattr(stream, "get_extra_info", None)
    if not callable(getter):
        return False
    try:
        sock = getter("socket")
    except Exception:  # noqa: BLE001
        return False
    if not isinstance(sock, socket.socket):
        return False
    try:
        # The base-class call also works for TLS sockets without tearing down the SSL object
        # under the reading thread.
        socket.socket.shutdown(sock, socket.SHUT_RDWR)
    except OSError:
        pass
    if sys.platform == "win32":
        # Winsock does not wake a select()/recv() blocked in another thread on shutdown; closing the
        # handle does. Close at the C level only, so an SSL wrapper is left for its own thread to unwind.
        try:
            _socket.socket.close(sock)
        except OSError:
            pass
    return True


class CallHandle:
    """One logical call (all of its attempts). :meth:`cancel` may be called from any thread."""

    def __init__(self) -> None:
        self._event = threading.Event()
        self._lock = threading.Lock()
        self._responses: list[Any] = []
        self._streams: list[Any] = []

    @property
    def cancelled(self) -> bool:
        return self._event.is_set()

    def wait(self, seconds: float) -> bool:
        """Sleep up to ``seconds``; True when the call was cancelled meanwhile."""
        return self._event.wait(max(seconds, 0.0))

    def extensions(self) -> dict[str, Any]:
        """``httpx`` request extensions that let :meth:`cancel` reach the connection's socket."""
        return {"trace": self._trace}

    def _trace(self, event: str, info: Mapping[str, Any]) -> None:
        if event.endswith((".connect_tcp.complete", ".start_tls.complete", ".connect_unix_socket.complete")):
            stream = info.get("return_value") if isinstance(info, Mapping) else None
            if stream is not None:
                with self._lock:
                    self._streams.append(stream)
                if self.cancelled:
                    _interrupt_stream(stream)

    def attach(self, response: Any) -> None:
        """Remember the open response of the current attempt (closed/interrupted on cancel)."""
        with self._lock:
            self._responses.append(response)
        if self.cancelled:
            self._interrupt(response)

    def end_attempt(self) -> None:
        with self._lock:
            self._responses.clear()
            self._streams.clear()

    def lines(self, response: Any) -> Iterator[str]:
        """``response.iter_lines()`` that stops as soon as the call is cancelled."""
        self.attach(response)
        for line in response.iter_lines():
            if self.cancelled:
                return
            yield line

    @staticmethod
    def _interrupt(response: Any) -> None:
        extensions = getattr(response, "extensions", None) or {}
        if _interrupt_stream(extensions.get("network_stream")):
            return
        try:
            response.close()  # in-memory or custom transports: closing ends the body iterator
        except Exception:  # noqa: BLE001 - cancellation is best effort
            log.debug("closing a cancelled response failed", exc_info=True)

    def cancel(self) -> None:
        self._event.set()
        with self._lock:
            responses = list(self._responses)
            streams = list(self._streams)
        for stream in streams:
            _interrupt_stream(stream)
        for response in responses:
            self._interrupt(response)


_UNSET = object()


class Resilience:
    """Retry, breaker and cancellation runner owned by one adapter instance."""

    def __init__(self, provider_id: str, name: str, *, policy: RetryPolicy | None = None,
                 health: ProviderHealth | None = None, clock: Callable[[], float] = time.monotonic,
                 rng: Callable[[], float] = random.random) -> None:
        self.provider_id = provider_id
        self.name = name
        self.policy = policy if policy is not None else RetryPolicy.from_settings()
        self.health = health if health is not None else ProviderHealth(provider_id, name)
        self._clock = clock
        self._rng = rng
        self._lock = threading.Lock()
        self._active: set[CallHandle] = set()

    # ------------------------------------------------------------ handles
    @contextlib.contextmanager
    def _track(self) -> Iterator[CallHandle]:
        handle = CallHandle()
        with self._lock:
            self._active.add(handle)
        try:
            yield handle
        finally:
            with self._lock:
                self._active.discard(handle)

    def cancel(self) -> None:
        """Cancel every call of this adapter that is in flight (waits and blocked reads end promptly)."""
        with self._lock:
            handles = list(self._active)
        for handle in handles:
            handle.cancel()

    @property
    def active_calls(self) -> int:
        with self._lock:
            return len(self._active)

    # ------------------------------------------------------------ helpers
    def _admit(self, key: str | None) -> bool:
        status = self.health.rejected_status(key)
        if status is not None:
            raise self.health.rejected_key_error(status)
        return self.health.before_call()

    def _settle(self, outcome: Any, key: str | None, probe: bool) -> None:
        if outcome is None:
            self.health.record(None, probe=probe)
            return
        if isinstance(outcome, ProviderError):
            status = getattr(outcome, "http_status", None)
            if key and status in KEY_REJECTED_STATUS:
                self.health.reject_key(key, status)
            self.health.record(outcome, probe=probe)
            return
        # Programming errors, GeneratorExit or an unset outcome: no verdict about the provider.
        self.health.record(cancelled_error(), probe=probe)

    def _failure(self, exc: BaseException, handle: CallHandle) -> ProviderError:
        if handle.cancelled:
            return exc if isinstance(exc, ProviderError) and exc.code == "CANCELLED" \
                else cancelled_error(self.provider_id)
        if isinstance(exc, ProviderError):
            return exc
        raise exc  # an adapter bug: surface it unchanged, never retry it

    def _delay(self, error: ProviderError, attempt: int, start: float) -> float | None:
        if error.code == "CANCELLED" or not self.health.allows():
            return None
        delay = self.policy.next_delay(error, attempt=attempt, elapsed=self._clock() - start, rng=self._rng)
        if delay is not None:
            log.info("%s: retrying after %s (attempt %d of %d) in %.1f s", self.provider_id, error.code,
                     attempt + 1, self.policy.max_attempts, delay)
        return delay

    # ------------------------------------------------------------ runners
    def call(self, attempt_fn: Callable[[CallHandle], T], *, key: str | None = None) -> T:
        """Run ``attempt_fn(handle)`` with retries; ``attempt_fn`` raises ``ProviderError`` on failure."""
        with self._track() as handle:
            probe = self._admit(key)
            outcome: Any = _UNSET
            try:
                start = self._clock()
                attempt = 0
                while True:
                    attempt += 1
                    if handle.cancelled:
                        raise cancelled_error(self.provider_id)
                    try:
                        result = attempt_fn(handle)
                    except Exception as exc:  # noqa: BLE001 - classified below
                        error = self._failure(exc, handle)
                        delay = self._delay(error, attempt, start)
                        if delay is None:
                            if error is exc:
                                raise
                            raise error from exc
                        if handle.wait(delay):
                            raise cancelled_error(self.provider_id) from error
                        continue
                    finally:
                        handle.end_attempt()
                    outcome = None
                    return result
            except BaseException as exc:
                outcome = exc
                raise
            finally:
                self._settle(outcome, key, probe)

    def stream(self, open_fn: Callable[[CallHandle], Iterator[T]], *, key: str | None = None) -> Iterator[T]:
        """Yield from ``open_fn(handle)``; retried only while nothing has been yielded yet."""
        with self._track() as handle:
            probe = self._admit(key)
            outcome: Any = _UNSET
            try:
                start = self._clock()
                attempt = 0
                while True:
                    attempt += 1
                    if handle.cancelled:
                        raise cancelled_error(self.provider_id)
                    produced = False
                    try:
                        for piece in open_fn(handle):
                            produced = True
                            yield piece
                    except GeneratorExit:
                        raise
                    except Exception as exc:  # noqa: BLE001 - classified below
                        error = self._failure(exc, handle)
                        # After the first piece a retry would duplicate output and cost: surface it.
                        delay = None if produced else self._delay(error, attempt, start)
                        if delay is None:
                            if error is exc:
                                raise
                            raise error from exc
                        if handle.wait(delay):
                            raise cancelled_error(self.provider_id) from error
                        continue
                    finally:
                        handle.end_attempt()
                    if handle.cancelled:
                        raise cancelled_error(self.provider_id)
                    outcome = None
                    return
            except GeneratorExit:
                raise
            except BaseException as exc:
                outcome = exc
                raise
            finally:
                self._settle(outcome, key, probe)

    def probe(self, fn: Callable[[CallHandle], T], *, key: str | None = None) -> T:
        """A connection test: one attempt, no breaker gate, no rejected-key gate.

        Success forgets a rejected key; a 401/403 remembers it.
        """
        with self._track() as handle:
            try:
                result = fn(handle)
            except ProviderError as exc:
                status = getattr(exc, "http_status", None)
                if key and status in KEY_REJECTED_STATUS:
                    self.health.reject_key(key, status)
                raise
            finally:
                handle.end_attempt()
            if key:
                self.health.forget_rejected_keys()
            return result

    def snapshot(self) -> dict[str, Any]:
        data = self.health.snapshot()
        data["active_calls"] = self.active_calls
        return data
