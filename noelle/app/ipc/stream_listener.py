"""Dedicated QThread that owns the DEALER socket.

ZeroMQ sockets are not thread-safe, and ``QSocketNotifier`` on ``ZMQ_FD`` is
edge-triggered (easy to lose messages), so this thread polls the socket itself:
outgoing frames are queued from the GUI thread and sent here, incoming events
are decoded here and delivered to the GUI thread as queued Qt signals.

Backpressure: everything that arrived in one poll cycle (up to :data:`MAX_BATCH`
frames) is delivered as ONE queued signal, so a fast token stream costs one GUI
event per cycle instead of one per token; the client then merges adjacent tokens.
Undecodable frames are counted (``invalid_frames``) and dropped.
"""

from __future__ import annotations

import queue

import zmq
from PySide6.QtCore import QThread, Signal

from noelle.runtime.protocol import ProtocolError, decode

MAX_BATCH = 512


class StreamListener(QThread):
    messages_received = Signal(list)
    connection_error = Signal(str)

    def __init__(self, endpoint: str, parent: object | None = None) -> None:
        super().__init__(parent)
        self._endpoint = endpoint
        self._outgoing: queue.Queue[bytes] = queue.Queue()
        self._running = True
        self.invalid_frames = 0

    def send(self, frame: bytes) -> None:
        if not self._running:
            return  # the socket is gone (or stopping); callers fail their pending requests instead of queueing forever
        self._outgoing.put(frame)

    def stop(self, timeout_ms: int = 2000) -> None:
        self._running = False
        self.wait(timeout_ms)

    def run(self) -> None:
        ctx = zmq.Context.instance()
        sock = ctx.socket(zmq.DEALER)
        sock.setsockopt(zmq.LINGER, 0)
        sock.setsockopt(zmq.RCVHWM, 0)
        sock.setsockopt(zmq.SNDHWM, 0)
        try:
            sock.connect(self._endpoint)
        except zmq.ZMQError as exc:
            self._running = False
            self.connection_error.emit(str(exc))
            sock.close(linger=0)
            return
        poller = zmq.Poller()
        poller.register(sock, zmq.POLLIN)
        try:
            while self._running:
                while True:
                    try:
                        frame = self._outgoing.get_nowait()
                    except queue.Empty:
                        break
                    sock.send(frame)
                ready = dict(poller.poll(15))
                if sock not in ready:
                    continue
                batch: list[dict] = []
                while len(batch) < MAX_BATCH:
                    try:
                        data = sock.recv(zmq.NOBLOCK)
                    except zmq.Again:
                        break
                    try:
                        batch.append(decode(data))
                    except ProtocolError:
                        self.invalid_frames += 1
                        continue
                if batch:
                    self.messages_received.emit(batch)
        except zmq.ZMQError as exc:
            self._running = False
            self.connection_error.emit(str(exc))
        finally:
            self._running = False
            sock.close(linger=0)
