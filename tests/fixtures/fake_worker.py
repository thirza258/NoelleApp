"""Scriptable stand-in for ``noelle worker`` used by the supervisor/IPC reliability tests.

It speaks the real wire protocol (ROUTER socket on loopback, READY line on stdout,
heartbeats to every client that sent HELLO) without importing torch, so crash,
restart, timeout and malformed-traffic scenarios run in CI in milliseconds.

Behaviour comes from environment variables:

``FAKE_MODE``       comma-separated flags:
                    ``crash_after_hello`` exit(3) right after answering HELLO
                    ``crash_once``        like crash_after_hello, but only on the first launch (needs FAKE_STATE_DIR)
                    ``no_ready``          never print the READY line
                    ``silent``            stop sending heartbeats after HELLO (process stays alive)
                    ``protocol=N``        report protocol_version N in HELLO
                    ``slow``              ACK GENERATE_STREAM (not queued) and never answer it
                    ``queued``            ACK GENERATE_STREAM as queued and never answer it
                    ``chaos``             answer GENERATE_STREAM with garbage, wrong versions, tokens,
                                          a duplicate terminal event and a late token
                    ``burst=N``           answer GENERATE_STREAM with N tokens in one burst
``FAKE_STATE_DIR``  folder for launch counters
``FAKE_CURRENT``    when set, heartbeats report this request id as the running job
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import zmq


def main() -> int:
    modes = {m.split("=")[0]: (m.split("=", 1)[1] if "=" in m else "1")
             for m in os.environ.get("FAKE_MODE", "").split(",") if m}
    state = Path(os.environ.get("FAKE_STATE_DIR", ".")) if os.environ.get("FAKE_STATE_DIR") else None
    launch = 1
    if state is not None:
        counter = state / "launches"
        launch = int(counter.read_text()) + 1 if counter.exists() else 1
        counter.write_text(str(launch))
    ctx = zmq.Context.instance()
    sock = ctx.socket(zmq.ROUTER)
    sock.setsockopt(zmq.LINGER, 0)
    # Same as the real worker: a ROUTER silently drops frames past the (default 1000) send HWM.
    sock.setsockopt(zmq.SNDHWM, 0)
    sock.setsockopt(zmq.RCVHWM, 0)
    port = sock.bind_to_random_port("tcp://127.0.0.1")
    if "no_ready" not in modes:
        print(f"NOELLE_WORKER_READY port={port}", flush=True)
    clients: set[bytes] = set()
    last_beat = 0.0
    hello_done = False
    current = os.environ.get("FAKE_CURRENT") or None

    def send(identity: bytes, obj: dict | bytes) -> None:
        data = obj if isinstance(obj, bytes) else json.dumps(obj).encode()
        sock.send_multipart([identity, data])

    def event(identity: bytes, rid: str | None, name: str, payload: dict | None = None, v: int = 1) -> None:
        send(identity, {"v": v, "id": rid, "event": name, "payload": payload or {}})

    poller = zmq.Poller()
    poller.register(sock, zmq.POLLIN)
    while True:
        now = time.monotonic()
        if now - last_beat > 0.2 and not ("silent" in modes and hello_done):
            last_beat = now
            for identity in list(clients):
                event(identity, None, "HEARTBEAT", {"runtime_ready": True, "loaded": [], "pid": os.getpid(),
                                                    "current": {"request_id": current} if current else None})
        if not dict(poller.poll(50)):
            continue
        identity, data = sock.recv_multipart()
        try:
            request = json.loads(data)
        except ValueError:
            continue
        rid, cmd = request.get("id"), request.get("cmd")
        if cmd == "HELLO":
            clients.add(identity)
            protocol = int(modes.get("protocol", "1"))
            event(identity, rid, "RESULT", {"version": "fake", "protocol_version": protocol, "pid": os.getpid(),
                                            "runtime_ready": True, "runtime_caps": {}})
            hello_done = True
            if "crash_after_hello" in modes or ("crash_once" in modes and launch == 1):
                time.sleep(0.05)
                os._exit(3)
        elif cmd == "PING":
            event(identity, rid, "RESULT", {"pong": True})
        elif cmd == "STOP_GENERATION":
            print(f"STOP_SEEN {request.get('payload', {}).get('target_id')}", flush=True)
        elif cmd == "SHUTDOWN":
            return 0
        elif cmd == "GENERATE_STREAM":
            if "slow" in modes:
                event(identity, rid, "ACK", {"queued": False, "position": 0})
            elif "queued" in modes:
                event(identity, rid, "ACK", {"queued": True, "position": 1})
            elif "chaos" in modes:
                send(identity, b"\xff\xfe not json")
                send(identity, json.dumps([1, 2, 3]).encode())
                event(identity, rid, "TOKEN_STREAM", {"text": "BAD"}, v=99)
                send(identity, json.dumps({"v": 1, "id": 7, "event": "TOKEN_STREAM", "payload": {}}).encode())
                send(identity, json.dumps({"v": 1, "id": rid, "event": "", "payload": {}}).encode())
                event(identity, rid, "TOKEN_STREAM", {"text": "Hel"})
                event(identity, rid, "TOKEN_STREAM", {"text": "lo"})
                event(identity, rid, "GENERATION_COMPLETE", {"text": "Hello"})
                event(identity, rid, "GENERATION_COMPLETE", {"text": "Hello again"})
                event(identity, rid, "TOKEN_STREAM", {"text": "late"})
                event(identity, "unknown-request", "TOKEN_STREAM", {"text": "stray"})
            elif "burst" in modes:
                count = int(modes["burst"])
                for index in range(count):
                    event(identity, rid, "TOKEN_STREAM", {"text": f"{index},"})
                event(identity, rid, "GENERATION_COMPLETE",
                      {"text": "".join(f"{i}," for i in range(count))})
            else:
                event(identity, rid, "TOKEN_STREAM", {"text": "ok"})
                event(identity, rid, "GENERATION_COMPLETE", {"text": "ok"})
        else:
            event(identity, rid, "ERROR", {"code": "BAD_REQUEST", "message": f"fake worker: {cmd}"})


if __name__ == "__main__":
    sys.exit(main())
