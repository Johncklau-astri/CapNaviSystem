"""Local authenticated messaging between the demo GUI and its child processes."""

from __future__ import annotations

import json
import socket
import socketserver
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any


_MAX_MESSAGE_BYTES = 65536
MOTOR_ESTOP_REQUEST_FILE = Path(__file__).with_name(".demo_estop_request")


class _BridgeRequestHandler(socketserver.StreamRequestHandler):
    def handle(self) -> None:
        raw_request = self.rfile.readline(_MAX_MESSAGE_BYTES + 1)
        if not raw_request or len(raw_request) > _MAX_MESSAGE_BYTES:
            self._write_response({"ok": False, "error": "Invalid request size."})
            return

        try:
            request = json.loads(raw_request.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            self._write_response({"ok": False, "error": "Invalid JSON request."})
            return

        if not isinstance(request, dict):
            self._write_response({"ok": False, "error": "Request must be an object."})
            return
        if request.get("token") != self.server.token:
            self._write_response({"ok": False, "error": "Authentication failed."})
            return

        kind = request.get("kind")
        if kind == "confirmation":
            result = bool(self.server.on_request(request))
            self._write_response({"ok": True, "confirmed": result})
        elif kind in ("status", "progress", "motor_state", "alert"):
            self.server.on_request(request)
            self._write_response({"ok": True})
        else:
            self._write_response({"ok": False, "error": "Unsupported request kind."})

    def _write_response(self, response: dict[str, Any]) -> None:
        self.wfile.write(
            (json.dumps(response, separators=(",", ":")) + "\n").encode("utf-8")
        )


class _ThreadingServer(socketserver.ThreadingTCPServer):
    allow_reuse_address = True
    daemon_threads = True

    def __init__(
        self,
        address: tuple[str, int],
        token: str,
        on_request: Callable[[dict[str, Any]], Any],
    ) -> None:
        self.token = token
        self.on_request = on_request
        super().__init__(address, _BridgeRequestHandler)


class OperatorBridgeServer:
    """Serve GUI confirmations on an ephemeral loopback TCP port."""

    def __init__(
        self,
        token: str,
        on_request: Callable[[dict[str, Any]], Any],
    ) -> None:
        self._server = _ThreadingServer(("127.0.0.1", 0), token, on_request)
        self.host, self.port = self._server.server_address
        self._thread = threading.Thread(
            target=self._server.serve_forever,
            name="demo-operator-bridge",
            daemon=True,
        )

    def start(self) -> None:
        self._thread.start()

    def close(self) -> None:
        self._server.shutdown()
        self._server.server_close()
        self._thread.join(timeout=2)


def _send_request(
    host: str,
    port: int,
    token: str,
    request: dict[str, Any],
) -> dict[str, Any]:
    request["token"] = token
    with socket.create_connection((host, port), timeout=5) as connection:
        connection.settimeout(None)
        connection.sendall(
            (json.dumps(request, separators=(",", ":")) + "\n").encode("utf-8")
        )
        with connection.makefile("r", encoding="utf-8") as response_stream:
            response_line = response_stream.readline(_MAX_MESSAGE_BYTES + 1)

    if not response_line or len(response_line) > _MAX_MESSAGE_BYTES:
        raise RuntimeError("The demo operator GUI returned an invalid response.")
    try:
        response = json.loads(response_line)
    except json.JSONDecodeError as exc:
        raise RuntimeError("The demo operator GUI returned invalid JSON.") from exc
    if not isinstance(response, dict) or not response.get("ok"):
        detail = response.get("error", "unknown error") if isinstance(response, dict) else "invalid response"
        raise RuntimeError(f"The demo operator GUI rejected a request: {detail}")
    return response


def request_operator_confirmation(
    host: str,
    port: int,
    token: str,
    title: str,
    prompt: str,
    image_id: str = "",
) -> bool:
    response = _send_request(
        host,
        port,
        token,
        {
            "kind": "confirmation",
            "title": title,
            "prompt": prompt,
            "image_id": image_id,
        },
    )
    return bool(response.get("confirmed"))


def report_operator_status(
    host: str,
    port: int,
    token: str,
    message: str,
) -> None:
    _send_request(
        host,
        port,
        token,
        {"kind": "status", "message": message},
    )


def report_operator_alert(
    host: str,
    port: int,
    token: str,
    title: str,
    message: str,
) -> None:
    _send_request(
        host,
        port,
        token,
        {
            "kind": "alert",
            "title": title,
            "message": message,
        },
    )


def report_operator_progress(
    host: str,
    port: int,
    token: str,
    label: str,
    deleted: int,
    total: int,
) -> None:
    _send_request(
        host,
        port,
        token,
        {
            "kind": "progress",
            "label": label,
            "deleted": deleted,
            "total": total,
        },
    )


def report_operator_motor_state(
    host: str,
    port: int,
    token: str,
    moving: bool,
    movement_index: int,
    movement_total: int,
    stop_pending: bool = False,
    all_stopped: bool = False,
) -> None:
    _send_request(
        host,
        port,
        token,
        {
            "kind": "motor_state",
            "moving": moving,
            "movement_index": movement_index,
            "movement_total": movement_total,
            "stop_pending": stop_pending,
            "all_stopped": all_stopped,
            "observed_at": time.time(),
        },
    )


def request_motor_emergency_stop() -> None:
    with MOTOR_ESTOP_REQUEST_FILE.open("x", encoding="ascii") as request_file:
        request_file.write("stop\n")
