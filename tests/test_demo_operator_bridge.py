import threading

import pytest

from demo_operator_bridge import (
    OperatorBridgeServer,
    report_operator_motor_state,
    report_operator_alert,
    report_operator_progress,
    report_operator_status,
    request_operator_confirmation,
)


def run_bridge(callback):
    server = OperatorBridgeServer("test-token", callback)
    server.start()
    return server


def test_confirmation_request_returns_gui_decision():
    received = []
    server = run_bridge(lambda request: received.append(request) or True)
    try:
        result = request_operator_confirmation(
            server.host,
            server.port,
            "test-token",
            "Robot safety",
            "Check the area is clear.",
            "robot_safety",
        )
    finally:
        server.close()

    assert result is True
    assert received[0]["title"] == "Robot safety"
    assert received[0]["prompt"] == "Check the area is clear."
    assert received[0]["image_id"] == "robot_safety"


def test_confirmation_can_be_declined():
    server = run_bridge(lambda request: False)
    try:
        result = request_operator_confirmation(
            server.host, server.port, "test-token", "Check", "Confirm?"
        )
    finally:
        server.close()

    assert result is False


def test_invalid_token_is_rejected():
    server = run_bridge(lambda request: pytest.fail("Unauthenticated request reached GUI"))
    try:
        with pytest.raises(RuntimeError, match="Authentication failed"):
            request_operator_confirmation(
                server.host, server.port, "wrong-token", "Check", "Confirm?"
            )
    finally:
        server.close()


def test_status_is_delivered_without_waiting_for_confirmation():
    received = []
    status_received = threading.Event()

    def handle(request):
        received.append(request)
        status_received.set()

    server = run_bridge(handle)
    try:
        report_operator_status(
            server.host, server.port, "test-token", "Launcher is ready."
        )
        assert status_received.wait(timeout=1)
    finally:
        server.close()

    assert received[0]["kind"] == "status"
    assert received[0]["message"] == "Launcher is ready."


def test_alert_is_delivered_to_operator_gui():
    received = []
    alert_received = threading.Event()

    def handle(request):
        received.append(request)
        alert_received.set()

    server = run_bridge(handle)
    try:
        report_operator_alert(
            server.host,
            server.port,
            "test-token",
            "Capsule calibration failed",
            "Turn off capsule power and restart the demo.",
        )
        assert alert_received.wait(timeout=1)
    finally:
        server.close()

    assert received[0]["kind"] == "alert"
    assert received[0]["title"] == "Capsule calibration failed"
    assert received[0]["message"] == (
        "Turn off capsule power and restart the demo."
    )


def test_progress_and_motor_state_are_forwarded_to_gui():
    received = []
    request_received = threading.Event()

    def handle(request):
        received.append(request)
        if len(received) == 2:
            request_received.set()

    server = run_bridge(handle)
    try:
        report_operator_progress(
            server.host, server.port, "test-token", "output", 50, 100
        )
        report_operator_motor_state(
            server.host,
            server.port,
            "test-token",
            True,
            4,
            12,
            all_stopped=True,
        )
        assert request_received.wait(timeout=1)
    finally:
        server.close()

    assert received[0]["kind"] == "progress"
    assert received[0]["deleted"] == 50
    assert received[0]["total"] == 100
    assert received[1]["kind"] == "motor_state"
    assert received[1]["moving"] is True
    assert received[1]["movement_index"] == 4
    assert received[1]["movement_total"] == 12
    assert received[1]["all_stopped"] is True
    assert isinstance(received[1]["observed_at"], float)
