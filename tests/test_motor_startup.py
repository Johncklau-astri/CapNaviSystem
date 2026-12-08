import threading
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

import motorControl
import demo_operator_bridge


@pytest.fixture
def startup(monkeypatch):
    device = Mock()
    device.set_bitrate.return_value = True
    scan = Mock(return_value=(True, device))
    call_order = []
    premove = Mock(side_effect=lambda *args, **kwargs: call_order.append("vert"))
    hori_premove = Mock(side_effect=lambda *args, **kwargs: call_order.append("hori"))
    premove.call_order = call_order
    monkeypatch.setattr(motorControl, "scan_for_device", scan)
    monkeypatch.setattr(motorControl, "vertPreMove", premove)
    monkeypatch.setattr(motorControl, "horiPreMove", hori_premove)
    monkeypatch.setattr(motorControl, "disable_stepper_28XTpdo", Mock())
    monkeypatch.setattr(motorControl, "tpdo_setup", Mock())
    monkeypatch.setattr(motorControl.threading, "Thread", Mock())
    monkeypatch.setattr(motorControl.time, "sleep", Mock())
    monkeypatch.setattr(motorControl, "threads", [])
    monkeypatch.setattr(motorControl.sys, "argv", ["motorControl.py"])
    return device, scan, premove


def run_until_menu_exhausted(monkeypatch, choices=()):
    choices = iter(choices)
    prompts = []

    def fake_input(prompt):
        prompts.append(prompt)
        try:
            return next(choices)
        except StopIteration:
            raise EOFError

    monkeypatch.setattr("builtins.input", fake_input)
    with pytest.raises(EOFError):
        motorControl.main()
    return prompts


def assert_operational_frame(device):
    frame = device.send.call_args_list[0].args[0]
    assert frame.can_id == 0
    assert frame.can_dlc == 2
    assert bytes(frame.data[:2]) == b"\x01\x00"


def test_demo_confirmation_uses_operator_gui_when_configured(monkeypatch):
    gui_confirmation = Mock(return_value=True)
    monkeypatch.setattr(motorControl, "request_operator_confirmation", gui_confirmation)
    args = SimpleNamespace(
        operator_gui_host="127.0.0.1",
        operator_gui_port=54321,
        operator_gui_token="session-token",
    )

    confirmed = motorControl.confirm_demo_step(
        args, "Start demo", "Check the area.", "motor_demo_start"
    )

    assert confirmed is True
    gui_confirmation.assert_called_once_with(
        "127.0.0.1",
        54321,
        "session-token",
        "Start demo",
        "Check the area.",
        "motor_demo_start",
    )


def test_demo_confirmation_keeps_terminal_fallback(monkeypatch):
    args = SimpleNamespace(
        operator_gui_host=None,
        operator_gui_port=None,
        operator_gui_token=None,
    )
    terminal_input = Mock(return_value="y")
    monkeypatch.setattr("builtins.input", terminal_input)

    assert motorControl.confirm_demo_step(
        args, "Start demo", "Confirm?", "motor_demo_start"
    )
    terminal_input.assert_called_once_with("Confirm?")


def test_capsule_photo_capture_starts_with_the_demo_movement(monkeypatch):
    run = Mock()
    monkeypatch.setattr(motorControl.subprocess, "run", run)
    monkeypatch.setattr(motorControl.sys, "executable", "python.exe")

    motorControl.start_capsule_photo_capture()

    run.assert_called_once()
    command = run.call_args.args[0]
    assert command[:2] == ["python.exe", "-c"]
    assert "at+photo=p,1,100000\\r" in command[2]
    assert "at+photo+\\r" in command[2]
    assert run.call_args.kwargs == {"check": True}


def test_gui_estop_uses_existing_quick_stop_and_disable_frames(
    monkeypatch, tmp_path
):
    request_file = tmp_path / "estop_request"
    request_file.write_text("stop\n", encoding="ascii")
    monkeypatch.setattr(motorControl, "MOTOR_ESTOP_REQUEST_FILE", request_file)
    device = Mock()
    motors = [
        SimpleNamespace(node_id=2, name="rotary"),
        SimpleNamespace(node_id=3, name="pitch"),
    ]
    args = SimpleNamespace(operator_gui_host="127.0.0.1")

    requested = motorControl.handle_operator_estop_request(args, device, motors)

    assert requested is True
    assert not request_file.exists()
    sent_frames = [call.args[0] for call in device.send.call_args_list]
    assert [frame.can_id for frame in sent_frames] == [0x602, 0x602, 0x603, 0x603]
    assert [bytes(frame.data) for frame in sent_frames] == [
        bytes.fromhex("2B4060000B000000"),
        bytes.fromhex("2B40600006000000"),
        bytes.fromhex("2B4060000B000000"),
        bytes.fromhex("2B40600006000000"),
    ]
    assert motorControl.operator_estop_event.is_set()
    motorControl.operator_estop_event.clear()


def test_gui_estop_request_creates_signal_file(monkeypatch, tmp_path):
    request_file = tmp_path / "estop_request"
    monkeypatch.setattr(
        demo_operator_bridge,
        "MOTOR_ESTOP_REQUEST_FILE",
        request_file,
    )

    demo_operator_bridge.request_motor_emergency_stop()

    assert request_file.read_text(encoding="ascii") == "stop\n"


def test_gui_motor_monitor_services_estop_request(monkeypatch, tmp_path):
    request_file = tmp_path / "estop_request"
    request_file.write_text("stop\n", encoding="ascii")
    monkeypatch.setattr(motorControl, "MOTOR_ESTOP_REQUEST_FILE", request_file)
    device = Mock()
    motor = SimpleNamespace(
        node_id=2,
        name="rotary",
        is_stopped=True,
        last_update_time=motorControl.time.time(),
    )
    args = SimpleNamespace(
        operator_gui_host="127.0.0.1",
        operator_gui_port=54321,
        operator_gui_token="session-token",
    )
    stop_event = threading.Event()

    def report_state(*_args, **_kwargs):
        if motorControl.operator_estop_event.is_set():
            stop_event.set()

    monkeypatch.setattr(motorControl, "notify_operator_motor_state", report_state)
    motorControl.operator_estop_event.clear()

    motorControl.operator_motor_monitor(args, device, [motor], stop_event)

    assert not request_file.exists()
    assert device.send.call_count == 2
    assert motorControl.operator_estop_event.is_set()
    assert motorControl.operator_estop_feedback_complete.is_set()
    motorControl.operator_estop_event.clear()
    motorControl.operator_estop_feedback_complete.clear()


def test_stopped_feedback_requires_every_motor_to_be_fresh_and_stationary():
    now = 100.0
    motors = [
        SimpleNamespace(is_stopped=True, last_update_time=99.9),
        SimpleNamespace(is_stopped=True, last_update_time=99.8),
    ]

    assert motorControl.has_fresh_stationary_motor_feedback(motors, now=now)

    motors[1].is_stopped = False
    assert not motorControl.has_fresh_stationary_motor_feedback(motors, now=now)

    motors[1].is_stopped = True
    motors[1].last_update_time = 98.0
    assert not motorControl.has_fresh_stationary_motor_feedback(motors, now=now)


@pytest.mark.parametrize(
    ("hori1_position", "hori2_position", "hori1_update", "hori2_update", "stops"),
    [
        (1.0, 1.5, 99.9, 99.9, False),
        (1.0, 1.51, 99.9, 99.9, True),
        (0.0, 0.51, 99.9, 99.9, True),
        (1.0, 2.0, 99.4, 99.9, False),
    ],
)
def test_horizontal_sync_monitor_stops_only_for_fresh_over_limit_feedback(
    monkeypatch,
    hori1_position,
    hori2_position,
    hori1_update,
    hori2_update,
    stops,
):
    stop_event = threading.Event()
    emergency_stop = Mock()
    motors = [
        SimpleNamespace(
            name="hori1",
            current_position_real_unit=hori1_position,
            last_update_time=hori1_update,
        ),
        SimpleNamespace(
            name="hori2",
            current_position_real_unit=hori2_position,
            last_update_time=hori2_update,
        ),
    ]
    monkeypatch.setattr(motorControl.time, "time", lambda: 100.0)
    monkeypatch.setattr(motorControl.time, "sleep", lambda _interval: stop_event.set())
    monkeypatch.setattr(motorControl, "emergency_stop_all", emergency_stop)

    motorControl.horizontal_sync_monitoring(
        Mock(),
        motors,
        stop_event=stop_event,
    )

    if stops:
        emergency_stop.assert_called_once()
    else:
        emergency_stop.assert_not_called()


def test_manual_mode_temporarily_raises_sync_checks_to_five_centimetres(monkeypatch):
    stop_event = threading.Event()
    emergency_stop = Mock()
    motors = [
        SimpleNamespace(
            name="hori1",
            current_position_real_unit=1.0,
            last_update_time=99.9,
        ),
        SimpleNamespace(
            name="hori2",
            current_position_real_unit=6.0,
            last_update_time=99.9,
        ),
        SimpleNamespace(
            name="vert1",
            current_position=4000,
            current_position_real_unit=1.0,
            last_update_time=99.9,
        ),
        SimpleNamespace(
            name="vert2",
            current_position=24000,
            current_position_real_unit=6.0,
            last_update_time=99.9,
        ),
    ]
    monkeypatch.setattr(motorControl.time, "time", lambda: 100.0)
    monkeypatch.setattr(motorControl.time, "sleep", lambda _interval: stop_event.set())
    monkeypatch.setattr(motorControl, "emergency_stop_all", emergency_stop)

    motorControl.relax_sync_checks_for_manual_mode()
    try:
        assert motorControl.active_horizontal_sync_tolerance_cm(0.5) == 5.0
        assert motorControl.active_vertical_sync_tolerance_counts(1000) == 20000
        motorControl.horizontal_sync_monitoring(Mock(), motors, stop_event=stop_event)
        stop_event.clear()
        motorControl.vert_sync_monitoring(
            Mock(), motors, tolerance=1000, stop_event=stop_event
        )
        emergency_stop.assert_not_called()

        motors[1].current_position_real_unit = 6.01
        motors[3].current_position = 24001
        stop_event.clear()
        motorControl.horizontal_sync_monitoring(Mock(), motors, stop_event=stop_event)
        emergency_stop.assert_called_once()
        emergency_stop.reset_mock()
        stop_event.clear()
        motorControl.vert_sync_monitoring(
            Mock(), motors, tolerance=1000, stop_event=stop_event
        )
        emergency_stop.assert_called_once()
    finally:
        motorControl.restore_sync_checks_after_manual_mode()

    assert motorControl.manual_mode_sync_override_cm is None
    assert motorControl.active_horizontal_sync_tolerance_cm(0.5) == 0.5
    assert motorControl.active_vertical_sync_tolerance_counts(1000) == 1000


def test_default_startup_scans_and_sends_operational_nmt(startup, monkeypatch):
    device, scan, premove = startup
    prompts = run_until_menu_exhausted(monkeypatch)

    scan.assert_called_once_with(motorControl.coveredCanConverterId)
    device.set_bitrate.assert_called_once_with(motorControl.canBusBitRate)
    device.start.assert_called_once_with(motorControl.GS_CAN_MODE_NORMAL)
    device.send.assert_called_once()
    assert_operational_frame(device)
    premove.assert_called_once_with(device, motorControl.motors)
    motorControl.horiPreMove.assert_called_once_with(device, motorControl.motors)
    assert premove.call_order == ["vert", "hori"]
    assert len(prompts) == 1 and "Choose an option" in prompts[0]
    horizontal_monitors = [
        call
        for call in motorControl.threading.Thread.call_args_list
        if call.kwargs.get("target") is motorControl.horizontal_sync_monitoring
    ]
    assert len(horizontal_monitors) == 1
    assert horizontal_monitors[0].kwargs["args"][2] == 0.5


@pytest.mark.parametrize("failure", ["not_found", "bitrate"])
def test_failed_connection_waits_for_manual_retry(startup, monkeypatch, failure):
    device, scan, premove = startup
    if failure == "not_found":
        scan.side_effect = [(False, None), (True, device)]
    else:
        device.set_bitrate.side_effect = [False, True]

    prompts = run_until_menu_exhausted(monkeypatch, ["1"])

    assert scan.call_count == 2
    assert len(prompts) == 2 and all("Choose an option" in p for p in prompts)
    device.start.assert_called_once()
    device.send.assert_called_once()
    assert_operational_frame(device)
    premove.assert_called_once()
    assert premove.call_order == ["vert", "hori"]


def test_hori_premove_jogs_both_horizontal_motors(monkeypatch):
    calls = []
    monkeypatch.setattr(
        motorControl,
        "setUpHoriMotorMove",
        lambda *args: calls.append(("setup", args)),
    )
    monkeypatch.setattr(
        motorControl,
        "launchMoveCommand",
        lambda *args: calls.append(("launch", args)),
    )
    monkeypatch.setattr(motorControl.time, "sleep", Mock())
    device = Mock()
    motors = [Mock()]

    motorControl.horiPreMove(device, motors)

    assert calls == [
        ("setup", (device, motorControl.hori2, 0.05, 50, 100, 100)),
        ("launch", (device, motors)),
        ("setup", (device, motorControl.hori2, -0.05, 50, 100, 100)),
        ("launch", (device, motors)),
        ("setup", (device, motorControl.hori1, 0.05, 50, 100, 100)),
        ("launch", (device, motors)),
        ("setup", (device, motorControl.hori1, -0.05, 50, 100, 100)),
        ("launch", (device, motors)),
    ]
    assert motorControl.time.sleep.call_count == 3


def test_manual_nmt_still_requires_power_confirmation(startup, monkeypatch):
    device, _, premove = startup
    prompts = run_until_menu_exhausted(monkeypatch, ["2", "01", "n"])

    assert any("restart the motor power" in prompt for prompt in prompts)
    device.send.assert_called_once()
    premove.assert_called_once()
    motorControl.horiPreMove.assert_called_once_with(device, motorControl.motors)
    assert premove.call_order == ["vert", "hori"]


def test_auto_nmt_flag_still_prompts_for_zeroing(startup, monkeypatch):
    device, _, _ = startup
    monkeypatch.setattr(motorControl.sys, "argv", ["motorControl.py", "--auto-scan", "--auto-nmt"])
    prompts = run_until_menu_exhausted(monkeypatch, ["n"])

    device.send.assert_called_once()
    assert "automatic zeroing" in prompts[0]
    assert "Choose an option" in prompts[1]


def test_ctrl_c_requests_completion_after_stop_commands(startup, monkeypatch, tmp_path):
    device, _, _ = startup
    request = tmp_path / "inspection_request"
    monkeypatch.setattr(motorControl, "INSPECTION_COMPLETE_REQUEST_FILE", request)
    monkeypatch.setattr("builtins.input", Mock(side_effect=KeyboardInterrupt))

    def sleep_until_wait(seconds):
        if seconds == 0.3:
            assert request.is_file()
            assert device.send.call_count == 2 + 3 * len(motorControl.motors) + 1
            raise KeyboardInterrupt

    monkeypatch.setattr(motorControl.time, "sleep", sleep_until_wait)
    with pytest.raises(KeyboardInterrupt):
        motorControl.main()

    assert request.read_text(encoding="utf-8") == "inspection complete\n"


def test_ctrl_c_requests_completion_without_can_device(startup, monkeypatch, tmp_path):
    _, scan, _ = startup
    scan.return_value = (False, None)
    request = tmp_path / "inspection_request"
    monkeypatch.setattr(motorControl, "INSPECTION_COMPLETE_REQUEST_FILE", request)
    monkeypatch.setattr("builtins.input", Mock(side_effect=KeyboardInterrupt))

    motorControl.main()

    assert request.read_text(encoding="utf-8") == "inspection complete\n"


def test_ctrl_c_requests_completion_if_stop_command_fails(startup, monkeypatch, tmp_path):
    device, _, _ = startup
    device.send.side_effect = [None, OSError("CAN disconnected")]
    request = tmp_path / "inspection_request"
    monkeypatch.setattr(motorControl, "INSPECTION_COMPLETE_REQUEST_FILE", request)
    monkeypatch.setattr("builtins.input", Mock(side_effect=KeyboardInterrupt))

    with pytest.raises(OSError, match="CAN disconnected"):
        motorControl.main()

    assert request.read_text(encoding="utf-8") == "inspection complete\n"


def test_other_emergency_stops_do_not_request_completion(startup, monkeypatch, tmp_path):
    device, _, _ = startup
    request = tmp_path / "inspection_request"
    monkeypatch.setattr(motorControl, "INSPECTION_COMPLETE_REQUEST_FILE", request)

    def sleep_until_wait(seconds):
        if seconds == 0.3:
            raise KeyboardInterrupt

    monkeypatch.setattr(motorControl.time, "sleep", sleep_until_wait)
    with pytest.raises(KeyboardInterrupt):
        motorControl.emergency_stop_all(device, motorControl.motors)

    assert not request.exists()
