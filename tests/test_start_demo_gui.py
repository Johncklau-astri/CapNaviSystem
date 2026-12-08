import queue
import threading
from unittest.mock import Mock

from start_demo_gui import PREPARATION_STEPS, StartupGui


class FakeWidget:
    def __init__(self):
        self.options = {}
        self.visible = False

    def configure(self, **options):
        self.options.update(options)

    def pack(self, **_options):
        self.visible = True

    def pack_forget(self):
        self.visible = False

    def winfo_manager(self):
        return "pack" if self.visible else ""

    def after(self, *_args):
        pass


def test_capsule_warmup_is_not_a_preparation_step():
    assert [step[2] for step in PREPARATION_STEPS] == [
        "coil_safety",
        "recorder",
    ]
    assert PREPARATION_STEPS[0][1] == (
        "Coil is set to 10Hz AC Sine wave with current of 12A reading\n"
        "REMEMBER:\n"
        "1: Make sure before turning on, gain is set to MINIMUM\n"
        "2: Wait for 2mins to warm up\n"
        "3: :Slowly increase the current to 12A, or it will burn the driver"
    )
    assert PREPARATION_STEPS[1][1] == (
        "1: Capsule power is OFF\n"
        "2: Recorder is re-flashed using eclipse in Virtualbox.\n"
        "3: Capsule is powered ON\n\n"
        'Refer to manuel "How to flash Recorder program"'
    )


def test_calibration_alert_is_shown_by_operator_gui(monkeypatch):
    gui = StartupGui.__new__(StartupGui)
    gui.bridge_queue = queue.Queue()
    gui.root = FakeWidget()
    gui.status = FakeWidget()
    show_error = Mock()
    monkeypatch.setattr("start_demo_gui.messagebox.showerror", show_error)

    gui.handle_bridge_request(
        {
            "kind": "alert",
            "title": "Capsule calibration failed",
            "message": "Turn off capsule power and restart the demo.",
        }
    )
    gui.process_bridge_queue()

    show_error.assert_called_once_with(
        "Capsule calibration failed",
        "Turn off capsule power and restart the demo.",
        parent=gui.root,
    )
    assert gui.status.options["text"] == (
        "Turn off capsule power and restart the demo."
    )


def test_demo_start_checkpoint_uses_start_demo_button_label():
    gui = StartupGui.__new__(StartupGui)
    gui.confirm_button = FakeWidget()
    gui.step_title = FakeWidget()
    gui.set_text = Mock()
    gui.show_image = Mock()

    gui.show_checkpoint("Start demo sequence", "Start moving.", "motor_demo_start")
    assert gui.confirm_button.options["text"] == "START DEMO"

    gui.show_checkpoint("Robot safety", "Check the area.", "robot_safety")
    assert gui.confirm_button.options["text"] == "I have completed this step"


def test_motor_checkpoint_waits_for_confirmed_stop_feedback():
    gui = StartupGui.__new__(StartupGui)
    gui.pending_request = {
        "image_id": "motor_rotation",
        "event": threading.Event(),
        "confirmed": False,
    }
    gui.estop_pending = False
    gui.motor_stopped_confirmed = False
    gui.last_motor_state_observed_at = 0.0
    gui.motor_stop_confirmation_requested_at = 1.0
    gui.confirmation_requires_stopped_motors = True
    gui.confirm_button = FakeWidget()
    gui.cancel_button = FakeWidget()
    gui.estop_button = FakeWidget()
    gui.estop_button.pack()
    gui.status = FakeWidget()
    gui.progress = FakeWidget()
    gui.step_title = FakeWidget()
    gui.step_text = FakeWidget()
    gui.image_label = FakeWidget()

    gui.update_motor_state(
        {"moving": False, "all_stopped": True, "observed_at": 0.5}
    )
    assert gui.confirm_button.options["state"] == "disabled"
    assert gui.estop_button.visible
    assert gui.estop_button.options["state"] == "normal"

    gui.update_motor_state(
        {"moving": True, "all_stopped": False, "observed_at": 1.5}
    )

    assert gui.confirm_button.options["state"] == "disabled"
    gui.confirm_step()
    assert not gui.pending_request["event"].is_set()

    gui.update_motor_state(
        {"moving": False, "all_stopped": True, "observed_at": 2.0}
    )

    assert gui.confirm_button.options["state"] == "normal"
    assert gui.estop_button.visible
    gui.confirm_step()
    assert gui.pending_request is None


def test_estop_button_appears_after_robot_safety_confirmation():
    gui = StartupGui.__new__(StartupGui)
    gui.pending_request = {
        "image_id": "robot_safety",
        "event": threading.Event(),
        "confirmed": False,
    }
    gui.confirmation_requires_stopped_motors = False
    gui.estop_button = FakeWidget()
    gui.image_label = FakeWidget()
    gui.confirm_button = FakeWidget()
    gui.cancel_button = FakeWidget()
    gui.status = FakeWidget()

    assert not gui.estop_button.visible
    gui.confirm_step()

    assert gui.estop_button.visible
    assert gui.pending_request is None


def test_estop_request_is_available_while_motors_are_stopped(monkeypatch):
    gui = StartupGui.__new__(StartupGui)
    gui.estop_pending = False
    gui.estop_button = FakeWidget()
    gui.status = FakeWidget()
    request_stop = Mock()
    monkeypatch.setattr("start_demo_gui.request_motor_emergency_stop", request_stop)

    gui.send_estop()

    request_stop.assert_called_once_with()
    assert gui.estop_pending
    assert gui.estop_button.options["state"] == "disabled"


def test_cleanup_progress_is_hidden_after_both_directories_finish():
    gui = StartupGui.__new__(StartupGui)
    gui.cleanup_bars = {"output": FakeWidget(), "export": FakeWidget()}
    gui.cleanup_counts = {"output": FakeWidget(), "export": FakeWidget()}
    gui.cleanup_completed = set()
    gui.cleanup_frame = FakeWidget()
    gui.image_label = FakeWidget()
    gui.status = FakeWidget()

    gui.update_cleanup_progress(
        {"label": "output", "deleted": 2, "total": 2, "complete": False}
    )
    assert "%" in gui.cleanup_counts["output"].options["text"]
    assert gui.cleanup_frame.visible

    gui.update_cleanup_progress(
        {"label": "output", "deleted": 2, "total": 2, "complete": True}
    )
    assert "%" not in gui.cleanup_counts["output"].options["text"]
    assert gui.cleanup_frame.visible

    gui.update_cleanup_progress(
        {"label": "export", "deleted": 3, "total": 3, "complete": True}
    )

    assert not gui.cleanup_frame.visible
    assert gui.status.options["text"] == "Previous-run cleanup complete."
