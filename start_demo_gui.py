"""Persistent button-based operator checklist for the CapNavi demo."""

from __future__ import annotations

import queue
import secrets
import shutil
import subprocess
import threading
import time
import tkinter as tk
from pathlib import Path
from tkinter import messagebox, ttk

from demo_operator_bridge import (
    OperatorBridgeServer,
    request_motor_emergency_stop,
)

try:
    from PIL import Image, ImageTk
except ImportError:
    Image = None
    ImageTk = None


ROOT = Path(__file__).resolve().parent
LAUNCHER = ROOT / "start_demo.ps1"
REQUIRED_FOLDER = Path(r"R:\Release_Internal_V1A")
SOURCE_FOLDER = Path(r"C:\Users\johncklau\Desktop\Release_Internal_V1A")
IMAGE_FILES = {
    "coil_safety": "coil_safety",
    "recorder": "recorder",
    "fx3_setup": "fx3_setup",
    "linux_algorithm": "linux_algorithm",
    "robot_safety": "robot_safety",
    "motor_zeroing": "motor_zeroing",
    "motor_rotation": "motor_rotation",
    "motor_demo_start": "motor_demo_start",
}
IMAGE_EXTENSIONS = (".png", ".jpg", ".jpeg", ".gif", ".bmp")
MOTOR_STOP_CHECKPOINTS = frozenset(
    {"motor_zeroing", "motor_rotation", "motor_demo_start"}
)

PREPARATION_STEPS = [
    (
        "Coil safety",
        "Coil is set to 10Hz AC Sine wave with current of 12A reading\n"
        "REMEMBER:\n"
        "1: Make sure before turning on, gain is set to MINIMUM\n"
        "2:Slowly increase the current to 12A, or it will burn the driver\n"
        "3: slowly decrease to zero for shutting off\n\n"
        'Refer to manuel "How to turn on coil"',
        "coil_safety",
    ),
    (
        "Recorder and capsule",
        "1: Capsule power is OFF\n"
        "2: Recorder is re-flashed using eclipse in Virtualbox.\n"
        "3: Capsule is powered ON\n\n"
        'Refer to manuel "How to flash Recorder program"',
        "recorder",
    ),
]


class StartupGui:
    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        self.step_index = 0
        self.process: subprocess.Popen[bytes] | None = None
        self.bridge_token = secrets.token_hex(32)
        self.bridge_queue: queue.Queue[tuple[str, object]] = queue.Queue()
        self.pending_request: dict[str, object] | None = None
        self.current_photo = None
        self.motor_moving = False
        self.motor_stopped_confirmed = False
        self.last_motor_state_observed_at = 0.0
        self.motor_stop_confirmation_requested_at = 0.0
        self.confirmation_requires_stopped_motors = False
        self.cleanup_completed: set[str] = set()
        self.estop_pending = False
        self.launched = False
        self.bridge_closed = False
        self.bridge = OperatorBridgeServer(
            self.bridge_token,
            self.handle_bridge_request,
        )
        self.bridge.start()

        root.title("CapNavi Demo Operator")
        root.geometry("1000x820")
        root.minsize(860, 700)
        root.attributes("-topmost", True)
        style = ttk.Style(root)
        style.configure(
            "Large.TButton",
            font=("Segoe UI", 14, "bold"),
            padding=(20, 14),
        )
        ttk.Label(
            root,
            text="CapNavi Demo Operator",
            font=("Segoe UI", 18, "bold"),
        ).pack(pady=(18, 8))

        self.progress = ttk.Label(root, text="Preparation checklist")
        self.progress.pack()

        self.step_title = ttk.Label(root, font=("Segoe UI", 16, "bold"))
        self.step_title.pack(pady=(18, 8))

        self.step_text = tk.Text(root, height=5, width=88, wrap="word")
        self.step_text.configure(
            state="disabled",
            font=("Segoe UI", 18),
            padx=12,
            pady=10,
        )
        self.step_text.pack(fill="x", padx=28)

        self.cleanup_frame = ttk.LabelFrame(root, text="Previous run cleanup")
        self.cleanup_bars: dict[str, ttk.Progressbar] = {}
        self.cleanup_counts: dict[str, ttk.Label] = {}
        for row, label in enumerate(("Output", "Export")):
            ttk.Label(
                self.cleanup_frame,
                text=f"{label} files",
                font=("Segoe UI", 11, "bold"),
            ).grid(row=row, column=0, sticky="w", padx=(12, 8), pady=8)
            bar = ttk.Progressbar(
                self.cleanup_frame,
                orient="horizontal",
                mode="determinate",
                maximum=100,
                length=560,
            )
            bar.grid(row=row, column=1, sticky="ew", padx=8, pady=8)
            count = ttk.Label(
                self.cleanup_frame,
                text="0 / 0 files · 0%",
                font=("Segoe UI", 11),
                width=22,
            )
            count.grid(row=row, column=2, sticky="e", padx=(8, 12), pady=8)
            self.cleanup_bars[label.lower()] = bar
            self.cleanup_counts[label.lower()] = count
        self.cleanup_frame.columnconfigure(1, weight=1)

        self.image_label = ttk.Label(
            root,
            text="Optional step image can be added to the demo_images folder.",
            anchor="center",
        )
        self.image_label.pack(fill="both", expand=True, padx=28, pady=14)

        self.estop_button = tk.Button(
            root,
            text="E-STOP\nQUICK STOP + DISABLE MOTORS",
            command=self.send_estop,
            font=("Segoe UI", 18, "bold"),
            fg="white",
            bg="#c62828",
            activeforeground="white",
            activebackground="#9e1b1b",
            relief="raised",
            borderwidth=4,
            height=2,
        )

        controls = ttk.Frame(root)
        controls.pack(pady=(4, 12))
        self.confirm_button = tk.Button(
            controls,
            text="I have completed this step",
            command=self.confirm_step,
            state="disabled",
            font=("Segoe UI", 14, "bold"),
            fg="white",
            bg="#2e7d32",
            activeforeground="white",
            activebackground="#1b5e20",
            disabledforeground="#777777",
            relief="raised",
            borderwidth=3,
            padx=20,
            pady=14,
            width=28,
        )
        self.confirm_button.grid(row=0, column=0, padx=6)
        self.cancel_button = ttk.Button(
            controls,
            text="Cancel workflow",
            command=self.cancel_step,
            state="disabled",
            style="Large.TButton",
            width=20,
        )
        self.cancel_button.grid(row=0, column=1, padx=6)

        self.status = ttk.Label(root, text="Checking required folder...")
        self.status.pack(pady=(0, 12))
        self.root.protocol("WM_DELETE_WINDOW", self.close)
        self.check_required_folder()
        self.root.after(100, self.process_bridge_queue)

    def check_required_folder(self) -> None:
        self.confirm_button.configure(state="disabled")
        self.cancel_button.configure(state="disabled")
        self.progress.configure(text="Checking required folder...")
        self.step_title.configure(text="R disk")
        self.set_text(
            "Checking whether R:\\Release_Internal_V1A exists. "
            "If it is missing, it will be copied from the desktop source folder."
        )
        self.status.configure(text="Please wait...")
        self.root.update_idletasks()

        try:
            if not REQUIRED_FOLDER.is_dir():
                if not SOURCE_FOLDER.is_dir():
                    raise FileNotFoundError(
                        f"Source folder not found: {SOURCE_FOLDER}"
                    )
                shutil.copytree(
                    SOURCE_FOLDER,
                    REQUIRED_FOLDER,
                    dirs_exist_ok=True,
                )
            if not REQUIRED_FOLDER.is_dir():
                raise FileNotFoundError(
                    f"Required folder is still missing: {REQUIRED_FOLDER}"
                )
        except OSError as exc:
            self.confirm_button.configure(
                state="normal",
                text="Retry folder check",
                command=self.check_required_folder,
            )
            self.cancel_button.configure(state="normal")
            self.status.configure(text="Required folder check failed.")
            messagebox.showerror("R disk setup failed", str(exc))
            return

        self.confirm_button.configure(
            state="normal",
            text="I have completed this step",
            command=self.confirm_step,
        )
        self.cancel_button.configure(state="normal")
        self.status.configure(text="Required folder is ready.")
        self.show_preparation_step()

    def show_preparation_step(self) -> None:
        if self.step_index >= len(PREPARATION_STEPS):
            self.launch()
            return

        title, prompt, image_id = PREPARATION_STEPS[self.step_index]
        self.progress.configure(
            text=f"Preparation step {self.step_index + 1} "
            f"of {len(PREPARATION_STEPS)}"
        )
        self.show_checkpoint(title, prompt, image_id)
        self.status.configure(text="Confirm when this physical check is complete.")
        self.confirm_button.configure(state="normal")
        self.cancel_button.configure(state="normal")

    def show_checkpoint(self, title: str, prompt: str, image_id: str) -> None:
        self.step_title.configure(text=title)
        self.confirm_button.configure(
            text=(
                "START DEMO"
                if image_id == "motor_demo_start"
                else "I have completed this step"
            )
        )
        self.set_text(prompt)
        self.show_image(image_id)

    def show_image(self, image_id: str) -> None:
        self.current_photo = None
        base_name = IMAGE_FILES.get(image_id)
        image_path = None
        if base_name:
            image_path = next(
                (
                    ROOT / "demo_images" / f"{base_name}{extension}"
                    for extension in IMAGE_EXTENSIONS
                    if (ROOT / "demo_images" / f"{base_name}{extension}").is_file()
                ),
                None,
            )

        if image_path is None:
            self.image_label.configure(
                image="",
                text=(
                    "Optional image: demo_images/"
                    f"{base_name or image_id}.[png|jpg|jpeg|gif|bmp]"
                ),
            )
            return

        try:
            if Image is not None and ImageTk is not None:
                image = Image.open(image_path)
                image.thumbnail((780, 330))
                self.current_photo = ImageTk.PhotoImage(image)
            else:
                self.current_photo = tk.PhotoImage(file=str(image_path))
            self.image_label.configure(image=self.current_photo, text="")
        except (OSError, tk.TclError) as exc:
            self.image_label.configure(
                image="",
                text=f"Could not load {image_path.name}: {exc}",
            )

    def set_text(self, text: str) -> None:
        self.step_text.configure(state="normal")
        self.step_text.delete("1.0", tk.END)
        self.step_text.insert("1.0", text)
        self.step_text.configure(state="disabled")

    def confirm_step(self) -> None:
        if self.pending_request is not None:
            request = self.pending_request
            image_id = str(request["image_id"])
            if (
                image_id in MOTOR_STOP_CHECKPOINTS
                and not self.motor_stopped_confirmed
            ):
                self.update_confirmation_availability()
                return

            request["confirmed"] = True
            request["event"].set()
            self.pending_request = None
            self.confirmation_requires_stopped_motors = False
            self.confirm_button.configure(state="disabled")
            self.cancel_button.configure(state="disabled")
            if image_id == "motor_demo_start":
                self.progress.configure(text="Demo authorized")
                self.step_title.configure(text="Demo sequence starting")
                self.set_text(
                    "The motor sequence will proceed automatically using its "
                    "existing motor-stop and timing checks. This window does "
                    "not stop the motors if it is closed."
                )
                self.show_image("")
                self.status.configure(
                    text="No per-movement confirmation is required."
                )
            else:
                self.status.configure(text="Confirmed. Waiting for the next step.")
            return

        self.step_index += 1
        self.show_preparation_step()

    def cancel_step(self) -> None:
        if self.pending_request is not None:
            request = self.pending_request
            request["confirmed"] = False
            request["event"].set()
            self.pending_request = None
            self.confirmation_requires_stopped_motors = False
            self.confirm_button.configure(state="disabled")
            self.cancel_button.configure(state="disabled")
            if str(request["image_id"]).startswith("motor_"):
                message = (
                    "Automated demo cancelled at this checkpoint. The motor "
                    "controller may remain open for manual operation."
                )
            else:
                message = (
                    "Step declined. No further automated step will be authorized."
                )
            self.status.configure(text=message)
            return

        if not self.launched:
            self.status.configure(text="Workflow cancelled before startup.")
            self.close()

    def handle_bridge_request(self, request: dict[str, object]) -> bool:
        kind = request.get("kind")
        if kind in ("status", "progress", "motor_state", "alert"):
            self.bridge_queue.put((str(kind), request))
            return True

        pending: dict[str, object] = {
            "title": str(request.get("title", "Demo checkpoint")),
            "prompt": str(request.get("prompt", "")),
            "image_id": str(request.get("image_id", "")),
            "event": threading.Event(),
            "confirmed": False,
        }
        self.bridge_queue.put(("confirmation", pending))
        pending["event"].wait()
        return bool(pending["confirmed"])

    def process_bridge_queue(self) -> None:
        while True:
            try:
                kind, value = self.bridge_queue.get_nowait()
            except queue.Empty:
                break

            if not isinstance(value, dict):
                continue
            if kind == "status":
                self.status.configure(text=str(value.get("message", "")))
                continue
            if kind == "alert":
                message = str(value.get("message", ""))
                self.status.configure(text=message)
                messagebox.showerror(
                    str(value.get("title", "Operator alert")),
                    message,
                    parent=self.root,
                )
                continue
            if kind == "progress":
                self.update_cleanup_progress(value)
                continue
            if kind == "motor_state":
                self.update_motor_state(value)
                continue

            request = value
            self.pending_request = request
            image_id = str(request["image_id"])
            self.confirmation_requires_stopped_motors = (
                image_id in MOTOR_STOP_CHECKPOINTS
            )
            if self.confirmation_requires_stopped_motors:
                self.motor_stopped_confirmed = False
                self.motor_stop_confirmation_requested_at = time.time()
            self.progress.configure(text="Demo checkpoint")
            self.show_checkpoint(
                str(request["title"]),
                str(request["prompt"]),
                str(request["image_id"]),
            )
            self.status.configure(text="Confirm when this action is complete.")
            self.update_confirmation_availability()
            self.cancel_button.configure(state="normal")

        self.root.after(100, self.process_bridge_queue)

    def update_cleanup_progress(self, progress: dict[str, object]) -> None:
        label = str(progress.get("label", "")).lower()
        if label not in self.cleanup_bars:
            self.status.configure(text=f"Unknown cleanup target: {label}")
            return

        try:
            deleted = max(0, int(progress.get("deleted", 0)))
            total = max(0, int(progress.get("total", 0)))
        except (TypeError, ValueError):
            self.status.configure(text="Invalid cleanup progress from launcher.")
            return
        percent = 100 if total == 0 else min(100, int(deleted * 100 / total))
        complete = progress.get("complete") is True

        if not self.cleanup_frame.winfo_manager():
            self.cleanup_frame.pack(
                fill="x",
                padx=28,
                pady=8,
                before=self.image_label,
            )
        self.cleanup_bars[label].configure(value=percent)
        if complete:
            self.cleanup_completed.add(label)
            self.cleanup_counts[label].configure(
                text=f"{deleted:,} / {total:,} files"
            )
        else:
            self.cleanup_counts[label].configure(
                text=f"{deleted:,} / {total:,} files · {percent}%"
            )

        if self.cleanup_completed == {"output", "export"}:
            self.cleanup_frame.pack_forget()
            self.status.configure(text="Previous-run cleanup complete.")
            return

        self.status.configure(
            text=f"Deleting previous {label} data: {percent}% complete."
        )

    def update_motor_state(self, motor_state: dict[str, object]) -> None:
        try:
            observed_at = float(motor_state.get("observed_at", time.time()))
        except (TypeError, ValueError):
            return
        if observed_at < self.last_motor_state_observed_at:
            return
        self.last_motor_state_observed_at = observed_at

        moving = bool(motor_state.get("moving"))
        self.motor_stopped_confirmed = (
            observed_at >= self.motor_stop_confirmation_requested_at
            and motor_state.get("all_stopped") is True
        )
        self.update_confirmation_availability()
        try:
            movement_index = int(motor_state.get("movement_index", 0))
            movement_total = int(motor_state.get("movement_total", 0))
        except (TypeError, ValueError):
            movement_index = 0
            movement_total = 0

        if movement_total > 0:
            self.progress.configure(
                text=f"Demo running · Movement {movement_index} of {movement_total}"
            )

        if not moving:
            was_estop_pending = self.estop_pending
            self.motor_moving = False
            self.estop_pending = False
            self.estop_button.pack_forget()
            if was_estop_pending:
                if self.motor_stopped_confirmed:
                    self.status.configure(
                        text="E-STOP command sent; motor feedback reports stopped."
                    )
                else:
                    self.status.configure(
                        text="Waiting for fresh motor feedback to confirm a stop."
                    )
            elif self.confirmation_requires_stopped_motors and not self.motor_stopped_confirmed:
                self.status.configure(
                    text="Waiting for fresh feedback to confirm all motors stopped."
                )
            elif self.motor_stopped_confirmed:
                self.status.configure(text="All motors are stopped.")
            else:
                self.status.configure(
                    text="Waiting for fresh motor feedback to confirm a stop."
                )
            return

        self.motor_moving = True
        if bool(motor_state.get("stop_pending")):
            self.estop_pending = True
            self.estop_button.configure(
                text="STOP SENT\nMOTION NOT CONFIRMED",
                state="disabled",
            )
            self.status.configure(
                text=(
                    "Quick Stop and disable were sent, but motor feedback has "
                    "not confirmed a stop. Use the physical E-STOP if motion continues."
                )
            )
        elif self.estop_pending:
            self.estop_button.configure(
                text="E-STOP REQUESTED\nWAITING FOR MOTOR",
                state="disabled",
            )
            self.status.configure(text="E-STOP requested; waiting for motor feedback.")
        else:
            self.estop_button.configure(
                text="E-STOP\nQUICK STOP + DISABLE MOTORS",
                state="normal",
            )
            self.status.configure(text="Motors moving.")

        if not self.estop_button.winfo_manager():
            self.estop_button.pack(
                fill="x",
                padx=28,
                pady=(4, 10),
                before=self.image_label,
            )

    def update_confirmation_availability(self) -> None:
        if self.pending_request is None:
            return

        image_id = str(self.pending_request["image_id"])
        requires_stopped_motors = image_id in MOTOR_STOP_CHECKPOINTS
        ready = not requires_stopped_motors or self.motor_stopped_confirmed
        self.confirm_button.configure(
            state="normal" if ready else "disabled"
        )
        if requires_stopped_motors:
            self.status.configure(
                text=(
                    "All motors are stopped; you can continue."
                    if ready
                    else "Waiting for fresh feedback to confirm all motors stopped."
                )
            )

    def send_estop(self) -> None:
        if not self.motor_moving or self.estop_pending:
            return
        self.estop_pending = True
        self.estop_button.configure(
            text="E-STOP REQUESTED\nWAITING FOR MOTOR",
            state="disabled",
        )
        self.status.configure(text="Sending Quick Stop and disable request...")
        try:
            request_motor_emergency_stop()
        except OSError as exc:
            self.estop_pending = False
            self.estop_button.configure(
                text="E-STOP\nQUICK STOP + DISABLE MOTORS",
                state="normal",
            )
            self.status.configure(
                text="Could not signal motor controller. Use the physical E-STOP."
            )
            messagebox.showerror("E-STOP request failed", str(exc))

    def launch(self) -> None:
        if not LAUNCHER.is_file():
            messagebox.showerror("Launcher not found", str(LAUNCHER))
            self.status.configure(text="Launcher file was not found.")
            return

        self.launched = True
        self.progress.configure(text="Starting CapNavi...")
        self.step_title.configure(text="Launcher checks")
        self.set_text(
            "The launcher is checking system readiness. The next operator "
            "checkpoint will appear here when needed."
        )
        self.show_image("")
        self.confirm_button.configure(state="disabled")
        self.cancel_button.configure(state="disabled")
        self.status.configure(text="Waiting for launcher...")

        try:
            self.process = subprocess.Popen(
                [
                    "powershell.exe",
                    "-NoProfile",
                    "-ExecutionPolicy",
                    "Bypass",
                    "-File",
                    str(LAUNCHER),
                    "-GuiConfirmed",
                    "-GuiHost",
                    self.bridge.host,
                    "-GuiPort",
                    str(self.bridge.port),
                    "-GuiToken",
                    self.bridge_token,
                ],
                cwd=str(ROOT),
                creationflags=subprocess.CREATE_NO_WINDOW,
            )
        except OSError as exc:
            self.launched = False
            messagebox.showerror("Could not start launcher", str(exc))
            self.status.configure(text="Failed to start the launcher.")
            self.cancel_button.configure(state="normal")
            return

        self.status.configure(
            text="Launcher started. Checkpoints will appear in this window."
        )

    def close(self) -> None:
        if self.launched and not messagebox.askyesno(
            "Close operator window?",
            "Closing this window does not stop programs or motors that have "
            "already started. Close it anyway?",
        ):
            return

        if self.pending_request is not None:
            request = self.pending_request
            request["confirmed"] = False
            request["event"].set()
            self.pending_request = None

        if not self.bridge_closed:
            self.bridge_closed = True
            self.bridge.close()
        self.root.destroy()


def main() -> None:
    window = tk.Tk()
    StartupGui(window)
    window.mainloop()


if __name__ == "__main__":
    main()
