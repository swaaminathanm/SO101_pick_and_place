#!/usr/bin/env python3
"""
Fantech WGP13S (D-Input) -> LeRobot SO-101 Inverse Kinematics Teleop + Live CLI.

Features:
  - Uses LeRobot's `RobotKinematics` (placo) with `assets/config/robot.urdf`
  - Enforces joint min/max limits from LeRobot's calibration JSON (`so101_follower.json`)
  - Supports Fantech WGP13S in D-Input mode (with `--probe-joystick` to verify bindings)
  - Smooth interpolated Default Home Pose (on startup and via Start button)
  - Live `rich` terminal UI showing motor temperatures, joint limits, EE pose, and key-to-action map
  - `--dry-run` mode to test joystick + IK + CLI without hardware connected

Usage:
  # 1. Verify your Fantech WGP13S raw axis/button IDs:
  /home/swami/miniforge3/envs/lerobot/bin/python scripts/other/teleop_joystick_ik.py --probe-joystick

  # 2. Test IK + Home + CLI without robot hardware:
  /home/swami/miniforge3/envs/lerobot/bin/python scripts/other/teleop_joystick_ik.py --dry-run

  # 3. Live control on physical SO-101:
  /home/swami/miniforge3/envs/lerobot/bin/python scripts/other/teleop_joystick_ik.py --port /dev/ttyACM0
"""

from __future__ import annotations

import argparse
import math
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from rich.console import Console
from rich.layout import Layout
from rich.live import Live
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

# Allow running from repo root or scripts/other/
REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.other.apply_lerobot_joint_limits import (  # noqa: E402
    DEFAULT_CALIB_JSON,
    load_lerobot_joint_limits_deg,
)

# Headless SDL video driver so pygame works in SSH / terminal-only sessions
os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
import pygame  # noqa: E402

from lerobot.model.kinematics import RobotKinematics  # noqa: E402
from lerobot.robots.so_follower import SO101Follower, SO101FollowerConfig  # noqa: E402
from lerobot.utils.rotation import Rotation  # noqa: E402

DEFAULT_URDF = REPO_ROOT / "assets" / "config" / "robot.urdf"
TARGET_FRAME_NAME = "gripper_frame_link"

ARM_JOINTS = [
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_roll",
]
ALL_MOTORS = ARM_JOINTS + ["gripper"]

MOTOR_IDS = {
    "shoulder_pan": 1,
    "shoulder_lift": 2,
    "elbow_flex": 3,
    "wrist_flex": 4,
    "wrist_roll": 5,
    "gripper": 6,
}

# Elbow-up default home pose matching LegoBrickPickPlaceEnv / SO101PickPlaceController:
# [0.0, -1.50, 1.50, 1.25, -1.5708] rad converted to degrees + gripper midpoint.
DEFAULT_HOME_POSE_DEG: dict[str, float] = {
    "shoulder_pan": 0.0,
    "shoulder_lift": -85.94,
    "elbow_flex": 85.94,
    "wrist_flex": 71.62,
    "wrist_roll": -90.0,
    "gripper": 50.0,
}


@dataclass(frozen=True)
class BindingDoc:
    control: str
    action: str
    details: str


# Fantech WGP13S (D-Input) verified mapping + CLI legend source of truth.
WGP13S_MAP = {
    "axis_x": 1,        # Left Stick Up/Down -> EE X (forward/back)
    "axis_y": 0,        # Left Stick Left/Right -> EE Y (left/right)
    "axis_z": 3,        # Right Stick Up/Down -> EE Z (up/down)
    "axis_roll": 2,     # Right Stick Left/Right -> EE Roll
    "axis_dpad_y": 7,   # D-Pad Up/Down -> EE Pitch (wrist_flex)
    "btn_a": 0,         # A (Down)
    "btn_b": 1,         # B (Right)
    "btn_relatch": 3,   # X (Left): re-latch IK target to current FK
    "btn_home": 4,      # Y (Top): smoothly move to Default Home Pose
    "btn_clutch": 6,    # L1: hold to enable IK motion
    "btn_slow": 7,      # R1: hold for precision (0.3x) speed
    "btn_l2": 8,        # L2: close gripper
    "btn_r2": 9,        # R2: open gripper
}

WGP13S_LEGEND: list[BindingDoc] = [
    BindingDoc("L1 (Hold, Btn 6)", "Enable / Clutch", "Hold to move arm; release to freeze"),
    BindingDoc("R1 (Hold, Btn 7)", "Precision Mode", "Scales speed to 0.3x while held"),
    BindingDoc("Left Stick Y (Axis 1)", "EE Radial (Out / In)", "Up = extend out, Down = retract in"),
    BindingDoc("Left Stick X (Axis 0)", "EE Circle (Left / Right)", "Left/Right = sweep arc around base"),
    BindingDoc("Right Stick Y (Axis 3)", "EE Z (Up / Down)", "Up = +Z up, Down = -Z down"),
    BindingDoc("Right Stick X (Axis 2)", "EE Roll", "Left/Right rotates wrist roll"),
    BindingDoc("D-Pad Up/Down", "EE Pitch (wrist_flex)", "Up/Down = tilt gripper up/down"),
    BindingDoc("L2 / R2 (Btn 8 / 9)", "Gripper Close / Open", "Adjusts gripper (0–100%)"),
    BindingDoc("Y / Top (Btn 4)", "Default Home Pose", "Smoothly moves arm to home stance"),
    BindingDoc("X / Left (Btn 3)", "Re-latch IK Target", "Resets target EE pose to current FK"),
    BindingDoc("A + B (Btn 0 + 1)", "Quit", "Exits cleanly (also Ctrl+C)"),
]


def apply_deadzone(val: float, deadzone: float = 0.12) -> float:
    """Apply symmetric deadzone and rescale remaining range to [-1, 1]."""
    if abs(val) < deadzone:
        return 0.0
    sign = 1.0 if val > 0 else -1.0
    return sign * (abs(val) - deadzone) / (1.0 - deadzone)


def clamp_joints(
    q_deg: dict[str, float],
    limits_deg: dict[str, tuple[float, float]],
) -> dict[str, float]:
    """Clamp arm joints to LeRobot calibration limits and gripper to [0, 100]."""
    out = dict(q_deg)
    for name in ARM_JOINTS:
        if name in limits_deg:
            lo, hi = limits_deg[name]
            out[name] = float(np.clip(out[name], lo, hi))
    if "gripper" in out:
        out["gripper"] = float(np.clip(out["gripper"], 0.0, 100.0))
    return out


def _list_pygame_joysticks() -> list[tuple[int, pygame.joystick.JoystickType]]:
    """Initialize pygame and return all detected (index, Joystick) pairs."""
    pygame.init()
    pygame.joystick.init()
    devices: list[tuple[int, pygame.joystick.JoystickType]] = []
    for i in range(pygame.joystick.get_count()):
        js = pygame.joystick.Joystick(i)
        js.init()
        devices.append((i, js))
    return devices


def list_joysticks() -> None:
    """Print all detected joysticks with index, name, axes, buttons, and hats."""
    devices = _list_pygame_joysticks()
    console = Console()
    if not devices:
        console.print("[red]No joysticks detected by pygame.[/]")
        return
    for i, js in devices:
        console.print(
            f"  [cyan][{i}][/] {js.get_name()} "
            f"(axes={js.get_numaxes()}, buttons={js.get_numbuttons()}, hats={js.get_numhats()})"
        )


def init_joystick(index: int | None) -> pygame.joystick.JoystickType:
    """Open the requested joystick index, or auto-select the first real gamepad."""
    devices = _list_pygame_joysticks()
    if not devices:
        raise RuntimeError(
            "No joystick detected by pygame. Check USB/Bluetooth connection and /dev/input/js* permissions."
        )
    if index is not None:
        if index < 0 or index >= len(devices):
            raise RuntimeError(f"Joystick index {index} out of range (found {len(devices)} device(s)).")
        return devices[index][1]

    # Auto-select: skip non-gamepad HID devices (e.g. ASRock LED Controller)
    ignored_keywords = ("asrock", "led controller", "rgb")
    for _, js in devices:
        name_lower = js.get_name().lower()
        if any(k in name_lower for k in ignored_keywords):
            continue
        if js.get_numaxes() >= 2 and js.get_numbuttons() >= 4:
            return js

    # Fallback to first device if no heuristic matched
    return devices[0][1]


def probe_joystick(index: int | None) -> None:
    """Print live raw axes, buttons, and hats for verifying controller bindings."""
    list_joysticks()
    js = init_joystick(index)
    console = Console()
    console.print(
        f"[bold cyan]Probing Joystick [{index}]:[/] {js.get_name()} "
        f"(axes={js.get_numaxes()}, buttons={js.get_numbuttons()}, hats={js.get_numhats()})"
    )
    console.print("Press buttons / move sticks (Ctrl+C to exit)...")
    try:
        while True:
            pygame.event.pump()
            axes = [round(js.get_axis(i), 2) for i in range(js.get_numaxes())]
            buttons = [i for i in range(js.get_numbuttons()) if js.get_button(i)]
            hats = [js.get_hat(i) for i in range(js.get_numhats())]
            console.print(f"axes={axes}  pressed={buttons}  hats={hats}", end="\r")
            time.sleep(0.05)
    except KeyboardInterrupt:
        console.print("\nStopped probe.")


def build_kinematics(
    urdf_path: Path,
    limits_deg: dict[str, tuple[float, float]],
) -> RobotKinematics:
    """Create RobotKinematics and apply LeRobot calibration limits to placo."""
    kin = RobotKinematics(
        urdf_path=str(urdf_path),
        target_frame_name=TARGET_FRAME_NAME,
        joint_names=ARM_JOINTS,
    )
    for name in ARM_JOINTS:
        if name in limits_deg:
            lo_deg, hi_deg = limits_deg[name]
            kin.robot.set_joint_limits(name, math.radians(lo_deg), math.radians(hi_deg))
    kin.solver.enable_joint_limits(True)
    return kin


def read_wgp13s(js: pygame.joystick.JoystickType, deadzone: float) -> dict[str, Any]:
    """Read Fantech WGP13S D-Input state into normalized commands."""
    pygame.event.pump()
    n_axes = js.get_numaxes()
    n_btns = js.get_numbuttons()

    def axis(idx: int) -> float:
        return apply_deadzone(js.get_axis(idx), deadzone) if idx < n_axes else 0.0

    def btn(idx: int) -> bool:
        return bool(js.get_button(idx)) if idx < n_btns else False

    dpad_y = axis(WGP13S_MAP["axis_dpad_y"])
    if dpad_y == 0.0 and js.get_numhats() > 0:
        _, hat_y = js.get_hat(0)
        # pygame hat Y is +1 up / -1 down, opposite of axis_dpad_y (-1 up / +1 down)
        dpad_y = float(-hat_y)

    return {
        "dx": -axis(WGP13S_MAP["axis_x"]),      # Stick up (-1) -> +X forward
        "dy": -axis(WGP13S_MAP["axis_y"]),      # Stick left (-1) -> +Y left
        "dz": -axis(WGP13S_MAP["axis_z"]),      # Stick up (-1) -> +Z up
        "droll": axis(WGP13S_MAP["axis_roll"]),
        "dpitch": -dpad_y,                      # D-Pad up (-1) -> +Pitch
        "clutch": btn(WGP13S_MAP["btn_clutch"]),
        "slow": btn(WGP13S_MAP["btn_slow"]),
        "gripper_close": btn(WGP13S_MAP["btn_l2"]),
        "gripper_open": btn(WGP13S_MAP["btn_r2"]),
        "relatch": btn(WGP13S_MAP["btn_relatch"]),
        "home": btn(WGP13S_MAP["btn_home"]),
        "quit": btn(WGP13S_MAP["btn_a"]) and btn(WGP13S_MAP["btn_b"]),
    }


def temp_style(temp_c: float | None) -> tuple[str, str]:
    """Return formatted temperature string and Rich color style."""
    if temp_c is None:
        return "--", "dim"
    if temp_c >= 65.0:
        return f"{temp_c:.0f}°C", "bold red"
    if temp_c >= 50.0:
        return f"{temp_c:.0f}°C", "yellow"
    return f"{temp_c:.0f}°C", "green"


def status_style(status_code: int | None) -> tuple[str, str]:
    """Decode Feetech STS3215 Status byte (addr 65) into label and Rich style."""
    if status_code is None:
        return "--", "dim"
    if status_code == 0:
        return "OK", "green"
    flags = []
    if status_code & 0x01:
        flags.append("VOLT")
    if status_code & 0x02:
        flags.append("SENSOR")
    if status_code & 0x04:
        flags.append("TEMP")
    if status_code & 0x08:
        flags.append("CURRENT")
    if status_code & 0x20:
        flags.append("OVERLOAD")
    label = "+".join(flags) if flags else f"FAULT(0x{status_code:02X})"
    return label, "bold red"


def render_dashboard(
    *,
    mode_label: str,
    js_name: str,
    state_label: str,
    clutch: bool,
    slow: bool,
    current_q: dict[str, float],
    target_q: dict[str, float],
    limits_deg: dict[str, tuple[float, float]],
    temps_c: dict[str, float | None],
    statuses: dict[str, int | None] | None = None,
    ee_pose: np.ndarray,
    loop_hz: float,
    limit_joints: set[str] | None = None,
) -> Layout:
    """Build the Rich Live dashboard layout."""
    layout = Layout()
    layout.split_column(
        Layout(name="header", size=3),
        Layout(name="body"),
    )
    layout["body"].split_row(
        Layout(name="telemetry", ratio=3),
        Layout(name="legend", ratio=2),
    )

    xyz = ee_pose[:3, 3]
    rpy_deg = np.rad2deg(Rotation.matrix_to_euler_xyz(ee_pose[:3, :3])).ravel()
    clutch_txt = "[bold green]ENGAGED[/]" if clutch else "[dim]DISENGAGED (Hold L1)[/]"
    slow_txt = " [bold cyan][PRECISION 0.3x][/]" if slow else ""
    header_text = Text.from_markup(
        f"[bold]{mode_label}[/] | Controller: [cyan]{js_name}[/] | "
        f"State: [bold yellow]{state_label}[/] | Clutch: {clutch_txt}{slow_txt} | "
        f"EE: ({xyz[0]:+.3f}, {xyz[1]:+.3f}, {xyz[2]:+.3f}) m  "
        f"RPY: ({rpy_deg[0]:+.1f}, {rpy_deg[1]:+.1f}, {rpy_deg[2]:+.1f})° | {loop_hz:.0f} Hz"
    )
    layout["header"].update(Panel(header_text, border_style="blue"))

    motor_table = Table(title="SO-101 Motors & Calibrated Limits", expand=True)
    motor_table.add_column("ID", justify="right", style="dim", width=3)
    motor_table.add_column("Joint", style="bold")
    motor_table.add_column("Current", justify="right")
    motor_table.add_column("Target", justify="right")
    motor_table.add_column("Min / Max", justify="right", style="dim")
    motor_table.add_column("Temp", justify="right")
    motor_table.add_column("Status", justify="right")

    at_limit = limit_joints or set()
    status_map = statuses or {}
    for name in ALL_MOTORS:
        cur = current_q.get(name, 0.0)
        tgt = target_q.get(name, 0.0)
        if name == "gripper":
            lim_str = "0.0 / 100.0 %"
            cur_str, tgt_str = f"{cur:6.1f}%", f"{tgt:6.1f}%"
        else:
            lo, hi = limits_deg.get(name, (-180.0, 180.0))
            lim_str = f"{lo:+.1f}° / {hi:+.1f}°"
            cur_str, tgt_str = f"{cur:+6.2f}°", f"{tgt:+6.2f}°"
        t_str, t_style = temp_style(temps_c.get(name))
        s_code = status_map.get(name)
        s_str, s_style = status_style(s_code)
        has_fault = s_code is not None and s_code != 0
        if name in at_limit or has_fault:
            joint_cell = f"[bold red]{name}[/]"
            cur_cell = f"[bold red]{cur_str}[/]"
            tgt_cell = f"[bold red]{tgt_str}[/]"
            lim_cell = f"[bold red]{lim_str}[/]"
        else:
            joint_cell = name
            cur_cell = cur_str
            tgt_cell = tgt_str
            lim_cell = lim_str
        motor_table.add_row(
            str(MOTOR_IDS[name]),
            joint_cell,
            cur_cell,
            tgt_cell,
            lim_cell,
            f"[{t_style}]{t_str}[/]",
            f"[{s_style}]{s_str}[/]",
        )
    layout["telemetry"].update(Panel(motor_table, border_style="green"))

    legend_table = Table(title="Fantech WGP13S (D-Input) Bindings", expand=True)
    legend_table.add_column("Input", style="cyan")
    legend_table.add_column("Action", style="bold")
    legend_table.add_column("Details", style="dim")
    for b in WGP13S_LEGEND:
        legend_table.add_row(b.control, b.action, b.details)
    layout["legend"].update(Panel(legend_table, border_style="magenta"))

    return layout


def run_teleop(args: argparse.Namespace) -> None:
    limits_deg = load_lerobot_joint_limits_deg(args.calib_json)
    kinematics = build_kinematics(args.urdf, limits_deg)
    js = init_joystick(args.joystick_index)

    robot: SO101Follower | None = None
    if not args.dry_run:
        cfg = SO101FollowerConfig(
            port=args.port,
            id=args.robot_id,
            calibration_dir=args.calib_json.parent,
            use_degrees=True,
        )
        robot = SO101Follower(cfg)
        robot.connect(calibrate=False)

    def read_robot_q() -> dict[str, float]:
        if robot is None:
            return dict(DEFAULT_HOME_POSE_DEG)
        obs = robot.get_observation()
        return {name: float(obs[f"{name}.pos"]) for name in ALL_MOTORS}

    def send_robot_q(q_deg: dict[str, float]) -> None:
        if robot is not None:
            robot.send_action({f"{name}.pos": float(q_deg[name]) for name in ALL_MOTORS})

    def read_register_map(reg_name: str, cast_fn) -> dict[str, Any]:
        if robot is None:
            return {name: None for name in ALL_MOTORS}
        try:
            raw = robot.bus.sync_read(reg_name, normalize=False)
            return {name: cast_fn(raw[name]) if name in raw else None for name in ALL_MOTORS}
        except Exception:
            out: dict[str, Any] = {}
            for name in ALL_MOTORS:
                try:
                    out[name] = cast_fn(robot.bus.read(reg_name, name, normalize=False))
                except Exception:
                    out[name] = None
            return out

    current_q = clamp_joints(read_robot_q(), limits_deg)
    target_q = dict(current_q)
    home_q = clamp_joints(DEFAULT_HOME_POSE_DEG, limits_deg)

    q_arm_vec = np.array([current_q[j] for j in ARM_JOINTS], dtype=float)
    target_ee = kinematics.forward_kinematics(q_arm_vec)

    homing_active = True
    prev_clutch = False
    prev_home_btn = False
    prev_relatch_btn = False
    temps_c: dict[str, float | None] = {name: None for name in ALL_MOTORS}
    statuses: dict[str, int | None] = {name: None for name in ALL_MOTORS}
    dt_target = 1.0 / args.hz
    tick = 0
    loop_hz = float(args.hz)

    mode_label = "DRY-RUN (No Hardware)" if args.dry_run else f"LIVE ({args.port})"

    try:
        with Live(refresh_per_second=15, screen=True) as live:
            while True:
                t0 = time.perf_counter()
                cmd = read_wgp13s(js, args.deadzone)
                if cmd["quit"]:
                    break

                if not args.dry_run:
                    current_q = read_robot_q()

                # Rising-edge Home trigger
                if cmd["home"] and not prev_home_btn:
                    homing_active = True
                prev_home_btn = cmd["home"]

                # Rising-edge Re-latch trigger
                if cmd["relatch"] and not prev_relatch_btn:
                    target_q = clamp_joints(current_q, limits_deg)
                    q_arm_vec = np.array([target_q[j] for j in ARM_JOINTS], dtype=float)
                    target_ee = kinematics.forward_kinematics(q_arm_vec)
                prev_relatch_btn = cmd["relatch"]

                state_label = "IDLE"
                limit_joints: set[str] = set()
                if homing_active:
                    state_label = "HOMING"
                    max_step = args.home_speed * dt_target
                    done = True
                    next_q = dict(target_q)
                    for name in ALL_MOTORS:
                        diff = home_q[name] - target_q[name]
                        if abs(diff) > 0.25:
                            done = False
                            step = float(np.clip(diff, -max_step, max_step))
                            next_q[name] = target_q[name] + step
                        else:
                            next_q[name] = home_q[name]
                    target_q = clamp_joints(next_q, limits_deg)
                    send_robot_q(target_q)
                    if args.dry_run:
                        current_q = dict(target_q)
                    q_arm_vec = np.array([target_q[j] for j in ARM_JOINTS], dtype=float)
                    target_ee = kinematics.forward_kinematics(q_arm_vec)
                    if done:
                        homing_active = False

                elif cmd["clutch"]:
                    state_label = "TELEOP"
                    if not prev_clutch:
                        # Latch current FK pose on clutch press so arm never jumps
                        target_q = clamp_joints(current_q, limits_deg)
                        q_arm_vec = np.array([target_q[j] for j in ARM_JOINTS], dtype=float)
                        target_ee = kinematics.forward_kinematics(q_arm_vec)

                    scale = 0.3 if cmd["slow"] else 1.0
                    pos_step = args.linear_speed * scale * dt_target
                    rot_step = math.radians(args.angular_speed * scale * dt_target)

                    target_ee = target_ee.copy()
                    # Cylindrical (R, theta, Z) update so Left/Right sweeps in a circle around base
                    r_curr = math.hypot(float(target_ee[0, 3]), float(target_ee[1, 3]))
                    theta_curr = math.atan2(float(target_ee[1, 3]), float(target_ee[0, 3]))
                    r_new = float(np.clip(r_curr + cmd["dx"] * pos_step, 0.06, 0.38))
                    dtheta = cmd["dy"] * rot_step
                    theta_new = theta_curr + dtheta

                    target_ee[0, 3] = r_new * math.cos(theta_new)
                    target_ee[1, 3] = r_new * math.sin(theta_new)
                    target_ee[2, 3] += cmd["dz"] * pos_step

                    if abs(dtheta) > 1e-9:
                        target_ee[:3, :3] = (
                            Rotation.from_rotvec(np.array([0.0, 0.0, dtheta], dtype=float)).as_matrix()
                            @ target_ee[:3, :3]
                        )

                    # Roll (wrist_roll) rotates around gripper_frame_link's local -Z axis
                    if abs(cmd["droll"]) > 1e-9:
                        target_ee[:3, :3] = (
                            target_ee[:3, :3]
                            @ Rotation.from_rotvec(np.array([0.0, 0.0, -cmd["droll"] * rot_step], dtype=float)).as_matrix()
                        )

                    q_guess = np.array([target_q[j] for j in ARM_JOINTS], dtype=float)
                    q_sol = kinematics.inverse_kinematics(
                        current_joint_pos=q_guess,
                        desired_ee_pose=target_ee,
                        position_weight=1.0,
                        orientation_weight=0.5,
                        max_iters=8,
                    )

                    next_q = dict(target_q)
                    for i, name in enumerate(ARM_JOINTS):
                        delta = float(np.clip(q_sol[i] - target_q[name], -args.max_step_deg, args.max_step_deg))
                        next_q[name] = target_q[name] + delta

                    # Direct wrist_flex control from D-Pad Up/Down (dpitch), then sync target_ee via FK
                    if abs(cmd["dpitch"]) > 1e-9:
                        wrist_step_deg = cmd["dpitch"] * args.angular_speed * scale * dt_target
                        next_q["wrist_flex"] = target_q["wrist_flex"] - wrist_step_deg

                    grip_delta = (float(cmd["gripper_open"]) - float(cmd["gripper_close"])) * args.gripper_speed * dt_target
                    next_q["gripper"] = target_q["gripper"] + grip_delta

                    target_q = clamp_joints(next_q, limits_deg)
                    if abs(cmd["dpitch"]) > 1e-9:
                        q_arm_vec = np.array([target_q[j] for j in ARM_JOINTS], dtype=float)
                        target_ee = kinematics.forward_kinematics(q_arm_vec)
                    send_robot_q(target_q)
                    if args.dry_run:
                        current_q = dict(target_q)

                prev_clutch = cmd["clutch"]

                # Poll motor temperatures & status flags at ~4 Hz to avoid slowing down the control loop
                if tick % max(1, int(args.hz // 4)) == 0:
                    temps_c = read_register_map("Present_Temperature", float)
                    statuses = read_register_map("Status", int)

                q_disp = np.array([current_q[j] for j in ARM_JOINTS], dtype=float)
                ee_disp = kinematics.forward_kinematics(q_disp)
                live.update(
                    render_dashboard(
                        mode_label=mode_label,
                        js_name=js.get_name(),
                        state_label=state_label,
                        clutch=cmd["clutch"],
                        slow=cmd["slow"],
                        current_q=current_q,
                        target_q=target_q,
                        limits_deg=limits_deg,
                        temps_c=temps_c,
                        statuses=statuses,
                        ee_pose=ee_disp,
                        loop_hz=loop_hz,
                        limit_joints=limit_joints,
                    )
                )

                tick += 1
                elapsed = time.perf_counter() - t0
                if elapsed < dt_target:
                    time.sleep(dt_target - elapsed)
                dt_actual = time.perf_counter() - t0
                if dt_actual > 0:
                    loop_hz = 0.9 * loop_hz + 0.1 * (1.0 / dt_actual)
    except KeyboardInterrupt:
        pass
    finally:
        if robot is not None and robot.is_connected:
            robot.disconnect()
        pygame.quit()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Fantech WGP13S (D-Input) IK teleop for SO-101 with LeRobot joint limits & CLI."
    )
    parser.add_argument("--port", default="/dev/ttyACM0", help="SO-101 serial port (e.g. /dev/ttyACM0)")
    parser.add_argument("--robot-id", default="so101_follower", help="LeRobot calibration robot ID")
    parser.add_argument("--calib-json", type=Path, default=DEFAULT_CALIB_JSON, help="LeRobot calibration JSON")
    parser.add_argument("--urdf", type=Path, default=DEFAULT_URDF, help="Path to SO-101 URDF")
    parser.add_argument(
        "--joystick-index",
        type=int,
        default=None,
        help="Pygame joystick index (default: auto-select, skipping LED/RGB HID devices)",
    )
    parser.add_argument("--list-joysticks", action="store_true", help="List detected joysticks and exit")
    parser.add_argument("--deadzone", type=float, default=0.12, help="Stick deadzone [0..1]")
    parser.add_argument("--hz", type=float, default=30.0, help="Control loop rate (Hz)")
    parser.add_argument("--linear-speed", type=float, default=0.15, help="Max EE linear speed (m/s)")
    parser.add_argument("--angular-speed", type=float, default=60.0, help="Max EE angular speed (deg/s)")
    parser.add_argument("--gripper-speed", type=float, default=60.0, help="Gripper speed (%%/s)")
    parser.add_argument("--home-speed", type=float, default=45.0, help="Homing joint speed (deg/s)")
    parser.add_argument("--max-step-deg", type=float, default=8.0, help="Safety max joint delta per tick (deg)")
    parser.add_argument("--dry-run", action="store_true", help="Run IK + CLI without connecting to robot hardware")
    parser.add_argument("--probe-joystick", action="store_true", help="Print raw joystick axes/buttons/hats and exit")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.list_joysticks:
        list_joysticks()
        return
    if args.probe_joystick:
        probe_joystick(args.joystick_index)
        return
    run_teleop(args)


if __name__ == "__main__":
    main()
