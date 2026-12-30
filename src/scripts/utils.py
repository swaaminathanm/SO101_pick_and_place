"""Shared real SO-101 joint unit conversion and motion helpers."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Dict, Optional, Tuple

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from cameras import (
    DEFAULT_OVERHEAD_CALIB_PATH,
    OVERHEAD_CAM_POS,
    OVERHEAD_CAM_QUAT,
    load_camera_intrinsics,
)
from constants import (
    BIN_HALF_LENGTH,
    BIN_HALF_WIDTH,
    DEFAULT_BIN_POS_MAX,
    DEFAULT_BIN_POS_MIN,
    LEGO_WORKSPACE_POS_MAX,
    LEGO_WORKSPACE_POS_MIN,
    OVERHEAD_CROP_BOX,
    REAL_BIN_ZONE_PX_FULL,
    REAL_TO_SIM_JOINT_OFFSET_RAD,
    WORKSPACE_HEIGHT,
)

ARM_JOINTS: Tuple[str, ...] = (
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_roll",
)
ALL_MOTORS: Tuple[str, ...] = ARM_JOINTS + ("gripper",)


def clamp_joints(
    q_cmd: Dict[str, float],
    limits_deg: Dict[str, Tuple[float, float]],
) -> Dict[str, float]:
    """Clamps arm joint degrees to `limits_deg` and gripper percentage to [0, 100]."""
    out: Dict[str, float] = {}
    for name, val in q_cmd.items():
        if name == "gripper":
            out[name] = float(np.clip(val, 0.0, 100.0))
        elif name in limits_deg:
            lo, hi = limits_deg[name]
            out[name] = float(np.clip(val, lo, hi))
        else:
            out[name] = float(val)
    return out


def gripper_pct_to_deg(
    pct: float,
    limits_deg: Dict[str, Tuple[float, float]],
) -> float:
    """Maps gripper percentage [0, 100]% to calibrated gripper degrees."""
    if "gripper" not in limits_deg:
        return float(np.clip(pct, 0.0, 100.0))
    lo_deg, hi_deg = limits_deg["gripper"]
    return float(lo_deg + np.clip(float(pct), 0.0, 100.0) / 100.0 * (hi_deg - lo_deg))


def gripper_deg_to_pct(
    deg: float,
    limits_deg: Dict[str, Tuple[float, float]],
) -> float:
    """Inverse of `gripper_pct_to_deg`: maps calibrated gripper degrees to [0, 100]%."""
    if "gripper" not in limits_deg:
        return float(np.clip(deg, 0.0, 100.0))
    lo_deg, hi_deg = limits_deg["gripper"]
    span = hi_deg - lo_deg
    if abs(span) < 1e-6:
        return 50.0
    pct = (float(deg) - lo_deg) / span * 100.0
    return float(np.clip(pct, 0.0, 100.0))


def obs_deg_to_rad(
    q_deg: Dict[str, float],
    limits_deg: Dict[str, Tuple[float, float]],
    apply_sim_offset: bool = True,
) -> np.ndarray:
    """Convert SO101Follower observation dict (arm deg, gripper %) to [6] radians (sim space by default)."""
    arm_rad = [np.deg2rad(q_deg[name]) for name in ARM_JOINTS]
    grip_deg = gripper_pct_to_deg(q_deg["gripper"], limits_deg)
    if grip_deg is None:
        grip_deg = q_deg["gripper"]
    q_rad = np.array(arm_rad + [np.deg2rad(grip_deg)], dtype=np.float32)
    return q_rad + REAL_TO_SIM_JOINT_OFFSET_RAD if apply_sim_offset else q_rad


def action_rad_to_cmd_deg(
    action_rad: np.ndarray,
    limits_deg: Dict[str, Tuple[float, float]],
    apply_sim_offset: bool = True,
) -> Dict[str, float]:
    """Convert [6] radian action (sim space by default) to SO101Follower command dict (arm deg, gripper %)."""
    q_rad = np.asarray(action_rad, dtype=np.float32)
    if apply_sim_offset:
        q_rad = q_rad - REAL_TO_SIM_JOINT_OFFSET_RAD
    cmd: Dict[str, float] = {}
    for i, name in enumerate(ARM_JOINTS):
        deg = float(np.rad2deg(q_rad[i]))
        if name in limits_deg:
            lo, hi = limits_deg[name]
            deg = float(np.clip(deg, lo, hi))
        cmd[name] = deg

    grip_deg = float(np.rad2deg(q_rad[5]))
    cmd["gripper"] = gripper_deg_to_pct(grip_deg, limits_deg)
    return cmd


def rate_limit_command(
    target_cmd: Dict[str, float],
    prev_cmd: Dict[str, float],
    max_arm_delta_deg: float,
    max_gripper_delta_pct: float,
) -> Dict[str, float]:
    """Clamp per-step joint delta to prevent sudden jumps on the physical arm."""
    limited: Dict[str, float] = {}
    for name in ARM_JOINTS:
        delta = float(np.clip(target_cmd[name] - prev_cmd[name], -max_arm_delta_deg, max_arm_delta_deg))
        limited[name] = prev_cmd[name] + delta

    grip_delta = float(
        np.clip(target_cmd["gripper"] - prev_cmd["gripper"], -max_gripper_delta_pct, max_gripper_delta_pct)
    )
    limited["gripper"] = float(np.clip(prev_cmd["gripper"] + grip_delta, 0.0, 100.0))
    return limited


def move_smoothly_to_pose(
    robot,
    start_cmd: Dict[str, float],
    goal_cmd: Dict[str, float],
    duration_s: float = 2.0,
    fps: int = 30,
) -> Dict[str, float]:
    """Linearly interpolate robot from `start_cmd` to `goal_cmd` over `duration_s`."""
    steps = max(1, int(duration_s * fps))
    dt = 1.0 / fps
    current = dict(start_cmd)
    for step in range(1, steps + 1):
        t0 = time.monotonic()
        alpha = step / steps
        current = {
            name: start_cmd[name] + alpha * (goal_cmd[name] - start_cmd[name])
            for name in ALL_MOTORS
        }
        if robot is not None:
            robot.send_action({f"{name}.pos": float(current[name]) for name in ALL_MOTORS})
        elapsed = time.monotonic() - t0
        if elapsed < dt:
            time.sleep(dt - elapsed)
    return current


def connect_robot_with_retry(
    robot,
    calibrate: bool = False,
    max_attempts: int = 3,
    retry_delay_s: float = 0.3,
) -> None:
    """Connect to an SO-101 robot, retrying transient Feetech bus timeouts."""
    for attempt in range(1, max_attempts + 1):
        try:
            robot.connect(calibrate=calibrate)
            return
        except ConnectionError as exc:
            if attempt == max_attempts:
                raise
            print(f"Connect attempt {attempt} timed out ({exc}); retrying...")
            try:
                robot.bus.disconnect()
            except Exception:
                pass
            time.sleep(retry_delay_s)


def open_camera(device: str, width: int, height: int, fps: int) -> cv2.VideoCapture:
    """Opens a V4L2 camera device configured for MJPG at the requested resolution and FPS."""
    cap = cv2.VideoCapture(device, cv2.CAP_V4L2)
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    cap.set(cv2.CAP_PROP_FPS, fps)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open camera device: {device}")
    return cap


def _project_world_rect(
    x_min: float,
    y_min: float,
    x_max: float,
    y_max: float,
    z: float,
    calib_path: Path = DEFAULT_OVERHEAD_CALIB_PATH,
    crop_box: Tuple[int, int, int, int] = OVERHEAD_CROP_BOX,
) -> np.ndarray:
    """Projects a 3D world-frame XY rectangle at height z into cropped undistorted pixels."""
    K, _, _ = load_camera_intrinsics(calib_path)
    R_world_cam_usd = Rotation.from_quat(OVERHEAD_CAM_QUAT, scalar_first=True).as_matrix()
    R_world_cam_cv = R_world_cam_usd @ np.diag([1.0, -1.0, -1.0])
    R_cam_world = R_world_cam_cv.T
    tvec = (-R_cam_world @ OVERHEAD_CAM_POS.astype(np.float64)).reshape(3, 1)
    rvec, _ = cv2.Rodrigues(R_cam_world)

    corners_3d = np.array(
        [[x_min, y_min, z], [x_max, y_min, z], [x_max, y_max, z], [x_min, y_max, z]],
        dtype=np.float64,
    )
    pts_2d, _ = cv2.projectPoints(corners_3d, rvec, tvec, K, np.zeros(5))
    return pts_2d.reshape(-1, 2) - np.array([crop_box[0], crop_box[1]], dtype=np.float64)


def compute_brick_box_poly(
    calib_path: Path = DEFAULT_OVERHEAD_CALIB_PATH,
    crop_box: Tuple[int, int, int, int] = OVERHEAD_CROP_BOX,
) -> np.ndarray:
    """Projects the 3D brick sampling bounds into cropped undistorted pixels."""
    x_min, y_min, _ = [float(v) for v in LEGO_WORKSPACE_POS_MIN]
    x_max, y_max, _ = [float(v) for v in LEGO_WORKSPACE_POS_MAX]
    return _project_world_rect(x_min, y_min, x_max, y_max, float(WORKSPACE_HEIGHT), calib_path, crop_box)


def compute_bin_box_poly(
    calib_path: Path = DEFAULT_OVERHEAD_CALIB_PATH,
    crop_box: Tuple[int, int, int, int] = OVERHEAD_CROP_BOX,
) -> np.ndarray:
    """Projects the 3D bin placement footprint (Yaw=90 deg) into cropped undistorted pixels."""
    x_min = float(DEFAULT_BIN_POS_MIN[0]) - float(BIN_HALF_WIDTH)
    y_min = float(DEFAULT_BIN_POS_MIN[1]) - float(BIN_HALF_LENGTH)
    x_max = float(DEFAULT_BIN_POS_MAX[0]) + float(BIN_HALF_WIDTH)
    y_max = float(DEFAULT_BIN_POS_MAX[1]) + float(BIN_HALF_LENGTH)
    return _project_world_rect(x_min, y_min, x_max, y_max, float(WORKSPACE_HEIGHT), calib_path, crop_box)


def draw_bin_overlay(
    img: np.ndarray,
    brick_poly_ref: Optional[np.ndarray] = None,
    crop_box: Tuple[int, int, int, int] = OVERHEAD_CROP_BOX,
    bin_zone_full_px: Tuple[int, int, int, int] = REAL_BIN_ZONE_PX_FULL,
    bin_poly_ref: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Draws the 3D-projected BIN box, BRICK ZONE box, and pixel number-line rulers."""
    del bin_zone_full_px  # Kept for caller compatibility; BIN is projected from 3D world bounds.
    out = img.copy()
    ref_crop_w = crop_box[2] - crop_box[0]
    ref_crop_h = crop_box[3] - crop_box[1]
    sx = out.shape[1] / ref_crop_w
    sy = out.shape[0] / ref_crop_h

    if bin_poly_ref is None:
        bin_poly_ref = compute_bin_box_poly(crop_box=crop_box)
    bin_pts = np.round(bin_poly_ref * np.array([sx, sy])).astype(int)
    cv2.polylines(out, [bin_pts], True, (0, 255, 0), 3, cv2.LINE_AA)
    cv2.putText(
        out,
        "BIN",
        (int(bin_pts[:, 0].min()), max(25, int(bin_pts[:, 1].min()) - 10)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.9,
        (0, 255, 0),
        2,
        cv2.LINE_AA,
    )

    if brick_poly_ref is None:
        brick_poly_ref = compute_brick_box_poly(crop_box=crop_box)
    brick_pts = np.round(brick_poly_ref * np.array([sx, sy])).astype(int)
    cv2.polylines(out, [brick_pts], True, (0, 140, 255), 3, cv2.LINE_AA)
    lbl_x = int(brick_pts[:, 0].min())
    lbl_y = max(45, int(brick_pts[:, 1].min()) - 10)
    cv2.putText(
        out,
        "BRICK ZONE",
        (lbl_x, lbl_y),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 140, 255),
        2,
        cv2.LINE_AA,
    )

    h, w = out.shape[:2]
    ruler_color = (0, 220, 255)
    cv2.line(out, (0, 0), (w - 1, 0), ruler_color, 1)
    cv2.line(out, (0, 0), (0, h - 1), ruler_color, 1)
    for x in range(0, w, 50):
        is_major = x % 100 == 0
        tick_len = 12 if is_major else 6
        cv2.line(out, (x, 0), (x, tick_len), ruler_color, 1)
        if is_major and x > 0:
            cv2.putText(out, str(x), (x - 14, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.45, ruler_color, 1, cv2.LINE_AA)
    for y in range(0, h, 50):
        is_major = y % 100 == 0
        tick_len = 12 if is_major else 6
        cv2.line(out, (0, y), (tick_len, y), ruler_color, 1)
        if is_major and y > 0:
            cv2.putText(out, str(y), (16, y + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.45, ruler_color, 1, cv2.LINE_AA)
    return out
