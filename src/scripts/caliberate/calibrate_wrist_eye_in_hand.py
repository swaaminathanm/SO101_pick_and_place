#!/usr/bin/env python3
"""
Automatic wrist-camera hand-eye calibration for the SO-101.

The robot is moved through a set of small, raised poses around a calibration base
pose.  At each pose the script records the measured arm joint angles and a wrist
camera image with the checkerboard visible.  Forward kinematics gives the gripper
pose in the base frame; solvePnP gives the board pose in the camera frame.
cv2.calibrateHandEye then solves the constant camera-to-gripper transform.

The camera prim in the sim is parented under the wrist-roll mesh prim, which is
rotated 180 deg about X relative to `gripper_link`.  The script prints the
hand-eye result relative to `gripper_link` and also converts it into the sim
camera parent frame, so the latter values can be pasted directly into
`WRIST_CAM_POS` / `WRIST_CAM_QUAT` in cameras/camera_rig.py.

Workflow:
  1. Put an 8x5 checkerboard (25 mm squares) flat/rigid on the table so it is
     visible in the wrist camera.
  2. Run this script.  It connects to the SO-101 with torque disabled so you can
     freely position the arm by hand while watching the wrist preview.
     Position the arm/board until the full checkerboard is green, then press
     SPACE.
  3. On SPACE, the script enables torque, locks that current pose `q` as the
     calibration base pose, and moves through the candidate poses automatically.
     Valid samples are saved under out/camera_previews/wrist_handeye/<timestamp>/.
  4. The script solves hand-eye calibration, prints the values to paste into
     camera_rig.py, and then smoothly returns the arm to the sim home pose
     before disconnecting. Make sure the checkerboard is clear of the gripper
     before it descends.

Run:
  /home/swami/miniforge3/envs/lerobot/bin/python src/scripts/other/calibrate_wrist_eye_in_hand.py

Options such as --device, --port, --intrinsics, --cols/--rows and --square-size
are available; see --help.
"""

from __future__ import annotations

import argparse
import json
import sys
import threading
import time
from pathlib import Path
from typing import Any, Optional

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

SRC_DIR = Path(__file__).resolve().parents[2]
PROJECT_ROOT = SRC_DIR.parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from cameras import (  # noqa: E402
    DEFAULT_CAMERA_FPS,
    DEFAULT_WRIST_CALIB_PATH,
    load_camera_intrinsics,
)
from constants import ROBOT_HOME_Q_RAD  # noqa: E402
from scripts.other.apply_lerobot_joint_limits import (  # noqa: E402
    DEFAULT_CALIB_JSON,
    load_lerobot_joint_limits_deg,
)
from scripts.other.deploy_real_so101 import (  # noqa: E402
    action_rad_to_cmd_deg,
    move_smoothly_to_pose,
    obs_deg_to_rad,
    open_camera,
)
from scripts.utils import (  # noqa: E402
    ALL_MOTORS,
    ARM_JOINTS,
    clamp_joints,
)

DEFAULT_URDF = PROJECT_ROOT / "assets" / "config" / "robot.urdf"
WIN_READY = "Wrist Hand-Eye (SPACE: save pose | ENTER: solve | q: quit)"

# Fixed transform of the camera's parent mesh prim
#     gripper_link/wrist_roll_follower_so101_v1
# relative to gripper_link, from assets/so101_new_calib/payloads/base.usda.
# (USD quaternion is w,x,y,z; scipy expects x,y,z,w.)
WRIST_MESH_QUAT_XYZW = (-1.0, 0.0, 0.0, 1.326794859e-6)
WRIST_MESH_TRANSLATION = np.array([8.32667e-17, -0.000218214, 0.000949706], dtype=np.float64)

SUBPIX_CRITERIA = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
MAX_FRAME_AGE_S = 0.5
MAX_REPROJ_PX = 1.4


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Automatic wrist-camera hand-eye calibration for the SO-101."
    )
    parser.add_argument("--port", default="/dev/ttyACM0", help="SO-101 serial port.")
    parser.add_argument("--calib-json", type=Path, default=DEFAULT_CALIB_JSON)
    parser.add_argument("--robot-id", default=None)
    parser.add_argument("--device", default="/dev/video2", help="Wrist V4L2 device.")
    parser.add_argument("--intrinsics", type=Path, default=DEFAULT_WRIST_CALIB_PATH)
    parser.add_argument("--urdf", type=Path, default=DEFAULT_URDF)
    parser.add_argument("--cols", type=int, default=8, help="Checkerboard inner corners horizontally.")
    parser.add_argument("--rows", type=int, default=5, help="Checkerboard inner corners vertically.")
    parser.add_argument("--square-size", type=float, default=0.025, help="Checkerboard square size (m).")
    parser.add_argument("--move-duration", type=float, default=1.0, help="Seconds per move.")
    parser.add_argument("--settle", type=float, default=0.6, help="Seconds to wait after each move.")
    parser.add_argument(
        "--home-duration",
        type=float,
        default=2.5,
        help="Seconds for the smooth final move back to SIM_INIT_POSE_RAD.",
    )
    parser.add_argument("--max-samples", type=int, default=20, help="Stop after this many valid samples.")
    parser.add_argument("--frames-per-pose", type=int, default=5, help="Frames checked per pose.")
    parser.add_argument("--min-board-px", type=float, default=80.0, help="Min checkerboard bbox side (px).")
    parser.add_argument("--out-dir", type=Path, default=PROJECT_ROOT / "out" / "camera_previews" / "wrist_handeye")
    return parser.parse_args()


# Optimal deltas [pan, lift, elbow, wrist_flex] (deg) + wrist_roll deltas (deg)
# around the initial green pose: covers roll, pitch, yaw, and ΔZ.
BASE_VARIANTS_DEG = (
    (0.0, 0.0, 0.0, 0.0),
    (-15.0, 0.0, 0.0, 14.0),
    (15.0, 0.0, 0.0, -14.0),
    (0.0, 0.0, 0.0, 16.0),
    (0.0, 0.0, 0.0, -16.0),
    (0.0, 8.0, -8.0, 0.0),
    (0.0, -6.0, 6.0, 0.0),
    (-12.0, 6.0, -6.0, 10.0),
    (12.0, 6.0, -6.0, -10.0),
)
WRIST_ROLL_DELTAS_DEG = (0.0, -35.0, 35.0)


def candidate_deltas_deg() -> list[tuple[str, np.ndarray]]:
    out: list[tuple[str, np.ndarray]] = []
    for roll in WRIST_ROLL_DELTAS_DEG:
        for vi, base in enumerate(BASE_VARIANTS_DEG):
            out.append((f"v{vi}_roll{roll:+.0f}", np.array([*base, roll], dtype=np.float32)))
    return out


def resolve_T_camera_board(
    frame: np.ndarray,
    pattern: tuple[int, int],
    objp: np.ndarray,
    K: np.ndarray,
    dist: np.ndarray,
    max_reproj_px: float,
    min_board_px: float,
) -> tuple[Optional[np.ndarray], Optional[float], Optional[np.ndarray], str]:
    """Finds the checkerboard and returns (T_camera_board, rms_px, corners, '') or (None, None, None, reason)."""
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    corners = None
    found = False
    for flags in (
        cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE | cv2.CALIB_CB_FAST_CHECK,
        0,
    ):
        if flags:
            found, corners = cv2.findChessboardCorners(gray, pattern, None, flags=flags)
        else:
            found, corners = cv2.findChessboardCorners(gray, pattern, None)
        if found:
            break
    if not found or corners is None:
        return None, None, None, "no corners found"

    corners = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), SUBPIX_CRITERIA)
    pts = corners.reshape(-1, 2)
    span_x = float(pts[:, 0].max() - pts[:, 0].min())
    span_y = float(pts[:, 1].max() - pts[:, 1].min())
    if span_x < min_board_px or span_y < min_board_px:
        return None, None, None, f"too small ({span_x:.0f}x{span_y:.0f} < {min_board_px:.0f} px)"

    ok, rvec, tvec = cv2.solvePnP(objp, corners, K, dist, flags=cv2.SOLVEPNP_ITERATIVE)
    if not ok:
        return None, None, None, "solvePnP failed"
    proj, _ = cv2.projectPoints(objp, rvec, tvec, K, dist)
    err = corners.reshape(-1, 2) - proj.reshape(-1, 2)
    rms = float(np.sqrt(np.mean(np.sum(err * err, axis=1))))
    if rms > max_reproj_px:
        return None, None, None, f"high reproj rms ({rms:.2f} > {max_reproj_px:.2f} px)"

    R_cam_board, _ = cv2.Rodrigues(rvec)
    T_camera_board = make_T(R_cam_board, tvec.reshape(3))
    return T_camera_board, rms, corners, ""


class LatestFrameCapture:
    """Continuously drains the VideoCapture so `read()` always returns a current frame."""

    def __init__(self, cap: cv2.VideoCapture):
        self.cap = cap
        self._lock = threading.Lock()
        self._frame: Optional[np.ndarray] = None
        self._stamp = 0.0
        self._stop = False
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self) -> None:
        while not self._stop:
            ok, frame = self.cap.read()
            if not ok:
                time.sleep(0.005)
                continue
            with self._lock:
                self._frame = frame
                self._stamp = time.monotonic()

    def read(self) -> tuple[bool, Optional[np.ndarray]]:
        ok, frame, _ = self.read_with_age()
        return ok, frame

    def read_with_age(self) -> tuple[bool, Optional[np.ndarray], float]:
        with self._lock:
            if self._frame is None:
                return False, None, float("inf")
            return True, self._frame.copy(), time.monotonic() - self._stamp

    def stop(self) -> None:
        self._stop = True
        self._thread.join(timeout=1.0)


def show_preview_frame(
    frame: np.ndarray,
    pattern: tuple[int, int],
    corners: Optional[np.ndarray],
    status: str,
    color: tuple[int, int, int],
) -> int:
    """Renders the wrist preview with optional detected corners and status HUD; returns key."""
    vis = frame.copy()
    if corners is not None:
        cv2.drawChessboardCorners(vis, pattern, corners, True)
    vis = cv2.resize(vis, (960, 540), interpolation=cv2.INTER_AREA)
    cv2.putText(vis, status, (12, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 0, 0), 5, cv2.LINE_AA)
    cv2.putText(vis, status, (12, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.65, color, 2, cv2.LINE_AA)
    cv2.imshow(WIN_READY, vis)
    return cv2.waitKey(1) & 0xFF


def wait_for_board(
    cap: LatestFrameCapture,
    pattern: tuple[int, int],
    objp: np.ndarray,
    K: np.ndarray,
    dist: np.ndarray,
    args: argparse.Namespace,
) -> bool:
    """Shows the wrist view and waits until SPACE is pressed with a valid board."""
    cv2.namedWindow(WIN_READY, cv2.WINDOW_NORMAL)
    print(
        "Position the checkerboard so the full board is visible in the wrist camera. "
        "Press SPACE to start, q/ESC to quit."
    )
    while True:
        ok, frame = cap.read()
        if not ok or frame is None:
            continue
        T_cam_board, rms, corners, reason = resolve_T_camera_board(
            frame, pattern, objp, K, dist, MAX_REPROJ_PX, args.min_board_px
        )
        if T_cam_board is not None and rms is not None:
            status = f"Board detected (rms {rms:.2f} px) - press SPACE to start"
            color = (0, 220, 0)
        else:
            status = f"Rejected ({reason}) - adjust board/arm"
            color = (0, 0, 255)
        key = show_preview_frame(frame, pattern, corners, status, color)
        if key in (ord("q"), 27):
            return False
        if key == 32 and T_cam_board is not None:
            return True


def read_joint_degrees(robot) -> dict[str, float]:
    obs = robot.get_observation()
    return {name: float(obs[f"{name}.pos"]) for name in ALL_MOTORS}


def wait_for_stable_pose(
    robot, max_wait_s: float = 2.0, tol_deg: float = 0.3, interval_s: float = 0.15
) -> dict[str, float]:
    """Waits until the measured arm joints stop changing."""
    prev = read_joint_degrees(robot)
    started = time.monotonic()
    while time.monotonic() - started < max_wait_s:
        time.sleep(interval_s)
        cur = read_joint_degrees(robot)
        max_delta = max(abs(cur[name] - prev[name]) for name in ARM_JOINTS)
        prev = cur
        if max_delta <= tol_deg:
            return cur
    return prev


def current_command(robot, limits_deg: dict) -> dict[str, float]:
    return clamp_joints(read_joint_degrees(robot), limits_deg)


def move_to_pose_rad(
    robot, target_rad: np.ndarray, limits_deg: dict, duration_s: float, apply_sim_offset: bool = False
) -> None:
    start = current_command(robot, limits_deg)
    goal = clamp_joints(
        action_rad_to_cmd_deg(np.asarray(target_rad, dtype=np.float32), limits_deg, apply_sim_offset=apply_sim_offset),
        limits_deg,
    )
    move_smoothly_to_pose(robot, start, goal, duration_s=duration_s, fps=30)


def return_home_smoothly(robot, limits_deg: dict, duration_s: float, settle_s: float) -> None:
    """Smoothly moves the arm to ROBOT_HOME_Q_RAD and lets it settle."""
    move_to_pose_rad(robot, ROBOT_HOME_Q_RAD, limits_deg, duration_s, apply_sim_offset=False)
    time.sleep(settle_s)
    wait_for_stable_pose(robot, max_wait_s=1.5)


def make_T(R: np.ndarray, t: np.ndarray) -> np.ndarray:
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = np.asarray(t, dtype=np.float64).reshape(3)
    return T


def consistency(
    T_base_gripper_list: list[np.ndarray],
    T_camera_board_list: list[np.ndarray],
    T_gripper_camera: np.ndarray,
) -> tuple[float, float, float, float]:
    """Returns (trans_rms_mm, rot_rms_deg, max_trans_mm, max_rot_deg) for T_base_board."""
    Ts = np.stack(T_base_gripper_list) @ T_gripper_camera @ np.stack(T_camera_board_list)
    tvecs = Ts[:, :3, 3]
    rots = Rotation.from_matrix(Ts[:, :3, :3])

    dt_mm = np.linalg.norm(tvecs - tvecs.mean(axis=0), axis=1) * 1000.0
    angles_deg = np.degrees((rots.mean().inv() * rots).magnitude())
    return (
        float(np.sqrt(np.mean(dt_mm * dt_mm))),
        float(np.sqrt(np.mean(angles_deg * angles_deg))),
        float(dt_mm.max()),
        float(angles_deg.max()),
    )


def resolve_T_gripper_camera(
    T_base_gripper_list: list[np.ndarray],
    T_camera_board_list: list[np.ndarray],
) -> tuple[np.ndarray, dict[str, Any], list[dict[str, Any]]]:
    """Runs cv2.calibrateHandEye with several methods and returns (best_T_gripper_camera, best_info, results)."""
    methods = (
        ("TSAI", cv2.CALIB_HAND_EYE_TSAI),
        ("PARK", cv2.CALIB_HAND_EYE_PARK),
        ("HORAUD", cv2.CALIB_HAND_EYE_HORAUD),
        ("ANDREFF", cv2.CALIB_HAND_EYE_ANDREFF),
        ("DANIILIDIS", cv2.CALIB_HAND_EYE_DANIILIDIS),
    )
    Rg = [T[:3, :3] for T in T_base_gripper_list]
    tg = [T[:3, 3].reshape(3, 1) for T in T_base_gripper_list]
    Rt = [T[:3, :3] for T in T_camera_board_list]
    tt = [T[:3, 3].reshape(3, 1) for T in T_camera_board_list]

    results: list[dict[str, Any]] = []
    for name, method in methods:
        try:
            R_cg, t_cg = cv2.calibrateHandEye(Rg, tg, Rt, tt, method=method)
        except cv2.error as exc:
            print(f"  {name:10s}: failed ({exc})")
            continue
        T_gripper_camera = make_T(R_cg, t_cg)
        tr, rr, mt, mr = consistency(T_base_gripper_list, T_camera_board_list, T_gripper_camera)
        results.append(
            {
                "method": name,
                "T_gripper_camera": T_gripper_camera,
                "trans_rms_mm": tr,
                "rot_rms_deg": rr,
                "max_trans_mm": mt,
                "max_rot_deg": mr,
            }
        )
        print(
            f"  {name:10s}: trans_rms={tr:.2f} mm, rot_rms={rr:.2f} deg, "
            f"max_trans={mt:.2f} mm, max_rot={mr:.2f} deg"
        )
    if not results:
        raise RuntimeError("All cv2.calibrateHandEye methods failed.")
    best = min(results, key=lambda r: (r["trans_rms_mm"], r["rot_rms_deg"]))
    best_T_gripper_camera = best["T_gripper_camera"]
    return best_T_gripper_camera, best, results


def gripper_to_wrist_mesh_pose(R_gripper_cam_usd: np.ndarray, t_gripper_cam: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Converts a camera pose in gripper_link to the wrist_roll_follower_so101_v1 mesh frame."""
    R_gripper_wrist_mesh = Rotation.from_quat(WRIST_MESH_QUAT_XYZW).as_matrix()  # maps wrist_mesh -> gripper
    R_wrist_mesh_cam = R_gripper_wrist_mesh.T @ R_gripper_cam_usd
    t_wrist_mesh_cam = R_gripper_wrist_mesh.T @ (t_gripper_cam - WRIST_MESH_TRANSLATION)
    quat_wxyz = Rotation.from_matrix(R_wrist_mesh_cam).as_quat(scalar_first=True)
    return t_wrist_mesh_cam, quat_wxyz


def main() -> None:
    args = parse_args()
    K, dist, (img_w, img_h) = load_camera_intrinsics(args.intrinsics)
    pattern = (args.cols, args.rows)
    grid = np.mgrid[0:args.cols, 0:args.rows].T.reshape(-1, 2)
    objp = np.zeros((args.cols * args.rows, 3), dtype=np.float32)
    objp[:, :2] = grid * args.square_size
    if not args.urdf.exists():
        raise FileNotFoundError(f"URDF not found: {args.urdf}")
    if not args.calib_json.exists():
        raise FileNotFoundError(f"LeRobot calibration JSON not found: {args.calib_json}")

    run_dir = args.out_dir / time.strftime("%Y%m%d_%H%M%S")
    run_dir.mkdir(parents=True, exist_ok=True)

    from lerobot.model.kinematics import RobotKinematics
    from lerobot.robots.so_follower import SO101Follower, SO101FollowerConfig

    limits_deg = load_lerobot_joint_limits_deg(args.calib_json)
    kinematics = RobotKinematics(
        str(args.urdf), target_frame_name="gripper_link", joint_names=list(ARM_JOINTS)
    )

    robot = None
    cap = None
    grabber = None
    try:
        print(f"Opening wrist camera {args.device} at {img_w}x{img_h} ...")
        cap = open_camera(args.device, img_w, img_h, DEFAULT_CAMERA_FPS)
        try:
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        except cv2.error:
            pass
        grabber = LatestFrameCapture(cap)
        print(f"Using wrist intrinsics: {args.intrinsics}")

        robot_id = args.robot_id or args.calib_json.stem
        robot = SO101Follower(
            SO101FollowerConfig(
                port=args.port,
                id=robot_id,
                calibration_dir=args.calib_json.parent,
                use_degrees=True,
            )
        )
        robot.connect(calibrate=False)
        print(f"Connected to SO101Follower on {args.port} (id={robot_id}).")

        robot.bus.disable_torque()
        cv2.namedWindow(WIN_READY, cv2.WINDOW_NORMAL)
        samples: list[dict[str, Any]] = []

        print("Torque disabled — place the arm once above the checkerboard until GREEN, then press SPACE to start auto-sweep.")
        if not wait_for_board(grabber, pattern, objp, K, dist, args):
            print("Aborted before recording.")
            return

        q_init_deg = read_joint_degrees(robot)
        base_cmd = clamp_joints(q_init_deg, limits_deg)
        robot.send_action({f"{name}.pos": float(base_cmd[name]) for name in ALL_MOTORS})
        robot.bus.enable_torque()
        current_cmd = dict(base_cmd)

        candidates = candidate_deltas_deg()
        print(f"Auto-sweeping up to {args.max_samples} samples from {len(candidates)} candidate poses...")
        for idx, (label, delta_deg) in enumerate(candidates):
            if len(samples) >= args.max_samples:
                break
            target_cmd = dict(base_cmd)
            for j_idx, name in enumerate(ARM_JOINTS):
                target_cmd[name] = base_cmd[name] + float(delta_deg[j_idx])
            target_cmd = clamp_joints(target_cmd, limits_deg)

            # FK safety check: stay >= 6 cm above table and clear of +Y wall
            arm_deg_chk = np.array([target_cmd[n] for n in ARM_JOINTS], dtype=np.float64)
            T_chk = kinematics.forward_kinematics(arm_deg_chk)
            if float(T_chk[2, 3]) < 0.06 or float(T_chk[1, 3]) > 0.10:
                print(f"[{idx + 1}/{len(candidates)}] {label}: skipped (FK safety z={T_chk[2,3]:.3f}, y={T_chk[1,3]:.3f})")
                continue

            print(f"[{idx + 1}/{len(candidates)}] {label}: moving...")
            current_cmd = move_smoothly_to_pose(robot, current_cmd, target_cmd, duration_s=args.move_duration, fps=30)
            time.sleep(args.settle)
            q_now = wait_for_stable_pose(robot)
            q_arm_deg = np.array([q_now[name] for name in ARM_JOINTS], dtype=np.float64)

            best = None
            last_reason = "no frames"
            frames_checked = 0
            frame_deadline = time.monotonic() + 2.0
            while frames_checked < max(1, args.frames_per_pose) and time.monotonic() < frame_deadline:
                ok, frame, age = grabber.read_with_age()
                if not ok or frame is None or age > MAX_FRAME_AGE_S:
                    time.sleep(0.05)
                    continue
                frames_checked += 1
                T_cam_board, rms, corners, reason = resolve_T_camera_board(
                    frame, pattern, objp, K, dist, MAX_REPROJ_PX, args.min_board_px
                )
                if T_cam_board is not None and rms is not None:
                    status = f"[{idx + 1}/{len(candidates)}] {label} | rms={rms:.2f} px ({len(samples)}/{args.max_samples})"
                    color = (0, 220, 0)
                    if best is None or rms < best[2]:
                        best = (frame.copy(), T_cam_board, rms)
                else:
                    status = f"[{idx + 1}/{len(candidates)}] {label} | {reason}"
                    color = (0, 0, 255)
                    if reason:
                        last_reason = reason
                key = show_preview_frame(frame, pattern, corners, status, color)
                if key in (ord("q"), 27):
                    raise KeyboardInterrupt("Aborted from preview window.")

            if best is None:
                print(f"    skipped ({last_reason})")
                continue

            frame, T_cam_board, rms = best
            img_path = run_dir / f"sample_{len(samples):02d}.png"
            cv2.imwrite(str(img_path), frame)
            samples.append(
                {
                    "label": label,
                    "image": str(img_path),
                    "q_arm_deg": q_arm_deg,
                    "T_camera_board": T_cam_board,
                    "rms_px": rms,
                }
            )
            print(f"    recorded sample {len(samples)}/{args.max_samples} (PnP rms {rms:.2f} px)")

        print("Returning smoothly to start pose...")
        move_smoothly_to_pose(robot, current_cmd, base_cmd, duration_s=args.move_duration, fps=30)
        time.sleep(args.settle)

        if len(samples) < 4:
            raise RuntimeError(
                f"Only {len(samples)} valid samples recorded; at least 4 are needed. "
                "Collect more poses with varied pitch/roll/pan and rerun."
            )

        T_base_gripper_list: list[np.ndarray] = []
        T_camera_board_list: list[np.ndarray] = []
        for s in samples:
            T_base_gripper_list.append(kinematics.forward_kinematics(s["q_arm_deg"]))
            T_camera_board_list.append(s["T_camera_board"])

        print(f"\nSolving hand-eye with {len(samples)} samples...")
        best_T_gripper_camera, best, results = resolve_T_gripper_camera(T_base_gripper_list, T_camera_board_list)

        # best_T_gripper_camera maps OpenCV camera axes -> gripper_link.  Convert to USD camera axes
        # (USD x=right, y=up, z=back; OpenCV x=right, y=down, z=forward).
        R_gripper_cam_usd = best_T_gripper_camera[:3, :3] @ np.diag([1.0, -1.0, -1.0])
        t_gripper_cam = best_T_gripper_camera[:3, 3]
        euler_gripper = Rotation.from_matrix(R_gripper_cam_usd).as_euler("xyz", degrees=True)

        t_wrist_mesh_cam, quat_wrist_mesh_cam = gripper_to_wrist_mesh_pose(
            R_gripper_cam_usd, t_gripper_cam
        )

        print(f"Chosen method: {best['method']}")
        print(
            f"Consistency: trans_rms={best['trans_rms_mm']:.2f} mm, "
            f"rot_rms={best['rot_rms_deg']:.2f} deg, "
            f"max_trans={best['max_trans_mm']:.2f} mm, max_rot={best['max_rot_deg']:.2f} deg"
        )
        print("\nHand-eye result: camera pose relative to URDF gripper_link")
        print(f"  position (m): {np.round(t_gripper_cam, 4).tolist()}")
        print(f"  euler XYZ (deg, USD camera axes): {np.round(euler_gripper, 2).tolist()}")

        if not (
            best["trans_rms_mm"] < 10.0
            and best["rot_rms_deg"] < 3.0
            and best["max_trans_mm"] < 25.0
            and best["max_rot_deg"] < 10.0
        ):
            print(
                "\nWARNING: residuals are too high; these values are NOT reliable."
            )
            print(
                "  Check that the checkerboard stayed fixed and fully visible, and that the "
                "camera frames are current. Re-run the calibration."
            )

        print("The arm will return to the home pose when this run finishes; keep the checkerboard clear.")

        samples_npz = run_dir / "samples.npz"
        np.savez(
            str(samples_npz),
            q_arm_deg=np.stack([s["q_arm_deg"] for s in samples]),
            T_camera_board=np.stack([s["T_camera_board"] for s in samples]),
            rvec=np.stack([cv2.Rodrigues(s["T_camera_board"][:3, :3])[0].reshape(3) for s in samples]),
            tvec=np.stack([s["T_camera_board"][:3, 3] for s in samples]),
            rms_px=np.array([s["rms_px"] for s in samples]),
            labels=np.array([s["label"] for s in samples]),
        )
        result = {
            "method": best["method"],
            "num_samples": len(samples),
            "camera_pose_gripper_link": {
                "position_m": t_gripper_cam.tolist(),
                "euler_xyz_deg_usd": euler_gripper.tolist(),
            },
            "wrist_cam_wrist_mesh": {
                "translation_m": t_wrist_mesh_cam.tolist(),
                "quat_wxyz": quat_wrist_mesh_cam.tolist(),
            },
            "consistency": {
                "trans_rms_mm": best["trans_rms_mm"],
                "rot_rms_deg": best["rot_rms_deg"],
                "max_trans_mm": best["max_trans_mm"],
                "max_rot_deg": best["max_rot_deg"],
            },
            "methods": [
                {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in r.items() if k != "T_gripper_camera"}
                for r in results
            ],
        }
        (run_dir / "result.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
        print(f"\nSaved samples and result to: {run_dir}")
    finally:
        if grabber is not None:
            grabber.stop()
        if cap is not None:
            cap.release()
        cv2.destroyAllWindows()
        if robot is not None and getattr(robot, "is_connected", False):
            try:
                robot.bus.enable_torque()
                print("Returning smoothly to ROBOT_HOME_Q_RAD...")
                return_home_smoothly(robot, limits_deg, args.home_duration, args.settle)
            except KeyboardInterrupt:
                print("Home move interrupted; disconnecting at the current pose.")
            except Exception as exc:
                print(f"Could not return home ({exc}); disconnecting at the current pose.")
            try:
                robot.bus.disable_torque()
            except Exception:
                pass
            robot.disconnect()
            print("Disconnected SO101Follower.")


if __name__ == "__main__":
    main()
