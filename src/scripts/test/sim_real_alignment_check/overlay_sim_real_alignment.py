#!/usr/bin/env python3
"""
Transparently overlay live overhead (/dev/video0) and wrist (/dev/video2) feeds
onto Isaac Sim home-pose reference images after moving the physical SO-101 to home.

Workflow:
  1. Run live overlay using existing sim reference views:
       /home/swami/miniforge3/envs/lerobot/bin/python src/scripts/test/sim_real_alignment_check/overlay_sim_real_alignment.py
  2. Re-capture sim reference views automatically before starting overlay:
       /home/swami/miniforge3/envs/lerobot/bin/python src/scripts/test/sim_real_alignment_check/overlay_sim_real_alignment.py --recapture

Controls in OpenCV window:
  Trackbar / '+' / '-' : Adjust live-camera alpha (0% = pure sim, 100% = pure real)
  '0' / '5' / '1'      : Jump alpha to 0% (sim), 50% (blend), 100% (real)
  'd'                  : Toggle alpha-blend vs. absdiff alignment mode
  's'                  : Save current overlay & live snapshots to out/camera_previews/
  'q' / ESC            : Quit
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Tuple

import cv2
import numpy as np

SRC_DIR = Path(__file__).resolve().parents[3]
REPO_ROOT = SRC_DIR.parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from cameras import (  # noqa: E402
    DEFAULT_CAMERA_FPS,
    DEFAULT_CAMERA_RESOLUTION,
    DEFAULT_OVERHEAD_CALIB_PATH,
    DEFAULT_WRIST_CALIB_PATH,
    OverheadImagePreprocessor,
    WristImagePreprocessor,
)
from constants import REAL_TO_SIM_JOINT_OFFSET_RAD, ROBOT_HOME_Q_RAD  # noqa: E402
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
from scripts.utils import ALL_MOTORS, ARM_JOINTS, clamp_joints, connect_robot_with_retry  # noqa: E402

WIN_OVERLAY = "Sim-Real Alignment (Overhead | Wrist)"
TRACKBAR_OVERHEAD = "Overhead Alpha %"
TRACKBAR_WRIST = "Wrist Alpha %"
CAPTURE_SCRIPT = Path(__file__).resolve().parent / "capture_sim_home_views.py"


def run_sim_capture(out_dir: Path) -> None:
    """Invoke `capture_sim_home_views.py --headless` via `run.sh` in a clean environment."""
    run_sh = REPO_ROOT / "run.sh"
    env = os.environ.copy()
    for var in ("PYTHONPATH", "PYTHONHOME", "CONDA_PREFIX", "CONDA_DEFAULT_ENV", "CONDA_SHLVL"):
        env.pop(var, None)
    cmd = [
        str(run_sh),
        str(CAPTURE_SCRIPT),
        "--headless",
        "--out-dir",
        str(out_dir),
    ]
    print(f"Capturing Isaac Sim home views: {' '.join(cmd)}")
    subprocess.run(cmd, cwd=str(REPO_ROOT), env=env, check=True)


def load_and_match_sim_image(path: Path, target_wh: Tuple[int, int]) -> np.ndarray:
    """Load a BGR sim reference image and resize to match `target_wh` (width, height)."""
    if not path.exists():
        raise FileNotFoundError(
            f"Sim reference image not found: {path}\n"
            "Generate it first with:\n"
            "  ./run.sh src/scripts/test/sim_real_alignment_check/capture_sim_home_views.py --headless"
        )
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        raise RuntimeError(f"Failed to read sim reference image: {path}")
    w, h = target_wh
    if (img.shape[1], img.shape[0]) != (w, h):
        img = cv2.resize(img, (w, h), interpolation=cv2.INTER_LINEAR)
    return img


def trim_arm_to_pose(
    robot,
    q_ref: np.ndarray,
    limits_deg: dict,
    gain: float = 0.8,
    tol_deg: float = 0.5,
    max_iters: int = 12,
    settle_s: float = 0.25,
) -> None:
    """Closed-loop trims the arm commands until measured joints match `q_ref` (radians)."""
    q_ref = np.asarray(q_ref, dtype=np.float32)
    cmd = clamp_joints(action_rad_to_cmd_deg(q_ref, limits_deg), limits_deg)
    n_arm = len(ARM_JOINTS)
    for it in range(max_iters):
        time.sleep(settle_s)
        obs = robot.get_observation()
        q_meas = obs_deg_to_rad(
            {name: float(obs[f"{name}.pos"]) for name in ALL_MOTORS}, limits_deg
        )
        err_deg = np.rad2deg(q_ref[:n_arm] - q_meas[:n_arm])
        max_err = float(np.max(np.abs(err_deg)))
        print(
            f"  trim iter {it + 1}: max |err| = {max_err:.2f} deg, "
            f"err(deg) = {np.round(err_deg, 2).tolist()}"
        )
        if max_err <= tol_deg:
            break
        for i, name in enumerate(ARM_JOINTS):
            lo, hi = limits_deg[name]
            cmd[name] = float(np.clip(cmd[name] + gain * err_deg[i], lo, hi))
        robot.send_action({f"{name}.pos": float(cmd[name]) for name in ALL_MOTORS})

    time.sleep(settle_s)
    obs = robot.get_observation()
    q_meas = obs_deg_to_rad(
        {name: float(obs[f"{name}.pos"]) for name in ALL_MOTORS}, limits_deg
    )
    err_deg = np.rad2deg(q_ref[:n_arm] - q_meas[:n_arm])
    print(f"  final arm error(deg) = {np.round(err_deg, 2).tolist()}")


def render_overlay(
    live_bgr: np.ndarray,
    sim_bgr: np.ndarray,
    alpha: float,
    diff_mode: bool,
    label: str,
) -> np.ndarray:
    """Blend `live_bgr` over `sim_bgr` (or show absdiff) with an on-screen HUD."""
    if diff_mode:
        blended = cv2.absdiff(live_bgr, sim_bgr)
        mode_str = "ABSDIFF"
    else:
        blended = cv2.addWeighted(live_bgr, alpha, sim_bgr, 1.0 - alpha, 0.0)
        mode_str = f"alpha={alpha:.2f} (0=Sim, 1=Real)"

    hud = f"{label} | {mode_str} | [+/-] alpha  [d] diff  [s] save  [q] quit"
    cv2.putText(blended, hud, (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(blended, hud, (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 255), 1, cv2.LINE_AA)
    return blended


def parse_args() -> argparse.Namespace:
    default_preview_dir = REPO_ROOT / "out" / "camera_previews"
    parser = argparse.ArgumentParser(
        description="Move SO-101 to home pose and transparently overlay live cameras onto sim views."
    )
    parser.add_argument("--port", default="/dev/ttyACM0", help="SO-101 serial port.")
    parser.add_argument("--calib-json", type=Path, default=DEFAULT_CALIB_JSON)
    parser.add_argument("--robot-id", default=None)
    parser.add_argument("--overhead-device", required=True, help="Overhead V4L2 device (e.g. /dev/video0).")
    parser.add_argument("--wrist-device", required=True, help="Wrist V4L2 device (e.g. /dev/video2).")
    parser.add_argument("--overhead-calib", type=Path, default=DEFAULT_OVERHEAD_CALIB_PATH)
    parser.add_argument("--wrist-calib", type=Path, default=DEFAULT_WRIST_CALIB_PATH)
    parser.add_argument(
        "--sim-overhead",
        type=Path,
        default=default_preview_dir / "sim_home_overhead.png",
        help="Path to sim overhead reference PNG.",
    )
    parser.add_argument(
        "--sim-wrist",
        type=Path,
        default=default_preview_dir / "sim_home_wrist.png",
        help="Path to sim wrist reference PNG.",
    )
    parser.add_argument(
        "--recapture",
        action="store_true",
        help="Re-capture Isaac Sim home reference PNGs before starting the overlay.",
    )
    parser.add_argument("--cam-width", type=int, default=DEFAULT_CAMERA_RESOLUTION[0])
    parser.add_argument("--cam-height", type=int, default=DEFAULT_CAMERA_RESOLUTION[1])
    parser.add_argument("--cam-fps", type=int, default=DEFAULT_CAMERA_FPS)
    parser.add_argument("--alpha", type=float, default=0.5, help="Initial live overlay opacity [0..1].")
    parser.add_argument("--disp-height", type=int, default=540, help="Display height (px) for side-by-side window.")
    parser.add_argument("--move-duration", type=float, default=2.5, help="Seconds to move arm to home pose.")
    parser.add_argument(
        "--no-trim",
        action="store_true",
        help="Skip the closed-loop joint trim after moving to the home pose.",
    )
    parser.add_argument("--save-dir", type=Path, default=default_preview_dir, help="Directory for saved snapshots.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    alpha_pct = int(round(np.clip(args.alpha, 0.0, 1.0) * 100))

    if args.recapture or not args.sim_overhead.exists() or not args.sim_wrist.exists():
        run_sim_capture(args.sim_overhead.parent)

    overhead_pre = OverheadImagePreprocessor(calib_path=args.overhead_calib)
    wrist_pre = WristImagePreprocessor(calib_path=args.wrist_calib)

    print(f"Opening cameras: overhead={args.overhead_device}, wrist={args.wrist_device}")
    cap_ov = open_camera(args.overhead_device, args.cam_width, args.cam_height, args.cam_fps)
    cap_wr = open_camera(args.wrist_device, args.cam_width, args.cam_height, args.cam_fps)

    robot = None
    sim_home_cmd = None
    limits_deg = None
    try:
        from lerobot.robots.so_follower import SO101Follower, SO101FollowerConfig

        calib_json = args.calib_json.expanduser()
        robot_id = args.robot_id or calib_json.stem
        limits_deg = load_lerobot_joint_limits_deg(calib_json)
        cfg = SO101FollowerConfig(
            port=args.port,
            id=robot_id,
            calibration_dir=calib_json.parent,
            use_degrees=True,
        )
        robot = SO101Follower(cfg)
        connect_robot_with_retry(robot, calibrate=False)
        print(f"Connected to SO101Follower on {args.port} (id={robot_id}).")

        sim_home_q_rad = ROBOT_HOME_Q_RAD + REAL_TO_SIM_JOINT_OFFSET_RAD
        obs = robot.get_observation()
        current_cmd = clamp_joints({name: float(obs[f"{name}.pos"]) for name in ALL_MOTORS}, limits_deg)
        sim_home_cmd = clamp_joints(action_rad_to_cmd_deg(sim_home_q_rad, limits_deg), limits_deg)
        print("Moving smoothly to sim home pose...")
        move_smoothly_to_pose(robot, current_cmd, sim_home_cmd, duration_s=args.move_duration, fps=30)
        if not args.no_trim:
            print("Trimming arm to sim home pose using joint feedback...")
            trim_arm_to_pose(robot, sim_home_q_rad, limits_deg)
        print("Robot at home pose. Holding position during alignment.")

        # Read one frame from each camera to determine preprocessed dimensions
        ret_ov, first_ov = cap_ov.read()
        ret_wr, first_wr = cap_wr.read()
        if not ret_ov or not ret_wr:
            raise RuntimeError("Failed to read initial frames from overhead and/or wrist cameras.")

        ov_live0 = overhead_pre(first_ov)
        wr_live0 = wrist_pre(first_wr)
        sim_ov = load_and_match_sim_image(args.sim_overhead, (ov_live0.shape[1], ov_live0.shape[0]))
        sim_wr = load_and_match_sim_image(args.sim_wrist, (wr_live0.shape[1], wr_live0.shape[0]))

        cv2.namedWindow(WIN_OVERLAY, cv2.WINDOW_NORMAL)
        cv2.createTrackbar(TRACKBAR_OVERHEAD, WIN_OVERLAY, alpha_pct, 100, lambda _v: None)
        cv2.createTrackbar(TRACKBAR_WRIST, WIN_OVERLAY, alpha_pct, 100, lambda _v: None)

        diff_mode = False
        print("Streaming live overlays. Adjust 'Overhead Alpha %' / 'Wrist Alpha %' sliders or press +/-, d, s, q.")
        while True:
            ret_ov, frame_ov = cap_ov.read()
            ret_wr, frame_wr = cap_wr.read()
            if not ret_ov or not ret_wr:
                continue

            ov_live = overhead_pre(frame_ov)
            wr_live = wrist_pre(frame_wr)

            ov_alpha_pct = cv2.getTrackbarPos(TRACKBAR_OVERHEAD, WIN_OVERLAY)
            wr_alpha_pct = cv2.getTrackbarPos(TRACKBAR_WRIST, WIN_OVERLAY)

            ov_vis = render_overlay(ov_live, sim_ov, ov_alpha_pct / 100.0, diff_mode, "OVERHEAD")
            wr_vis = render_overlay(wr_live, sim_wr, wr_alpha_pct / 100.0, diff_mode, "WRIST")

            disp_h = max(120, args.disp_height)
            ov_w = max(1, int(round(ov_vis.shape[1] * (disp_h / ov_vis.shape[0]))))
            wr_w = max(1, int(round(wr_vis.shape[1] * (disp_h / wr_vis.shape[0]))))
            ov_disp = cv2.resize(ov_vis, (ov_w, disp_h), interpolation=cv2.INTER_AREA)
            wr_disp = cv2.resize(wr_vis, (wr_w, disp_h), interpolation=cv2.INTER_AREA)
            combined = np.hstack([ov_disp, wr_disp])

            cv2.imshow(WIN_OVERLAY, combined)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            elif key in (ord("+"), ord("=")):
                cv2.setTrackbarPos(TRACKBAR_OVERHEAD, WIN_OVERLAY, min(100, ov_alpha_pct + 5))
                cv2.setTrackbarPos(TRACKBAR_WRIST, WIN_OVERLAY, min(100, wr_alpha_pct + 5))
            elif key in (ord("-"), ord("_")):
                cv2.setTrackbarPos(TRACKBAR_OVERHEAD, WIN_OVERLAY, max(0, ov_alpha_pct - 5))
                cv2.setTrackbarPos(TRACKBAR_WRIST, WIN_OVERLAY, max(0, wr_alpha_pct - 5))
            elif key == ord("0"):
                cv2.setTrackbarPos(TRACKBAR_OVERHEAD, WIN_OVERLAY, 0)
                cv2.setTrackbarPos(TRACKBAR_WRIST, WIN_OVERLAY, 0)
            elif key == ord("5"):
                cv2.setTrackbarPos(TRACKBAR_OVERHEAD, WIN_OVERLAY, 50)
                cv2.setTrackbarPos(TRACKBAR_WRIST, WIN_OVERLAY, 50)
            elif key == ord("1"):
                cv2.setTrackbarPos(TRACKBAR_OVERHEAD, WIN_OVERLAY, 100)
                cv2.setTrackbarPos(TRACKBAR_WRIST, WIN_OVERLAY, 100)
            elif key == ord("d"):
                diff_mode = not diff_mode
            elif key == ord("s"):
                args.save_dir.mkdir(parents=True, exist_ok=True)
                ts = time.strftime("%Y%m%d_%H%M%S")
                ov_out = args.save_dir / f"overlay_overhead_{ts}.png"
                wr_out = args.save_dir / f"overlay_wrist_{ts}.png"
                comb_out = args.save_dir / f"overlay_side_by_side_{ts}.png"
                cv2.imwrite(str(ov_out), ov_vis)
                cv2.imwrite(str(wr_out), wr_vis)
                cv2.imwrite(str(comb_out), combined)
                print(f"Saved snapshots:\n  {ov_out}\n  {wr_out}\n  {comb_out}")
    finally:
        cap_ov.release()
        cap_wr.release()
        cv2.destroyAllWindows()
        if robot is not None:
            if sim_home_cmd is not None and limits_deg is not None:
                try:
                    print("Returning smoothly to home pose...")
                    obs = robot.get_observation()
                    cur_cmd = clamp_joints({name: float(obs[f"{name}.pos"]) for name in ALL_MOTORS}, limits_deg)
                    move_smoothly_to_pose(robot, cur_cmd, sim_home_cmd, duration_s=args.move_duration, fps=30)
                except KeyboardInterrupt:
                    print("Home move interrupted; disconnecting at current pose.")
                except Exception as exc:
                    print(f"Could not return home ({exc}); disconnecting at current pose.")
            robot.disconnect()
            print("Disconnected SO101Follower.")


if __name__ == "__main__":
    main()
