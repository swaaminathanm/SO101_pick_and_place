#!/usr/bin/env python3
"""
Deploy a trained HFACTPolicy checkpoint on the physical SO-101 follower arm.

Features:
  - Loads `HFACTPolicy` + `stats.json` normalization via `RobotObservationProcessor`
  - Uses `OverheadImagePreprocessor` and `WristImagePreprocessor` from `cameras.camera_rig`
  - Converts between SO-101 LeRobot units (arm degrees, gripper %) and policy units (radians)
  - Smoothly moves to the sim's default ready pose (`[0, -20°, +40°, +90°, 0°, open]`) before starting rollout
  - Applies calibrated joint limits (`so101_follower.json`) and per-step delta rate limiting
  - Supports `TemporalEnsembleBuffer` for smooth 30 Hz closed-loop control

Usage:
  /home/swami/miniforge3/envs/lerobot/bin/python src/scripts/other/deploy_real_so101.py \
      --checkpoint out/checkpoints/quick_test_72ep/best.pt \
      --port /dev/ttyACM0 \
      --overhead-device /dev/video0 \
      --wrist-device /dev/video2 \
      --show-cameras
"""

from __future__ import annotations

import argparse
import datetime
import sys
import time
from pathlib import Path
from typing import Dict, Tuple

import cv2
import imageio.v2 as imageio
import numpy as np
import torch

SRC_DIR = Path(__file__).resolve().parents[2]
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
from constants import ROBOT_HOME_Q_RAD  # noqa: E402
from models.hf_act import HFACTPolicy  # noqa: E402
from models.processor import RobotObservationProcessor  # noqa: E402
from models.temporal_ensemble import TemporalEnsembleBuffer  # noqa: E402
from scripts.other.apply_lerobot_joint_limits import (  # noqa: E402
    DEFAULT_CALIB_JSON,
    load_lerobot_joint_limits_deg,
)
from scripts.utils import (  # noqa: E402
    ALL_MOTORS,
    ARM_JOINTS,
    action_rad_to_cmd_deg,
    clamp_joints,
    compute_brick_box_poly,
    connect_robot_with_retry,
    draw_bin_overlay,
    gripper_deg_to_pct,
    move_smoothly_to_pose,
    obs_deg_to_rad,
    rate_limit_command,
)

# Sim ready/default stance matching physical robot resting pose
SIM_INIT_POSE_RAD = np.array([-0.3298, -1.5029, 1.5200, 0.7566, -1.5793, 0.0304], dtype=np.float32)


WIN_POLICY_INPUTS = "SO-101 Policy Inputs (Overhead | Wrist)"


class _PreviewRecorder:
    """Toggles MP4 recording of the side-by-side preview window via 's' key."""

    def __init__(self, out_dir: Path, fps: int):
        self.out_dir = out_dir
        self.fps = fps
        self._writer = None
        self._path: Path | None = None
        self._frames = 0
        self._count = 0

    @property
    def is_recording(self) -> bool:
        return self._writer is not None

    def toggle(self, episode: int) -> None:
        if self.is_recording:
            self.stop()
        else:
            self.out_dir.mkdir(parents=True, exist_ok=True)
            self._count += 1
            ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
            self._path = self.out_dir / f"deploy_{ts}_ep{episode:02d}_{self._count:02d}.mp4"
            self._writer = imageio.get_writer(str(self._path), fps=self.fps)
            self._frames = 0
            print(f"[REC] Started recording -> {self._path}")

    def write(self, frame_bgr: np.ndarray) -> None:
        if self._writer is not None:
            self._writer.append_data(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))
            self._frames += 1

    def stop(self) -> None:
        if self._writer is not None:
            self._writer.close()
            print(f"[REC] Saved {self._path} ({self._frames} frames)")
            self._writer = None
            self._path = None
            self._frames = 0

    def display_frame(self, vis_bgr: np.ndarray) -> np.ndarray:
        """Returns vis_bgr with a REC badge if recording is active."""
        if not self.is_recording:
            return vis_bgr
        disp = vis_bgr.copy()
        h, w = disp.shape[:2]
        cv2.circle(disp, (w - 68, 22), 7, (0, 0, 255), -1, cv2.LINE_AA)
        cv2.putText(disp, "REC", (w - 54, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2, cv2.LINE_AA)
        return disp


def _render_camera_preview(
    ov_cropped_bgr: np.ndarray,
    wr_224_rgb: np.ndarray,
    brick_poly_ref,
    banner_text: str | None = None,
) -> np.ndarray:
    """Builds the side-by-side Overhead | Wrist preview image with optional HUD banner."""
    ov_annotated = draw_bin_overlay(ov_cropped_bgr, brick_poly_ref=brick_poly_ref)
    disp_h = 360
    ov_w = max(1, int(round(ov_annotated.shape[1] * (disp_h / ov_annotated.shape[0]))))
    ov_disp = cv2.resize(ov_annotated, (ov_w, disp_h), interpolation=cv2.INTER_AREA)
    wr_disp = cv2.resize(cv2.cvtColor(wr_224_rgb, cv2.COLOR_RGB2BGR), (disp_h, disp_h), interpolation=cv2.INTER_AREA)
    vis = np.hstack([ov_disp, wr_disp])
    if banner_text:
        cv2.putText(vis, banner_text, (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(vis, banner_text, (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 255), 1, cv2.LINE_AA)
    return vis


def open_camera(device: str, width: int, height: int, fps: int) -> cv2.VideoCapture:
    """Open a V4L2 camera device configured for MJPG at the requested resolution and FPS."""
    cap = cv2.VideoCapture(device, cv2.CAP_V4L2)
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    cap.set(cv2.CAP_PROP_FPS, fps)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open camera device: {device}")
    return cap


def load_policy(
    checkpoint_path: Path,
    device: torch.device,
) -> Tuple[HFACTPolicy, RobotObservationProcessor, int]:
    """Load `HFACTPolicy` checkpoint and matching `RobotObservationProcessor`."""
    ckpt = torch.load(checkpoint_path, map_location=device)
    cfg = ckpt.get("config", {})
    chunk_size = int(cfg.get("chunk_size", 100))

    policy = HFACTPolicy(
        state_dim=int(cfg.get("state_dim", 6)),
        action_dim=int(cfg.get("action_dim", 6)),
        chunk_size=chunk_size,
        hidden_dim=int(cfg.get("hidden_dim", 512)),
        camera_names=tuple(cfg.get("camera_names", ("overhead", "wrist"))),
        pretrained_backbone=False,
        kl_weight=float(cfg.get("kl_weight", 10.0)),
    ).to(device)
    policy.load_state_dict(ckpt["model_state_dict"])
    policy.eval()

    stats = ckpt.get("stats")
    if stats is None:
        stats_path = checkpoint_path.parent / "stats.json"
        if not stats_path.exists():
            raise FileNotFoundError(f"No 'stats' in checkpoint and {stats_path} not found.")
        stats = str(stats_path)

    processor = RobotObservationProcessor(stats=stats, img_size=(224, 224), device=str(device))
    return policy, processor, chunk_size


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run trained HFACTPolicy on real SO-101 arm.")
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=REPO_ROOT / "checkpoints" / "hf_act_full_ws_mahogany_night_pos_128ep" / "best_policy.pt",
        help="Path to trained policy checkpoint (.pt).",
    )
    parser.add_argument("--port", default="/dev/ttyACM0", help="SO-101 serial port (e.g. /dev/ttyACM0).")
    parser.add_argument(
        "--calib-json",
        type=Path,
        default=DEFAULT_CALIB_JSON,
        help="Path to LeRobot so101_follower.json calibration file.",
    )
    parser.add_argument("--robot-id", default=None, help="LeRobot calibration robot ID (default: calib-json stem).")
    parser.add_argument("--overhead-device", required=True, help="V4L2 device for overhead camera (e.g. /dev/video0).")
    parser.add_argument("--wrist-device", required=True, help="V4L2 device for wrist camera (e.g. /dev/video2).")
    parser.add_argument("--overhead-calib", type=Path, default=DEFAULT_OVERHEAD_CALIB_PATH)
    parser.add_argument("--wrist-calib", type=Path, default=DEFAULT_WRIST_CALIB_PATH)
    parser.add_argument("--cam-width", type=int, default=DEFAULT_CAMERA_RESOLUTION[0])
    parser.add_argument("--cam-height", type=int, default=DEFAULT_CAMERA_RESOLUTION[1])
    parser.add_argument("--cam-fps", type=int, default=DEFAULT_CAMERA_FPS)
    parser.add_argument("--fps", type=int, default=30, help="Policy control loop rate in Hz (default: 30).")
    parser.add_argument("--max-steps", type=int, default=400, help="Max control steps per rollout (0 = unlimited).")
    parser.add_argument("--no-temporal-ensemble", action="store_true", help="Disable TemporalEnsembleBuffer.")
    parser.add_argument("--decay-rate", type=float, default=0.01, help="TemporalEnsembleBuffer exponential decay m (default: 0.01).")
    parser.add_argument("--max-delta-deg", type=float, default=8.0, help="Max arm joint change per step (deg).")
    parser.add_argument("--max-gripper-delta-pct", type=float, default=15.0, help="Max gripper change per step (%%).")
    parser.add_argument("--no-home", action="store_true", help="Skip moving to sim default pose on startup.")
    parser.add_argument(
        "--loop",
        dest="loop_episodes",
        action="store_true",
        default=True,
        help="Loop episodes continuously until quit (default: True).",
    )
    parser.add_argument(
        "--no-loop",
        dest="loop_episodes",
        action="store_false",
        help="Run a single episode and exit.",
    )
    parser.add_argument("--show-cameras", action="store_true", help="Show live 224x224 policy camera inputs.")
    parser.add_argument("--device", default="cuda", help="Torch device ('cuda' or 'cpu').")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = torch.device(args.device if (torch.cuda.is_available() and args.device.startswith("cuda")) else "cpu")

    calib_json = args.calib_json.expanduser()
    robot_id = args.robot_id or calib_json.stem
    limits_deg = load_lerobot_joint_limits_deg(calib_json)

    print(f"Loading policy from {args.checkpoint} on {device}...")
    policy, processor, chunk_size = load_policy(args.checkpoint, device)
    ensembler = (
        None
        if args.no_temporal_ensemble
        else TemporalEnsembleBuffer(chunk_size=chunk_size, action_dim=6, decay_rate=args.decay_rate)
    )

    overhead_pre = OverheadImagePreprocessor(calib_path=args.overhead_calib)
    wrist_pre = WristImagePreprocessor(calib_path=args.wrist_calib)
    brick_poly_ref = compute_brick_box_poly(args.overhead_calib) if args.show_cameras else None

    print(f"Opening cameras: overhead={args.overhead_device}, wrist={args.wrist_device}")
    cap_ov = open_camera(args.overhead_device, args.cam_width, args.cam_height, args.cam_fps)
    cap_wr = open_camera(args.wrist_device, args.cam_width, args.cam_height, args.cam_fps)

    from lerobot.robots.so_follower import SO101Follower, SO101FollowerConfig

    cfg = SO101FollowerConfig(
        port=args.port,
        id=robot_id,
        calibration_dir=calib_json.parent,
        use_degrees=True,
    )
    robot = SO101Follower(cfg)
    connect_robot_with_retry(robot, calibrate=False)
    print(f"Connected to SO101Follower on {args.port} (id={robot_id}).")

    if args.show_cameras:
        cv2.namedWindow(WIN_POLICY_INPUTS, cv2.WINDOW_NORMAL)
    recorder = _PreviewRecorder(REPO_ROOT / "out" / "deploy_videos", fps=args.fps)

    dt = 1.0 / args.fps
    try:
        sim_home_cmd = clamp_joints(
            action_rad_to_cmd_deg(ROBOT_HOME_Q_RAD, limits_deg, apply_sim_offset=False),
            limits_deg,
        )
        obs = robot.get_observation()
        current_cmd = clamp_joints({name: float(obs[f"{name}.pos"]) for name in ALL_MOTORS}, limits_deg)
        if not args.no_home:
            print("Moving smoothly to sim default pose [0, -20°, +40°, +90°, 0°, open]...")
            current_cmd = move_smoothly_to_pose(robot, current_cmd, sim_home_cmd, duration_s=2.0, fps=args.fps)

        print("Ready. Press SPACE in camera window to start rollout, or Ctrl+C / 'q' to stop.")
        episode = 1
        quit_requested = False
        while not quit_requested:
            if args.show_cameras:
                print(f"\n[Episode {episode}] Waiting for [SPACE] in camera window (or 'q'/ESC to quit)...")
                while True:
                    ret_ov, frame_ov_bgr = cap_ov.read()
                    ret_wr, frame_wr_bgr = cap_wr.read()
                    if ret_ov and ret_wr:
                        ov_cropped_bgr = overhead_pre(frame_ov_bgr)
                        wr_rgb = cv2.cvtColor(wrist_pre(frame_wr_bgr), cv2.COLOR_BGR2RGB)
                        wr_224 = processor.resize_frame(wr_rgb)
                        vis = _render_camera_preview(
                            ov_cropped_bgr,
                            wr_224,
                            brick_poly_ref,
                            banner_text=f"Episode {episode} READY | [SPACE] start | [s] rec | [h] home | [q/ESC] quit",
                        )
                        recorder.write(vis)
                        cv2.imshow(WIN_POLICY_INPUTS, recorder.display_frame(vis))
                    key = cv2.waitKey(15) & 0xFF
                    if key == ord(" "):
                        break
                    if key in (ord("s"), ord("S")):
                        recorder.toggle(episode)
                    if key in (ord("h"), ord("H")):
                        print("Home requested from camera window. Moving smoothly to home pose...")
                        obs = robot.get_observation()
                        current_cmd = clamp_joints(
                            {name: float(obs[f"{name}.pos"]) for name in ALL_MOTORS},
                            limits_deg,
                        )
                        current_cmd = move_smoothly_to_pose(robot, current_cmd, sim_home_cmd, duration_s=2.0, fps=args.fps)
                    if key in (ord("q"), 27):
                        print("Quit requested from camera window.")
                        quit_requested = True
                        break
                if quit_requested:
                    break

            print(f"\n=== Episode {episode} ===")
            if ensembler is not None:
                ensembler.reset()

            step = 0
            home_requested = False
            while args.max_steps <= 0 or step < args.max_steps:
                t0 = time.monotonic()

                ret_ov, frame_ov_bgr = cap_ov.read()
                ret_wr, frame_wr_bgr = cap_wr.read()
                if not ret_ov or not ret_wr:
                    print("Warning: failed to read from one or both cameras; skipping step.")
                    continue

                # Undistort/crop (still BGR), convert BGR -> RGB, and resize to 224x224
                ov_cropped_bgr = overhead_pre(frame_ov_bgr)
                wr_bgr = wrist_pre(frame_wr_bgr)
                ov_rgb = cv2.cvtColor(ov_cropped_bgr, cv2.COLOR_BGR2RGB)
                wr_rgb = cv2.cvtColor(wr_bgr, cv2.COLOR_BGR2RGB)
                ov_224 = processor.resize_frame(ov_rgb)
                wr_224 = processor.resize_frame(wr_rgb)

                if args.show_cameras:
                    vis = _render_camera_preview(ov_cropped_bgr, wr_224, brick_poly_ref)
                    recorder.write(vis)
                    cv2.imshow(WIN_POLICY_INPUTS, recorder.display_frame(vis))
                    key = cv2.waitKey(1) & 0xFF
                    if key in (ord("s"), ord("S")):
                        recorder.toggle(episode)
                    if key in (ord("h"), ord("H")):
                        print("Home requested from camera window. Stopping episode and returning home...")
                        home_requested = True
                        break
                    if key in (ord("q"), 27):
                        print("Quit requested from camera window.")
                        quit_requested = True
                        break

                obs = robot.get_observation()
                q_deg = {name: float(obs[f"{name}.pos"]) for name in ALL_MOTORS}

                state_rad = obs_deg_to_rad(q_deg, limits_deg)
                state_norm = processor.normalize_state(state_rad)
                images = {
                    "overhead": processor.process_image(ov_224),
                    "wrist": processor.process_image(wr_224),
                }

                with torch.no_grad():
                    pred_norm = policy.predict(images, state_norm)
                pred_rad = processor.unnormalize_action(pred_norm, to_numpy=True)

                if ensembler is not None:
                    action_rad = ensembler.update_and_query(pred_rad)
                else:
                    action_rad = pred_rad[0]

                target_cmd = action_rad_to_cmd_deg(action_rad, limits_deg)
                safe_cmd = rate_limit_command(
                    target_cmd,
                    current_cmd,
                    max_arm_delta_deg=args.max_delta_deg,
                    max_gripper_delta_pct=args.max_gripper_delta_pct,
                )

                robot.send_action({f"{name}.pos": float(safe_cmd[name]) for name in ALL_MOTORS})
                current_cmd = safe_cmd

                if step % 15 == 0:
                    arm_str = " ".join(f"{n[:4]}:{safe_cmd[n]:+6.1f}°" for n in ARM_JOINTS)
                    print(f"[ep {episode} | step {step:04d}] {arm_str} grip:{safe_cmd['gripper']:5.1f}%")

                step += 1
                elapsed = time.monotonic() - t0
                if elapsed < dt:
                    time.sleep(dt - elapsed)

            if quit_requested:
                print("Returning smoothly to home pose before shutdown...")
                current_cmd = move_smoothly_to_pose(robot, current_cmd, sim_home_cmd, duration_s=2.0, fps=args.fps)
                break

            if not args.loop_episodes:
                if home_requested:
                    print("Returning smoothly to sim default pose...")
                    current_cmd = move_smoothly_to_pose(robot, current_cmd, sim_home_cmd, duration_s=2.0, fps=args.fps)
                break

            episode += 1
            if home_requested or not args.no_home:
                print("Returning smoothly to sim default pose for next episode...")
                current_cmd = move_smoothly_to_pose(robot, current_cmd, sim_home_cmd, duration_s=2.0, fps=args.fps)
    except KeyboardInterrupt:
        print("\nInterrupted by user.")
    finally:
        recorder.stop()
        cap_ov.release()
        cap_wr.release()
        if args.show_cameras:
            cv2.destroyAllWindows()
        robot.disconnect()
        print("Disconnected SO101Follower.")


if __name__ == "__main__":
    main()
