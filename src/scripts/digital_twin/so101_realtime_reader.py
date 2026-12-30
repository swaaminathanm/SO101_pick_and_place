#!/usr/bin/env python3
"""
LeRobot-env reader for `realtime_digital_twin.py`.
Opens the real overhead camera and physical SO-101 (torque OFF), streams `q_sim`
as JSON lines over stdout, and toggles motor torque on SPACE in the camera window.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
from lerobot.robots.so_follower import SO101Follower, SO101FollowerConfig

CURRENT_DIR = Path(__file__).resolve().parent
SRC_DIR = CURRENT_DIR.parents[1]
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from cameras import (
    DEFAULT_CAMERA_FPS,
    DEFAULT_CAMERA_RESOLUTION,
    DEFAULT_OVERHEAD_CALIB_PATH,
    DEFAULT_WRIST_CALIB_PATH,
    OverheadImagePreprocessor,
    WristImagePreprocessor,
)
from constants import OVERHEAD_CROP_BOX, REAL_BIN_ZONE_PX_FULL
from scripts.other.apply_lerobot_joint_limits import (
    DEFAULT_CALIB_JSON,
    load_lerobot_joint_limits_deg,
)
from scripts.utils import (
    ALL_MOTORS,
    clamp_joints,
    compute_brick_box_poly,
    draw_bin_overlay,
    obs_deg_to_rad,
    open_camera,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Stream real SO-101 joint angles to Isaac Sim.")
    parser.add_argument("--port", default="/dev/ttyACM0")
    parser.add_argument("--device", required=True, help="Real overhead camera device (e.g. /dev/video0).")
    parser.add_argument("--wrist-device", required=True, help="Real wrist camera device (e.g. /dev/video2).")
    parser.add_argument("--calib-json", type=Path, default=DEFAULT_CALIB_JSON)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    calib_json = args.calib_json.expanduser()
    limits_deg = load_lerobot_joint_limits_deg(calib_json)

    cfg = SO101FollowerConfig(
        port=args.port,
        id=calib_json.stem,
        calibration_dir=calib_json.parent,
        use_degrees=True,
    )
    robot = SO101Follower(cfg)
    for attempt in range(1, 4):
        try:
            robot.connect(calibrate=False)
            break
        except ConnectionError as exc:
            if attempt == 3:
                raise
            print(f"[Reader] Connect attempt {attempt} timed out ({exc}); retrying...", file=sys.stderr)
            try:
                robot.bus.disconnect()
            except Exception:
                pass
            time.sleep(0.3)
    robot.bus.disable_torque()
    held = False

    preprocessor = OverheadImagePreprocessor(
        calib_path=DEFAULT_OVERHEAD_CALIB_PATH,
        crop_box=OVERHEAD_CROP_BOX,
    )
    wrist_preprocessor = WristImagePreprocessor(calib_path=DEFAULT_WRIST_CALIB_PATH)
    brick_poly_ref = compute_brick_box_poly(
        DEFAULT_OVERHEAD_CALIB_PATH,
        crop_box=OVERHEAD_CROP_BOX,
    )
    w, h = DEFAULT_CAMERA_RESOLUTION
    cap_overhead = open_camera(args.device, w, h, DEFAULT_CAMERA_FPS)
    try:
        cap_wrist = open_camera(args.wrist_device, w, h, DEFAULT_CAMERA_FPS)
    except Exception as exc:
        print(f"[Reader] Warning: could not open wrist camera {args.wrist_device} ({exc})", file=sys.stderr)
        cap_wrist = None

    win = "Real Cameras: Overhead | Wrist (SPACE: Hold/Release Motors | q: Quit)"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)

    try:
        while True:
            obs = robot.get_observation()
            q_deg = {name: float(obs[f"{name}.pos"]) for name in ALL_MOTORS}
            q_sim = obs_deg_to_rad(q_deg, limits_deg, apply_sim_offset=True)
            sys.stdout.write(json.dumps({"q_sim": [round(float(x), 5) for x in q_sim]}) + "\n")
            sys.stdout.flush()

            ret_oh, frame_oh = cap_overhead.read()
            ret_wr, frame_wr = cap_wrist.read() if cap_wrist is not None else (False, None)
            if ret_oh:
                vis_oh = draw_bin_overlay(
                    preprocessor.crop(preprocessor.undistort(frame_oh)),
                    brick_poly_ref=brick_poly_ref,
                    crop_box=OVERHEAD_CROP_BOX,
                    bin_zone_full_px=REAL_BIN_ZONE_PX_FULL,
                )
                out_h = vis_oh.shape[0]
                wrist_w = max(1, round(w * out_h / h))
                if ret_wr and frame_wr is not None:
                    vis_wr = cv2.resize(
                        wrist_preprocessor.undistort(frame_wr),
                        (wrist_w, out_h),
                        interpolation=cv2.INTER_AREA,
                    )
                else:
                    vis_wr = np.zeros((out_h, wrist_w, 3), dtype=np.uint8)
                    cv2.putText(
                        vis_wr,
                        "WRIST CAMERA UNAVAILABLE",
                        (40, out_h // 2),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.9,
                        (0, 140, 255),
                        2,
                        cv2.LINE_AA,
                    )

                cv2.putText(vis_oh, "OVERHEAD", (15, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)
                cv2.putText(vis_wr, "WRIST", (15, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)
                vis = np.hstack([vis_oh, vis_wr])

                msg = (
                    "MOTORS HELD (TORQUE ON) - SPACE to release"
                    if held
                    else "FREE MOVE (TORQUE OFF) - SPACE to hold"
                )
                col = (0, 220, 0) if held else (0, 200, 255)
                cv2.putText(vis, msg, (15, vis.shape[0] - 18), cv2.FONT_HERSHEY_SIMPLEX, 0.7, col, 2, cv2.LINE_AA)
                cv2.imshow(win, vis)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            elif key == ord(" "):
                if not held:
                    hold_cmd = clamp_joints(q_deg, limits_deg)
                    robot.send_action({f"{name}.pos": float(hold_cmd[name]) for name in ALL_MOTORS})
                    robot.bus.enable_torque()
                    held = True
                    q_real_rad = obs_deg_to_rad(q_deg, limits_deg, apply_sim_offset=False)
                    print(f"[Reader] HELD q_real_rad={[round(float(x), 4) for x in q_real_rad]}", file=sys.stderr, flush=True)
                else:
                    robot.bus.disable_torque()
                    held = False

            time.sleep(0.01)
    finally:
        cap_overhead.release()
        if cap_wrist is not None:
            cap_wrist.release()
        cv2.destroyAllWindows()
        try:
            robot.bus.disable_torque()
        except Exception:
            pass
        robot.disconnect()


if __name__ == "__main__":
    main()
