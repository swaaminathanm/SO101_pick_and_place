#!/usr/bin/env python3
"""
Capture Isaac Sim home-pose reference views (`sim_home_overhead.png`, `sim_home_wrist.png`)
using the current `SO101CameraRig` intrinsics/extrinsics and `ROBOT_HOME_Q_RAD`.

Usage:
  ./run.sh src/scripts/test/sim_real_alignment_check/capture_sim_home_views.py --headless
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2

SRC_DIR = Path(__file__).resolve().parents[3]
REPO_ROOT = SRC_DIR.parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))


def parse_args() -> argparse.Namespace:
    default_out = REPO_ROOT / "out" / "camera_previews"
    parser = argparse.ArgumentParser(description="Capture Isaac Sim home-pose camera reference PNGs.")
    parser.add_argument("--headless", action="store_true", help="Run Isaac Sim headless.")
    parser.add_argument("--out-dir", type=Path, default=default_out, help="Output directory for reference PNGs.")
    parser.add_argument("--warmup-frames", type=int, default=15, help="Render frames to step before capturing.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    from isaacsim import SimulationApp

    simulation_app = SimulationApp({"headless": args.headless})

    from constants import REAL_TO_SIM_JOINT_OFFSET_RAD, ROBOT_HOME_Q_RAD
    from envs import SO101LegoPickPlaceGymEnv

    env = SO101LegoPickPlaceGymEnv(
        simulation_app=simulation_app,
        img_size=None,
        enable_cameras=True,
        randomize=True,
        randomize_lighting=False,
        randomize_table=False,
        randomize_brick_pos=False,
        randomize_bin=True,
        debug_draw=False,
    )
    try:
        if env.sim_env.camera_rig is not None:
            env.sim_env.camera_rig.enable_pose_jitter = False
        env.reset()

        default_sim_q = [float(x) for x in (ROBOT_HOME_Q_RAD + REAL_TO_SIM_JOINT_OFFSET_RAD)]
        dof_count = env.articulation.num_dofs
        pose = default_sim_q[:dof_count] + [0.0] * max(0, dof_count - len(default_sim_q))
        env.articulation.set_dof_positions(pose)
        env.articulation.set_dof_position_targets(pose)

        for _ in range(max(1, args.warmup_frames)):
            simulation_app.update()

        obs = env._get_obs()
        ov_rgb = obs["overhead_rgb"]
        wr_rgb = obs["wrist_rgb"]

        args.out_dir.mkdir(parents=True, exist_ok=True)
        ov_path = args.out_dir / "sim_home_overhead.png"
        wr_path = args.out_dir / "sim_home_wrist.png"
        cv2.imwrite(str(ov_path), cv2.cvtColor(ov_rgb, cv2.COLOR_RGB2BGR))
        cv2.imwrite(str(wr_path), cv2.cvtColor(wr_rgb, cv2.COLOR_RGB2BGR))
        print(f"Saved {ov_path} ({ov_rgb.shape[1]}x{ov_rgb.shape[0]})")
        print(f"Saved {wr_path} ({wr_rgb.shape[1]}x{wr_rgb.shape[0]})")
    finally:
        env.close()
        simulation_app.close()


if __name__ == "__main__":
    main()
