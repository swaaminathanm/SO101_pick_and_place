#!/usr/bin/env python3
"""
Touch-test verification for the 4 corners + center of both BIN and BRICK ZONE
in Isaac Sim and on the physical SO-101, reporting per-point and RMS errors.

For each of the 10 targets (bin_c0..c3, bin_center, brick_c0..c3, brick_center):
  1. Solves IK (URDF `gripper_frame_link`) for approach (touch_z + 0.06 m) and touch_z.
  2. Moves the Isaac Sim robot to `q_sim` and reads the settled Sim EE 3D pose + joints.
  3. Moves the physical SO-101 smoothly to the same pose, reads actual motor encoders,
     and computes the Real EE 3D pose (plus saves an annotated overhead snapshot).
  4. Prints per-point 3D/joint differences and overall RMS error (mm) for Bin, Brick, and Total.

Run:
  ./run.sh src/scripts/other/verify_workspace_corners.py
  ./run.sh src/scripts/other/verify_workspace_corners.py --sim-only
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Optional

import numpy as np

CURRENT_DIR = Path(__file__).resolve().parent
SRC_DIR = CURRENT_DIR.parents[1]
PROJECT_ROOT = SRC_DIR.parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from constants import (  # noqa: E402
    BIN_HALF_LENGTH,
    BIN_HALF_WIDTH,
    DEFAULT_BIN_POS_MAX,
    DEFAULT_BIN_POS_MIN,
    LEGO_WORKSPACE_POS_MAX,
    LEGO_WORKSPACE_POS_MIN,
    OVERHEAD_CROP_BOX,
    REAL_TO_SIM_JOINT_OFFSET_RAD,
    ROBOT_HOME_Q_RAD,
    WORKSPACE_HEIGHT,
)

DEFAULT_LEROBOT_PYTHON = "/home/swami/miniforge3/envs/lerobot/bin/python"
DEFAULT_CALIB_JSON = Path("/home/swami/.cache/huggingface/lerobot/calibration/robots/so_follower/so101_follower.json")
DEFAULT_URDF = PROJECT_ROOT / "assets" / "config" / "robot.urdf"
GRIPPER_FRAME_PRIM = (
    "/World/so101/Geometry/base_link/shoulder_link/upper_arm_link/"
    "lower_arm_link/wrist_link/gripper_link/gripper_frame_link"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Touch 4 corners + center of Bin & Brick zones in Sim and Real.")
    parser.add_argument("--touch-z", type=float, default=WORKSPACE_HEIGHT + 0.015, help="Touch height Z (m).")
    parser.add_argument("--approach-dz", type=float, default=0.06, help="Vertical approach clearance (m).")
    parser.add_argument("--port", default="/dev/ttyACM0", help="SO-101 serial port.")
    parser.add_argument("--device", default="/dev/video0", help="Overhead camera device.")
    parser.add_argument("--calib-json", type=Path, default=DEFAULT_CALIB_JSON, help="LeRobot calibration JSON.")
    parser.add_argument("--lerobot-python", default=DEFAULT_LEROBOT_PYTHON, help="LeRobot Python binary.")
    parser.add_argument("--move-duration", type=float, default=1.2, help="Real move duration per step (s).")
    parser.add_argument("--settle", type=float, default=0.4, help="Settle wait after move (s).")
    parser.add_argument("--sim-only", action="store_true", help="Run simulation targets without physical robot.")
    parser.add_argument("--headless", action="store_true", help="Run Isaac Sim headless (with --sim-only).")
    parser.add_argument("--real-worker", action="store_true", help=argparse.SUPPRESS)
    return parser.parse_args()


def build_targets(touch_z: float) -> list[dict[str, Any]]:
    """Returns 5 (name, group, xyz) targets: 4 corners + center of the brick workspace."""
    wx0, wy0, _ = [float(v) for v in LEGO_WORKSPACE_POS_MIN]
    wx1, wy1, _ = [float(v) for v in LEGO_WORKSPACE_POS_MAX]

    return [
        {"name": "brick_c0", "group": "brick", "xyz": [wx0, wy0, touch_z]},
        {"name": "brick_c1", "group": "brick", "xyz": [wx1, wy0, touch_z]},
        {"name": "brick_c2", "group": "brick", "xyz": [wx1, wy1, touch_z]},
        {"name": "brick_c3", "group": "brick", "xyz": [wx0, wy1, touch_z]},
        {"name": "brick_center", "group": "brick", "xyz": [0.5 * (wx0 + wx1), 0.5 * (wy0 + wy1), touch_z]},
    ]


def run_real_worker(args: argparse.Namespace) -> None:
    """Runs inside LeRobot env: solves IK, moves physical SO-101, and measures actual EE pose."""
    import cv2
    from lerobot.model.kinematics import RobotKinematics
    from lerobot.robots.so_follower import SO101Follower, SO101FollowerConfig
    from cameras import DEFAULT_CAMERA_FPS, DEFAULT_CAMERA_RESOLUTION, DEFAULT_OVERHEAD_CALIB_PATH, OverheadImagePreprocessor
    from scripts.other.apply_lerobot_joint_limits import load_lerobot_joint_limits_deg
    from scripts.utils import (
        ALL_MOTORS,
        ARM_JOINTS,
        action_rad_to_cmd_deg,
        clamp_joints,
        draw_bin_overlay,
        move_smoothly_to_pose,
        obs_deg_to_rad,
        open_camera,
    )

    calib_json = args.calib_json.expanduser()
    limits_deg = load_lerobot_joint_limits_deg(calib_json)
    kinematics = RobotKinematics(str(DEFAULT_URDF), target_frame_name="gripper_frame_link", joint_names=list(ARM_JOINTS))

    # Downward tool orientation from URDF at [0, -20, 40, 70, 0] deg
    R_down = kinematics.forward_kinematics(np.array([0.0, -20.0, 40.0, 70.0, 0.0]))[:3, :3]

    def solve_ik_sim_rad(xyz: list[float]) -> tuple[np.ndarray, np.ndarray]:
        x, y, z = xyz
        T_des = np.eye(4, dtype=np.float64)
        T_des[:3, :3] = R_down
        T_des[:3, 3] = [x, y, z]
        pan_seed_deg = float(-np.rad2deg(np.arctan2(y, max(0.05, x))))
        q_seed_deg = np.array([pan_seed_deg, 10.0, -20.0, 80.0, pan_seed_deg], dtype=np.float64)
        q_sol_deg = kinematics.inverse_kinematics(
            q_seed_deg, T_des, position_weight=1.0, orientation_weight=0.005, max_iters=60
        )
        T_fk = kinematics.forward_kinematics(q_sol_deg)
        home_grip_sim_rad = float((ROBOT_HOME_Q_RAD + REAL_TO_SIM_JOINT_OFFSET_RAD)[5])
        q_sim_rad = np.concatenate([np.deg2rad(q_sol_deg), [home_grip_sim_rad]]).astype(np.float32)
        return q_sim_rad, T_fk[:3, 3].astype(np.float64)

    robot = None
    if not args.sim_only:
        robot = SO101Follower(
            SO101FollowerConfig(
                port=args.port,
                id=calib_json.stem,
                calibration_dir=calib_json.parent,
                use_degrees=True,
            )
        )
        robot.connect(calibrate=False)
        robot.bus.enable_torque()

    try:
        for line in sys.stdin:
            line = line.strip()
            if not line:
                continue
            req = json.loads(line)
            cmd = req["cmd"]
            if cmd == "quit":
                break
            elif cmd == "ik":
                q_sim_rad, fk_xyz = solve_ik_sim_rad(req["xyz"])
                sys.stdout.write(json.dumps({"q_sim": q_sim_rad.tolist(), "ik_xyz": fk_xyz.tolist()}) + "\n")
                sys.stdout.flush()
            elif cmd == "fk":
                q_sim_rad = np.asarray(req["q_sim"], dtype=np.float64)
                T_fk = kinematics.forward_kinematics(np.rad2deg(q_sim_rad[:5]))
                sys.stdout.write(json.dumps({"xyz": T_fk[:3, 3].tolist()}) + "\n")
                sys.stdout.flush()
            elif cmd == "move_and_measure":
                assert robot is not None
                q_sim_rad = np.asarray(req["q_sim"], dtype=np.float32)
                goal_cmd = clamp_joints(action_rad_to_cmd_deg(q_sim_rad, limits_deg, apply_sim_offset=True), limits_deg)
                obs = robot.get_observation()
                cur_cmd = clamp_joints({n: float(obs[f"{n}.pos"]) for n in ALL_MOTORS}, limits_deg)
                move_smoothly_to_pose(robot, cur_cmd, goal_cmd, duration_s=args.move_duration, fps=30)
                time.sleep(args.settle)

                obs_after = robot.get_observation()
                q_meas_deg = {n: float(obs_after[f"{n}.pos"]) for n in ALL_MOTORS}
                q_meas_sim_rad = obs_deg_to_rad(q_meas_deg, limits_deg, apply_sim_offset=True)
                T_real = kinematics.forward_kinematics(np.rad2deg(q_meas_sim_rad[:5]).astype(np.float64))

                sys.stdout.write(
                    json.dumps(
                        {
                            "q_real_sim_rad": q_meas_sim_rad.tolist(),
                            "real_xyz": T_real[:3, 3].tolist(),
                        }
                    )
                    + "\n"
                )
                sys.stdout.flush()
            elif cmd == "home":
                if robot is not None:
                    goal_cmd = clamp_joints(
                        action_rad_to_cmd_deg(ROBOT_HOME_Q_RAD, limits_deg, apply_sim_offset=False), limits_deg
                    )
                    obs = robot.get_observation()
                    cur_cmd = clamp_joints({n: float(obs[f"{n}.pos"]) for n in ALL_MOTORS}, limits_deg)
                    move_smoothly_to_pose(robot, cur_cmd, goal_cmd, duration_s=2.0, fps=30)
                sys.stdout.write(json.dumps({"ok": True}) + "\n")
                sys.stdout.flush()
    finally:
        if robot is not None:
            try:
                robot.bus.disable_torque()
            except Exception:
                pass
            robot.disconnect()


def main() -> None:
    args = parse_args()
    if args.real_worker:
        run_real_worker(args)
        return

    env_vars = os.environ.copy()
    env_vars["PYTHONPATH"] = str(SRC_DIR)
    env_vars.pop("PYTHONHOME", None)
    worker_cmd = [
        args.lerobot_python,
        str(Path(__file__).resolve()),
        "--real-worker",
        "--port",
        args.port,
        "--device",
        args.device,
        "--calib-json",
        str(args.calib_json),
        "--move-duration",
        str(args.move_duration),
        "--settle",
        str(args.settle),
    ]
    if args.sim_only:
        worker_cmd.append("--sim-only")

    worker = subprocess.Popen(
        worker_cmd,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
        bufsize=1,
        env=env_vars,
    )

    def rpc(payload: dict[str, Any]) -> dict[str, Any]:
        assert worker.stdin is not None and worker.stdout is not None
        worker.stdin.write(json.dumps(payload) + "\n")
        worker.stdin.flush()
        while True:
            resp = worker.stdout.readline()
            if not resp:
                raise RuntimeError("Worker exited unexpectedly.")
            resp = resp.strip()
            if resp.startswith("{"):
                return json.loads(resp)

    from isaacsim import SimulationApp

    simulation_app = SimulationApp({"headless": bool(args.headless and args.sim_only)})
    from envs import SO101LegoPickPlaceGymEnv

    env = SO101LegoPickPlaceGymEnv(
        simulation_app=simulation_app,
        enable_cameras=True,
        randomize=True,
        randomize_lighting=False,
        randomize_table=False,
        randomize_brick_pos=False,
        randomize_bin=True,
        debug_draw=True,
    )
    if env.sim_env.camera_rig is not None:
        env.sim_env.camera_rig.enable_pose_jitter = False
    env.reset()

    def _to_np(val: Any) -> np.ndarray:
        if hasattr(val, "detach"):
            val = val.detach().cpu().numpy()
        elif hasattr(val, "numpy"):
            val = val.numpy()
        return np.asarray(val, dtype=np.float64).flatten()

    def move_sim_and_read(q_sim_rad: list[float], steps: int = 45) -> tuple[np.ndarray, np.ndarray]:
        env.articulation.set_dof_position_targets(q_sim_rad)
        for _ in range(steps):
            simulation_app.update()
        q_act = _to_np(env.articulation.get_dof_positions()).astype(np.float32)[:6]
        fk_resp = rpc({"cmd": "fk", "q_sim": q_act.tolist()})
        return np.asarray(fk_resp["xyz"], dtype=np.float64), q_act

    targets = build_targets(args.touch_z)
    records: list[dict[str, Any]] = []

    try:
        print(f"\n[TouchTest] Running {len(targets)} targets (touch_z={args.touch_z:.4f} m, sim_only={args.sim_only})...")
        for t in targets:
            xyz_approach = [t["xyz"][0], t["xyz"][1], t["xyz"][2] + args.approach_dz]
            ik_approach = rpc({"cmd": "ik", "xyz": xyz_approach})
            ik_touch = rpc({"cmd": "ik", "xyz": t["xyz"]})

            # Move Sim: approach -> touch -> lift
            move_sim_and_read(ik_approach["q_sim"], steps=30)
            sim_xyz, q_sim_act = move_sim_and_read(ik_touch["q_sim"], steps=45)

            rec: dict[str, Any] = {
                "name": t["name"],
                "group": t["group"],
                "target_xyz": t["xyz"],
                "ik_xyz": ik_touch["ik_xyz"],
                "sim_xyz": sim_xyz.tolist(),
                "q_sim_actual": q_sim_act.tolist(),
            }

            if not args.sim_only:
                if float(ik_touch["ik_xyz"][2]) < float(WORKSPACE_HEIGHT) + 0.005:
                    print(f"  {t['name']:13s} | skipped on real (IK Z={ik_touch['ik_xyz'][2]:.3f} m below table safety)")
                    records.append(rec)
                    continue
                rpc({"cmd": "move_and_measure", "q_sim": ik_approach["q_sim"], "name": t["name"], "save_img": False})
                meas = rpc({"cmd": "move_and_measure", "q_sim": ik_touch["q_sim"], "name": t["name"], "save_img": True})
                real_xyz = np.asarray(meas["real_xyz"], dtype=np.float64)
                q_real_act = np.asarray(meas["q_real_sim_rad"], dtype=np.float32)
                diff_xyz_mm = (sim_xyz - real_xyz) * 1000.0
                err_3d_mm = float(np.linalg.norm(diff_xyz_mm))
                joint_err_deg = float(np.max(np.abs(np.rad2deg(q_sim_act[:5] - q_real_act[:5]))))
                rec.update(
                    {
                        "real_xyz": real_xyz.tolist(),
                        "diff_xyz_mm": diff_xyz_mm.tolist(),
                        "err_3d_mm": err_3d_mm,
                        "max_joint_err_deg": joint_err_deg,
                        "image": meas.get("image"),
                    }
                )
                print(
                    f"  {t['name']:13s} | target={np.round(t['xyz'], 3).tolist()} | "
                    f"sim_vs_real={err_3d_mm:6.2f} mm (dx={diff_xyz_mm[0]:+5.1f}, dy={diff_xyz_mm[1]:+5.1f}, dz={diff_xyz_mm[2]:+5.1f}) | "
                    f"max_j_err={joint_err_deg:4.2f} deg"
                )
                rpc({"cmd": "move_and_measure", "q_sim": ik_approach["q_sim"], "name": t["name"], "save_img": False})
            else:
                ik_err_mm = float(np.linalg.norm((sim_xyz - np.asarray(t["xyz"])) * 1000.0))
                rec["sim_vs_target_mm"] = ik_err_mm
                print(
                    f"  {t['name']:13s} | target={np.round(t['xyz'], 3).tolist()} | "
                    f"sim={np.round(sim_xyz, 4).tolist()} | sim_vs_target={ik_err_mm:6.2f} mm"
                )

            move_sim_and_read(ik_approach["q_sim"], steps=25)
            records.append(rec)

        if not args.sim_only:
            rpc({"cmd": "home"})
            errs = [r["err_3d_mm"] for r in records if "err_3d_mm" in r]
            if errs:
                rms = float(np.sqrt(np.mean(np.square(errs))))
                print(f"[RMS] trans_rms={rms:.2f} mm | mean={np.mean(errs):.2f} mm | max={np.max(errs):.2f} mm ({len(errs)} pts)")
    except Exception:
        import traceback
        traceback.print_exc()
        raise
    finally:
        try:
            if worker.stdin is not None and worker.poll() is None:
                worker.stdin.write(json.dumps({"cmd": "quit"}) + "\n")
                worker.stdin.flush()
                worker.wait(timeout=3.0)
        except Exception:
            if worker.poll() is None:
                worker.kill()
        env.close()
        simulation_app.close()


if __name__ == "__main__":
    main()
