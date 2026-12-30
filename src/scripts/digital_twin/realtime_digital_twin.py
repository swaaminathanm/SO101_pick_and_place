#!/usr/bin/env python3
"""
Real-time SO-101 Digital Twin (single command):
  ./run.sh src/scripts/other/realtime_digital_twin.py

Controls in the Real Cameras window:
  SPACE : Hold (torque ON) / Release (torque OFF) the physical motors
  q/ESC : Release torque and quit
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import threading
from pathlib import Path
from typing import Optional

import numpy as np

CURRENT_DIR = Path(__file__).resolve().parent
SRC_DIR = CURRENT_DIR.parents[1]
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

DEFAULT_LEROBOT_PYTHON = "/home/swami/miniforge3/envs/lerobot/bin/python"
READER_SCRIPT_PATH = CURRENT_DIR / "so101_realtime_reader.py"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Real-time SO-101 real-to-sim digital twin.")
    parser.add_argument("--device", required=True, help="Real overhead camera device (e.g. /dev/video0).")
    parser.add_argument("--wrist-device", required=True, help="Real wrist camera device (e.g. /dev/video2).")
    parser.add_argument("--port", default="/dev/ttyACM0", help="SO-101 serial port (default: /dev/ttyACM0).")
    parser.add_argument(
        "--calib-json",
        default="/home/swami/.cache/huggingface/lerobot/calibration/robots/so_follower/so101_follower.json",
        help="Path to LeRobot so101_follower.json.",
    )
    parser.add_argument("--lerobot-python", default=DEFAULT_LEROBOT_PYTHON, help="Path to LeRobot Python binary.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    from isaacsim import SimulationApp

    simulation_app = SimulationApp({"headless": False})

    from constants import REAL_TO_SIM_JOINT_OFFSET_RAD, ROBOT_HOME_Q_RAD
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

    latest_lock = threading.Lock()
    latest_q_sim: Optional[np.ndarray] = None
    reader_alive = True

    env_vars = os.environ.copy()
    # Do NOT inherit Isaac Sim's PYTHONPATH (contains old typing_extensions / pip_prebundle)
    env_vars["PYTHONPATH"] = str(SRC_DIR)
    env_vars.pop("PYTHONHOME", None)
    proc = subprocess.Popen(
        [
            args.lerobot_python,
            str(READER_SCRIPT_PATH),
            "--port",
            args.port,
            "--device",
            args.device,
            "--wrist-device",
            args.wrist_device,
            "--calib-json",
            str(args.calib_json),
        ],
        stdout=subprocess.PIPE,
        text=True,
        bufsize=1,
        env=env_vars,
    )

    def _read_loop() -> None:
        nonlocal latest_q_sim, reader_alive
        assert proc.stdout is not None
        for line in proc.stdout:
            line = line.strip()
            if not line:
                continue
            try:
                q = np.asarray(json.loads(line)["q_sim"], dtype=np.float32)
                with latest_lock:
                    latest_q_sim = q
            except Exception:
                continue
        reader_alive = False

    threading.Thread(target=_read_loop, daemon=True).start()

    dof_count = env.articulation.num_dofs
    default_sim_q = ROBOT_HOME_Q_RAD + REAL_TO_SIM_JOINT_OFFSET_RAD
    initialized_pose = False

    print("\n[Digital Twin] Live mirroring started.")
    print("  • Move the real arm by hand (torque is OFF).")
    print("  • Press SPACE in the Real Cameras window to HOLD/RELEASE the motors.")
    print("  • Press 'q' or ESC in the Real Cameras window (or close Isaac Sim) to quit.\n")

    try:
        while simulation_app.is_running() and reader_alive:
            with latest_lock:
                q_sim = latest_q_sim.copy() if latest_q_sim is not None else default_sim_q

            pose = [float(x) for x in q_sim[:dof_count]]
            if len(pose) < dof_count:
                pose += [0.0] * (dof_count - len(pose))

            if not initialized_pose:
                env.articulation.set_dof_positions(pose)
                initialized_pose = True
            env.articulation.set_dof_position_targets(pose)
            simulation_app.update()
    except KeyboardInterrupt:
        pass
    finally:
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=3.0)
            except subprocess.TimeoutExpired:
                proc.kill()
        env.close()
        simulation_app.close()


if __name__ == "__main__":
    main()
