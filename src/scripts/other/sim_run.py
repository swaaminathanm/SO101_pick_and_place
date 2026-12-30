"""
Main execution script for SO-101 Pick and Place environment in Isaac Sim.
Uses standard Gymnasium interface (SO101LegoPickPlaceGymEnv) and
cuMotion RMPflow pick-and-place controller (SO101PickPlaceController).
"""

import os
import sys
import json
import time
import argparse
import numpy as np

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
SRC_DIR = os.path.abspath(os.path.join(CURRENT_DIR, "..", ".."))
PROJECT_ROOT = os.path.dirname(SRC_DIR)
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from envs.env_utils import add_workspace_args, resolve_workspace_env_kwargs

# Parse CLI arguments before SimulationApp startup
parser = argparse.ArgumentParser(
    description="Run SO-101 Lego Pick-and-Place simulation with Gymnasium environment"
)
parser.add_argument("--headless", action="store_true", default=False, help="Run headless or GUI")
parser.add_argument("--episodes", type=int, default=0, help="Number of episodes to run (0 for continuous loop)")
parser.add_argument("--max-steps", type=int, default=600, help="Max control steps per episode (default: 600)")
parser.add_argument("--randomize-brick-rot", dest="randomize_brick_rot", action="store_true", default=True, help="Randomize brick yaw rotation (default: True)")
parser.add_argument("--no-randomize-brick-rot", dest="randomize_brick_rot", action="store_false", help="Fixed brick rotation (0 deg)")
parser.add_argument("--randomize-lighting", dest="randomize_lighting", action="store_true", default=True, help="Randomize lighting (default: True)")
parser.add_argument("--no-randomize-lighting", dest="randomize_lighting", action="store_false", help="Fixed lighting")
parser.add_argument("--lighting", choices=["night", "sunny"], default=None, help="Force lighting state: 'night' or 'sunny' (default: random)")
parser.add_argument("--randomize-table", dest="randomize_table", action="store_true", default=True, help="Randomize tabletop texture/tint/roughness/UV (default: True)")
parser.add_argument("--no-randomize-table", dest="randomize_table", action="store_false", help="Disable tabletop texture/tint/roughness/UV-rotation randomization")
parser.add_argument("--randomize-brick-pos", dest="randomize_brick_pos", action="store_true", default=True, help="Randomize brick tabletop position (default: True)")
parser.add_argument("--no-randomize-brick-pos", dest="randomize_brick_pos", action="store_false", help="Fixed brick tabletop position")
parser.add_argument("--stratify-pos", dest="stratify_pos", action="store_true", default=True, help="Enable cell-based grid stratification for brick position (default: True)")
parser.add_argument("--no-stratify-pos", dest="stratify_pos", action="store_false", help="Disable cell-based grid stratification")
parser.add_argument("--grid-cells-x", type=int, default=3, help="Grid cells along X axis (default: 3)")
parser.add_argument("--grid-cells-y", type=int, default=3, help="Grid cells along Y axis (default: 3)")
parser.add_argument("--target-cells", "--cells", type=int, nargs="+", default=None,
                    help="Specific 0-based grid cells to cycle through, e.g. 2 5 6 (default: all cells)")
parser.add_argument("--target-bin-cells", "--bin-cells", type=int, nargs="+", default=None,
                    help="Specific 0-based bin grid cells to cycle through, e.g. 0 4 8 (default: all cells)")
parser.add_argument("--debug-draw", dest="debug_draw", action="store_true", default=True, help="Draw brick cell grid and bin bounding box in the viewport (default: True)")
parser.add_argument("--no-debug-draw", dest="debug_draw", action="store_false", help="Disable brick and bin debug draw lines")
parser.add_argument("--seed", type=int, default=None, help="Optional random seed")
parser.add_argument("--no-controller", action="store_true", default=False, help="Hold initial joint pose without running the controller (inspect scene)")
parser.add_argument("--save-failures", dest="save_failures", action="store_true", default=True, help="Save failed episode diagnostics and final camera frames (default: True)")
parser.add_argument("--no-save-failures", dest="save_failures", action="store_false", help="Disable saving failed episode diagnostics")
parser.add_argument("--failures-dir", default=os.path.join(PROJECT_ROOT, "out", "sim_failures"), help="Directory for saved failure logs/images")
add_workspace_args(parser)

if "-h" in sys.argv or "--help" in sys.argv:
    parser.print_help()
    sys.exit(0)

args, _ = parser.parse_known_args()

DEFAULT_DECIMATION = 2
DEFAULT_BIN_GRID_CELLS_X = 3
DEFAULT_BIN_GRID_CELLS_Y = 3

if args.target_cells:
    total_cells = args.grid_cells_x * args.grid_cells_y
    invalid = [c for c in args.target_cells if not (0 <= c < total_cells)]
    if invalid:
        parser.error(
            f"--target-cells {invalid} out of range: valid indices are "
            f"0..{total_cells - 1} for a {args.grid_cells_x}x{args.grid_cells_y} grid."
        )

if args.target_bin_cells:
    total_bin_cells = DEFAULT_BIN_GRID_CELLS_X * DEFAULT_BIN_GRID_CELLS_Y
    invalid_bin = [c for c in args.target_bin_cells if not (0 <= c < total_bin_cells)]
    if invalid_bin:
        parser.error(
            f"--target-bin-cells {invalid_bin} out of range: valid indices are "
            f"0..{total_bin_cells - 1} for a {DEFAULT_BIN_GRID_CELLS_X}x{DEFAULT_BIN_GRID_CELLS_Y} bin grid."
        )

# Initialize Isaac Sim SimulationApp
from isaacsim import SimulationApp

simulation_app = SimulationApp({"headless": args.headless})

import isaacsim.core.experimental.utils.app as app_utils
from envs import SO101LegoPickPlaceGymEnv
from constants import ROBOT_PRIM_PATH
from motion import SO101PickPlaceController


def main():
    has_target_cells = args.target_cells is not None
    effective_randomize_pos = args.randomize_brick_pos or has_target_cells
    effective_stratify_pos = args.stratify_pos or has_target_cells

    total_bin_cells = DEFAULT_BIN_GRID_CELLS_X * DEFAULT_BIN_GRID_CELLS_Y
    workspace_kwargs = resolve_workspace_env_kwargs(args)

    print(f"\n[SO-101] Initializing simulation via Gymnasium environment...")
    print(f"  Headless:       {args.headless}")
    print(f"  Max Steps:      {args.max_steps}")
    print(f"  Randomize:      True (Rot: {args.randomize_brick_rot}, Pos: {effective_randomize_pos}, Light: {args.randomize_lighting} [{args.lighting or 'random'}])")
    print(f"  Stratify Pos:   {effective_stratify_pos} (Grid: {args.grid_cells_x}x{args.grid_cells_y} = {args.grid_cells_x * args.grid_cells_y} cells)")
    print(f"  Target Cells:   {args.target_cells if args.target_cells else 'all'}")
    print(f"  Stratify Bin:   True (Grid: {DEFAULT_BIN_GRID_CELLS_X}x{DEFAULT_BIN_GRID_CELLS_Y} = {total_bin_cells} cells)")
    print(f"  Target BinCell: {args.target_bin_cells if args.target_bin_cells else 'all'}")
    print(f"  Debug Draw:     {args.debug_draw} (brick cells + bin)")

    # 1. Instantiate Gymnasium Environment
    env = SO101LegoPickPlaceGymEnv(
        simulation_app=simulation_app,
        img_size=(224, 224),
        decimation=DEFAULT_DECIMATION,
        max_episode_steps=args.max_steps,
        randomize=True,
        randomize_brick_rot=args.randomize_brick_rot,
        randomize_color=True,
        randomize_bin=True,
        randomize_lighting=args.randomize_lighting,
        lighting_state=args.lighting,
        randomize_table=args.randomize_table,
        table_texture=None,
        randomize_brick_pos=effective_randomize_pos,
        enable_cameras=True,
        debug_draw=args.debug_draw,
        stratify_brick_pos=effective_stratify_pos,
        grid_cells_x=args.grid_cells_x,
        grid_cells_y=args.grid_cells_y,
        stratify_bin_pos=True,
        bin_grid_cells_x=DEFAULT_BIN_GRID_CELLS_X,
        bin_grid_cells_y=DEFAULT_BIN_GRID_CELLS_Y,
        bin_z_rot_range=(0.0, 360.0),
        **workspace_kwargs,
    )

    # 2. Setup Pick and Place Controller
    controller = SO101PickPlaceController(
        articulation=env.articulation,
        world_interface=env.world_interface,
        robot_prim_path=ROBOT_PRIM_PATH,
        half_width=getattr(env.sim_env, "half_width", None),
    )
    controller.initialize()
    controller._PHYSICS_DT = (1.0 / 60.0) * env.decimation

    # Clear or draw debug visualizations if enabled on randomizers
    if any(getattr(r, "debug_draw", False) for r in env.randomizers):
        for r in env.randomizers:
            if getattr(r, "debug_draw", False):
                r.draw_bounding_box()
    else:
        try:
            from isaacsim.util.debug_draw import _debug_draw
            _debug_draw.acquire_debug_draw_interface().clear_lines()
        except Exception:
            pass

    episode_idx = 0
    completed_episodes = 0
    successful_episodes = 0
    failure_dir = None
    if args.save_failures and not args.no_controller:
        failure_dir = os.path.join(args.failures_dir, time.strftime("%Y%m%d_%H%M%S"))
        os.makedirs(failure_dir, exist_ok=True)

    try:
        while simulation_app.is_running():
            if args.episodes > 0 and episode_idx >= args.episodes:
                print(f"\n[SO-101] Finished requested {args.episodes} episodes. Exiting...")
                break
            episode_idx += 1

            print(f"\n>>> [SO-101] Starting Episode {episode_idx}...")
            reset_options = {"episode_id": episode_idx}
            if args.target_cells:
                reset_options["cell_idx"] = args.target_cells[(episode_idx - 1) % len(args.target_cells)]
            if args.target_bin_cells:
                reset_options["bin_cell_idx"] = args.target_bin_cells[(episode_idx - 1) % len(args.target_bin_cells)]
            reset_seed = (args.seed + episode_idx - 1) if args.seed is not None else None
            obs, info = env.reset(seed=reset_seed, options=reset_options)
            init_b_pos, init_b_ori, init_bin_pos, init_bin_ori = env.get_object_poses()
            hold_action = obs["joint_positions"].copy()
            if not args.no_controller:
                controller.reset(episode_id=episode_idx)

            active_cell = info.get("cell_idx", None)
            active_bin_cell = info.get("bin_cell_idx", None)
            from randomisation import LegoBrickRandomisation, BinRandomisation
            brick_rand = next((r for r in env.randomizers if isinstance(r, LegoBrickRandomisation)), None)
            bin_rand = next((r for r in env.randomizers if isinstance(r, BinRandomisation)), None)
            if active_cell is not None and brick_rand:
                label = brick_rand.get_cell_label(active_cell)
                print(f"  [SO-101] Episode {episode_idx} | Active Stratified Cell: {label}")
            if active_bin_cell is not None and bin_rand:
                bin_label = bin_rand.get_cell_label(active_bin_cell)
                bin_yaw = info.get("bin_yaw_deg")
                yaw_str = f" (Yaw: {bin_yaw:.1f}°)" if bin_yaw is not None else ""
                print(f"  [SO-101] Episode {episode_idx} | Active Stratified Bin Cell: {bin_label}{yaw_str}")

            step = 0
            while simulation_app.is_running():
                # Allow user to pause simulation in GUI while keeping interface responsive
                if not app_utils.is_playing():
                    simulation_app.update()
                    continue

                step += 1

                # Read live object poses using Gym environment
                b_pos, b_ori, b_bin, b_bin_ori = env.get_object_poses()

                # Step controller or hold initial pose
                action = hold_action if args.no_controller else controller.step(b_pos, b_ori, b_bin)

                # Step environment with commanded action
                obs, reward, terminated, truncated, step_info = env.step(action)

                if not args.no_controller:
                    # Check task completion: brick physically inside bin AND arm retracted home
                    is_in_bin = env.is_brick_in_bin(brick_pos=b_pos, bin_pos=b_bin, bin_ori=b_bin_ori)
                    arm_home = controller.is_phase_converged(controller.phase.RETRACT_HOME)

                    if is_in_bin and arm_home:
                        completed_episodes += 1
                        successful_episodes += 1
                        print(f"\n>>> [SO-101] Pick & Place task completed successfully (brick inside bin at step {step})! [{successful_episodes}/{completed_episodes}]\n")
                        break

                if not args.no_controller and (truncated or step >= args.max_steps):
                    completed_episodes += 1
                    print(f"\n>>> [SO-101] Episode {episode_idx} finished without successful placement ({step} steps). [{successful_episodes}/{completed_episodes}]\n")
                    if failure_dir is not None:
                        import cv2
                        fail_rec = {
                            "episode": episode_idx,
                            "seed": reset_seed,
                            "steps": step,
                            "phase": controller.phase.name,
                            "cell_idx": info.get("cell_idx"),
                            "bin_cell_idx": info.get("bin_cell_idx"),
                            "init_brick_pos": np.asarray(init_b_pos).tolist(),
                            "init_brick_ori": np.asarray(init_b_ori).tolist(),
                            "init_bin_pos": np.asarray(init_bin_pos).tolist(),
                            "final_brick_pos": np.asarray(b_pos).tolist(),
                            "final_bin_pos": np.asarray(b_bin).tolist(),
                            "is_in_bin": bool(env.is_brick_in_bin(brick_pos=b_pos, bin_pos=b_bin, bin_ori=b_bin_ori)),
                            "arm_home": bool(controller.is_phase_converged(controller.phase.RETRACT_HOME)),
                        }
                        with open(os.path.join(failure_dir, "failures.jsonl"), "a", encoding="utf-8") as f:
                            f.write(json.dumps(fail_rec) + "\n")
                        for cam_key, tag in (("overhead_rgb", "overhead"), ("wrist_rgb", "wrist")):
                            img = obs.get(cam_key)
                            if img is not None:
                                cv2.imwrite(
                                    os.path.join(failure_dir, f"ep_{episode_idx:04d}_{tag}.png"),
                                    cv2.cvtColor(np.asarray(img, dtype=np.uint8), cv2.COLOR_RGB2BGR),
                                )
                    break

    except KeyboardInterrupt:
        print("\n[SO-101] Interrupted by user.")
    finally:
        if completed_episodes > 0:
            rate = 100.0 * successful_episodes / completed_episodes
            print(f"\n[SO-101] Summary: {successful_episodes}/{completed_episodes} episodes succeeded ({rate:.1f}%).")
        env.close()
        simulation_app.close()


if __name__ == "__main__":
    main()
