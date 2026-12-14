"""
Main execution script for SO-101 Pick and Place environment in Isaac Sim.
Uses standard Gymnasium interface (SO101LegoPickPlaceGymEnv) and
cuMotion RMPflow pick-and-place controller (SO101PickPlaceController).
"""

import os
import sys
import argparse
import numpy as np

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(CURRENT_DIR, "..", ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from envs.env_utils import add_workspace_args, resolve_workspace_env_kwargs

# Parse CLI arguments before SimulationApp startup
parser = argparse.ArgumentParser(
    description="Run SO-101 Lego Pick-and-Place simulation with Gymnasium environment"
)
parser.add_argument("--headless", action="store_true", default=False, help="Run headless or GUI")
parser.add_argument("--no-cameras", action="store_true", default=False, help="Disable camera sensors")
parser.add_argument("--episodes", type=int, default=0, help="Number of episodes to run (0 for continuous loop)")
parser.add_argument("--max-steps", type=int, default=600, help="Max control steps per episode (default: 600)")
parser.add_argument("--decimation", type=int, default=2, help="Physics decimation factor (default: 2, 60Hz physics / 2 = 30Hz control)")
parser.add_argument("--randomize", dest="randomize", action="store_true", default=True, help="Enable domain randomization (default: True)")
parser.add_argument("--no-randomize", dest="randomize", action="store_false", help="Disable domain randomization")
parser.add_argument("--brick-rot", nargs="+", default=["full"], help="Brick rotation modes: none, yaw, xrot, yrot, full (e.g. --brick-rot xrot yaw. Default: full)")
parser.add_argument("--randomize-color", dest="randomize_color", action="store_true", default=True, help="Randomize brick color (default: True)")
parser.add_argument("--no-randomize-color", dest="randomize_color", action="store_false", help="Fixed brick color")
parser.add_argument("--randomize-bin", dest="randomize_bin", action="store_true", default=True, help="Randomize bin position (default: True)")
parser.add_argument("--no-randomize-bin", dest="randomize_bin", action="store_false", help="Fixed bin position")
parser.add_argument("--randomize-lighting", dest="randomize_lighting", action="store_true", default=True, help="Randomize lighting (default: True)")
parser.add_argument("--no-randomize-lighting", dest="randomize_lighting", action="store_false", help="Fixed lighting")
parser.add_argument("--lighting", choices=["night", "sunny"], default=None, help="Force lighting state: 'night' or 'sunny' (default: random)")
parser.add_argument("--randomize-brick-pos", dest="randomize_brick_pos", action="store_true", default=True, help="Randomize brick tabletop position (default: True)")
parser.add_argument("--no-randomize-brick-pos", dest="randomize_brick_pos", action="store_false", help="Fixed brick tabletop position")
parser.add_argument("--stratify-pos", dest="stratify_pos", action="store_true", default=True, help="Enable cell-based grid stratification for brick position (default: True)")
parser.add_argument("--no-stratify-pos", dest="stratify_pos", action="store_false", help="Disable cell-based grid stratification")
parser.add_argument("--grid-cells-x", type=int, default=3, help="Grid cells along X axis (default: 3)")
parser.add_argument("--grid-cells-y", type=int, default=3, help="Grid cells along Y axis (default: 3)")
parser.add_argument("--target-cells", "--cells", type=int, nargs="+", default=None,
                    help="Specific 0-based grid cells to cycle through, e.g. 2 5 6 (default: all cells)")
parser.add_argument("--stratify-bin-pos", dest="stratify_bin_pos", action="store_true", default=True,
                    help="Enable cell-based grid stratification for bin position (default: True)")
parser.add_argument("--no-stratify-bin-pos", dest="stratify_bin_pos", action="store_false",
                    help="Disable cell-based grid stratification for bin position")
parser.add_argument("--bin-grid-cells-x", type=int, default=3, help="Bin grid cells along X axis (default: 3)")
parser.add_argument("--bin-grid-cells-y", type=int, default=3, help="Bin grid cells along +Y axis (default: 3)")
parser.add_argument("--target-bin-cells", "--bin-cells", type=int, nargs="+", default=None,
                    help="Specific 0-based bin grid cells to cycle through, e.g. 0 4 8 (default: all cells)")
parser.add_argument("--randomize-bin-yaw", dest="randomize_bin_yaw", action="store_true", default=True,
                    help="Randomize bin tabletop yaw rotation 0-360 deg (default: True)")
parser.add_argument("--no-randomize-bin-yaw", dest="randomize_bin_yaw", action="store_false",
                    help="Keep fixed bin tabletop yaw rotation (0 deg)")
parser.add_argument("--debug-draw", dest="debug_draw", action="store_true", default=True, help="Draw brick cell grid and bin bounding box in the viewport (default: True)")
parser.add_argument("--no-debug-draw", dest="debug_draw", action="store_false", help="Disable brick and bin debug draw lines")
parser.add_argument("--preview", dest="save_preview", action="store_true", default=True, help="Save live camera preview images (default: True)")
parser.add_argument("--no-preview", dest="save_preview", action="store_false", help="Disable saving live camera preview images")
parser.add_argument("--preview-interval", type=int, default=30, help="Interval in control steps to save preview images (default: 30)")
parser.add_argument("--seed", type=int, default=None, help="Optional random seed")
parser.add_argument("--no-controller", action="store_true", default=False, help="Hold initial joint pose without running the controller (inspect scene)")
add_workspace_args(parser)

if "-h" in sys.argv or "--help" in sys.argv:
    parser.print_help()
    sys.exit(0)

args, _ = parser.parse_known_args()

if args.full_workspace and (args.target_cells is not None or args.target_bin_cells is not None):
    parser.error("--full-workspace uses uniform sampling and cannot be combined with --target-cells or --target-bin-cells.")

if args.target_cells:
    total_cells = args.grid_cells_x * args.grid_cells_y
    invalid = [c for c in args.target_cells if not (0 <= c < total_cells)]
    if invalid:
        parser.error(
            f"--target-cells {invalid} out of range: valid indices are "
            f"0..{total_cells - 1} for a {args.grid_cells_x}x{args.grid_cells_y} grid."
        )
    if not args.randomize:
        parser.error("--target-cells requires domain randomization (remove --no-randomize).")

if args.target_bin_cells:
    total_bin_cells = args.bin_grid_cells_x * args.bin_grid_cells_y
    invalid_bin = [c for c in args.target_bin_cells if not (0 <= c < total_bin_cells)]
    if invalid_bin:
        parser.error(
            f"--target-bin-cells {invalid_bin} out of range: valid indices are "
            f"0..{total_bin_cells - 1} for a {args.bin_grid_cells_x}x{args.bin_grid_cells_y} bin grid."
        )
    if not args.randomize:
        parser.error("--target-bin-cells requires domain randomization (remove --no-randomize).")

# Initialize Isaac Sim SimulationApp
from isaacsim import SimulationApp

simulation_app = SimulationApp({"headless": args.headless})

from PIL import Image
import isaacsim.core.experimental.utils.app as app_utils
from envs import SO101LegoPickPlaceGymEnv
from envs.constants import ROBOT_PRIM_PATH
from motion import SO101PickPlaceController


def save_preview(image_array: np.ndarray, file_path: str):
    """Saves uint8 RGB image to disk."""
    if image_array is None:
        return
    os.makedirs(os.path.dirname(file_path), exist_ok=True)
    if image_array.ndim == 3 and image_array.shape[2] == 4:
        image_array = image_array[:, :, :3]
    Image.fromarray(image_array).save(file_path)


def main():
    has_target_cells = args.target_cells is not None
    effective_randomize_pos = args.randomize_brick_pos or has_target_cells
    effective_stratify_pos = (not args.full_workspace) and (args.stratify_pos or has_target_cells)

    has_target_bin_cells = args.target_bin_cells is not None
    effective_randomize_bin = args.randomize_bin or has_target_bin_cells
    effective_stratify_bin_pos = (not args.full_workspace) and (
        (args.stratify_bin_pos and effective_randomize_bin) or has_target_bin_cells
    )
    total_bin_cells = max(1, args.bin_grid_cells_x) * max(1, args.bin_grid_cells_y)
    workspace_kwargs = resolve_workspace_env_kwargs(args)

    print(f"\n[SO-101] Initializing simulation via Gymnasium environment...")
    print(f"  Headless:       {args.headless}")
    print(f"  Cameras:        {not args.no_cameras}")
    print(f"  Decimation:     {args.decimation} (Control Freq: {60 // args.decimation} Hz)")
    print(f"  Max Steps:      {args.max_steps}")
    print(f"  Full Workspace: {args.full_workspace} (Uniform: {args.full_workspace})")
    print(f"  Randomize:      {args.randomize} (Rot: {args.brick_rot}, Pos: {effective_randomize_pos}, Bin: {effective_randomize_bin}, BinYaw: {args.randomize_bin_yaw}, Light: {args.randomize_lighting} [{args.lighting or 'random'}], Color: {args.randomize_color})")
    print(f"  Stratify Pos:   {effective_stratify_pos} (Grid: {args.grid_cells_x}x{args.grid_cells_y} = {args.grid_cells_x * args.grid_cells_y} cells)")
    print(f"  Target Cells:   {args.target_cells if args.target_cells else 'all'}")
    print(f"  Stratify Bin:   {effective_stratify_bin_pos} (Grid: {args.bin_grid_cells_x}x{args.bin_grid_cells_y} = {total_bin_cells} cells)")
    print(f"  Target BinCell: {args.target_bin_cells if args.target_bin_cells else 'all'}")
    print(f"  Debug Draw:     {args.debug_draw} (brick cells + bin)")
    print(f"  Bin Debug:      {args.debug_draw and effective_randomize_bin} (requires randomize_bin)")

    # 1. Instantiate Gymnasium Environment
    env = SO101LegoPickPlaceGymEnv(
        simulation_app=simulation_app,
        img_size=(224, 224),
        decimation=args.decimation,
        max_episode_steps=args.max_steps,
        randomize=args.randomize,
        brick_rot=args.brick_rot,
        randomize_color=args.randomize_color,
        randomize_bin=effective_randomize_bin,
        randomize_lighting=args.randomize_lighting,
        lighting_state=args.lighting,
        randomize_brick_pos=effective_randomize_pos,
        enable_cameras=not args.no_cameras,
        debug_draw=args.debug_draw,
        stratify_brick_pos=effective_stratify_pos,
        grid_cells_x=args.grid_cells_x,
        grid_cells_y=args.grid_cells_y,
        stratify_bin_pos=effective_stratify_bin_pos,
        bin_grid_cells_x=args.bin_grid_cells_x,
        bin_grid_cells_y=args.bin_grid_cells_y,
        bin_z_rot_range=(0.0, 360.0) if args.randomize_bin_yaw else (0.0, 0.0),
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

    preview_dir = os.path.join(PROJECT_ROOT, "camera_previews")
    episode_idx = 0
    completed_episodes = 0
    successful_episodes = 0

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

                # Periodically save camera previews to disk
                if not args.no_cameras and args.save_preview and (step % args.preview_interval == 0):
                    save_preview(obs.get("overhead_rgb"), os.path.join(preview_dir, "live_overhead.png"))
                    save_preview(obs.get("wrist_rgb"), os.path.join(preview_dir, "live_wrist.png"))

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
