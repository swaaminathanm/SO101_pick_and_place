"""
Stratified Tabletop Bin Placement Grid Evaluation for ACT Policy & Controller on SO-101 in Isaac Sim.

Systematically evaluates policy transport and placement across tabletop 2D bin placement cells (3x3 grid
within +Y workspace quadrant [0.22..0.30, 0.13..0.18]):
  - Row 2 (Far,   X ≈ 0.287m): Cell 06 (Inner), Cell 07 (Center), Cell 08 (Outer)
  - Row 1 (Mid,   X ≈ 0.260m): Cell 03 (Inner), Cell 04 (Center), Cell 05 (Outer)
  - Row 0 (Near,  X ≈ 0.233m): Cell 00 (Inner), Cell 01 (Center), Cell 02 (Outer)

Outputs:
  - Comprehensive per-cell performance table (Success Rate, Joint MAE, Gripper 3D Error)
  - ASCII 2D spatial success grid
  - Failure videos under eval_videos/<exp_name>/<timestamp>/ (no plots are written)
"""

import os
import sys
import argparse
import numpy as np

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
p = CURRENT_DIR
while p != "/" and not os.path.exists(os.path.join(p, "run.sh")):
    p = os.path.dirname(p)
PROJECT_ROOT = p
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from scripts.training.eval.eval_utils import (
    add_common_eval_args,
    format_camera_status,
    make_eval_video_path,
    make_run_timestamp,
    resolve_exp_name,
    save_eval_video,
    should_save_video,
)
from scripts.training.eval.precision_metrics import (
    EpisodePrecisionTracker,
    PrecisionMetricsLogger,
)

# Parse CLI arguments before SimulationApp initializes
parser = argparse.ArgumentParser(
    description="Stratified Bin Placement Grid Cell Evaluation for Trained ACT Policy with 2D Spatial Heatmap"
)
parser.add_argument(
    "--checkpoint",
    type=str,
    default="checkpoints/act_brick_pos_yaw_xrot_yrot/best_policy.pt",
    help="Path to trained policy checkpoint (.pt)",
)
parser.add_argument(
    "--bin-grid-cells-x",
    "--grid-cells-x",
    dest="bin_grid_cells_x",
    type=int,
    default=3,
    help="Number of bin spatial grid rows along X axis (Near -> Far, default: 3)",
)
parser.add_argument(
    "--bin-grid-cells-y",
    "--grid-cells-y",
    dest="bin_grid_cells_y",
    type=int,
    default=3,
    help="Number of bin spatial grid columns along +Y axis (Inner -> Outer, default: 3)",
)
parser.add_argument(
    "--trials-per-cell",
    dest="trials_per_cell",
    type=int,
    default=3,
    help="Number of evaluation trials per bin grid cell (default: 3)",
)
parser.add_argument(
    "--target-bin-cells",
    "--target-cells",
    "--bin-cells",
    "--cells",
    dest="target_cells",
    type=int,
    nargs="+",
    default=None,
    help="Specific bin grid cell indices to evaluate, e.g. --target-cells 6 7 8 (default: all cells)",
)
parser.add_argument("--max-steps", type=int, default=600, help="Max control steps per episode (600 = 20s at 30 Hz)")
parser.add_argument("--headless", action="store_true", default=False, help="Run headless or GUI")

# Brick & Scene Randomization Controls
parser.add_argument(
    "--brick-rot",
    nargs="+",
    default=["none"],
    help="Brick rotation modes: none, yaw, xrot, yrot, full (e.g. --brick-rot none. Default: none)",
)
parser.add_argument(
    "--randomize-brick-pos",
    dest="randomize_brick_pos",
    action="store_true",
    default=True,
    help="Randomize brick tabletop position during bin evaluation (default: True)",
)
parser.add_argument(
    "--no-randomize-brick-pos",
    dest="randomize_brick_pos",
    action="store_false",
    help="Keep fixed brick tabletop position",
)
parser.add_argument(
    "--randomize-bin-yaw",
    dest="randomize_bin_yaw",
    action="store_true",
    default=True,
    help="Randomize target bin yaw 0-360° (default: True)",
)
parser.add_argument(
    "--no-randomize-bin-yaw",
    dest="randomize_bin_yaw",
    action="store_false",
    help="Keep fixed bin yaw (0°)",
)
parser.add_argument(
    "--randomize-lighting",
    dest="randomize_lighting",
    action="store_true",
    default=True,
    help="Randomize lighting intensity and temperature (default: True)",
)
parser.add_argument(
    "--no-randomize-lighting",
    dest="randomize_lighting",
    action="store_false",
    help="Keep fixed scene lighting",
)
parser.add_argument(
    "--randomize-color",
    dest="randomize_color",
    action="store_true",
    default=True,
    help="Randomize brick color (default: True)",
)
parser.add_argument(
    "--no-randomize-color",
    dest="randomize_color",
    action="store_false",
    help="Keep fixed brick color",
)
parser.add_argument("--debug-draw", action="store_true", default=False, help="Enable viewport debug draw lines")

# Execution Modes
mode_group = parser.add_mutually_exclusive_group()
mode_group.add_argument(
    "--shadow-controller",
    action="store_true",
    default=True,
    help="Policy is LIVE (drives robot), Controller is in SHADOW mode (tracks error). [DEFAULT]",
)
mode_group.add_argument(
    "--shadow-policy",
    action="store_true",
    default=False,
    help="Controller is LIVE (drives robot), Policy is in SHADOW mode (evaluates divergence).",
)

# Temporal Ensembling
parser.add_argument(
    "--temporal-ensemble",
    dest="temporal_ensemble",
    action="store_true",
    default=True,
    help="Enable temporal ensembling (default: True)",
)
parser.add_argument(
    "--no-ensemble",
    dest="temporal_ensemble",
    action="store_false",
    help="Disable temporal ensembling (use immediate first action)",
)
parser.add_argument(
    "--decay-rate",
    type=float,
    default=0.01,
    help="Exponential decay rate m for weighting older predictions: w = exp(-m * age) (default: 0.01)",
)
parser.add_argument("--chunk-size", type=int, default=50, help="Future action chunk size (default: 50)")
parser.add_argument("--action-dim", type=int, default=6, help="Action dimension (default: 6)")
parser.add_argument(
    "--gripper-effort",
    type=float,
    default=0.3,
    help="Gripper max effort (N*m) on the sim drive (default: 0.3)",
)
parser.add_argument(
    "--closed-pos",
    type=float,
    default=None,
    help="Override the controller's closed jaw position in rad (default: controller default -0.10)",
)
add_common_eval_args(parser)

if "-h" in sys.argv or "--help" in sys.argv:
    parser.print_help()
    sys.exit(0)

args, unknown_args = parser.parse_known_args()
if unknown_args:
    print(f"[WARN] Ignoring unrecognized CLI arguments: {' '.join(unknown_args)}")
    print("[WARN] Check spelling; unknown flags are silently dropped and do NOT change the eval schedule.")

# Fail fast on an out-of-range --target-cells before Isaac Sim / env initialization
_total_grid_cells = args.bin_grid_cells_x * args.bin_grid_cells_y
if args.target_cells:
    _invalid_cells = [c for c in args.target_cells if not (0 <= int(c) < _total_grid_cells)]
    if _invalid_cells:
        parser.error(
            f"--target-bin-cells {_invalid_cells} out of range: valid indices are "
            f"0..{_total_grid_cells - 1} for a {args.bin_grid_cells_x}x{args.bin_grid_cells_y} bin grid."
        )

# Initialize Isaac Sim SimulationApp
from isaacsim import SimulationApp

simulation_app = SimulationApp({"headless": args.headless})

import torch
from envs import SO101LegoPickPlaceGymEnv
from models.act import ACTPolicy
from models.processor import RobotObservationProcessor
from models.temporal_ensemble import TemporalEnsembleBuffer
from motion import SO101PickPlaceController
from randomisation import BinRandomisation


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"

    if args.shadow_policy:
        mode = "shadow_policy"
        live_agent = "controller"
        shadow_agent = "policy"
        mode_desc = "CONTROLLER LIVE | POLICY SHADOW"
    else:
        mode = "shadow_controller"
        live_agent = "policy"
        shadow_agent = "controller"
        mode_desc = "POLICY LIVE | CONTROLLER SHADOW"

    total_cells = args.bin_grid_cells_x * args.bin_grid_cells_y
    bin_z_rot_range = (0.0, 360.0) if args.randomize_bin_yaw else (0.0, 0.0)

    # 1. Instantiate Gymnasium Environment with Stratified Bin Position
    env = SO101LegoPickPlaceGymEnv(
        simulation_app=simulation_app,
        img_size=(224, 224),
        decimation=2,  # 60 Hz physics / 2 = 30 Hz control loop
        max_episode_steps=args.max_steps,
        randomize=True,
        brick_rot=args.brick_rot,
        randomize_color=args.randomize_color,
        randomize_bin=True,
        randomize_lighting=args.randomize_lighting,
        randomize_brick_pos=args.randomize_brick_pos,
        enable_overhead=not args.hide_overhead,
        enable_wrist=not args.hide_wrist,
        debug_draw=args.debug_draw,
        stratify_brick_pos=False,
        stratify_yaw=False,
        stratify_bin_pos=True,
        bin_grid_cells_x=args.bin_grid_cells_x,
        bin_grid_cells_y=args.bin_grid_cells_y,
        bin_z_rot_range=bin_z_rot_range,
    )

    # 2. Load Trained ACT Policy Checkpoint
    checkpoint_path = args.checkpoint
    if not os.path.isabs(checkpoint_path) and not os.path.exists(checkpoint_path):
        checkpoint_path = os.path.join(PROJECT_ROOT, checkpoint_path)

    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(f"Checkpoint not found at: {checkpoint_path}")

    print(f"\n[ACT] Loading model checkpoint from: {checkpoint_path}")
    checkpoint = torch.load(checkpoint_path, map_location=device)
    stats = checkpoint["stats"]

    processor = RobotObservationProcessor(stats=stats, img_size=(224, 224), device=device)
    policy = ACTPolicy(
        state_dim=args.action_dim,
        action_dim=args.action_dim,
        chunk_size=args.chunk_size,
        hidden_dim=256,
        latent_dim=32,
        camera_names=("overhead", "wrist"),
        pretrained_backbone=True,
    ).to(device)

    state_dict = checkpoint["model_state_dict"] if "model_state_dict" in checkpoint else checkpoint
    policy.load_state_dict(state_dict)
    policy.eval()

    epoch = checkpoint.get("epoch", "N/A")
    val_loss = checkpoint.get("val_loss", 0.0)
    print(f"[ACT] Policy successfully loaded from epoch {epoch} (Val Loss: {val_loss:.4f})")

    exp_name = resolve_exp_name(checkpoint_path, args.exp_name)
    run_timestamp = make_run_timestamp()

    ensembler = TemporalEnsembleBuffer(
        chunk_size=args.chunk_size,
        action_dim=args.action_dim,
        decay_rate=args.decay_rate,
    )

    # 3. Initialize cuMotion Reference Controller
    print("\n[Controller] Initializing cuMotion RMPflow Pick-and-Place Controller...")
    controller = SO101PickPlaceController(
        articulation=env.sim_env._articulation,
        world_interface=env.world_interface,
        robot_prim_path="/World/so101",
        half_width=getattr(env.sim_env, "half_width", None),
        gripper_max_effort=args.gripper_effort,
        **({"closed_pos": args.closed_pos} if args.closed_pos is not None else {}),
    )
    controller.initialize()
    controller._PHYSICS_DT = (1.0 / 60.0) * env.decimation

    precision_tracker = EpisodePrecisionTracker(
        kinematics=controller._cumotion_robot.kinematics,
        articulation=env.sim_env._articulation,
    )
    metrics_logger = PrecisionMetricsLogger(
        log_dir=args.log_dir,
        exp_name=exp_name,
        run_timestamp=run_timestamp,
        project_root=PROJECT_ROOT,
        suite="bin_pos",
        mode=mode,
        hide_overhead=args.hide_overhead,
        hide_wrist=args.hide_wrist,
    )

    # Resolve the evaluated bin cell subset (--target-cells), keeping true grid indices
    if args.target_cells:
        eval_cells = []
        for c in args.target_cells:
            c_idx = int(c)
            if c_idx not in eval_cells:
                eval_cells.append(c_idx)
    else:
        eval_cells = list(range(total_cells))

    # Build Stratified Evaluation Schedule across the selected Bin Position Grid Cells
    eval_schedule = []
    for c_idx in eval_cells:
        for trial in range(1, args.trials_per_cell + 1):
            eval_schedule.append((c_idx, trial))

    total_eval_episodes = len(eval_schedule)

    cell_stats = {
        c: {
            "trials": 0,
            "successes": 0,
            "maes": [],
            "ee_errs": [],
        }
        for c in eval_cells
    }

    success_count = 0
    all_episodes_mae = []
    all_episodes_ee_err = []

    bin_rand = next((r for r in getattr(env, "randomizers", []) if isinstance(r, BinRandomisation)), None)

    eval_cell_desc = ", ".join(
        (bin_rand.get_cell_label(c) if bin_rand else f"BinCell {c}") for c in eval_cells
    )

    print("\n" + "=" * 70)
    print("      SO-101 Stratified Bin Placement Grid Evaluation")
    print(f"  Experiment Name:    {exp_name}")
    print(f"  Execution Mode:     {mode_desc}")
    print(f"  Live Agent:         {live_agent.upper()}")
    print(f"  Shadow Agent:       {shadow_agent.upper()}")
    print(f"  Checkpoint:         {checkpoint_path}")
    print(f"  Cameras:            {format_camera_status(args)}")
    print(f"  Eval Videos:        {args.save_videos} -> {os.path.join(args.video_dir, exp_name, run_timestamp)}")
    print(f"  Episode CSV:        {metrics_logger.csv_path}")
    print(f"  Bin Grid Dims:      {args.bin_grid_cells_x}x{args.bin_grid_cells_y} = {total_cells} cells")
    print(f"  Cells Evaluated:    {len(eval_cells)}/{total_cells} -> {eval_cells}")
    print(f"  Cell Labels:        {eval_cell_desc}")
    print(f"  Trials per Cell:    {args.trials_per_cell}")
    print(f"  Total Episodes:     {total_eval_episodes} ({len(eval_cells)} cells x {args.trials_per_cell} trials)")
    rot_str = " ".join(args.brick_rot) if isinstance(args.brick_rot, list) else str(args.brick_rot)
    print(f"  Brick Rotation:     {rot_str.upper()}")
    print(f"  Brick Pos Rand:     {args.randomize_brick_pos}")
    print(f"  Bin Yaw Rand:       {args.randomize_bin_yaw} ({bin_z_rot_range[0]:.0f}°-{bin_z_rot_range[1]:.0f}°)")
    print(f"  Max Steps/Episode:  {args.max_steps} ({args.max_steps / 30.0:.1f}s)")
    print(f"  Temporal Ensemble:  {args.temporal_ensemble} (decay={args.decay_rate}, chunk={args.chunk_size})")
    closed_pos_eff = getattr(controller, "_closed_pos", args.closed_pos)
    closed_pos_str = f"{closed_pos_eff:.3f} rad ({np.degrees(closed_pos_eff):.1f}°)" if closed_pos_eff is not None else "N/A"
    print(f"  Gripper Max Effort: {args.gripper_effort:.2f} N*m")
    print(f"  Gripper Closed Pos: {closed_pos_str}")
    print("=" * 70 + "\n")

    for ep_num, (target_cell, trial_idx) in enumerate(eval_schedule, start=1):
        if not simulation_app.is_running():
            break

        obs, info = env.reset(options={"episode_id": ep_num, "bin_cell_idx": target_cell})
        active_cell = info.get("bin_cell_idx", target_cell)
        if active_cell not in cell_stats:
            cell_stats[active_cell] = {"trials": 0, "successes": 0, "maes": [], "ee_errs": []}
        ensembler.reset()
        controller.reset(episode_id=ep_num)
        precision_tracker.reset()

        c_label = bin_rand.get_cell_label(active_cell) if bin_rand else f"BinCell {active_cell}"
        bin_yaw = info.get("bin_yaw_deg")
        yaw_info = f" | BinYaw={bin_yaw:.1f}°" if bin_yaw is not None else ""
        print(
            f"\n>>> Starting Episode {ep_num}/{total_eval_episodes} [{mode_desc}] | "
            f"Bin {c_label}{yaw_info} (Trial {trial_idx}/{args.trials_per_cell})..."
        )

        done = False
        step = 0
        ep_maes = []
        ep_steps = []
        ep_ee_errors_cm = []
        ep_video_overhead = []
        ep_video_wrist = []
        terminated = False

        while not done and simulation_app.is_running():
            step += 1

            if args.save_videos != "none":
                ep_video_overhead.append(obs["overhead_rgb"])
                ep_video_wrist.append(obs["wrist_rgb"])

            # A. Compute Policy Action
            inputs = processor.process_observation(obs)

            with torch.no_grad():
                pred_chunk_norm = policy(
                    images=inputs["images"],
                    state=inputs["state"],
                    actions=None,
                )
            pred_chunk_rad = processor.unnormalize_action(pred_chunk_norm, to_numpy=True)
            if args.temporal_ensemble:
                policy_action = ensembler.update_and_query(pred_chunk_rad)
            else:
                policy_action = pred_chunk_rad[0]

            # B. Compute cuMotion Reference Controller Action
            b_pos, b_ori, b_bin, b_bin_ori = env.get_object_poses()
            precision_tracker.record_step(obs["joint_positions"], b_pos, b_bin, b_bin_ori)
            controller_action = controller.step(b_pos, b_ori, b_bin)

            # C. Shadow Divergence & Kinematic Metrics
            action_diff = np.abs(policy_action - controller_action)
            step_mae = float(np.mean(action_diff))
            ep_maes.append(step_mae)
            ep_steps.append(step)

            kin = controller._cumotion_robot.kinematics
            pos_policy = np.array(kin.position(policy_action[:5], "gripper_frame_link"), dtype=np.float32)
            pos_ctrl = np.array(kin.position(controller_action[:5], "gripper_frame_link"), dtype=np.float32)
            step_ee_err_cm = float(np.linalg.norm(pos_policy - pos_ctrl) * 100.0)
            ep_ee_errors_cm.append(step_ee_err_cm)

            if step % 30 == 0:
                joint_names = ["pan", "lift", "elbow", "w_flex", "w_roll", "grip"]
                diff_deg = np.degrees(action_diff)
                diff_str = " ".join(f"{name}:{d:.1f}°" for name, d in zip(joint_names, diff_deg))
                print(
                    f"  ... step {step:3d} | Live: {live_agent.upper():10s} | "
                    f"Joint MAE: {np.degrees(step_mae):.2f}° | EE Error: {step_ee_err_cm:.2f} cm | Diff: [{diff_str}]"
                )

            # D. Live Action Step
            action_to_step = policy_action if live_agent == "policy" else controller_action

            # E. Step Gymnasium Environment
            obs, reward, terminated, truncated, step_info = env.step(action_to_step)
            done = terminated or truncated

            if terminated:
                if args.save_videos != "none":
                    ep_video_overhead.append(obs["overhead_rgb"])
                    ep_video_wrist.append(obs["wrist_rgb"])
                print(f"  >>> SUCCESS: Brick placed in bin at step {step} ({step / 30.0:.2f}s)!")
                success_count += 1
                break

        if not terminated:
            print(f"  >>> Episode {ep_num} ended without placement (steps: {step}).")

        b_pos_f, _, b_bin_f, b_bin_ori_f = env.get_object_poses()
        precision_tracker.record_step(obs["joint_positions"], b_pos_f, b_bin_f, b_bin_ori_f)
        ep_precision = precision_tracker.finalize_episode(
            final_brick_pos=b_pos_f,
            final_bin_pos=b_bin_f,
            final_bin_ori=b_bin_ori_f,
        )
        grasp_line, drop_line = EpisodePrecisionTracker.format_console_lines(ep_precision)
        print(grasp_line)
        print(drop_line)

        if should_save_video(args.save_videos, terminated) and ep_video_overhead:
            vid_path = make_eval_video_path(
                video_dir=args.video_dir,
                exp_name=exp_name,
                suite="bin_pos",
                mode=mode,
                tag=f"bincell{active_cell:02d}",
                ep_num=ep_num,
                is_success=terminated,
                project_root=PROJECT_ROOT,
                run_timestamp=run_timestamp,
            )
            save_eval_video(ep_video_overhead, ep_video_wrist, vid_path)

        # Update per-cell statistics
        cell_stats[active_cell]["trials"] += 1
        if terminated:
            cell_stats[active_cell]["successes"] += 1

        ep_mean_mae_deg = float("nan")
        ep_mean_ee_err = float("nan")
        if len(ep_maes) > 0:
            ep_mean_mae = float(np.mean(ep_maes))
            ep_mean_mae_deg = float(np.degrees(ep_mean_mae))
            all_episodes_mae.append(ep_mean_mae)
            ep_mean_ee_err = float(np.mean(ep_ee_errors_cm))
            all_episodes_ee_err.append(ep_mean_ee_err)

            cell_stats[active_cell]["maes"].append(ep_mean_mae)
            cell_stats[active_cell]["ee_errs"].append(ep_mean_ee_err)

            steps_arr = np.array(ep_steps)
            ee_arr = np.array(ep_ee_errors_cm)
            maes_arr_deg = np.degrees(np.array(ep_maes))
            mask_50_125 = (steps_arr >= 50) & (steps_arr <= 125)

            grasp_str = ""
            if np.any(mask_50_125):
                grasp_mae = float(np.mean(maes_arr_deg[mask_50_125]))
                grasp_ee = float(np.mean(ee_arr[mask_50_125]))
                grasp_str = f" | Steps 50–125: Joint MAE = {grasp_mae:.1f}°, Gripper Error = {grasp_ee:.2f} cm"

            print(
                f"  >>> Episode {ep_num} (Bin {c_label}): Mean Joint MAE = {ep_mean_mae_deg:.2f}° ({ep_mean_mae:.4f} rad) | "
                f"Mean EE Error = {ep_mean_ee_err:.2f} cm{grasp_str}"
            )

        metrics_logger.log_episode(
            episode=ep_num,
            is_success=terminated,
            steps=step,
            metrics=ep_precision,
            tag=f"bincell{active_cell:02d}",
            mean_joint_mae_deg=ep_mean_mae_deg,
            mean_ee_err_cm=ep_mean_ee_err,
            bin_cell_idx=active_cell,
        )

    # Evaluation Summary
    success_rate = 100.0 * success_count / max(1, total_eval_episodes)
    print("\n" + "=" * 70)
    print("  OVERALL BIN PLACEMENT EVALUATION SUMMARY")
    print(f"  Execution Mode:            {mode_desc}")
    print(f"  Total Episodes:            {total_eval_episodes}")
    print(f"  Successes:                 {success_count}")
    print(f"  Success Rate:              {success_rate:.1f}%")
    if len(all_episodes_mae) > 0:
        overall_mae = float(np.mean(all_episodes_mae))
        print(f"  Overall Shadow Divergence: {np.degrees(overall_mae):.2f}° ({overall_mae:.4f} rad)")
    if len(all_episodes_ee_err) > 0:
        overall_ee = float(np.mean(all_episodes_ee_err))
        print(f"  Overall Gripper 3D Error:  {overall_ee:.2f} cm ({overall_ee * 10:.1f} mm)")
    print("=" * 70 + "\n")

    # Stratified Summary by Bin Grid Cell
    print("=" * 70)
    print("  STRATIFIED EVALUATION SUMMARY BY BIN POSITION CELL")
    print("=" * 70)
    print(f"  {'Cell':4s} | {'Region Label':22s} | {'Success Rate':16s} | {'Joint MAE':10s} | {'EE Error':9s}")
    print("  -----+------------------------+------------------+------------+---------")

    nx = args.bin_grid_cells_x
    ny = args.bin_grid_cells_y

    for c_idx in eval_cells:
        c_data = cell_stats[c_idx]
        t = c_data["trials"]
        s = c_data["successes"]
        s_rate = (100.0 * s / t) if t > 0 else 0.0
        c_label = bin_rand.get_cell_label(c_idx) if bin_rand else f"BinCell {c_idx}"
        mae_deg_str = f"{np.degrees(np.mean(c_data['maes'])):.2f}°" if len(c_data["maes"]) > 0 else "N/A"
        ee_cm_str = f"{np.mean(c_data['ee_errs']):.2f} cm" if len(c_data["ee_errs"]) > 0 else "N/A"
        print(f"  {c_idx:02d}   | {c_label:22s} | {s_rate:5.1f}% ({s}/{t})      | {mae_deg_str:>10s} | {ee_cm_str:>9s}")

    print("  -----+------------------------+------------------+------------+---------")

    # ASCII Spatial Grid
    row_names = ["Far", "Mid", "Near"] if nx == 3 else [f"R{nx - 1 - r}" for r in range(nx)]
    col_names = ["Inner", "Center", "Outer"] if ny == 3 else [f"C{c}" for c in range(ny)]

    print("\n  BIN PLACEMENT SPATIAL SUCCESS RATE HEATMAP (Top=Far X, Bottom=Near X, Inner->Outer +Y):")
    divider_len = 16 + 21 * ny
    print("  +" + "-" * (divider_len - 3) + "+")
    for r_disp in range(nx):
        i = (nx - 1) - r_disp  # Row index: nx-1 (Far) down to 0 (Near)
        r_label = row_names[r_disp] if r_disp < len(row_names) else f"Row {i}"
        row_str = f"  | {r_label:6s} |"
        for j in range(ny):
            c_idx = i * ny + j
            c_data = cell_stats.get(c_idx)
            if c_data is None or c_data["trials"] == 0:
                row_str += f" [k={c_idx:02d}] {'n/a':^14s} |"
                continue
            t = c_data["trials"]
            s = c_data["successes"]
            rate = (100.0 * s / t) if t > 0 else 0.0
            row_str += f" [k={c_idx:02d}] {rate:5.1f}% ({s}/{t}) |"
        print(row_str)
    print("  +" + "-" * (divider_len - 3) + "+")
    col_header = "  |        |"
    for j in range(ny):
        c_label = col_names[j] if j < len(col_names) else f"Col {j}"
        col_header += f" {c_label:^18s} |"
    print(col_header)
    print("  +" + "-" * (divider_len - 3) + "+\n")

    env.close()
    simulation_app.close()


if __name__ == "__main__":
    main()
