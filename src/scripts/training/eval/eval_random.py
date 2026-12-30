"""
Randomized Domain Evaluation for ACT Policy & Controller on SO-101 in Isaac Sim.

Evaluates manipulation performance under full domain randomization:
  - Randomized tabletop brick position (continuous uniform)
  - Randomized brick orientation (none, yaw 360°, or full 3D X/Y/Z)
  - Randomized target bin position and orientation
  - Randomized scene lighting (intensity, temperature, direction)
  - Randomized brick color

Outputs:
  - Overall success rate, Joint MAE divergence, and Gripper 3D position error
  - Failure videos under eval_videos/<exp_name>/<timestamp>/ (no plots are written)
"""

import os
import sys
import argparse
import datetime
import numpy as np

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
p = CURRENT_DIR
while p != "/" and not os.path.exists(os.path.join(p, "run.sh")):
    p = os.path.dirname(p)
PROJECT_ROOT = p
SRC_DIR = os.path.join(PROJECT_ROOT, "src")
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from envs.env_utils import add_workspace_args, resolve_workspace_env_kwargs
from scripts.training.eval.eval_utils import (
    add_common_eval_args,
    format_camera_status,
    make_eval_video_path,
    make_run_timestamp,
    resolve_exp_name,
    save_eval_video,
    should_save_video,
)

# Parse CLI arguments before SimulationApp initializes
parser = argparse.ArgumentParser(
    description="Evaluate Trained ACT Policy under Domain Randomization (Pos, Rot, Bin, Lighting, Color)"
)
parser.add_argument(
    "--checkpoint",
    type=str,
    default="checkpoints/act_pretrained_100ep/best_policy.pt",
    help="Path to trained policy checkpoint (.pt)",
)
parser.add_argument("--episodes", type=int, default=20, help="Number of randomized evaluation episodes (default: 20)")
parser.add_argument("--max-steps", type=int, default=600, help="Max control steps per episode (600 = 20s at 30 Hz)")
parser.add_argument("--headless", action="store_true", default=False, help="Run headless or GUI")

# Position & Scene Randomization Controls
parser.add_argument(
    "--randomize-brick-pos",
    dest="randomize_brick_pos",
    action="store_true",
    default=True,
    help="Randomize brick tabletop position (default: True)",
)
parser.add_argument(
    "--no-randomize-brick-pos",
    dest="randomize_brick_pos",
    action="store_false",
    help="Keep fixed brick tabletop position",
)
parser.add_argument("--grid-cells-x", type=int, default=3, help="Grid cells along X axis (default: 3)")
parser.add_argument("--grid-cells-y", type=int, default=3, help="Grid cells along Y axis (default: 3)")
parser.add_argument(
    "--target-cells",
    "--cells",
    type=int,
    nargs="+",
    default=None,
    help="Specific 0-based grid cells to evaluate (default: all cells)",
)
parser.add_argument(
    "--stratify-yaw",
    dest="stratify_yaw",
    action="store_true",
    default=True,
    help="Enable yaw-bin stratification when yaw rotation is active (default: True)",
)
parser.add_argument(
    "--no-stratify-yaw",
    dest="stratify_yaw",
    action="store_false",
    help="Disable yaw-bin stratification (sample yaw uniformly)",
)
parser.add_argument("--num-yaw-bins", type=int, default=8, help="Number of yaw bins across 360 deg (default: 8)")
parser.add_argument(
    "--target-yaw-bins",
    "--yaw-bins",
    type=int,
    nargs="+",
    default=None,
    help="Specific 0-based yaw bin indices to evaluate (default: all bins)",
)
parser.add_argument(
    "--randomize-bin",
    dest="randomize_bin",
    action="store_true",
    default=True,
    help="Randomize target bin position & yaw (default: True)",
)
parser.add_argument(
    "--no-randomize-bin",
    dest="randomize_bin",
    action="store_false",
    help="Keep fixed bin pose",
)
parser.add_argument(
    "--randomize-lighting",
    dest="randomize_lighting",
    action="store_true",
    default=True,
    help="Randomize lighting intensity, color temperature, and angle (default: True)",
)
parser.add_argument(
    "--no-randomize-lighting",
    dest="randomize_lighting",
    action="store_false",
    help="Keep fixed scene lighting",
)
parser.add_argument(
    "--lighting",
    choices=["night", "sunny"],
    default=None,
    help="Fix lighting state to 'night' or 'sunny' (default: random)",
)
parser.add_argument(
    "--randomize-table",
    dest="randomize_table",
    action="store_true",
    default=True,
    help="Randomize tabletop texture/tint/roughness/UV (default: True)",
)
parser.add_argument(
    "--no-randomize-table",
    dest="randomize_table",
    action="store_false",
    help="Disable tabletop texture/tint/roughness/UV-rotation randomization",
)
parser.add_argument(
    "--table-texture",
    type=str,
    default=None,
    help="Fix tabletop texture to a specific PNG filename or path (e.g. assets/table_textures/real_mahogany_wood.png)",
)
parser.add_argument(
    "--randomize-color",
    "--randomize-brick-color",
    dest="randomize_color",
    action="store_true",
    default=True,
    help="Randomize brick color (default: True)",
)
parser.add_argument(
    "--no-randomize-color",
    "--no-randomize-brick-color",
    dest="randomize_color",
    action="store_false",
    help="Keep fixed brick color",
)
parser.add_argument("--debug-draw", action="store_true", default=False, help="Enable viewport debug draw lines")

# Execution Mode (Policy is LIVE by default)
parser.add_argument(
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
add_workspace_args(parser)
add_common_eval_args(parser)

if "-h" in sys.argv or "--help" in sys.argv:
    parser.print_help()
    sys.exit(0)

args, _ = parser.parse_known_args()

if args.target_cells is not None:
    total_cells = max(1, args.grid_cells_x) * max(1, args.grid_cells_y)
    invalid = [c for c in args.target_cells if not (0 <= c < total_cells)]
    if invalid:
        parser.error(
            f"--target-cells {invalid} out of range: valid indices are "
            f"0..{total_cells - 1} for a {args.grid_cells_x}x{args.grid_cells_y} grid."
        )

if args.num_yaw_bins < 1:
    parser.error("--num-yaw-bins must be >= 1.")

if args.target_yaw_bins is not None:
    invalid_yaw = [b for b in args.target_yaw_bins if not (0 <= b < args.num_yaw_bins)]
    if invalid_yaw:
        parser.error(
            f"--target-yaw-bins {invalid_yaw} out of range: valid indices are 0..{args.num_yaw_bins - 1}."
        )

# Initialize Isaac Sim SimulationApp
from isaacsim import SimulationApp

simulation_app = SimulationApp({"headless": args.headless})

import torch
from envs import SO101LegoPickPlaceGymEnv
from models.hf_act import HFACTPipeClient
from models.processor import RobotObservationProcessor
from models.temporal_ensemble import TemporalEnsembleBuffer
from motion import SO101PickPlaceController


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

    ws_kwargs = resolve_workspace_env_kwargs(args)
    total_cells = max(1, args.grid_cells_x) * max(1, args.grid_cells_y)
    target_cells = args.target_cells if args.target_cells is not None else list(range(total_cells))
    effective_randomize_pos = args.randomize_brick_pos or (args.target_cells is not None)
    effective_stratify_pos = effective_randomize_pos

    has_yaw_rot = True
    effective_stratify_yaw = args.stratify_yaw or (args.target_yaw_bins is not None)
    target_yaw_bins = (
        args.target_yaw_bins if args.target_yaw_bins is not None else list(range(args.num_yaw_bins))
    )

    # 1. Instantiate Gymnasium Environment with Domain Randomization
    env = SO101LegoPickPlaceGymEnv(
        simulation_app=simulation_app,
        img_size=(224, 224),
        decimation=2,  # 60 Hz physics / 2 = 30 Hz control loop
        max_episode_steps=args.max_steps,
        randomize=True,
        randomize_brick_rot=has_yaw_rot,
        randomize_color=args.randomize_color,
        randomize_bin=args.randomize_bin,
        randomize_lighting=args.randomize_lighting,
        lighting_state=args.lighting,
        randomize_table=args.randomize_table,
        table_texture=args.table_texture,
        randomize_brick_pos=effective_randomize_pos,
        enable_overhead=not args.hide_overhead,
        enable_wrist=not args.hide_wrist,
        debug_draw=args.debug_draw,
        stratify_brick_pos=effective_stratify_pos,
        grid_cells_x=args.grid_cells_x,
        grid_cells_y=args.grid_cells_y,
        stratify_yaw=effective_stratify_yaw,
        num_yaw_bins=args.num_yaw_bins,
        **ws_kwargs,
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
    policy_type = checkpoint.get("policy_type", "hf_act")
    ckpt_cfg = checkpoint.get("config", {})
    eff_chunk_size = int(ckpt_cfg.get("chunk_size", args.chunk_size))

    if policy_type != "hf_act":
        raise ValueError(f"Unsupported policy_type '{policy_type}'; only 'hf_act' checkpoints are supported.")
    policy = HFACTPipeClient(checkpoint_path)

    epoch = checkpoint.get("epoch", "N/A")
    val_loss = checkpoint.get("val_loss", 0.0)
    print(f"[ACT] Policy ({policy_type}) successfully loaded from epoch {epoch} (Val Loss: {val_loss:.4f})")

    exp_name = resolve_exp_name(checkpoint_path, args.exp_name)
    run_timestamp = make_run_timestamp()

    ensembler = TemporalEnsembleBuffer(
        chunk_size=eff_chunk_size,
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
    )
    controller.initialize()
    controller._PHYSICS_DT = (1.0 / 60.0) * env.decimation

    success_count = 0
    cell_stats = {c: [0, 0] for c in target_cells} if effective_stratify_pos else {}
    yaw_stats = {y: [0, 0] for y in target_yaw_bins} if effective_stratify_yaw else {}
    matrix_stats = (
        {(c, y): [0, 0] for c in target_cells for y in target_yaw_bins}
        if (effective_stratify_pos and effective_stratify_yaw)
        else {}
    )
    all_episodes_mae = []
    all_episodes_ee_err = []

    print("\n" + "=" * 70)
    print("      SO-101 Domain-Randomized Policy Evaluation")
    print(f"  Experiment Name:     {exp_name}")
    print(f"  Execution Mode:      {mode_desc}")
    print(f"  Live Agent:          {live_agent.upper()}")
    print(f"  Shadow Agent:        {shadow_agent.upper()}")
    print(f"  Checkpoint:          {checkpoint_path}")
    print(f"  Cameras:             {format_camera_status(args)}")
    print(f"  Eval Videos:         {args.save_videos} -> {os.path.join(args.video_dir, exp_name, run_timestamp)}")
    print(f"  Total Episodes:      {args.episodes}")
    print(f"  Max Steps/Episode:   {args.max_steps} ({args.max_steps / 30.0:.1f}s)")
    print("  Brick Rotation:      YAW (360 deg)")
    print(f"  Brick Position Rand: {effective_randomize_pos}")
    print(f"  Target Cells:        {target_cells if effective_stratify_pos else 'disabled'} ({args.grid_cells_x}x{args.grid_cells_y} grid)")
    print(f"  Target Yaw Bins:     {target_yaw_bins if effective_stratify_yaw else 'disabled'} ({args.num_yaw_bins} bins)")
    print(f"  Bin Pose Rand:       {args.randomize_bin}")
    print(f"  Lighting Rand:       {args.randomize_lighting}")
    print(f"  Color Rand:          {args.randomize_color}")
    print(f"  Temporal Ensemble:   {args.temporal_ensemble} (decay={args.decay_rate}, chunk={args.chunk_size})")
    print("=" * 70 + "\n")

    for ep in range(1, args.episodes + 1):
        if not simulation_app.is_running():
            break

        reset_options = {"episode_id": ep}
        if effective_stratify_pos and effective_stratify_yaw:
            pair_idx = (ep - 1) % (len(target_cells) * len(target_yaw_bins))
            reset_options["cell_idx"] = target_cells[pair_idx % len(target_cells)]
            reset_options["yaw_bin"] = target_yaw_bins[(pair_idx // len(target_cells)) % len(target_yaw_bins)]
        elif effective_stratify_pos:
            reset_options["cell_idx"] = target_cells[(ep - 1) % len(target_cells)]
        elif effective_stratify_yaw:
            reset_options["yaw_bin"] = target_yaw_bins[(ep - 1) % len(target_yaw_bins)]
        obs, info = env.reset(options=reset_options)
        ensembler.reset()
        controller.reset(episode_id=ep)

        active_cell = info.get("cell_idx", reset_options.get("cell_idx"))
        active_yaw = info.get("yaw_bin", reset_options.get("yaw_bin"))
        active_yaw_deg = info.get("yaw_deg")
        cell_str = f" | Cell {active_cell}" if active_cell is not None else ""
        yaw_str = (
            f" | YawBin {active_yaw} ({active_yaw_deg:.1f}°)"
            if (active_yaw is not None and active_yaw_deg is not None)
            else (f" | YawBin {active_yaw}" if active_yaw is not None else "")
        )
        print(f"\n>>> Starting Episode {ep}/{args.episodes} [{mode_desc}]{cell_str}{yaw_str}...")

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

            # D. Select Live Action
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
            print(f"  >>> Episode {ep} ended without placement (steps: {step}).")

        if active_cell is not None and active_cell in cell_stats:
            cell_stats[active_cell][1] += 1
            if terminated:
                cell_stats[active_cell][0] += 1
        if active_yaw is not None and active_yaw in yaw_stats:
            yaw_stats[active_yaw][1] += 1
            if terminated:
                yaw_stats[active_yaw][0] += 1
        if (
            active_cell is not None
            and active_yaw is not None
            and (active_cell, active_yaw) in matrix_stats
        ):
            matrix_stats[(active_cell, active_yaw)][1] += 1
            if terminated:
                matrix_stats[(active_cell, active_yaw)][0] += 1

        if should_save_video(args.save_videos, terminated) and ep_video_overhead:
            vid_path = make_eval_video_path(
                video_dir=args.video_dir,
                exp_name=exp_name,
                suite="random",
                mode=mode,
                tag="",
                ep_num=ep,
                is_success=terminated,
                project_root=PROJECT_ROOT,
                run_timestamp=run_timestamp,
            )
            save_eval_video(ep_video_overhead, ep_video_wrist, vid_path)

        ep_mean_mae_deg = float("nan")
        ep_mean_ee_err = float("nan")
        if len(ep_maes) > 0:
            ep_mean_mae = float(np.mean(ep_maes))
            ep_mean_mae_deg = float(np.degrees(ep_mean_mae))
            all_episodes_mae.append(ep_mean_mae)
            ep_mean_ee_err = float(np.mean(ep_ee_errors_cm))
            all_episodes_ee_err.append(ep_mean_ee_err)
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
                f"  >>> Episode {ep} Shadow Divergence: Mean Joint MAE = {ep_mean_mae_deg:.2f}° ({ep_mean_mae:.4f} rad) | "
                f"Mean EE Error = {ep_mean_ee_err:.2f} cm{grasp_str}"
            )

    # Evaluation Summary
    total_episodes = args.episodes
    success_rate = 100.0 * success_count / max(1, total_episodes)
    print("\n" + "=" * 70)
    print("  OVERALL RANDOMIZED DOMAIN EVALUATION SUMMARY")
    print(f"  Experiment Name:           {exp_name}")
    print(f"  Execution Mode:            {mode_desc}")
    print(f"  Total Episodes:            {total_episodes}")
    print(f"  Successes:                 {success_count}")
    print(f"  Success Rate:              {success_rate:.1f}%")
    if matrix_stats:
        from randomisation import LegoBrickRandomisation
        brick_rand = next((r for r in env.randomizers if isinstance(r, LegoBrickRandomisation)), None)
        bin_w = 360.0 / float(args.num_yaw_bins)
        col_headers = [f"Y{y}({int(round(y * bin_w))}-{int(round((y + 1) * bin_w))}°)" for y in target_yaw_bins]
        col_w = max(12, max(len(h) for h in col_headers) + 1)
        row_w = 24
        print("  Success Matrix (Cell x YawBin):")
        header_line = f"    {'Cell \\ YawBin':<{row_w}}" + "".join(f"{h:>{col_w}}" for h in col_headers) + f"{'Total':>14}"
        print(header_line)
        print("    " + "-" * (len(header_line) - 4))
        for c in target_cells:
            c_label = brick_rand.get_cell_label(c) if brick_rand else f"Cell {c}"
            row_cells = []
            for y in target_yaw_bins:
                s, t = matrix_stats[(c, y)]
                val = f"{s}/{t}" if t > 0 else "-"
                row_cells.append(f"{val:>{col_w}}")
            c_succ, c_tot = cell_stats[c]
            c_rate = 100.0 * c_succ / c_tot if c_tot > 0 else 0.0
            tot_str = f"{c_succ}/{c_tot} ({c_rate:5.1f}%)"
            print(f"    {c_label:<{row_w}}" + "".join(row_cells) + f"{tot_str:>14}")
        print("    " + "-" * (len(header_line) - 4))
        yaw_tot_cells = []
        for y in target_yaw_bins:
            y_succ, y_tot = yaw_stats[y]
            y_rate = 100.0 * y_succ / y_tot if y_tot > 0 else 0.0
            yaw_tot_cells.append(f"{f'{y_succ}/{y_tot}({y_rate:.0f}%)':>{col_w}}")
        ov_str = f"{success_count}/{total_episodes} ({success_rate:5.1f}%)"
        print(f"    {'Total':<{row_w}}" + "".join(yaw_tot_cells) + f"{ov_str:>14}")
    elif cell_stats:
        from randomisation import LegoBrickRandomisation
        brick_rand = next((r for r in env.randomizers if isinstance(r, LegoBrickRandomisation)), None)
        print("  Per-Cell Success Rate:")
        for c in target_cells:
            c_succ, c_tot = cell_stats[c]
            c_rate = 100.0 * c_succ / c_tot if c_tot > 0 else 0.0
            c_label = brick_rand.get_cell_label(c) if brick_rand else f"Cell {c}"
            print(f"    {c_label:26s}: {c_succ:2d}/{c_tot:2d} ({c_rate:5.1f}%)")
    elif yaw_stats:
        bin_w = 360.0 / float(args.num_yaw_bins)
        print("  Per-YawBin Success Rate:")
        for y in target_yaw_bins:
            y_succ, y_tot = yaw_stats[y]
            y_rate = 100.0 * y_succ / y_tot if y_tot > 0 else 0.0
            print(f"    YawBin {y} ({y * bin_w:5.1f}°-{(y + 1) * bin_w:5.1f}°): {y_succ:2d}/{y_tot:2d} ({y_rate:5.1f}%)")
    if len(all_episodes_mae) > 0:
        overall_mae = float(np.mean(all_episodes_mae))
        print(f"  Overall Shadow Divergence: {np.degrees(overall_mae):.2f}° ({overall_mae:.4f} rad)")
    if len(all_episodes_ee_err) > 0:
        overall_ee = float(np.mean(all_episodes_ee_err))
        print(f"  Overall Gripper 3D Error:  {overall_ee:.2f} cm ({overall_ee * 10:.1f} mm)")
    print("  Brick Rotation Setting:    YAW")
    print(f"  Brick Pos Randomization:   {args.randomize_brick_pos}")
    print(f"  Lighting Randomization:    {args.randomize_lighting}")
    print(f"  Bin Pos Randomization:     {args.randomize_bin}")
    print("=" * 70 + "\n")

    if hasattr(policy, "close"):
        policy.close()
    env.close()
    simulation_app.close()


if __name__ == "__main__":
    main()
