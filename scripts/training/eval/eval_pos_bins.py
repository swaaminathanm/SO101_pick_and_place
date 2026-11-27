"""
Stratified Tabletop Position Grid Evaluation for ACT Policy & Controller on SO-101 in Isaac Sim.

Systematically evaluates policy reach and grasping across tabletop 2D workspace cells (3x3 grid):
  - Row 2 (Far,   X ≈ 0.270m): Cell 06 (Left), Cell 07 (Center), Cell 08 (Right)
  - Row 1 (Mid,   X ≈ 0.245m): Cell 03 (Left), Cell 04 (Center), Cell 05 (Right)
  - Row 0 (Near,  X ≈ 0.220m): Cell 00 (Left), Cell 01 (Center), Cell 02 (Right)

Outputs:
  - Comprehensive per-cell performance table (Success Rate, Joint MAE, Gripper 3D Error)
  - ASCII 2D spatial success grid
  - 2D Spatial Success Rate & Gripper Error Heatmap saved to:
    eval_plots/spatial_heatmap_{mode}_{timestamp}.png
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
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from scripts.training.eval.eval_utils import (
    add_common_eval_args,
    create_tb_writer,
    log_eval_summary_scalars,
    make_eval_video_path,
    make_run_timestamp,
    resolve_exp_name,
    save_eval_video,
    should_save_video,
)

# Parse CLI arguments before SimulationApp initializes
parser = argparse.ArgumentParser(
    description="Stratified Position Grid Cell Evaluation for Trained ACT Policy with 2D Spatial Heatmap"
)
parser.add_argument(
    "--checkpoint",
    type=str,
    default="checkpoints/act_pretrained_100ep/best_policy.pt",
    help="Path to trained policy checkpoint (.pt)",
)
parser.add_argument(
    "--grid-cells-x",
    type=int,
    default=3,
    help="Number of spatial grid rows along X axis (Near -> Far, default: 3)",
)
parser.add_argument(
    "--grid-cells-y",
    type=int,
    default=3,
    help="Number of spatial grid columns along Y axis (Left -> Right, default: 3)",
)
parser.add_argument(
    "--trials-per-cell",
    dest="trials_per_cell",
    type=int,
    default=3,
    help="Number of evaluation trials per grid cell (default: 3)",
)
parser.add_argument("--max-steps", type=int, default=600, help="Max control steps per episode (600 = 20s at 30 Hz)")
parser.add_argument("--headless", action="store_true", default=False, help="Run headless or GUI")
parser.add_argument(
    "--plot-dir",
    type=str,
    default="eval_plots",
    help="Directory to save spatial heatmap and diagnostic plots (default: 'eval_plots')",
)

# Brick Rotation during Position Evaluation
parser.add_argument(
    "--brick-rot",
    nargs="+",
    default=["none"],
    help="Brick rotation modes: none, yaw, xrot, yrot, full (e.g. --brick-rot none. Default: none)",
)

# Scene Randomization Controls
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
    default=0.25,
    help="Exponential decay rate m for weighting older predictions: w = exp(-m * age) (default: 0.25)",
)
parser.add_argument("--chunk-size", type=int, default=50, help="Future action chunk size (default: 50)")
parser.add_argument("--action-dim", type=int, default=6, help="Action dimension (default: 6)")
add_common_eval_args(parser)

if "-h" in sys.argv or "--help" in sys.argv:
    parser.print_help()
    sys.exit(0)

args, _ = parser.parse_known_args()

# Initialize Isaac Sim SimulationApp
from isaacsim import SimulationApp

simulation_app = SimulationApp({"headless": args.headless})

import matplotlib.pyplot as plt
import torch
from envs import SO101LegoPickPlaceGymEnv
from models.act import ACTPolicy
from models.processor import RobotObservationProcessor
from models.temporal_ensemble import TemporalEnsembleBuffer
from motion import SO101PickPlaceController
from randomisation import LegoBrickRandomisation
from scripts.training.eval.eval_plots import plot_observation_inputs, plot_spatial_heatmap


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

    total_cells = args.grid_cells_x * args.grid_cells_y

    # 1. Instantiate Gymnasium Environment with Stratified Brick Position
    env = SO101LegoPickPlaceGymEnv(
        simulation_app=simulation_app,
        img_size=(224, 224),
        decimation=2,  # 60 Hz physics / 2 = 30 Hz control loop
        max_episode_steps=args.max_steps,
        randomize=True,
        brick_rot=args.brick_rot,
        randomize_color=args.randomize_color,
        randomize_bin=args.randomize_bin,
        randomize_lighting=args.randomize_lighting,
        randomize_brick_pos=True,
        debug_draw=args.debug_draw,
        stratify_brick_pos=True,
        grid_cells_x=args.grid_cells_x,
        grid_cells_y=args.grid_cells_y,
        stratify_yaw=False,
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
    tb_writer, tb_log_dir = create_tb_writer(args.tb_dir, exp_name, PROJECT_ROOT)
    ckpt_step = int(epoch) if isinstance(epoch, (int, np.integer)) else 0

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
        gripper_max_effort=0.5,
    )
    controller.initialize()
    controller._PHYSICS_DT = (1.0 / 60.0) * env.decimation

    # Build Stratified Evaluation Schedule across Position Grid Cells
    eval_schedule = []
    for c_idx in range(total_cells):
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
        for c in range(total_cells)
    }

    success_count = 0
    all_episodes_mae = []
    all_episodes_ee_err = []

    print("\n" + "=" * 70)
    print("      SO-101 Stratified Position Grid Evaluation")
    print(f"  Experiment Name:    {exp_name}")
    print(f"  Execution Mode:     {mode_desc}")
    print(f"  Live Agent:         {live_agent.upper()}")
    print(f"  Shadow Agent:       {shadow_agent.upper()}")
    print(f"  Checkpoint:         {checkpoint_path}")
    print(f"  Eval Videos:        {args.save_videos} -> {os.path.join(args.video_dir, exp_name, run_timestamp)}")
    print(f"  TensorBoard:        {tb_log_dir}")
    print(f"  Grid Dimensions:    {args.grid_cells_x}x{args.grid_cells_y} = {total_cells} cells")
    print(f"  Trials per Cell:    {args.trials_per_cell}")
    print(f"  Total Episodes:     {total_eval_episodes}")
    rot_str = " ".join(args.brick_rot) if isinstance(args.brick_rot, list) else str(args.brick_rot)
    print(f"  Brick Rotation:     {rot_str.upper()}")
    print(f"  Max Steps/Episode:  {args.max_steps} ({args.max_steps / 30.0:.1f}s)")
    print(f"  Temporal Ensemble:  {args.temporal_ensemble} (decay={args.decay_rate}, chunk={args.chunk_size})")
    print("=" * 70 + "\n")

    brick_rand = getattr(env.sim_env, "brick_randomizer", None)
    if brick_rand is None and hasattr(env, "randomizers"):
        brick_rand = next((r for r in env.randomizers if isinstance(r, LegoBrickRandomisation)), None)

    for ep_num, (target_cell, trial_idx) in enumerate(eval_schedule, start=1):
        if not simulation_app.is_running():
            break

        obs, info = env.reset(options={"episode_id": ep_num, "cell_idx": target_cell})
        active_cell = info.get("cell_idx", target_cell)
        ensembler.reset()
        controller.reset(episode_id=ep_num)

        c_label = brick_rand.get_cell_label(active_cell) if brick_rand else f"Cell {active_cell}"
        print(f"\n>>> Starting Episode {ep_num}/{total_eval_episodes} [{mode_desc}] | {c_label} (Trial {trial_idx}/{args.trials_per_cell})...")

        done = False
        step = 0
        ep_maes = []
        ep_policy_actions = []
        ep_controller_actions = []
        ep_steps = []
        ep_ee_errors_cm = []
        ep_ee_policy_pos = []
        ep_ee_ctrl_pos = []
        ep_input_norm_states = []
        ep_input_raw_states = []
        ep_keyframe_steps = []
        ep_keyframe_overhead = []
        ep_keyframe_wrist = []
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

            ep_input_norm_states.append(inputs["state"].detach().cpu().numpy().flatten())
            ep_input_raw_states.append(np.asarray(obs["joint_positions"], dtype=np.float32).flatten())
            if args.save_episode_plots and (step == 1 or step % 25 == 0):
                ep_keyframe_steps.append(step)
                ep_keyframe_overhead.append(inputs["images"]["overhead"][0].permute(1, 2, 0).detach().cpu().numpy())
                ep_keyframe_wrist.append(inputs["images"]["wrist"][0].permute(1, 2, 0).detach().cpu().numpy())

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
            ep_policy_actions.append(policy_action)
            ep_controller_actions.append(controller_action)
            ep_steps.append(step)

            kin = controller._cumotion_robot.kinematics
            pos_policy = np.array(kin.position(policy_action[:5], "gripper_frame_link"), dtype=np.float32)
            pos_ctrl = np.array(kin.position(controller_action[:5], "gripper_frame_link"), dtype=np.float32)
            step_ee_err_cm = float(np.linalg.norm(pos_policy - pos_ctrl) * 100.0)
            ep_ee_errors_cm.append(step_ee_err_cm)
            ep_ee_policy_pos.append(pos_policy)
            ep_ee_ctrl_pos.append(pos_ctrl)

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

        if should_save_video(args.save_videos, terminated) and ep_video_overhead:
            vid_path = make_eval_video_path(
                video_dir=args.video_dir,
                exp_name=exp_name,
                suite="pos_bins",
                mode=mode,
                tag=f"cell{active_cell:02d}",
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

        if len(ep_maes) > 0:
            ep_mean_mae = float(np.mean(ep_maes))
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
                f"  >>> Episode {ep_num} ({c_label}): Mean Joint MAE = {np.degrees(ep_mean_mae):.2f}° ({ep_mean_mae:.4f} rad) | "
                f"Mean EE Error = {ep_mean_ee_err:.2f} cm{grasp_str}"
            )

            if args.save_episode_plots and len(ep_keyframe_steps) > 0:
                if ep_keyframe_steps[-1] != step:
                    ep_keyframe_steps.append(step)
                    ep_keyframe_overhead.append(inputs["images"]["overhead"][0].permute(1, 2, 0).detach().cpu().numpy())
                    ep_keyframe_wrist.append(inputs["images"]["wrist"][0].permute(1, 2, 0).detach().cpu().numpy())

                plot_observation_inputs(
                    keyframe_steps=ep_keyframe_steps,
                    overhead_frames=ep_keyframe_overhead,
                    wrist_frames=ep_keyframe_wrist,
                    raw_states=np.asarray(ep_input_raw_states, dtype=np.float32),
                    policy_actions=np.asarray(ep_policy_actions, dtype=np.float32),
                    controller_actions=np.asarray(ep_controller_actions, dtype=np.float32),
                    steps=np.asarray(ep_steps, dtype=np.int32),
                    episode=ep_num,
                    mode=mode,
                    is_success=terminated,
                    ee_errors_cm=np.asarray(ep_ee_errors_cm, dtype=np.float32),
                    ee_policy_pos=np.asarray(ep_ee_policy_pos, dtype=np.float32),
                    ee_ctrl_pos=np.asarray(ep_ee_ctrl_pos, dtype=np.float32),
                    normalized_states=np.asarray(ep_input_norm_states, dtype=np.float32),
                    output_dir=os.path.join(args.plot_dir, exp_name),
                )

    # Evaluation Summary
    success_rate = 100.0 * success_count / max(1, total_eval_episodes)
    print("\n" + "=" * 70)
    print("  OVERALL EVALUATION SUMMARY")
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

    # Stratified Summary by Grid Cell
    print("=" * 70)
    print("  STRATIFIED EVALUATION SUMMARY BY POSITION CELL")
    print("=" * 70)
    print(f"  {'Cell':4s} | {'Region Label':22s} | {'Success Rate':16s} | {'Joint MAE':10s} | {'EE Error':9s}")
    print("  -----+------------------------+------------------+------------+---------")

    nx = args.grid_cells_x
    ny = args.grid_cells_y

    for c_idx in range(total_cells):
        c_data = cell_stats[c_idx]
        t = c_data["trials"]
        s = c_data["successes"]
        s_rate = (100.0 * s / t) if t > 0 else 0.0
        c_label = brick_rand.get_cell_label(c_idx) if brick_rand else f"Cell {c_idx}"
        mae_deg_str = f"{np.degrees(np.mean(c_data['maes'])):.2f}°" if len(c_data["maes"]) > 0 else "N/A"
        ee_cm_str = f"{np.mean(c_data['ee_errs']):.2f} cm" if len(c_data["ee_errs"]) > 0 else "N/A"
        print(f"  {c_idx:02d}   | {c_label:22s} | {s_rate:5.1f}% ({s}/{t})      | {mae_deg_str:>10s} | {ee_cm_str:>9s}")

    print("  -----+------------------------+------------------+------------+---------")

    # ASCII Spatial Grid
    row_names = ["Far", "Mid", "Near"] if nx == 3 else [f"R{nx-1-r}" for r in range(nx)]
    col_names = ["Left", "Center", "Right"] if ny == 3 else [f"C{c}" for c in range(ny)]

    print("\n  SPATIAL SUCCESS RATE HEATMAP (Top=Far, Bottom=Near, Left->Right):")
    divider_len = 16 + 21 * ny
    print("  +" + "-" * (divider_len - 3) + "+")
    for r_disp in range(nx):
        i = (nx - 1) - r_disp  # Row index: nx-1 (Far) down to 0 (Near)
        r_label = row_names[r_disp] if r_disp < len(row_names) else f"Row {i}"
        row_str = f"  | {r_label:6s} |"
        for j in range(ny):
            c_idx = i * ny + j
            c_data = cell_stats[c_idx]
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

    # Generate spatial heatmap and log metrics/plot to TensorBoard
    fig, heatmap_path = plot_spatial_heatmap(
        cell_stats=cell_stats,
        grid_cells_x=nx,
        grid_cells_y=ny,
        output_dir=os.path.join(args.plot_dir, exp_name),
        mode=mode,
        save_png=args.save_summary_png,
        return_fig=True,
    )
    tb_prefix = f"eval_pos_bins/{mode}"
    log_eval_summary_scalars(tb_writer, tb_prefix, success_rate, all_episodes_mae, all_episodes_ee_err, ckpt_step)
    for c_idx in range(total_cells):
        c_data = cell_stats[c_idx]
        if c_data["trials"] > 0:
            tb_writer.add_scalar(
                f"{tb_prefix}/cell_{c_idx:02d}_success_rate",
                100.0 * c_data["successes"] / c_data["trials"],
                ckpt_step,
            )
    tb_writer.add_figure(f"{tb_prefix}/spatial_heatmap", fig, global_step=ckpt_step)
    plt.close(fig)
    tb_writer.flush()
    tb_writer.close()
    print(f"  >>> TensorBoard metrics & heatmap logged to: {tb_log_dir}")
    if heatmap_path:
        print(f"  >>> Spatial Tabletop Heatmap PNG saved at: {heatmap_path}\n")

    env.close()
    simulation_app.close()


if __name__ == "__main__":
    main()
