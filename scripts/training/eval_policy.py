"""
Full Closed-Loop ACT Policy & Controller Evaluation in Isaac Sim via Gymnasium Environment.
Features:
  - Standard Farama Gymnasium interface (SO101LegoPickPlaceGymEnv)
  - Execution Modes:
      * default:               Play simulation purely with learned ACT Policy
      * --controller-live:     Play simulation purely with scripted RMPflow Controller
      * --shadow-controller:   Policy is LIVE (drives robot), Controller in SHADOW mode (tracks error)
      * --shadow-policy:       Controller is LIVE (drives robot), Policy in SHADOW mode (tracks error)
  - Modular RobotObservationProcessor (automatic state/image preprocessing)
  - TemporalEnsembleBuffer (30 Hz exponential weighted average smoothing)
  - Domain randomized evaluation across novel brick positions, bin positions, and lighting
"""

import os
import sys
import json
import argparse
import datetime
import numpy as np

# Parse CLI arguments before SimulationApp initializes
parser = argparse.ArgumentParser(description="Evaluate Trained ACT Policy / Controller on SO-101 in Isaac Sim")
parser.add_argument(
    "--checkpoint",
    type=str,
    default="checkpoints/act_pretrained_100ep/best_policy.pt",
    help="Path to trained policy checkpoint (.pt)",
)
parser.add_argument("--episodes", type=int, default=5, help="Number of evaluation episodes")
parser.add_argument("--max-steps", type=int, default=600, help="Max control steps per episode (600 = 20s at 30 Hz)")
parser.add_argument("--headless", action="store_true", default=False, help="Run headless or GUI")
parser.add_argument(
    "--randomize",
    action="store_true",
    default=False,
    help="Enable domain randomization (brick pose, bin pose, lighting) on episode reset. Default: False (deterministic reset)",
)
parser.add_argument(
    "--plot-dir",
    type=str,
    default="eval_plots",
    help="Directory to save shadow action trajectory comparison PNG plots (default: 'eval_plots')",
)
parser.add_argument("--brick-rot", type=str, default="full", choices=["none", "yaw", "full"],
                    help="Brick rotation mode: none, yaw, or full (default: full)")
parser.add_argument("--no-brick-rot", "--no-rot", dest="brick_rot", action="store_const", const="none",
                    help="Disable brick rotation (studs-up flat, equivalent to --brick-rot none)")
parser.add_argument("--randomize-color", action="store_true", default=True, help="Randomize brick color (default: True)")
parser.add_argument("--no-randomize-color", dest="randomize_color", action="store_false", help="Keep fixed brick color")
parser.add_argument("--randomize-bin", action="store_true", default=True, help="Randomize bin pose (default: True)")
parser.add_argument("--no-randomize-bin", dest="randomize_bin", action="store_false", help="Keep fixed bin pose")
parser.add_argument("--randomize-lighting", action="store_true", default=True, help="Randomize lighting (default: True)")
parser.add_argument("--no-randomize-lighting", dest="randomize_lighting", action="store_false", help="Keep fixed lighting")
parser.add_argument("--randomize-brick-pos", "--randomize-pos", "--rand-pos", "--rand-brick-pos", dest="randomize_brick_pos", action="store_true", default=True, help="Randomize brick tabletop position (default: True)")
parser.add_argument("--no-randomize-brick-pos", "--no-randomize-pos", "--no-rand-pos", "--no-rand-brick-pos", dest="randomize_brick_pos", action="store_false", help="Keep fixed brick tabletop position")
parser.add_argument("--stratified-eval", action="store_true", default=False, help="Run stratified evaluation across all grid cells")
parser.add_argument("--eval-trials-per-cell", type=int, default=3, help="Number of evaluation trials per grid cell (default: 3)")
parser.add_argument("--grid-cells-x", type=int, default=3, help="Grid cells along X axis (default: 3)")
parser.add_argument("--grid-cells-y", type=int, default=3, help="Grid cells along Y axis (default: 3)")
parser.add_argument("--debug-draw", action="store_true", default=False, help="Enable viewport debug draw lines (default: False)")

# Execution Modes (2 flags)
mode_group = parser.add_mutually_exclusive_group()
mode_group.add_argument(
    "--shadow-controller",
    action="store_true",
    default=False,
    help="Policy is LIVE (drives robot), Controller is in SHADOW mode (tracks reference actions).",
)
mode_group.add_argument(
    "--shadow-policy",
    "--shadow-polyci",
    action="store_true",
    default=False,
    help="Controller is LIVE (drives robot), Policy is in SHADOW mode (predicts actions from observations).",
)

# Temporal Ensembler Arguments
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
    help="Disable temporal ensembling and take only the immediate first action",
)
parser.add_argument(
    "--decay-rate",
    type=float,
    default=0.01,
    help="Exponential decay rate m for weighting older predictions: w = exp(-m * age) (default: 0.01)",
)
parser.add_argument(
    "--chunk-size",
    type=int,
    default=50,
    help="Number of future predicted actions in each chunk K (default: 50)",
)
parser.add_argument(
    "--action-dim",
    type=int,
    default=6,
    help="Action dimension for robot joints (default: 6)",
)

if "-h" in sys.argv or "--help" in sys.argv:
    parser.print_help()
    sys.exit(0)

args, _ = parser.parse_known_args()

# Initialize Isaac Sim SimulationApp
from isaacsim import SimulationApp

simulation_app = SimulationApp({"headless": args.headless})

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(os.path.dirname(CURRENT_DIR))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import torch
from envs import SO101LegoPickPlaceGymEnv
from models.act import ACTPolicy
from models.processor import RobotObservationProcessor
from models.temporal_ensemble import TemporalEnsembleBuffer
from motion import SO101PickPlaceController

JOINT_NAMES = [
    "Shoulder Pan",
    "Shoulder Lift",
    "Elbow Flex",
    "Wrist Flex",
    "Wrist Roll",
    "Gripper",
]


def plot_observation_inputs(
    keyframe_steps: list,
    overhead_frames: list,
    wrist_frames: list,
    raw_states: np.ndarray,
    policy_actions: np.ndarray,
    controller_actions: np.ndarray,
    steps: np.ndarray,
    episode: int,
    mode: str,
    is_success: bool,
    output_dir: str = "eval_plots",
    **kwargs,
) -> str:
    """
    Plots unified evaluation diagnostic figure in radians (rad):
      - Row 1: Observation images (Overhead, 224x224)
      - Row 2: Wrist images (Wrist, 224x224)
      - Rows 3 & 4 (2x3 grid): 6 Joint subplots, each plotting:
          * Robot State (rad)
          * ACT Policy Action (rad)
          * cuMotion Controller Action (rad)
          * Shaded Absolute Difference (MAE in rad)
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    if not os.path.isabs(output_dir):
        output_dir = os.path.join(PROJECT_ROOT, output_dir)
    os.makedirs(output_dir, exist_ok=True)

    time_sec = steps / 30.0  # 30 Hz control loop
    diff_abs_rad = np.abs(policy_actions - controller_actions)
    mae_per_joint_rad = np.mean(diff_abs_rad, axis=0)
    overall_mae_rad = float(np.mean(mae_per_joint_rad))

    status_str = "SUCCESS (Placed in Bin)" if is_success else "TIMEOUT / INCOMPLETE"
    now = datetime.datetime.now()
    dt_title = now.strftime("%Y-%m-%d %H:%M:%S")
    dt_filename = now.strftime("%Y%m%d_%H%M%S")

    # Keyframe selection (up to 6 evenly spaced keyframes)
    num_keyframes = min(6, len(keyframe_steps))
    if len(keyframe_steps) <= 6:
        indices = list(range(len(keyframe_steps)))
    else:
        indices = np.linspace(0, len(keyframe_steps) - 1, num_keyframes, dtype=int)

    selected_steps = [keyframe_steps[i] for i in indices]
    selected_ov = [overhead_frames[i] for i in indices]
    selected_wr = [wrist_frames[i] for i in indices]

    mask_50_125 = (steps >= 50) & (steps <= 125)

    fig = plt.figure(figsize=(18, 14), dpi=150)
    fig.patch.set_facecolor("#fafafa")

    fig.suptitle(
        f"SO-101 Evaluation — Camera Inputs, Joint States & Predicted Actions (rad) — Episode {episode} [{status_str}]\n"
        f"Mode: {mode.replace('_', ' ').upper()} | Steps: {len(steps)} ({time_sec[-1]:.2f}s) | "
        f"Overall Policy vs Controller MAE: {overall_mae_rad:.4f} rad | {dt_title}",
        fontsize=13,
        fontweight="bold",
        y=0.985,
    )

    gs = fig.add_gridspec(
        nrows=4,
        ncols=num_keyframes,
        height_ratios=[1.1, 1.1, 1.35, 1.35],
        hspace=0.40,
        wspace=0.25,
    )

    # 1. Row 1: Overhead Camera Keyframes
    for col_idx, (s, img) in enumerate(zip(selected_steps, selected_ov)):
        ax = fig.add_subplot(gs[0, col_idx])
        ax.imshow(np.clip(img, 0.0, 1.0))
        time_s = s / 30.0
        ax.set_title(f"Step {s} ({time_s:.2f}s)", fontsize=9.5, fontweight="semibold")
        if col_idx == 0:
            ax.set_ylabel("Overhead\n(224×224)", fontsize=10, fontweight="bold", rotation=0, labelpad=40, va="center")
        ax.set_xticks([])
        ax.set_yticks([])

    # 2. Row 2: Wrist Camera Keyframes
    for col_idx, (s, img) in enumerate(zip(selected_steps, selected_wr)):
        ax = fig.add_subplot(gs[1, col_idx])
        ax.imshow(np.clip(img, 0.0, 1.0))
        time_s = s / 30.0
        ax.set_title(f"Step {s} ({time_s:.2f}s)", fontsize=9.5, fontweight="semibold")
        if col_idx == 0:
            ax.set_ylabel("Wrist\n(224×224)", fontsize=10, fontweight="bold", rotation=0, labelpad=40, va="center")
        ax.set_xticks([])
        ax.set_yticks([])

    # 3. Rows 3 & 4: 6-DoF Joint Subplots (State, Policy Action & Controller Action in same graph)
    sub_gs_bottom = gs[2:4, :].subgridspec(2, 3, hspace=0.36, wspace=0.28)

    for i in range(6):
        ax = fig.add_subplot(sub_gs_bottom[i // 3, i % 3])
        ax.set_facecolor("#ffffff")

        p_act = policy_actions[:, i]
        c_act = controller_actions[:, i]
        st_val = raw_states[:, i]
        j_mae_rad = float(mae_per_joint_rad[i])

        # Plot ACT Policy Action
        ax.plot(
            steps,
            p_act,
            label="ACT Policy (LIVE)" if mode == "shadow_controller" else "ACT Policy (SHADOW)",
            color="#1f77b4",
            linewidth=2.0,
            linestyle="-" if mode == "shadow_controller" else "--",
            alpha=0.9,
        )

        # Plot cuMotion Controller Action
        ax.plot(
            steps,
            c_act,
            label="cuMotion Controller (SHADOW)" if mode == "shadow_controller" else "cuMotion Controller (LIVE)",
            color="#d62728",
            linewidth=2.0,
            linestyle="--" if mode == "shadow_controller" else "-",
            alpha=0.9,
        )

        # Plot Actual Robot Joint State
        ax.plot(
            steps,
            st_val,
            label="Robot State (Actual)",
            color="#2ca02c",
            linewidth=1.6,
            linestyle=":",
            alpha=0.85,
        )

        # Shaded difference between Policy and Controller
        ax.fill_between(
            steps,
            p_act,
            c_act,
            color="#ff7f0e",
            alpha=0.15,
            label=f"Abs Diff (MAE: {j_mae_rad:.4f} rad)",
        )

        # Subtle vertical indicators for keyframe snapshot steps
        for ks in selected_steps:
            ax.axvline(ks, color="#7f8c8d", linestyle=":", alpha=0.45, linewidth=0.9)

        # Highlight Approach/Grasp Phase (Steps 50-125)
        if np.any(mask_50_125):
            ax.axvspan(50, 125, color="#f39c12", alpha=0.10)

        ax.set_title(
            f"Joint {i+1}: {JOINT_NAMES[i]} (MAE: {j_mae_rad:.4f} rad)",
            fontsize=10.5,
            fontweight="semibold",
        )
        ax.set_xlabel("Step", fontsize=8.5)
        ax.set_ylabel("Angle (rad)", fontsize=8.5)
        ax.grid(True, linestyle=":", alpha=0.5)
        ax.legend(fontsize=7.5, loc="best", framealpha=0.85)

    filename = f"observation_inputs_{mode}_ep{episode}_{dt_filename}.png"
    filepath = os.path.join(output_dir, filename)
    plt.savefig(filepath, dpi=150, bbox_inches="tight")
    plt.close(fig)

    print(f"  [Graph Saved] Observation inputs & action comparison plot (rad) saved to: {filepath}")
    return filepath


def plot_spatial_heatmap(
    cell_stats: dict,
    grid_cells_x: int,
    grid_cells_y: int,
    output_dir: str = "eval_plots",
    mode: str = "shadow_controller",
) -> str:
    """
    Plots a 2D spatial evaluation heatmap across tabletop grid cells:
      - Left: Success Rate (%) heatmap
      - Right: Gripper 3D Position Error (cm) heatmap
    Grid layout displays Far (top) to Near (bottom) to match the physical tabletop reach axis.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    if not os.path.isabs(output_dir):
        output_dir = os.path.join(PROJECT_ROOT, output_dir)
    os.makedirs(output_dir, exist_ok=True)

    nx = grid_cells_x
    ny = grid_cells_y

    success_matrix = np.zeros((nx, ny), dtype=np.float32)
    ee_matrix = np.zeros((nx, ny), dtype=np.float32)
    trials_matrix = np.zeros((nx, ny), dtype=np.int32)
    succ_matrix = np.zeros((nx, ny), dtype=np.int32)

    for cell_idx, data in cell_stats.items():
        i = cell_idx // ny  # 0=Near, 1=Mid, 2=Far
        j = cell_idx % ny   # 0=Left, 1=Center, 2=Right
        t = data["trials"]
        s = data["successes"]
        rate = (s / t * 100.0) if t > 0 else 0.0
        ee = float(np.mean(data["ee_errs"])) if len(data["ee_errs"]) > 0 else 0.0

        # Flip row index so that Far (i=nx-1) is at the top of the plot (row 0), Near (i=0) is at the bottom
        row_display = (nx - 1) - i
        col_display = j

        success_matrix[row_display, col_display] = rate
        ee_matrix[row_display, col_display] = ee
        trials_matrix[row_display, col_display] = t
        succ_matrix[row_display, col_display] = s

    # Row and Column labels
    row_labels = ["Far\n(X=0.27m)", "Mid\n(X=0.245m)", "Near\n(X=0.22m)"] if nx == 3 else [f"Row {nx-1-r}" for r in range(nx)]
    col_labels = ["Left (Y=-0.11m)", "Center (Y=-0.065m)", "Right (Y=-0.02m)"] if ny == 3 else [f"Col {c}" for c in range(ny)]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6), dpi=150)
    fig.patch.set_facecolor("#fafafa")

    now = datetime.datetime.now()
    dt_title = now.strftime("%Y-%m-%d %H:%M:%S")
    dt_filename = now.strftime("%Y%m%d_%H%M%S")

    fig.suptitle(
        f"SO-101 Stratified Spatial Evaluation Heatmap\nMode: {mode.replace('_', ' ').upper()} | {dt_title}",
        fontsize=13,
        fontweight="bold",
        y=0.98,
    )

    # Subplot 1: Success Rate Heatmap
    im1 = ax1.imshow(success_matrix, cmap="RdYlGn", vmin=0, vmax=100, aspect="auto")
    ax1.set_title("Success Rate (%)", fontsize=11, fontweight="bold")
    ax1.set_xticks(range(ny))
    ax1.set_xticklabels(col_labels, fontsize=9.5)
    ax1.set_yticks(range(nx))
    ax1.set_yticklabels(row_labels, fontsize=9.5)
    cbar1 = fig.colorbar(im1, ax=ax1, fraction=0.046, pad=0.04)
    cbar1.set_label("Success Rate (%)", fontsize=9)

    for r in range(nx):
        for c in range(ny):
            rate = success_matrix[r, c]
            succ = succ_matrix[r, c]
            trials = trials_matrix[r, c]
            orig_i = (nx - 1) - r
            cell_k = orig_i * ny + c
            text_color = "black" if (35.0 <= rate <= 80.0) else "white"
            ax1.text(
                c, r,
                f"Cell {cell_k}\n{rate:.1f}%\n({succ}/{trials})",
                ha="center", va="center",
                fontsize=10, fontweight="bold",
                color=text_color,
            )

    # Subplot 2: Gripper 3D Error Heatmap
    max_ee = float(np.max(ee_matrix)) if np.max(ee_matrix) > 0 else 1.0
    im2 = ax2.imshow(ee_matrix, cmap="YlOrRd", aspect="auto")
    ax2.set_title("Gripper 3D Position Error (cm)", fontsize=11, fontweight="bold")
    ax2.set_xticks(range(ny))
    ax2.set_xticklabels(col_labels, fontsize=9.5)
    ax2.set_yticks(range(nx))
    ax2.set_yticklabels(row_labels, fontsize=9.5)
    cbar2 = fig.colorbar(im2, ax=ax2, fraction=0.046, pad=0.04)
    cbar2.set_label("Mean EE Error (cm)", fontsize=9)

    for r in range(nx):
        for c in range(ny):
            ee = ee_matrix[r, c]
            orig_i = (nx - 1) - r
            cell_k = orig_i * ny + c
            text_color = "black" if ee < 0.6 * max_ee else "white"
            ax2.text(
                c, r,
                f"Cell {cell_k}\n{ee:.2f} cm",
                ha="center", va="center",
                fontsize=10, fontweight="bold",
                color=text_color,
            )

    plt.tight_layout()
    filename = f"spatial_heatmap_{mode}_{dt_filename}.png"
    filepath = os.path.join(output_dir, filename)
    plt.savefig(filepath, dpi=150, bbox_inches="tight")
    plt.close(fig)

    print(f"\n  [Heatmap Saved] Spatial evaluation heatmap saved to: {filepath}")
    return filepath


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # Determine execution mode (2 simplified flags: --shadow-policy or default --shadow-controller)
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

    # 1. Instantiate Gymnasium Environment
    env = SO101LegoPickPlaceGymEnv(
        simulation_app=simulation_app,
        img_size=(224, 224),
        decimation=2,  # 60 Hz physics / 2 = 30 Hz control loop
        max_episode_steps=args.max_steps,
        randomize=args.randomize or args.stratified_eval,
        brick_rot=args.brick_rot,
        randomize_color=args.randomize_color,
        randomize_bin=args.randomize_bin,
        randomize_lighting=args.randomize_lighting,
        randomize_brick_pos=args.randomize_brick_pos or args.stratified_eval,
        debug_draw=args.debug_draw,
        stratify_brick_pos=args.stratified_eval,
        grid_cells_x=args.grid_cells_x,
        grid_cells_y=args.grid_cells_y,
    )

    # 2. Always Load ACT Policy, Processor, and Ensembler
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

    ensembler = TemporalEnsembleBuffer(
        chunk_size=args.chunk_size,
        action_dim=args.action_dim,
        decay_rate=args.decay_rate,
    )

    # 3. Always Initialize cuMotion Scripted Controller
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

    success_count = 0
    all_episodes_mae = []

    total_cells = args.grid_cells_x * args.grid_cells_y
    if args.stratified_eval:
        eval_schedule = []
        for c in range(total_cells):
            for t in range(1, args.eval_trials_per_cell + 1):
                eval_schedule.append((c, t))
        total_eval_episodes = len(eval_schedule)
    else:
        total_eval_episodes = args.episodes
        eval_schedule = [(None, ep) for ep in range(1, total_eval_episodes + 1)]

    cell_stats = {
        c: {
            "trials": 0,
            "successes": 0,
            "maes": [],
            "ee_errs": [],
        }
        for c in range(total_cells)
    }

    print("\n" + "=" * 70)
    print("      SO-101 Pick-and-Place Gymnasium Evaluation")
    print(f"  Execution Mode:     {mode_desc}")
    print(f"  Live Agent:         {live_agent.upper()}")
    print(f"  Shadow Agent:       {shadow_agent.upper()}")
    print(f"  Checkpoint:         {checkpoint_path}")
    print(f"  Temporal Ensemble:  {args.temporal_ensemble} (m = {args.decay_rate}, K = {args.chunk_size})")
    print(f"  Total Episodes:     {total_eval_episodes}")
    if args.stratified_eval:
        print(f"  Stratified Eval:    True ({args.grid_cells_x}x{args.grid_cells_y}={total_cells} cells, {args.eval_trials_per_cell} trials/cell)")
    print(f"  Max Steps/Episode:  {args.max_steps} ({args.max_steps / 30.0:.1f} seconds)")
    print(f"  Control Rate:       30 Hz")
    print("=" * 70 + "\n")

    for ep, (target_cell, trial_num) in enumerate(eval_schedule, start=1):
        if not simulation_app.is_running():
            break

        reset_options = {"episode_id": ep}
        if target_cell is not None:
            reset_options["cell_idx"] = target_cell

        obs, info = env.reset(options=reset_options)
        active_cell = info.get("cell_idx", target_cell)
        ensembler.reset()
        controller.reset(episode_id=ep)

        brick_rand = getattr(env.sim_env, "brick_randomizer", None)
        if brick_rand is None and hasattr(env, "randomizers"):
            from randomisation import LegoBrickRandomisation
            brick_rand = next((r for r in env.randomizers if isinstance(r, LegoBrickRandomisation)), None)

        cell_str = ""
        if active_cell is not None and brick_rand is not None:
            c_label = brick_rand.get_cell_label(active_cell)
            cell_str = f" | {c_label} (Trial {trial_num}/{args.eval_trials_per_cell})"
        elif active_cell is not None:
            cell_str = f" | Cell {active_cell} (Trial {trial_num}/{args.eval_trials_per_cell})"

        print(f"\n>>> Starting Episode {ep}/{total_eval_episodes} [{mode_desc}]{cell_str}...")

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

        while not done and simulation_app.is_running():
            step += 1

            # A. Compute Policy Action
            inputs = processor.process_observation(obs)

            # Record inputs for diagnostic observation plot (both images & state)
            ep_input_norm_states.append(inputs["state"].detach().cpu().numpy().flatten())
            ep_input_raw_states.append(np.asarray(obs["joint_positions"], dtype=np.float32).flatten())
            if step == 1 or step % 25 == 0:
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

            # B. Compute Controller Action (returns 6-DoF joint position targets)
            b_pos, b_ori, b_bin, b_bin_ori = env.get_object_poses()
            controller_action = controller.step(b_pos, b_ori, b_bin)

            # C. Shadow Divergence Metrics (both actions always available)
            action_diff = np.abs(policy_action - controller_action)
            step_mae = float(np.mean(action_diff))
            ep_maes.append(step_mae)
            ep_policy_actions.append(policy_action)
            ep_controller_actions.append(controller_action)
            ep_steps.append(step)

            # Forward Kinematics (FK) for Gripper Tip 3D Position Error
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

            # D. Select Live Action to Drive Simulation
            action_to_step = policy_action if live_agent == "policy" else controller_action

            # E. Execute one control step in Gymnasium Environment
            obs, reward, terminated, truncated, step_info = env.step(action_to_step)
            done = terminated or truncated

            if terminated:
                print(f"  >>> SUCCESS: Brick placed in bin at step {step} ({step / 30.0:.2f}s)!")
                success_count += 1
                break

        if not terminated:
            print(f"  >>> Episode {ep} ended without placement (steps: {step}).")

        if active_cell is not None and active_cell in cell_stats:
            cell_stats[active_cell]["trials"] += 1
            if terminated:
                cell_stats[active_cell]["successes"] += 1

        if len(ep_maes) > 0:
            ep_mean_mae = float(np.mean(ep_maes))
            all_episodes_mae.append(ep_mean_mae)
            ep_mean_ee_err = float(np.mean(ep_ee_errors_cm))
            if not hasattr(main, "all_episodes_ee_err"):
                main.all_episodes_ee_err = []
            main.all_episodes_ee_err.append(ep_mean_ee_err)

            if active_cell is not None and active_cell in cell_stats:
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
                f"  >>> Episode {ep} Shadow Divergence: Mean Joint MAE = {np.degrees(ep_mean_mae):.2f}° ({ep_mean_mae:.4f} rad) | "
                f"Mean EE Error = {ep_mean_ee_err:.2f} cm{grasp_str}"
            )

            # Ensure final step keyframe is captured if needed
            if len(ep_keyframe_steps) > 0 and ep_keyframe_steps[-1] != step:
                ep_keyframe_steps.append(step)
                ep_keyframe_overhead.append(inputs["images"]["overhead"][0].permute(1, 2, 0).detach().cpu().numpy())
                ep_keyframe_wrist.append(inputs["images"]["wrist"][0].permute(1, 2, 0).detach().cpu().numpy())

            # Save consolidated observation inputs, states & predicted actions plot
            if len(ep_keyframe_steps) > 0:
                plot_observation_inputs(
                    keyframe_steps=ep_keyframe_steps,
                    overhead_frames=ep_keyframe_overhead,
                    wrist_frames=ep_keyframe_wrist,
                    raw_states=np.asarray(ep_input_raw_states, dtype=np.float32),
                    policy_actions=np.asarray(ep_policy_actions, dtype=np.float32),
                    controller_actions=np.asarray(ep_controller_actions, dtype=np.float32),
                    steps=np.asarray(ep_steps, dtype=np.int32),
                    episode=ep,
                    mode=mode,
                    is_success=terminated,
                    ee_errors_cm=np.asarray(ep_ee_errors_cm, dtype=np.float32),
                    ee_policy_pos=np.asarray(ep_ee_policy_pos, dtype=np.float32),
                    ee_ctrl_pos=np.asarray(ep_ee_ctrl_pos, dtype=np.float32),
                    normalized_states=np.asarray(ep_input_norm_states, dtype=np.float32),
                    output_dir=args.plot_dir,
                )

    # Evaluation Summary
    success_rate = 100.0 * success_count / max(1, total_eval_episodes)
    print("\n" + "=" * 70)
    print("  EVALUATION SUMMARY")
    print(f"  Execution Mode:    {mode_desc}")
    print(f"  Total Episodes:    {total_eval_episodes}")
    print(f"  Successes:         {success_count}")
    print(f"  Success Rate:      {success_rate:.1f}%")
    if len(all_episodes_mae) > 0:
        overall_mae = float(np.mean(all_episodes_mae))
        print(f"  Overall Shadow Divergence: {np.degrees(overall_mae):.2f}° ({overall_mae:.4f} rad)")
    if hasattr(main, "all_episodes_ee_err") and len(main.all_episodes_ee_err) > 0:
        overall_ee = float(np.mean(main.all_episodes_ee_err))
        print(f"  Overall Gripper 3D Error:  {overall_ee:.2f} cm ({overall_ee * 10:.1f} mm)")
    print("=" * 70 + "\n")

    if args.stratified_eval:
        print("=" * 70)
        print("  STRATIFIED EVALUATION SUMMARY BY CELL")
        print("=" * 70)
        print(f"  {'Cell':4s} | {'Region Label':22s} | {'Success Rate':16s} | {'Joint MAE':10s} | {'EE Error':9s}")
        print("  -----+------------------------+------------------+------------+---------")

        nx = args.grid_cells_x
        ny = args.grid_cells_y

        brick_rand = getattr(env.sim_env, "brick_randomizer", None)
        if brick_rand is None and hasattr(env, "randomizers"):
            from randomisation import LegoBrickRandomisation
            brick_rand = next((r for r in env.randomizers if isinstance(r, LegoBrickRandomisation)), None)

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
                row_str += f" [k={c_idx}] {rate:5.1f}% ({s}/{t}) |"
            print(row_str)
        print("  +" + "-" * (divider_len - 3) + "+")
        col_header = "  |        |"
        for j in range(ny):
            c_label = col_names[j] if j < len(col_names) else f"Col {j}"
            col_header += f" {c_label:^17s} |"
        print(col_header)
        print("  +" + "-" * (divider_len - 3) + "+\n")

        # Generate and save matplotlib heatmap plot
        plot_spatial_heatmap(
            cell_stats=cell_stats,
            grid_cells_x=nx,
            grid_cells_y=ny,
            output_dir=args.plot_dir,
            mode=mode,
        )

    env.close()
    simulation_app.close()


if __name__ == "__main__":
    main()
