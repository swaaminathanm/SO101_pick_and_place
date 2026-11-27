"""
Evaluation Plotting Utilities for SO-101 Pick-and-Place.
Provides diagnostic and summary visualization tools:
  1. plot_observation_inputs: Keyframe images & joint state/action comparison (rad)
  2. plot_spatial_heatmap: 2D tabletop grid heatmap (Far->Near x Left->Right)
  3. plot_yaw_heatmap: Polar rose compass diagram (0°-360°) & error metric bar chart
"""

import os
import sys
import datetime
import numpy as np

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
p = CURRENT_DIR
while p != "/" and not os.path.exists(os.path.join(p, "run.sh")):
    p = os.path.dirname(p)
PROJECT_ROOT = p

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

    # 3. Rows 3 & 4: 6-DoF Joint Subplots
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
    save_png: bool = True,
    return_fig: bool = False,
):
    """
    Plots a 2D spatial evaluation heatmap across tabletop grid cells:
      - Left: Success Rate (%) heatmap
      - Right: Gripper 3D Position Error (cm) heatmap
    Grid layout displays Far (top) to Near (bottom) to match the physical tabletop reach axis.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    if save_png:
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
    filepath = None
    if save_png:
        filename = f"spatial_heatmap_{mode}_{dt_filename}.png"
        filepath = os.path.join(output_dir, filename)
        plt.savefig(filepath, dpi=150, bbox_inches="tight")
        print(f"\n  [Heatmap Saved] Spatial evaluation heatmap saved to: {filepath}")

    if return_fig:
        return fig, filepath

    plt.close(fig)
    return filepath


def plot_yaw_heatmap(
    yaw_stats: dict,
    num_yaw_bins: int = 8,
    output_dir: str = "eval_plots",
    mode: str = "shadow_controller",
    save_png: bool = True,
    return_fig: bool = False,
):
    """
    Plots a dual-panel evaluation visualization across tabletop yaw octants:
      - Left: Polar compass heatmap of Success Rate (%) across the 8 sectors (0° to 360°)
      - Right: Bar chart of Gripper 3D Position Error (cm) and Shadow Divergence MAE (deg)
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    if save_png:
        if not os.path.isabs(output_dir):
            output_dir = os.path.join(PROJECT_ROOT, output_dir)
        os.makedirs(output_dir, exist_ok=True)

    octant_names = [
        "East (0°-45°)",
        "NE (45°-90°)",
        "North (90°-135°)",
        "NW (135°-180°)",
        "West (180°-225°)",
        "SW (225°-270°)",
        "South (270°-315°)",
        "SE (315°-360°)",
    ]

    bin_width = 360.0 / float(num_yaw_bins)
    theta_centers = np.radians([(b + 0.5) * bin_width for b in range(num_yaw_bins)])
    theta_width = np.radians(bin_width)

    rates = []
    ee_errs = []
    maes_deg = []
    trials_list = []
    succ_list = []

    for b in range(num_yaw_bins):
        data = yaw_stats.get(b, {"trials": 0, "successes": 0, "ee_errs": [], "maes": []})
        t = data["trials"]
        s = data["successes"]
        rate = (s / t * 100.0) if t > 0 else 0.0
        ee = float(np.mean(data["ee_errs"])) if len(data["ee_errs"]) > 0 else 0.0
        mae_deg = float(np.degrees(np.mean(data["maes"]))) if len(data["maes"]) > 0 else 0.0

        rates.append(rate)
        ee_errs.append(ee)
        maes_deg.append(mae_deg)
        trials_list.append(t)
        succ_list.append(s)

    fig = plt.figure(figsize=(15, 6), dpi=150)
    fig.patch.set_facecolor("#fafafa")

    now = datetime.datetime.now()
    dt_title = now.strftime("%Y-%m-%d %H:%M:%S")
    dt_filename = now.strftime("%Y%m%d_%H%M%S")

    fig.suptitle(
        f"SO-101 Stratified Yaw Rotation Evaluation Heatmap (360°)\nMode: {mode.replace('_', ' ').upper()} | {dt_title}",
        fontsize=13,
        fontweight="bold",
        y=0.98,
    )

    # Subplot 1: Polar Rose Diagram / Compass Heatmap
    ax1 = fig.add_subplot(1, 2, 1, projection="polar")
    ax1.set_theta_zero_location("E")  # 0 deg = East (+X in standard frame)
    ax1.set_theta_direction(1)        # Counter-clockwise

    cmap = plt.get_cmap("RdYlGn")
    norm_colors = [cmap(r / 100.0) for r in rates]

    bars = ax1.bar(
        theta_centers,
        [100.0] * num_yaw_bins,
        width=theta_width * 0.92,
        bottom=0.0,
        color=norm_colors,
        edgecolor="#333333",
        linewidth=1.2,
        alpha=0.88,
    )

    ax1.set_ylim(0, 115)
    ax1.set_yticks([25, 50, 75, 100])
    ax1.set_yticklabels(["25%", "50%", "75%", "100%"], fontsize=8, color="#555555")
    ax1.set_xticks(np.radians(np.linspace(0, 360, num_yaw_bins, endpoint=False)))
    ax1.set_xticklabels([f"{int(b*bin_width)}°" for b in range(num_yaw_bins)], fontsize=9, fontweight="bold")
    ax1.set_title("Success Rate by Yaw Octant (Compass)", fontsize=11, fontweight="bold", pad=15)

    for b in range(num_yaw_bins):
        tc = theta_centers[b]
        rate_val = rates[b]
        s = succ_list[b]
        t = trials_list[b]
        text_color = "black" if (35.0 <= rate_val <= 85.0) else "white"
        ax1.text(
            tc, 55,
            f"Oct {b}\n{rate_val:.0f}%\n({s}/{t})",
            ha="center", va="center",
            fontsize=8.5, fontweight="bold",
            color=text_color,
        )

    # Subplot 2: Horizontal Bar Chart of Error Metrics by Octant
    ax2 = fig.add_subplot(1, 2, 2)
    y_pos = np.arange(num_yaw_bins)
    bar_width = 0.38

    labels = octant_names[:num_yaw_bins] if num_yaw_bins <= len(octant_names) else [f"Octant {b}" for b in range(num_yaw_bins)]

    rects1 = ax2.barh(y_pos - bar_width/2, ee_errs, bar_width, label="Gripper 3D Error (cm)", color="#e67e22", alpha=0.9, edgecolor="#333")
    rects2 = ax2.barh(y_pos + bar_width/2, maes_deg, bar_width, label="Joint MAE (deg)", color="#3498db", alpha=0.9, edgecolor="#333")

    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(labels, fontsize=9.5)
    ax2.invert_yaxis()  # Octant 0 at top
    ax2.set_xlabel("Error Magnitude", fontsize=10, fontweight="bold")
    ax2.set_title("Kinematic Error Metrics per Yaw Octant", fontsize=11, fontweight="bold")
    ax2.grid(True, linestyle="--", alpha=0.5, axis="x")
    ax2.legend(loc="lower right", fontsize=9)

    for rect in rects1:
        w = rect.get_width()
        if w > 0:
            ax2.text(w + 0.05, rect.get_y() + rect.get_height()/2, f"{w:.2f} cm", va="center", fontsize=8, color="#d35400")

    for rect in rects2:
        w = rect.get_width()
        if w > 0:
            ax2.text(w + 0.05, rect.get_y() + rect.get_height()/2, f"{w:.1f}°", va="center", fontsize=8, color="#2980b9")

    plt.tight_layout()
    filepath = None
    if save_png:
        filename = f"yaw_heatmap_{mode}_{dt_filename}.png"
        filepath = os.path.join(output_dir, filename)
        plt.savefig(filepath, dpi=150, bbox_inches="tight")
        print(f"\n  [Heatmap Saved] Yaw rotation evaluation heatmap saved to: {filepath}")

    if return_fig:
        return fig, filepath

    plt.close(fig)
    return filepath


def plot_rot_heatmap(
    rot_stats: dict,
    rot_labels: dict | None = None,
    output_dir: str = "eval_plots",
    mode: str = "shadow_controller",
    save_png: bool = True,
    return_fig: bool = False,
):
    """
    Plots a dual-panel evaluation visualization across discrete brick rotation bins (e.g. 0°, 90°, 180°, 270°):
      - Left: Categorical Bar Heatmap of Success Rate (%) across the rotation bins
      - Right: Bar chart of Gripper 3D Position Error (cm) and Shadow Divergence MAE (deg)
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    if save_png:
        if not os.path.isabs(output_dir):
            output_dir = os.path.join(PROJECT_ROOT, output_dir)
        os.makedirs(output_dir, exist_ok=True)

    sorted_bins = sorted(rot_stats.keys())
    num_bins = len(sorted_bins)

    default_labels = {
        0: "Bin 0 (0° | Flat Studs-Up)",
        1: "Bin 1 (90° | Right-Side)",
        2: "Bin 2 (180° | Inverted Flip)",
        3: "Bin 3 (270° | Left-Side)",
    }

    labels = []
    rates = []
    ee_errs = []
    maes_deg = []
    trials_list = []
    succ_list = []

    for b in sorted_bins:
        data = rot_stats.get(b, {"trials": 0, "successes": 0, "ee_errs": [], "maes": []})
        t = data["trials"]
        s = data["successes"]
        rate = (s / t * 100.0) if t > 0 else 0.0
        ee = float(np.mean(data["ee_errs"])) if len(data["ee_errs"]) > 0 else 0.0
        mae_deg = float(np.degrees(np.mean(data["maes"]))) if len(data["maes"]) > 0 else 0.0

        lbl = (
            rot_labels.get(b)
            if (rot_labels and b in rot_labels)
            else default_labels.get(b, f"Bin {b}")
        )
        labels.append(lbl)
        rates.append(rate)
        ee_errs.append(ee)
        maes_deg.append(mae_deg)
        trials_list.append(t)
        succ_list.append(s)

    fig = plt.figure(figsize=(15, 6), dpi=150)
    fig.patch.set_facecolor("#fafafa")

    now = datetime.datetime.now()
    dt_title = now.strftime("%Y-%m-%d %H:%M:%S")
    dt_filename = now.strftime("%Y%m%d_%H%M%S")

    fig.suptitle(
        f"SO-101 Stratified Rotation Evaluation Heatmap (X-Axis / Resting Faces)\nMode: {mode.replace('_', ' ').upper()} | {dt_title}",
        fontsize=13,
        fontweight="bold",
        y=0.98,
    )

    cmap = plt.get_cmap("RdYlGn")
    norm_colors = [cmap(r / 100.0) for r in rates]

    # Subplot 1: Success Rate Bar Heatmap
    ax1 = fig.add_subplot(1, 2, 1)
    y_pos = np.arange(num_bins)
    bars1 = ax1.barh(y_pos, rates, color=norm_colors, edgecolor="#333333", height=0.55, linewidth=1.2, alpha=0.9)

    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(labels, fontsize=10, fontweight="bold")
    ax1.invert_yaxis()
    ax1.set_xlim(0, 115)
    ax1.set_xticks([0, 25, 50, 75, 100])
    ax1.set_xticklabels(["0%", "25%", "50%", "75%", "100%"], fontsize=9)
    ax1.set_xlabel("Task Success Rate (%)", fontsize=10, fontweight="bold")
    ax1.set_title("Success Rate by Rotation Bin", fontsize=11, fontweight="bold", pad=10)
    ax1.grid(True, linestyle="--", alpha=0.5, axis="x")

    for i, (b, r, s, t) in enumerate(zip(bars1, rates, succ_list, trials_list)):
        w = b.get_width()
        text_str = f" {r:.1f}% ({s}/{t})"
        ax1.text(w + 1.5, b.get_y() + b.get_height() / 2, text_str, va="center", fontsize=9.5, fontweight="bold", color="#222")

    # Subplot 2: Kinematic Error Metrics per Rotation Bin
    ax2 = fig.add_subplot(1, 2, 2)
    bar_width = 0.35

    rects1 = ax2.barh(y_pos - bar_width / 2, ee_errs, bar_width, label="Gripper 3D Error (cm)", color="#e67e22", alpha=0.9, edgecolor="#333")
    rects2 = ax2.barh(y_pos + bar_width / 2, maes_deg, bar_width, label="Joint MAE (deg)", color="#3498db", alpha=0.9, edgecolor="#333")

    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(labels, fontsize=9.5)
    ax2.invert_yaxis()
    ax2.set_xlabel("Error Magnitude", fontsize=10, fontweight="bold")
    ax2.set_title("Kinematic Error Metrics per Rotation Bin", fontsize=11, fontweight="bold", pad=10)
    ax2.grid(True, linestyle="--", alpha=0.5, axis="x")
    ax2.legend(loc="lower right", fontsize=9)

    for rect in rects1:
        w = rect.get_width()
        if w > 0:
            ax2.text(w + 0.05, rect.get_y() + rect.get_height() / 2, f"{w:.2f} cm", va="center", fontsize=8, color="#d35400")

    for rect in rects2:
        w = rect.get_width()
        if w > 0:
            ax2.text(w + 0.05, rect.get_y() + rect.get_height() / 2, f"{w:.1f}°", va="center", fontsize=8, color="#2980b9")

    plt.tight_layout()
    filepath = None
    if save_png:
        filename = f"rot_heatmap_{mode}_{dt_filename}.png"
        filepath = os.path.join(output_dir, filename)
        plt.savefig(filepath, dpi=150, bbox_inches="tight")
        print(f"\n  [Heatmap Saved] Rotation evaluation heatmap saved to: {filepath}")

    if return_fig:
        return fig, filepath

    plt.close(fig)
    return filepath


def plot_random_eval_summary(
    episode_results: list[dict],
    mode: str = "shadow_controller",
    output_dir: str = "eval_plots",
    save_png: bool = False,
    return_fig: bool = True,
):
    """
    Plots per-episode Joint MAE (deg) and Gripper 3D Error (cm) colored by outcome
    for randomized domain evaluation, suitable for TensorBoard logging.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    if save_png:
        if not os.path.isabs(output_dir):
            output_dir = os.path.join(PROJECT_ROOT, output_dir)
        os.makedirs(output_dir, exist_ok=True)

    episodes = [r["episode"] for r in episode_results]
    maes_deg = [r["mae_deg"] for r in episode_results]
    ee_errs = [r["ee_err_cm"] for r in episode_results]
    successes = [r["success"] for r in episode_results]
    colors = ["#27ae60" if s else "#e74c3c" for s in successes]

    succ_count = sum(1 for s in successes if s)
    total = max(1, len(successes))
    rate = 100.0 * succ_count / total

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5), dpi=150)
    fig.patch.set_facecolor("#fafafa")
    now = datetime.datetime.now()

    fig.suptitle(
        f"SO-101 Randomized Evaluation Summary — Success: {rate:.1f}% ({succ_count}/{total})\n"
        f"Mode: {mode.replace('_', ' ').upper()} | {now.strftime('%Y-%m-%d %H:%M:%S')}",
        fontsize=13,
        fontweight="bold",
        y=0.98,
    )

    x = np.arange(len(episodes))
    ax1.bar(x, maes_deg, color=colors, edgecolor="#333", alpha=0.88)
    ax1.set_xticks(x)
    ax1.set_xticklabels([f"Ep{e}" for e in episodes], fontsize=8, rotation=45 if len(episodes) > 10 else 0)
    ax1.set_ylabel("Mean Joint MAE (deg)", fontweight="bold")
    ax1.set_title("Per-Episode Joint MAE (Green=Success, Red=Fail)", fontweight="bold")
    ax1.grid(True, linestyle="--", alpha=0.5, axis="y")

    ax2.bar(x, ee_errs, color=colors, edgecolor="#333", alpha=0.88)
    ax2.set_xticks(x)
    ax2.set_xticklabels([f"Ep{e}" for e in episodes], fontsize=8, rotation=45 if len(episodes) > 10 else 0)
    ax2.set_ylabel("Mean Gripper 3D Error (cm)", fontweight="bold")
    ax2.set_title("Per-Episode Gripper Error (Green=Success, Red=Fail)", fontweight="bold")
    ax2.grid(True, linestyle="--", alpha=0.5, axis="y")

    plt.tight_layout()
    filepath = None
    if save_png:
        dt_filename = now.strftime("%Y%m%d_%H%M%S")
        filepath = os.path.join(output_dir, f"random_summary_{mode}_{dt_filename}.png")
        plt.savefig(filepath, dpi=150, bbox_inches="tight")
        print(f"\n  [Plot Saved] Random evaluation summary saved to: {filepath}")

    if return_fig:
        return fig, filepath

    plt.close(fig)
    return filepath
