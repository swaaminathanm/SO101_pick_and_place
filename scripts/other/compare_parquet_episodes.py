#!/usr/bin/env python3
"""
Plot Action Trajectory Comparison Chart Between Parquet Episodes.

Usage:
  # Compare specific episodes:
  ./run.sh scripts/compare_parquet_episodes.py --dataset-dir dataset/stage_1_no_rot_100ep --episode-ids 0,2 --output-file eval_plots/action_overlay_ep0_vs_ep2.png

  # Compare all episodes (omit --episode-ids or provide empty string):
  ./run.sh scripts/compare_parquet_episodes.py --dataset-dir dataset/stage_1_no_rot_100ep --output-file eval_plots/action_overlay_all.png
"""

import os
import sys
import glob
import re
import argparse
import numpy as np

# Non-interactive Agg backend for fast and reliable headless plotting
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.lines import Line2D

try:
    import pyarrow.parquet as pq
except ImportError:
    print("\n[ERROR] 'pyarrow' is required to read parquet dataset files.")
    print("Run via Isaac Sim python: ./run.sh scripts/compare_parquet_episodes.py ...\n")
    sys.exit(1)


JOINT_NAMES = [
    "Shoulder Pan (J1)",
    "Shoulder Lift (J2)",
    "Elbow Flex (J3)",
    "Wrist Flex (J4)",
    "Wrist Roll (J5)",
    "Gripper (J6)",
]

# Color palette & line styles for comparing multiple episodes
COLOR_PALETTE = [
    "#29b6f6",  # Light Blue / Cyan
    "#ff7043",  # Coral / Orange
    "#66bb6a",  # Emerald Green
    "#ab47bc",  # Purple
    "#ffd54f",  # Amber / Gold
    "#ef5350",  # Crimson Red
    "#26a69a",  # Teal
    "#ec407a",  # Pink
]

LINE_STYLES = [
    "-",
    "--",
    "-.",
    ":",
    (0, (3, 1, 1, 1)),
    (0, (5, 2)),
]


def resolve_project_root():
    current_dir = os.path.dirname(os.path.abspath(__file__))
    if os.path.basename(current_dir) == "scripts":
        return os.path.dirname(current_dir)
    return current_dir


PROJECT_ROOT = resolve_project_root()


def auto_detect_dataset_dir():
    """Finds the dataset directory containing parquet episodes."""
    candidates = [
        os.path.join(PROJECT_ROOT, "dataset", "stage_1_no_rot_100ep_test"),
        os.path.join(PROJECT_ROOT, "dataset", "so101_pick_place_sim", "lerobot_dataset"),
    ]
    for cand in candidates:
        if os.path.isdir(cand) and glob.glob(os.path.join(cand, "data", "chunk-*", "*.parquet")):
            return cand

    dataset_base = os.path.join(PROJECT_ROOT, "dataset")
    if os.path.isdir(dataset_base):
        for root, _, files in os.walk(dataset_base):
            if any(f.endswith(".parquet") for f in files):
                p = root
                while p != dataset_base:
                    if os.path.exists(os.path.join(p, "data")):
                        return p
                    p = os.path.dirname(p)
                return root

    raise FileNotFoundError("Could not find any dataset containing parquet episode files.")


def load_episode_action(parquet_path, ep_id):
    """Loads action trajectory from parquet file and detects grasp phase."""
    table = pq.read_table(parquet_path)
    if "action" not in table.column_names:
        raise KeyError(f"'action' column not found in {parquet_path}")

    actions = np.array(table["action"].to_pylist(), dtype=np.float32)

    # Detect grasp and release from gripper action (< 0.5 means closed)
    gripper = actions[:, 5]
    closed = np.where(gripper < 0.5)[0]
    grasp_frame = int(closed[0]) if len(closed) > 0 else None
    release_frame = int(closed[-1]) + 1 if len(closed) > 0 else None

    return {
        "id": ep_id,
        "filename": os.path.basename(parquet_path),
        "actions": actions,
        "length": len(actions),
        "grasp_frame": grasp_frame,
        "release_frame": release_frame,
    }


def plot_action_comparison(episodes, output_file, dataset_name=""):
    """Draws 2x3 action trajectory comparison grid across all joints."""
    num_episodes = len(episodes)
    is_large_batch = num_episodes > 10

    fig_bg = "#0e1117"
    ax_bg = "#151a24"
    spine_color = "#2c384a"
    grid_color = "#283445"
    text_color = "#ffffff"
    subtext_color = "#94a3b8"
    legend_bg = "#1b2230"

    phase_colors = {
        "reach": "#142033",            # Deep Navy
        "grasp_transport": "#122a2e",  # Deep Teal
        "release_home": "#241833",     # Deep Purple
    }

    fig, axes = plt.subplots(2, 3, figsize=(18, 10), dpi=150)
    fig.patch.set_facecolor(fig_bg)

    # Main Title
    if num_episodes == 2:
        title_main = f"SO-101 Joint Action Trajectory Comparison: Episode {episodes[0]['id']:06d} vs Episode {episodes[1]['id']:06d}"
    elif num_episodes <= 6:
        ep_strs = [f"Ep {ep['id']:06d}" for ep in episodes]
        title_main = f"SO-101 Joint Action Trajectory Comparison ({num_episodes} Episodes: {', '.join(ep_strs)})"
    else:
        title_main = f"SO-101 Joint Action Trajectory Comparison (All {num_episodes} Episodes)"

    subtitle = f"Dataset: {dataset_name} (Pick-and-Place Task, 30 FPS)"
    fig.suptitle(f"{title_main}\n{subtitle}", fontsize=15, fontweight="bold", color=text_color, y=0.97)

    # Phase boundaries from median grasp & release
    grasps = [ep["grasp_frame"] for ep in episodes if ep["grasp_frame"] is not None]
    releases = [ep["release_frame"] for ep in episodes if ep["release_frame"] is not None]
    ref_grasp = int(np.median(grasps)) if grasps else None
    ref_release = int(np.median(releases)) if releases else None

    max_len = max(ep["length"] for ep in episodes)

    # Compute mean action trajectory & mean grasp frame across episodes
    padded_actions = np.zeros((num_episodes, max_len, 6), dtype=np.float32)
    for ep_idx, ep in enumerate(episodes):
        padded_actions[ep_idx, :ep["length"]] = ep["actions"]
        if ep["length"] < max_len:
            padded_actions[ep_idx, ep["length"]:] = ep["actions"][-1]
    mean_actions = np.mean(padded_actions, axis=0)
    mean_timesteps = np.arange(max_len)
    mean_grasp = int(round(np.mean(grasps))) if grasps else None

    for j_idx, ax in enumerate(axes.flatten()):
        ax.set_facecolor(ax_bg)
        joint_name = JOINT_NAMES[j_idx]

        # 1. Background task phase shading
        if ref_grasp is not None and ref_release is not None:
            ax.axvspan(0, ref_grasp, color=phase_colors["reach"], alpha=0.9, zorder=0)
            ax.axvspan(ref_grasp, ref_release, color=phase_colors["grasp_transport"], alpha=0.9, zorder=0)
            ax.axvspan(ref_release, max_len, color=phase_colors["release_home"], alpha=0.9, zorder=0)

        # 2. Plot trajectory lines
        if not is_large_batch:
            for ep_idx, ep in enumerate(episodes):
                color = COLOR_PALETTE[ep_idx % len(COLOR_PALETTE)]
                style = LINE_STYLES[ep_idx % len(LINE_STYLES)]
                actions = ep["actions"]
                timesteps = np.arange(len(actions))

                label = f"Ep {ep['id']:06d} ({ep['length']} frames)"
                ax.plot(
                    timesteps,
                    actions[:, j_idx],
                    label=label,
                    color=color,
                    linestyle=style,
                    linewidth=2.2,
                    alpha=0.95,
                    zorder=3,
                )

                # Dot marker at grasp point
                if ep["grasp_frame"] is not None and ep["grasp_frame"] < len(actions):
                    g_f = ep["grasp_frame"]
                    ax.plot(g_f, actions[g_f, j_idx], marker="o", markersize=6.5, color=color, zorder=5)
        else:
            # Multi-episode bundle (all episodes)
            for ep_idx, ep in enumerate(episodes):
                actions = ep["actions"]
                timesteps = np.arange(len(actions))
                color = plt.cm.cool(ep_idx / float(num_episodes))
                ax.plot(
                    timesteps,
                    actions[:, j_idx],
                    color=color,
                    linewidth=1.2,
                    alpha=0.35,
                    zorder=3,
                )

        # 3. Plot mean trajectory & mean grasp marker
        mean_label = f"Mean (N={num_episodes})"
        ax.plot(
            mean_timesteps,
            mean_actions[:, j_idx],
            label=mean_label,
            color="#ffffff",
            linestyle="--",
            linewidth=2.4,
            alpha=0.95,
            zorder=6,
        )
        if mean_grasp is not None and mean_grasp < len(mean_actions):
            ax.plot(
                mean_grasp,
                mean_actions[mean_grasp, j_idx],
                marker="o",
                markersize=7.5,
                color="#ffffff",
                markeredgecolor="#0e1117",
                markeredgewidth=1.3,
                zorder=7,
            )

        # 4. Subplot styling & labels
        if j_idx == 5:
            ax.set_ylabel("Action Target (pos [closed=0, open=1.2])", fontsize=9.5, color=subtext_color)
        else:
            ax.set_ylabel("Action Target (rad)", fontsize=9.5, color=subtext_color)

        ax.set_xlabel("Timestep (Frame @ 30 FPS)", fontsize=9.5, color=subtext_color)
        ax.set_title(joint_name, fontsize=12, fontweight="bold", color=text_color, pad=8)

        ax.grid(True, linestyle=":", alpha=0.35, color=grid_color)
        ax.tick_params(colors=subtext_color, labelsize=9)
        for spine in ax.spines.values():
            spine.set_color(spine_color)
            spine.set_linewidth(0.8)

        # 5. Legend
        handles, labels = ax.get_legend_handles_labels()
        phase_patches = []
        if ref_grasp is not None:
            phase_patches = [
                Patch(facecolor=phase_colors["reach"], edgecolor=spine_color, label="Reach"),
                Patch(facecolor=phase_colors["grasp_transport"], edgecolor=spine_color, label="Grasp & Transport"),
                Patch(facecolor=phase_colors["release_home"], edgecolor=spine_color, label="Release & Home"),
            ]

        if is_large_batch:
            bundle_proxy = Line2D([0], [0], color="#29b6f6", lw=2, label=f"All Episodes (N={num_episodes})")
            mean_proxy = Line2D(
                [0], [0],
                color="#ffffff",
                lw=2.4,
                linestyle="--",
                marker="o",
                markersize=6,
                markeredgecolor="#0e1117",
                label=f"Mean (N={num_episodes})",
            )
            all_handles = phase_patches + [bundle_proxy, mean_proxy]
            ax.legend(
                handles=all_handles,
                loc="best",
                fontsize=8.5,
                facecolor=legend_bg,
                edgecolor=spine_color,
                labelcolor=text_color,
                framealpha=0.88,
            )
        else:
            if j_idx == 0 and ref_grasp is not None:
                handles = phase_patches + handles
            ax.legend(
                handles=handles,
                loc="best",
                fontsize=8.5,
                facecolor=legend_bg,
                edgecolor=spine_color,
                labelcolor=text_color,
                framealpha=0.88,
            )

    plt.tight_layout(rect=[0, 0.03, 1, 0.94])

    # Save output plot
    if not os.path.isabs(output_file):
        output_file = os.path.join(PROJECT_ROOT, output_file)
    os.makedirs(os.path.dirname(os.path.abspath(output_file)), exist_ok=True)

    plt.savefig(output_file, dpi=150, facecolor=fig.get_facecolor(), edgecolor="none")
    plt.close(fig)
    print(f"\n[Success] Action trajectory comparison saved to: {output_file}")


def parse_args():
    parser = argparse.ArgumentParser(
        description="Plot comparison chart between action trajectories from parquet episodes."
    )
    parser.add_argument(
        "--dataset-dir",
        "--dataset",
        "-d",
        dest="dataset_dir",
        type=str,
        default=None,
        help="Path to dataset directory containing parquet episodes (e.g. dataset/stage_1_no_rot_100ep). Default: auto-detected.",
    )
    # Named argument: --episode-ids (optional; if empty/omitted, plots all episodes)
    # NOTE: -e has been removed as requested.
    parser.add_argument(
        "--episode-ids",
        "--episode-id",
        dest="episode_ids",
        type=str,
        default=None,
        help="Comma-separated episode IDs (e.g. --episode-ids 0,2). If empty or omitted, all episodes are plotted.",
    )
    parser.add_argument(
        "--output-file",
        "--output",
        "-o",
        dest="output_file",
        type=str,
        required=True,
        help="Output image filepath (e.g. --output-file eval_plots/action_trajectories.png)",
    )

    return parser.parse_args()


def main():
    args = parse_args()
    raw_episodes = args.episode_ids
    output_file = args.output_file

    # Locate dataset
    dataset_dir = args.dataset_dir
    if dataset_dir:
        if not os.path.isabs(dataset_dir):
            dataset_dir = os.path.join(PROJECT_ROOT, dataset_dir)
        if not os.path.isdir(dataset_dir):
            print(f"[ERROR] Dataset directory not found: {dataset_dir}")
            sys.exit(1)
    else:
        dataset_dir = auto_detect_dataset_dir()

    dataset_name = os.path.basename(dataset_dir)
    print(f"[Compare Parquet] Dataset: {dataset_name} ({dataset_dir})")

    # Determine whether to load specific episodes or ALL episodes
    is_all_episodes = False
    ep_ids = []

    if raw_episodes is None or raw_episodes.strip() == "" or raw_episodes.strip().lower() == "all":
        is_all_episodes = True
        print("[Compare Parquet] Episode IDs empty/omitted -> Loading ALL episodes from dataset...")
    else:
        try:
            ep_ids = [int(x.strip()) for x in raw_episodes.split(",") if x.strip()]
        except ValueError:
            print(f"[ERROR] Invalid episode IDs: '{raw_episodes}'. Expected integers separated by commas (e.g. --episode-ids 0,2) or omit for all.")
            sys.exit(1)

        if not ep_ids:
            is_all_episodes = True
            print("[Compare Parquet] Episode IDs empty -> Loading ALL episodes from dataset...")

    # Locate all parquet episode files in dataset
    all_pq_files = sorted(glob.glob(os.path.join(dataset_dir, "data", "chunk-*", "*.parquet")))
    if not all_pq_files:
        all_pq_files = sorted(glob.glob(os.path.join(dataset_dir, "**", "*.parquet"), recursive=True))

    if not all_pq_files:
        print(f"[ERROR] No parquet files found in dataset: {dataset_dir}")
        sys.exit(1)

    # Build mapping from episode_id to file path
    ep_file_map = {}
    for f in all_pq_files:
        m = re.search(r"episode_(\d+)", os.path.basename(f))
        if m:
            ep_file_map[int(m.group(1))] = f

    # Load episodes
    episodes = []
    if is_all_episodes:
        print(f"[Compare Parquet] Found {len(all_pq_files)} total parquet episodes. Loading all...")
        for f in all_pq_files:
            m = re.search(r"episode_(\d+)", os.path.basename(f))
            ep_id = int(m.group(1)) if m else len(episodes)
            ep_data = load_episode_action(f, ep_id)
            episodes.append(ep_data)

        print(f"[Compare Parquet] Successfully loaded all {len(episodes)} episodes.")
    else:
        print(f"[Compare Parquet] Loading Episode IDs: {ep_ids}")
        for ep_id in ep_ids:
            if ep_id in ep_file_map:
                pq_path = ep_file_map[ep_id]
            elif 0 <= ep_id < len(all_pq_files):
                pq_path = all_pq_files[ep_id]
            else:
                print(f"[ERROR] Episode {ep_id} not found in {dataset_dir} ({len(all_pq_files)} total files available).")
                sys.exit(1)

            ep_data = load_episode_action(pq_path, ep_id)
            episodes.append(ep_data)
            dur = ep_data["length"] / 30.0
            g_info = f", Grasp @ frame {ep_data['grasp_frame']}" if ep_data['grasp_frame'] else ""
            print(f"  * Episode {ep_id:06d}: {ep_data['length']} frames ({dur:.2f}s){g_info}")

    # Draw the comparison chart
    plot_action_comparison(episodes, output_file, dataset_name=dataset_name)


if __name__ == "__main__":
    main()
