#!/usr/bin/env python3
"""
Visualize motor angles across episodes, grouped by Real vs. Sim for each of the 6 SO-101 motors.

Example:
  /home/swami/miniforge3/envs/lerobot/bin/python src/scripts/other/viz/plot_motor_angles.py \
    --real-dir dataset/raw/real_teleop \
    --sim-dir dataset/raw/pos_3x3_yaw8_504ep \
    --out out/viz/motor_angles_real_vs_sim.png
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np
import pyarrow.parquet as pq

DEFAULT_MOTORS = [
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_roll",
    "gripper",
]

PROJECT_ROOT = Path(__file__).resolve().parents[4]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Plot SO-101 motor angles across episodes grouped by Real vs. Sim."
    )
    parser.add_argument(
        "--real-dir",
        type=Path,
        default=PROJECT_ROOT / "dataset" / "raw" / "real_teleop",
        help="Path to real LeRobot v2.0 dataset root.",
    )
    parser.add_argument(
        "--sim-dir",
        type=Path,
        default=PROJECT_ROOT / "dataset" / "raw" / "pos_3x3_yaw8_504ep",
        help="Path to sim LeRobot v2.0 dataset root.",
    )
    parser.add_argument(
        "--column",
        choices=["observation.state", "action"],
        default="observation.state",
        help="Parquet vector column to plot (default: observation.state).",
    )
    parser.add_argument(
        "--unit",
        choices=["deg", "rad"],
        default="deg",
        help="Angle unit for display (default: deg).",
    )
    parser.add_argument(
        "--x-axis",
        choices=["time", "progress"],
        default="time",
        help="X-axis: 'time' in seconds or normalized episode 'progress' [0..1] (default: time).",
    )
    parser.add_argument(
        "--max-sim-episodes",
        type=int,
        default=0,
        help="Max sim episodes to sample and plot; <=0 plots all (default: 0 = all).",
    )
    parser.add_argument(
        "--max-real-episodes",
        type=int,
        default=0,
        help="Max real episodes to sample and plot; <=0 plots all (default: 0 = all).",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed when subsampling episodes.")
    parser.add_argument(
        "--out",
        type=Path,
        default=PROJECT_ROOT / "out" / "viz" / "motor_angles_real_vs_sim.png",
        help="Output PNG path.",
    )
    parser.add_argument("--show", action="store_true", help="Display interactive matplotlib window.")
    return parser.parse_args()


def load_motor_names(dataset_dir: Path, column: str) -> List[str]:
    info_path = dataset_dir / "meta" / "info.json"
    if not info_path.exists():
        return list(DEFAULT_MOTORS)
    with open(info_path, "r") as f:
        info = json.load(f)
    names = info.get("features", {}).get(column, {}).get("names")
    if isinstance(names, list) and len(names) == 6:
        return [str(n) for n in names]
    return list(DEFAULT_MOTORS)


def load_episodes(
    dataset_dir: Path,
    column: str,
    max_episodes: int,
    seed: int,
    unit: str,
) -> List[Tuple[np.ndarray, np.ndarray]]:
    """Returns list of (timestamps_s, angles_[T, 6]) per episode."""
    parquet_files = sorted((dataset_dir / "data").glob("chunk-*/episode_*.parquet"))
    if not parquet_files:
        raise FileNotFoundError(f"No episode parquet files found under {dataset_dir / 'data'}")

    if max_episodes > 0 and len(parquet_files) > max_episodes:
        rng = np.random.default_rng(seed)
        indices = sorted(rng.choice(len(parquet_files), size=max_episodes, replace=False).tolist())
        parquet_files = [parquet_files[i] for i in indices]

    episodes: List[Tuple[np.ndarray, np.ndarray]] = []
    for pq_path in parquet_files:
        table = pq.read_table(pq_path, columns=["timestamp", column])
        ts = table["timestamp"].to_numpy(zero_copy_only=False).astype(np.float64)
        vals = np.vstack(table[column].to_pylist()).astype(np.float64)
        if unit == "deg":
            vals = np.rad2deg(vals)
        episodes.append((ts, vals))
    return episodes


def compute_mean_std_band(
    episodes: Sequence[Tuple[np.ndarray, np.ndarray]],
    x_axis: str,
    num_grid: int = 200,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Interpolates episodes onto a common grid and returns (grid_x, mean_[G,6], std_[G,6])."""
    if x_axis == "progress":
        grid_x = np.linspace(0.0, 1.0, num_grid)
        interp_eps = []
        for _, vals in episodes:
            t_norm = np.linspace(0.0, 1.0, len(vals))
            interp_eps.append(np.column_stack([np.interp(grid_x, t_norm, vals[:, j]) for j in range(vals.shape[1])]))
        stacked = np.stack(interp_eps, axis=0)
        return grid_x, stacked.mean(axis=0), stacked.std(axis=0)

    # Time axis: interpolate up to median episode duration so trailing NaNs don't distort
    durations = [float(ts[-1] - ts[0]) if len(ts) > 1 else 0.0 for ts, _ in episodes]
    max_t = max(1e-3, float(np.median(durations)))
    grid_x = np.linspace(0.0, max_t, num_grid)
    interp_eps = []
    for ts, vals in episodes:
        t_rel = ts - ts[0]
        cols = [np.interp(grid_x, t_rel, vals[:, j], left=np.nan, right=np.nan) for j in range(vals.shape[1])]
        interp_eps.append(np.column_stack(cols))
    stacked = np.stack(interp_eps, axis=0)
    with np.errstate(invalid="ignore"):
        mean = np.nanmean(stacked, axis=0)
        std = np.nanstd(stacked, axis=0)
    return grid_x, mean, std


def plot_group(
    ax: plt.Axes,
    episodes: Sequence[Tuple[np.ndarray, np.ndarray]],
    motor_idx: int,
    x_axis: str,
    color: str,
    label: str,
    zorder_base: int = 2,
) -> None:
    if not episodes:
        return
    line_alpha = max(0.025, min(0.55, 3.0 / max(1, len(episodes))))
    for ts, vals in episodes:
        x = np.linspace(0.0, 1.0, len(vals)) if x_axis == "progress" else (ts - ts[0])
        ax.plot(x, vals[:, motor_idx], color=color, alpha=line_alpha, linewidth=0.8, zorder=zorder_base)

    grid_x, mean, std = compute_mean_std_band(episodes, x_axis)
    m = mean[:, motor_idx]
    s = std[:, motor_idx]
    valid = ~np.isnan(m)
    ax.fill_between(
        grid_x[valid],
        m[valid] - s[valid],
        m[valid] + s[valid],
        color=color,
        alpha=0.16,
        zorder=zorder_base + 1,
    )
    ax.plot(
        grid_x[valid],
        m[valid],
        color=color,
        linewidth=2.6,
        label=f"{label} (n={len(episodes)})",
        zorder=zorder_base + 5,
        path_effects=[pe.Stroke(linewidth=4.4, foreground="white"), pe.Normal()],
    )


def main() -> None:
    args = parse_args()

    real_eps: List[Tuple[np.ndarray, np.ndarray]] = []
    sim_eps: List[Tuple[np.ndarray, np.ndarray]] = []
    motor_names = list(DEFAULT_MOTORS)

    if args.sim_dir.exists():
        motor_names = load_motor_names(args.sim_dir, args.column)
        sim_eps = load_episodes(args.sim_dir, args.column, args.max_sim_episodes, args.seed, args.unit)
    else:
        print(f"[viz] Warning: sim-dir not found: {args.sim_dir}")

    if args.real_dir.exists():
        motor_names = load_motor_names(args.real_dir, args.column)
        real_eps = load_episodes(args.real_dir, args.column, args.max_real_episodes, args.seed, args.unit)
    else:
        print(f"[viz] Warning: real-dir not found: {args.real_dir}")

    if not real_eps and not sim_eps:
        raise RuntimeError("Neither real-dir nor sim-dir contained any episodes to plot.")

    if args.show:
        plt.switch_backend("TkAgg")

    fig, axes = plt.subplots(3, 2, figsize=(15, 11), sharex=True)
    axes_flat = axes.flatten()

    unit_lbl = "deg" if args.unit == "deg" else "rad"
    x_lbl = "Normalized Episode Progress" if args.x_axis == "progress" else "Time (s)"

    for idx, motor_name in enumerate(motor_names):
        ax = axes_flat[idx]
        plot_group(ax, sim_eps, idx, args.x_axis, color="#1f77b4", label="Sim", zorder_base=2)
        plot_group(ax, real_eps, idx, args.x_axis, color="#d62728", label="Real", zorder_base=4)
        ax.set_title(motor_name, fontsize=12, fontweight="bold")
        ax.set_ylabel(f"Angle ({unit_lbl})")
        ax.set_xlabel(x_lbl)
        ax.tick_params(labelbottom=True)
        ax.grid(True, alpha=0.3, linestyle="--")
        ax.legend(loc="upper right", fontsize=9)

    fig.suptitle(
        f"SO-101 Motor Angles Across Episodes: Real vs. Sim ({args.column})",
        fontsize=14,
        fontweight="bold",
        y=0.99,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.97])

    out_path = args.out.expanduser().resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180)
    print(f"[viz] Saved plot to {out_path} (sim={len(sim_eps)} eps, real={len(real_eps)} eps)")

    if args.show:
        plt.show()
    plt.close(fig)


if __name__ == "__main__":
    main()
