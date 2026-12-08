"""
Per-episode grasp & drop precision metrics tracking and CSV logging for SO-101 evaluations.

Computes physical grasp and placement errors from robot forward kinematics (gripper_frame_link)
and object world poses, logs full signed (dx, dy, dz) + Euclidean (2D/3D) metrics to CSV,
and formats compact Euclidean-only summaries for console output.
"""

import csv
import math
import os
from typing import Any, Optional

import numpy as np
from scipy.spatial.transform import Rotation

from scripts.training.eval.eval_utils import resolve_path

_PHASE_CLOSE_RAD = 0.5    # Jaw angle threshold separating open (~1.2 rad) vs. closed (~-0.13 rad)
_PHASE_SETTLE_STEPS = 20  # Control steps after jaw close to measure settled tool-to-brick offset
_DISTURBANCE_MAX_STEPS = 12  # Fallback window after t_close if brick never lifts
_LIFT_THRESH_M = 0.005    # 5 mm Z rise above pre-grasp height marks lift-off

_METRIC_PREFIXES = (
    "pre_grasp",
    "grasp_disturbance",
    "settled_tool_brick",
    "tool_release",
    "brick_release",
    "final_placement",
)
_METRIC_SUFFIXES = ("dx_mm", "dy_mm", "dz_mm", "2d_mm", "3d_mm")

CSV_COLUMNS = [
    "episode",
    "suite",
    "mode",
    "tag",
    "is_success",
    "steps",
    "t_close_step",
    "t_open_step",
    "hide_overhead",
    "hide_wrist",
    "mean_joint_mae_deg",
    "mean_ee_err_cm",
    "cell_idx",
    "yaw_bin",
    "rot_bin",
    "yrot_bin",
    "bin_cell_idx",
    *[f"{prefix}_{suffix}" for prefix in _METRIC_PREFIXES for suffix in _METRIC_SUFFIXES],
]


def _to_np(value: Any) -> np.ndarray:
    """Converts Isaac Sim tensors or array-like values to a numpy array."""
    if hasattr(value, "cpu"):
        return value.cpu().numpy()
    if hasattr(value, "numpy"):
        return value.numpy()
    return np.asarray(value)


def _decompose_vector(prefix: str, delta_m: Optional[np.ndarray]) -> dict[str, float]:
    """Decomposes a 3D meter vector into signed (dx, dy, dz) and 2D/3D Euclidean norms in mm."""
    if delta_m is None:
        return {f"{prefix}_{suffix}": float("nan") for suffix in _METRIC_SUFFIXES}

    vec_mm = np.asarray(delta_m, dtype=np.float64).flatten()[:3] * 1000.0
    dx, dy, dz = float(vec_mm[0]), float(vec_mm[1]), float(vec_mm[2])
    norm_2d = float(math.hypot(dx, dy))
    norm_3d = float(math.sqrt(dx * dx + dy * dy + dz * dz))
    return {
        f"{prefix}_dx_mm": dx,
        f"{prefix}_dy_mm": dy,
        f"{prefix}_dz_mm": dz,
        f"{prefix}_2d_mm": norm_2d,
        f"{prefix}_3d_mm": norm_3d,
    }


def _fmt_mm(val: float) -> str:
    """Formats a millimeter scalar for compact console display."""
    if val is None or not math.isfinite(val):
        return "N/A"
    return f"{val:.1f}mm"


class EpisodePrecisionTracker:
    """
    Records per-step robot joints and object poses during an episode and computes
    grasp (pre-grasp, disturbance, settled tool-to-brick) and drop (tool aim, brick release,
    final placement) errors at episode end.
    """

    def __init__(
        self,
        kinematics: Any,
        articulation: Any = None,
        close_rad: float = _PHASE_CLOSE_RAD,
        settle_steps: int = _PHASE_SETTLE_STEPS,
    ) -> None:
        self._kinematics = kinematics
        self.close_rad = float(close_rad)
        self.settle_steps = int(settle_steps)
        self.base_T = np.eye(4, dtype=np.float64)

        if articulation is not None:
            try:
                base_pos, base_ori = articulation.get_world_poses()
                w, x, y, z = _to_np(base_ori).flatten()[:4]
                self.base_T[:3, :3] = Rotation.from_quat([x, y, z, w]).as_matrix()
                self.base_T[:3, 3] = _to_np(base_pos).flatten()[:3]
            except Exception as exc:
                print(f"[PrecisionMetrics] WARNING: robot base pose unavailable ({exc}); assuming base == world.")

        self._steps: list[dict[str, np.ndarray]] = []

    def reset(self) -> None:
        """Clears recorded step history for a new episode."""
        self._steps.clear()

    def record_step(
        self,
        q_pos: np.ndarray,
        brick_pos: np.ndarray,
        bin_pos: np.ndarray,
        bin_ori: np.ndarray,
    ) -> None:
        """Stores one control step's joint angles and object poses in memory."""
        self._steps.append(
            {
                "q_pos": np.asarray(q_pos, dtype=np.float64).flatten()[:6].copy(),
                "brick_pos": np.asarray(brick_pos, dtype=np.float64).flatten()[:3].copy(),
                "bin_pos": np.asarray(bin_pos, dtype=np.float64).flatten()[:3].copy(),
                "bin_ori": np.asarray(bin_ori, dtype=np.float64).flatten()[:4].copy(),
            }
        )

    def _tool_world_pos(self, q_pos: np.ndarray) -> Optional[np.ndarray]:
        """Computes world-frame gripper_frame_link position for joint vector q_pos."""
        if self._kinematics is None:
            return None
        tool_base = np.asarray(
            self._kinematics.position(q_pos[:5], "gripper_frame_link"),
            dtype=np.float64,
        ).flatten()[:3]
        return self.base_T[:3, :3] @ tool_base + self.base_T[:3, 3]

    def finalize_episode(
        self,
        final_brick_pos: Optional[np.ndarray] = None,
        final_bin_pos: Optional[np.ndarray] = None,
        final_bin_ori: Optional[np.ndarray] = None,
    ) -> dict[str, float]:
        """
        Computes all grasp and drop precision metrics for the completed episode.

        Args:
            final_brick_pos: Brick world position [3] at episode termination/end.
            final_bin_pos: Bin world position [3] at episode termination/end.
            final_bin_ori: Bin world quaternion [w, x, y, z] at episode termination/end.
        """
        metrics: dict[str, float] = {
            "t_close_step": float("nan"),
            "t_open_step": float("nan"),
        }

        pre_grasp_delta = None
        disturbance_delta = None
        settled_tb_delta = None
        tool_rel_delta = None
        brick_rel_delta = None
        final_delta = None

        n_steps = len(self._steps)
        if n_steps > 0:
            jaw = np.array([s["q_pos"][5] for s in self._steps], dtype=np.float64)
            closed_steps = np.flatnonzero(jaw < self.close_rad)

            if closed_steps.size > 0:
                t_close = int(closed_steps[0])
                t_pre = max(t_close - 1, 0)
                t_settled = min(t_close + self.settle_steps, n_steps - 1)
                metrics["t_close_step"] = float(t_close + 1)

                tool_pre = self._tool_world_pos(self._steps[t_pre]["q_pos"])
                brick_pre = self._steps[t_pre]["brick_pos"]
                if tool_pre is not None:
                    pre_grasp_delta = tool_pre - brick_pre

                open_after = np.flatnonzero(jaw[t_close + 1 :] >= self.close_rad)
                t_open = t_close + 1 + int(open_after[0]) if open_after.size > 0 else None

                # Measure grasp disturbance on the table right before lift-off (or release),
                # rather than at t_settled where lift/transport has already begun.
                disturb_cap = min(t_close + _DISTURBANCE_MAX_STEPS, n_steps - 1)
                if t_open is not None:
                    disturb_cap = min(disturb_cap, max(t_pre, t_open - 1))
                t_disturb = disturb_cap
                for t_idx in range(t_close, disturb_cap + 1):
                    if (self._steps[t_idx]["brick_pos"][2] - brick_pre[2]) > _LIFT_THRESH_M:
                        t_disturb = max(t_pre, t_idx - 1)
                        break
                disturbance_delta = self._steps[t_disturb]["brick_pos"] - brick_pre

                brick_settled = self._steps[t_settled]["brick_pos"]
                tool_settled = self._tool_world_pos(self._steps[t_settled]["q_pos"])
                if tool_settled is not None:
                    settled_tb_delta = tool_settled - brick_settled

                if t_open is not None:
                    metrics["t_open_step"] = float(t_open + 1)
                    step_open = self._steps[t_open]
                    bin_pos_open = step_open["bin_pos"]

                    tool_open = self._tool_world_pos(step_open["q_pos"])
                    if tool_open is not None:
                        tool_rel_delta = tool_open - bin_pos_open
                    brick_rel_delta = step_open["brick_pos"] - bin_pos_open

            last_step = self._steps[-1]
            b_pos_f = (
                np.asarray(final_brick_pos, dtype=np.float64).flatten()[:3]
                if final_brick_pos is not None
                else last_step["brick_pos"]
            )
            bin_pos_f = (
                np.asarray(final_bin_pos, dtype=np.float64).flatten()[:3]
                if final_bin_pos is not None
                else last_step["bin_pos"]
            )
            final_delta = b_pos_f - bin_pos_f
        elif final_brick_pos is not None and final_bin_pos is not None:
            final_delta = np.asarray(final_brick_pos, dtype=np.float64).flatten()[:3] - np.asarray(
                final_bin_pos, dtype=np.float64
            ).flatten()[:3]

        metrics.update(_decompose_vector("pre_grasp", pre_grasp_delta))
        metrics.update(_decompose_vector("grasp_disturbance", disturbance_delta))
        metrics.update(_decompose_vector("settled_tool_brick", settled_tb_delta))
        metrics.update(_decompose_vector("tool_release", tool_rel_delta))
        metrics.update(_decompose_vector("brick_release", brick_rel_delta))
        metrics.update(_decompose_vector("final_placement", final_delta))
        return metrics

    @staticmethod
    def format_console_lines(metrics: dict[str, float]) -> tuple[str, str]:
        """Formats compact Euclidean-only per-episode grasp and drop lines for stdout."""
        grasp_line = (
            f"  >>> Grasp: PreGrasp={_fmt_mm(metrics['pre_grasp_3d_mm'])} | "
            f"Disturbance={_fmt_mm(metrics['grasp_disturbance_2d_mm'])} | "
            f"SettledToolBrick={_fmt_mm(metrics['settled_tool_brick_3d_mm'])}"
        )
        drop_line = (
            f"  >>> Drop:  ToolAim={_fmt_mm(metrics['tool_release_2d_mm'])} | "
            f"BrickRel={_fmt_mm(metrics['brick_release_2d_mm'])} | "
            f"FinalPlacement={_fmt_mm(metrics['final_placement_2d_mm'])}"
        )
        return grasp_line, drop_line


class PrecisionMetricsLogger:
    """
    Streams per-episode precision metrics and metadata to <log_dir>/<exp_name>/<timestamp>/episodes.csv.
    """

    def __init__(
        self,
        log_dir: str,
        exp_name: str,
        run_timestamp: str,
        project_root: str,
        suite: str,
        mode: str,
        hide_overhead: bool = False,
        hide_wrist: bool = False,
    ) -> None:
        base_log = resolve_path(log_dir, project_root)
        self.output_dir = os.path.join(base_log, exp_name, run_timestamp)
        os.makedirs(self.output_dir, exist_ok=True)
        self.csv_path = os.path.join(self.output_dir, "episodes.csv")

        self.suite = suite
        self.mode = mode
        self.hide_overhead = bool(hide_overhead)
        self.hide_wrist = bool(hide_wrist)

        with open(self.csv_path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=CSV_COLUMNS)
            writer.writeheader()

    def log_episode(
        self,
        episode: int,
        is_success: bool,
        steps: int,
        metrics: dict[str, float],
        tag: str = "",
        mean_joint_mae_deg: float = float("nan"),
        mean_ee_err_cm: float = float("nan"),
        cell_idx: Optional[int] = None,
        yaw_bin: Optional[int] = None,
        rot_bin: Optional[int] = None,
        yrot_bin: Optional[int] = None,
        bin_cell_idx: Optional[int] = None,
    ) -> None:
        """Appends one episode record to episodes.csv."""
        row: dict[str, Any] = {
            "episode": int(episode),
            "suite": self.suite,
            "mode": self.mode,
            "tag": tag,
            "is_success": int(bool(is_success)),
            "steps": int(steps),
            "hide_overhead": int(self.hide_overhead),
            "hide_wrist": int(self.hide_wrist),
            "mean_joint_mae_deg": round(float(mean_joint_mae_deg), 4) if math.isfinite(mean_joint_mae_deg) else "",
            "mean_ee_err_cm": round(float(mean_ee_err_cm), 4) if math.isfinite(mean_ee_err_cm) else "",
            "cell_idx": "" if cell_idx is None else int(cell_idx),
            "yaw_bin": "" if yaw_bin is None else int(yaw_bin),
            "rot_bin": "" if rot_bin is None else int(rot_bin),
            "yrot_bin": "" if yrot_bin is None else int(yrot_bin),
            "bin_cell_idx": "" if bin_cell_idx is None else int(bin_cell_idx),
        }

        for col in CSV_COLUMNS:
            if col in row:
                continue
            val = metrics.get(col, float("nan"))
            if isinstance(val, (int, float)) and math.isfinite(val):
                if col in ("t_close_step", "t_open_step"):
                    row[col] = int(val)
                else:
                    row[col] = round(float(val), 4)
            else:
                row[col] = ""

        with open(self.csv_path, "a", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=CSV_COLUMNS)
            writer.writerow(row)
            f.flush()
