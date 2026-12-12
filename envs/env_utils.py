"""
Pure Python / NumPy geometry and CLI helpers for workspace reachability
and bin-frame OBB collision avoidance (safe to import before SimulationApp).
"""

import argparse
from typing import Optional, Sequence, Tuple
import numpy as np
from scipy.spatial.transform import Rotation as R

from envs.constants import (
    FULL_WORKSPACE_POS_MAX,
    FULL_WORKSPACE_POS_MIN,
    ROBOT_SHOULDER_XY,
    WORKSPACE_HEIGHT,
)

# (bin_side, brick_side) quadrants where 'l' = +Y (left) and 'r' = -Y (right)
QUADRANT_ORDER: Tuple[str, ...] = ("ll", "lr", "rl", "rr")
QUADRANT_LABELS: dict[int, str] = {
    0: "LL (Bin Left, Brick Left)",
    1: "LR (Bin Left, Brick Right)",
    2: "RL (Bin Right, Brick Left)",
    3: "RR (Bin Right, Brick Right)",
}
QUADRANT_NAME_TO_BIN: dict[str, int] = {name: idx for idx, name in enumerate(QUADRANT_ORDER)}


def normalize_quadrant_spec(spec: str | int) -> Tuple[int, str]:
    """Converts a quadrant index (0..3) or name ('ll','lr','rl','rr') into (bin_idx, short_name)."""
    if isinstance(spec, (int, np.integer)):
        idx = int(spec)
        if 0 <= idx < len(QUADRANT_ORDER):
            return idx, QUADRANT_ORDER[idx]
        raise ValueError(f"Quadrant index {spec} out of range 0..{len(QUADRANT_ORDER) - 1}.")
    token = str(spec).strip().lower()
    if token.isdigit():
        return normalize_quadrant_spec(int(token))
    if token in QUADRANT_NAME_TO_BIN:
        return QUADRANT_NAME_TO_BIN[token], token
    raise ValueError(f"Invalid quadrant '{spec}'. Expected one of {QUADRANT_ORDER} or 0..3.")


def _half_workspace_bounds(
    side: str,
    ws_min: Sequence[float],
    ws_max: Sequence[float],
) -> Tuple[Tuple[float, float, float], Tuple[float, float, float]]:
    """Splits a 3D workspace bounding box into its 'l' (+Y) or 'r' (-Y) half."""
    x_min, y_min, z_min = float(ws_min[0]), float(ws_min[1]), float(ws_min[2])
    x_max, y_max, z_max = float(ws_max[0]), float(ws_max[1]), float(ws_max[2])
    if side == "l":
        hy_min, hy_max = max(0.0, y_min), y_max
    elif side == "r":
        hy_min, hy_max = y_min, min(0.0, y_max)
    else:
        raise ValueError(f"Invalid side '{side}'; expected 'l' or 'r'.")
    if hy_min >= hy_max:
        raise ValueError(f"Workspace Y range [{y_min}, {y_max}] has empty '{side}' half [{hy_min}, {hy_max}].")
    return (x_min, hy_min, z_min), (x_max, hy_max, z_max)


def resolve_quadrant_bounds(
    quadrant: str | int,
    bin_ws_min: Optional[Sequence[float]] = None,
    bin_ws_max: Optional[Sequence[float]] = None,
    brick_ws_min: Optional[Sequence[float]] = None,
    brick_ws_max: Optional[Sequence[float]] = None,
) -> dict:
    """Computes (bin, brick) pos_min/pos_max bounds for a named or indexed quadrant."""
    q_bin, q_name = normalize_quadrant_spec(quadrant)
    bin_side, brick_side = q_name[0], q_name[1]

    b_min = FULL_WORKSPACE_POS_MIN if bin_ws_min is None else bin_ws_min
    b_max = FULL_WORKSPACE_POS_MAX if bin_ws_max is None else bin_ws_max
    r_min = FULL_WORKSPACE_POS_MIN if brick_ws_min is None else brick_ws_min
    r_max = FULL_WORKSPACE_POS_MAX if brick_ws_max is None else brick_ws_max

    bin_min, bin_max = _half_workspace_bounds(bin_side, b_min, b_max)
    brick_min, brick_max = _half_workspace_bounds(brick_side, r_min, r_max)
    return {
        "quadrant_bin": q_bin,
        "quadrant_name": q_name,
        "quadrant_label": QUADRANT_LABELS[q_bin],
        "bin_pos_min": bin_min,
        "bin_pos_max": bin_max,
        "brick_pos_min": brick_min,
        "brick_pos_max": brick_max,
    }


def is_point_within_reach(
    xy: Sequence[float],
    center_xy: Tuple[float, float] = ROBOT_SHOULDER_XY,
    max_radius: Optional[float] = None,
) -> bool:
    """Returns True if planar point (x, y) lies within max_radius of center_xy."""
    if max_radius is None:
        return True
    dx = float(xy[0]) - float(center_xy[0])
    dy = float(xy[1]) - float(center_xy[1])
    return float(np.hypot(dx, dy)) <= float(max_radius)


def is_point_clear_of_obb(
    point_xy: Sequence[float],
    obb_center_xy: Sequence[float],
    obb_quat_wxyz: Sequence[float],
    obb_half_extents_xy: Sequence[float],
    pad_radius: float,
) -> bool:
    """
    Returns True if planar point_xy is outside the bin's local bounding box
    (rotated via rot_mat.T) by more than pad_radius along X or Y.
    """
    w, x, y, z = [float(v) for v in obb_quat_wxyz[:4]]
    rot_mat = R.from_quat([x, y, z, w]).as_matrix()
    delta = np.array(
        [float(point_xy[0]) - float(obb_center_xy[0]), float(point_xy[1]) - float(obb_center_xy[1]), 0.0],
        dtype=np.float64,
    )
    local_pos = rot_mat.T @ delta

    hx = float(obb_half_extents_xy[0])
    hy = float(obb_half_extents_xy[1])
    pad = float(pad_radius)
    return bool(abs(local_pos[0]) > (hx + pad) or abs(local_pos[1]) > (hy + pad))


def _parse_pos_tuple(vals: Optional[Sequence[float]], flag_name: str) -> Optional[Tuple[float, float, float]]:
    """Converts 2D [x, y] or 3D [x, y, z] CLI floats into a 3D (x, y, z) tuple."""
    if vals is None:
        return None
    if len(vals) == 2:
        return (float(vals[0]), float(vals[1]), float(WORKSPACE_HEIGHT))
    if len(vals) == 3:
        return (float(vals[0]), float(vals[1]), float(vals[2]))
    raise ValueError(f"{flag_name} expects 2 (X Y) or 3 (X Y Z) floats, got {len(vals)}.")


def add_workspace_args(parser: argparse.ArgumentParser) -> None:
    """Registers shared full-workspace and OBB clearance CLI arguments."""
    parser.add_argument(
        "--full-workspace",
        action="store_true",
        default=False,
        help="Use full robot-reachable workspace for both brick & bin with uniform sampling and bin-frame OBB clearance",
    )
    parser.add_argument(
        "--brick-pos-min",
        type=float,
        nargs="+",
        default=None,
        help="Override brick sampling min bounds: X Y [Z] (meters)",
    )
    parser.add_argument(
        "--brick-pos-max",
        type=float,
        nargs="+",
        default=None,
        help="Override brick sampling max bounds: X Y [Z] (meters)",
    )
    parser.add_argument(
        "--bin-pos-min",
        type=float,
        nargs="+",
        default=None,
        help="Override bin sampling min bounds: X Y [Z] (meters)",
    )
    parser.add_argument(
        "--bin-pos-max",
        type=float,
        nargs="+",
        default=None,
        help="Override bin sampling max bounds: X Y [Z] (meters)",
    )
    parser.add_argument(
        "--brick-bin-margin",
        type=float,
        default=None,
        help="Minimum gripper clearance (meters) between brick envelope and bin OBB walls (default in --full-workspace: 0.03)",
    )
    parser.add_argument(
        "--max-reach-radius",
        type=float,
        default=None,
        help="Max planar reach radius (meters) from shoulder axis [0.0888, 0.0] (default in --full-workspace: 0.275)",
    )


def resolve_workspace_env_kwargs(args: argparse.Namespace) -> dict:
    """Extracts SO101LegoPickPlaceGymEnv workspace/clearance kwargs from parsed CLI args."""
    return {
        "full_workspace": bool(getattr(args, "full_workspace", False)),
        "brick_pos_min": _parse_pos_tuple(getattr(args, "brick_pos_min", None), "--brick-pos-min"),
        "brick_pos_max": _parse_pos_tuple(getattr(args, "brick_pos_max", None), "--brick-pos-max"),
        "bin_pos_min": _parse_pos_tuple(getattr(args, "bin_pos_min", None), "--bin-pos-min"),
        "bin_pos_max": _parse_pos_tuple(getattr(args, "bin_pos_max", None), "--bin-pos-max"),
        "brick_bin_margin": getattr(args, "brick_bin_margin", None),
        "max_reach_radius": getattr(args, "max_reach_radius", None),
    }


def build_workspace_cli_flags(args: argparse.Namespace) -> list[str]:
    """Serializes workspace/clearance CLI arguments for worker subprocesses."""
    flags: list[str] = []
    if getattr(args, "full_workspace", False):
        flags.append("--full-workspace")
    for flag, attr in (
        ("--brick-pos-min", "brick_pos_min"),
        ("--brick-pos-max", "brick_pos_max"),
        ("--bin-pos-min", "bin_pos_min"),
        ("--bin-pos-max", "bin_pos_max"),
    ):
        vals = getattr(args, attr, None)
        if vals is not None:
            flags.extend([flag, *[str(v) for v in vals]])
    if getattr(args, "brick_bin_margin", None) is not None:
        flags.extend(["--brick-bin-margin", str(args.brick_bin_margin)])
    if getattr(args, "max_reach_radius", None) is not None:
        flags.extend(["--max-reach-radius", str(args.max_reach_radius)])
    return flags
