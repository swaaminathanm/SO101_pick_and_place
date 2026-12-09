"""
Pure Python / NumPy geometry and CLI helpers for workspace reachability
and bin-frame OBB collision avoidance (safe to import before SimulationApp).
"""

import argparse
from typing import Optional, Sequence, Tuple
import numpy as np
from scipy.spatial.transform import Rotation as R

from envs.constants import (
    ROBOT_SHOULDER_XY,
    WORKSPACE_HEIGHT,
)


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
