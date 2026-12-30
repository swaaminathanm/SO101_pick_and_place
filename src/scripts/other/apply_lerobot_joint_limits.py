"""
Convert LeRobot STS3215 calibration JSON joint ranges to degrees/radians and
apply them to the SO-101 robot in memory (USD stage or Articulation) without
modifying `assets/so101_new_calib/so101_new_calib.usda` on disk.

Usage (preview converted limits):
    python3 scripts/other/apply_lerobot_joint_limits.py \
        --calib-json /home/swami/.cache/huggingface/lerobot/calibration/robots/so_follower/so101_follower.json
"""

from __future__ import annotations

import argparse
import json
import math
import re
from pathlib import Path
from typing import Any, Dict, Iterable, Optional, Tuple

REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_CALIB_JSON = Path(
    "/home/swami/.cache/huggingface/lerobot/calibration/robots/so_follower/so101_follower.json"
)
DEFAULT_PHYSICS_USDA = (
    REPO_ROOT / "assets" / "so101_new_calib" / "payloads" / "Physics" / "physics.usda"
)
MAX_RES = 4095.0


def ticks_to_deg(ticks: float, midpoint: float) -> float:
    """Converts STS3215 encoder ticks to degrees matching LeRobot MotorNormMode.DEGREES."""
    return (float(ticks) - midpoint) * 360.0 / MAX_RES


def load_lerobot_joint_limits_deg(
    calib_json_path: str | Path = DEFAULT_CALIB_JSON,
) -> Dict[str, Tuple[float, float]]:
    """
    Loads a LeRobot calibration JSON and returns {joint_name: (lower_deg, upper_deg)}
    using LeRobot's MotorNormMode.DEGREES centering: mid = (range_min + range_max) / 2.
    Handles `drive_mode == 1` sign inversion.
    """
    path = Path(calib_json_path).expanduser()
    if not path.exists():
        raise FileNotFoundError(f"LeRobot calibration JSON not found: {path}")

    with path.open("r", encoding="utf-8") as f:
        calib = json.load(f)

    limits_deg: Dict[str, Tuple[float, float]] = {}
    for joint_name, entry in calib.items():
        mid = (float(entry["range_min"]) + float(entry["range_max"])) / 2.0
        lo = ticks_to_deg(entry["range_min"], midpoint=mid)
        hi = ticks_to_deg(entry["range_max"], midpoint=mid)
        if int(entry.get("drive_mode", 0)) == 1:
            lo, hi = -hi, -lo
        if lo > hi:
            lo, hi = hi, lo
        limits_deg[joint_name] = (lo, hi)
    return limits_deg


def apply_joint_limits_to_stage(
    stage: Any,
    calib_json_path: str | Path = DEFAULT_CALIB_JSON,
    robot_prim_path: str = "/World/so101",
) -> Dict[str, Tuple[float, float]]:
    """
    Applies `physics:lowerLimit` and `physics:upperLimit` (degrees) to the live
    USD stage prims under `{robot_prim_path}/Physics/{joint_name}` in memory.
    Does not save or modify the source `.usda` file on disk.
    """
    limits_deg = load_lerobot_joint_limits_deg(calib_json_path)
    for joint_name, (lo_deg, hi_deg) in limits_deg.items():
        joint_prim = stage.GetPrimAtPath(f"{robot_prim_path}/Physics/{joint_name}")
        if not joint_prim.IsValid():
            continue
        lo_attr = joint_prim.GetAttribute("physics:lowerLimit")
        hi_attr = joint_prim.GetAttribute("physics:upperLimit")
        if lo_attr.IsValid():
            lo_attr.Set(float(lo_deg))
        if hi_attr.IsValid():
            hi_attr.Set(float(hi_deg))
    return limits_deg


def apply_joint_limits_to_articulation(
    articulation: Any,
    calib_json_path: str | Path = DEFAULT_CALIB_JSON,
) -> Dict[str, Tuple[float, float]]:
    """
    Applies joint limits (in radians) directly to an initialized Isaac Sim
    Articulation via `set_dof_limits`, matching DOFs by `dof_names`.
    """
    import numpy as np

    limits_deg = load_lerobot_joint_limits_deg(calib_json_path)
    dof_names = list(getattr(articulation, "dof_names", []) or [])
    if not dof_names:
        raise RuntimeError("Articulation has no dof_names; cannot map joint limits.")

    current_limits = articulation.get_dof_limits()
    limits_arr = (
        current_limits.numpy().copy()
        if hasattr(current_limits, "numpy")
        else np.asarray(current_limits, dtype=np.float32).copy()
    )
    # Handle both (num_dofs, 2) and (1, num_dofs, 2) shapes
    target_view = limits_arr[0] if limits_arr.ndim == 3 else limits_arr

    applied: Dict[str, Tuple[float, float]] = {}
    for idx, name in enumerate(dof_names):
        if name in limits_deg:
            lo_deg, hi_deg = limits_deg[name]
            target_view[idx, 0] = math.radians(lo_deg)
            target_view[idx, 1] = math.radians(hi_deg)
            applied[name] = (lo_deg, hi_deg)

    articulation.set_dof_limits(limits_arr)
    return applied


def apply_joint_limits_to_physics_usda(
    physics_usda_path: str | Path = DEFAULT_PHYSICS_USDA,
    calib_json_path: str | Path = DEFAULT_CALIB_JSON,
    joints: Optional[Iterable[str]] = None,
) -> Dict[str, Tuple[float, float]]:
    """
    Updates `physics:lowerLimit` and `physics:upperLimit` (degrees) in `physics.usda`
    for the specified joints (or all joints present in the calibration JSON).
    """
    usda_path = Path(physics_usda_path).expanduser()
    if not usda_path.exists():
        raise FileNotFoundError(f"Physics USDA not found: {usda_path}")

    limits_deg = load_lerobot_joint_limits_deg(calib_json_path)
    target_joints = set(joints) if joints is not None else set(limits_deg.keys())

    text = usda_path.read_text(encoding="utf-8")
    lines = text.splitlines(keepends=True)

    current_joint: Optional[str] = None
    updated_lower: set[str] = set()
    updated_upper: set[str] = set()
    joint_header_re = re.compile(r'^\s*def\s+PhysicsRevoluteJoint\s+"([^"]+)"')
    lower_re = re.compile(r'^(\s*float\s+physics:lowerLimit\s*=\s*)([-+0-9.eE]+)(.*)$')
    upper_re = re.compile(r'^(\s*float\s+physics:upperLimit\s*=\s*)([-+0-9.eE]+)(.*)$')

    out_lines = []
    for line in lines:
        m_joint = joint_header_re.match(line)
        if m_joint:
            current_joint = m_joint.group(1)
        elif current_joint in target_joints and current_joint in limits_deg:
            lo_deg, hi_deg = limits_deg[current_joint]
            m_lo = lower_re.match(line)
            if m_lo:
                line = f"{m_lo.group(1)}{lo_deg:.6f}{m_lo.group(3)}\n"
                updated_lower.add(current_joint)
            else:
                m_hi = upper_re.match(line)
                if m_hi:
                    line = f"{m_hi.group(1)}{hi_deg:.6f}{m_hi.group(3)}\n"
                    updated_upper.add(current_joint)
        out_lines.append(line)

    usda_path.write_text("".join(out_lines), encoding="utf-8")
    return {
        j: limits_deg[j]
        for j in limits_deg
        if j in updated_lower and j in updated_upper
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Preview and convert LeRobot joint limits for SO-101 sim."
    )
    parser.add_argument(
        "--calib-json",
        type=Path,
        default=DEFAULT_CALIB_JSON,
        help="Path to LeRobot calibration JSON file.",
    )
    parser.add_argument(
        "--apply-usd",
        action="store_true",
        help="Write converted limits (degrees) into assets/so101_new_calib/payloads/Physics/physics.usda.",
    )
    parser.add_argument(
        "--physics-usda",
        type=Path,
        default=DEFAULT_PHYSICS_USDA,
        help="Path to physics.usda file to update when --apply-usd is set.",
    )
    parser.add_argument(
        "--joints",
        nargs="+",
        default=None,
        help="Optional subset of joint names to update (e.g. --joints gripper). Default: all joints.",
    )
    args = parser.parse_args()

    limits_deg = load_lerobot_joint_limits_deg(args.calib_json)
    print(f"Loaded limits from: {args.calib_json}")
    print(f"{'Joint':<16} {'Lower (deg)':>12} {'Upper (deg)':>12} {'Lower (rad)':>12} {'Upper (rad)':>12}")
    print("-" * 68)
    for name, (lo_deg, hi_deg) in limits_deg.items():
        if args.joints is not None and name not in args.joints:
            continue
        print(
            f"{name:<16} {lo_deg:12.3f} {hi_deg:12.3f} "
            f"{math.radians(lo_deg):12.4f} {math.radians(hi_deg):12.4f}"
        )

    if args.apply_usd:
        applied = apply_joint_limits_to_physics_usda(
            physics_usda_path=args.physics_usda,
            calib_json_path=args.calib_json,
            joints=args.joints,
        )
        print(f"\nUpdated {len(applied)} joint(s) in {args.physics_usda}: {sorted(applied.keys())}")


if __name__ == "__main__":
    main()
