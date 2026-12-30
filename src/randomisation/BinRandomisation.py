"""
Direct Math and Prim Domain Randomizer for Bin in SO-101 Pick and Place.
Applies small uniform XY position jitter around the real-table bin location
with fixed orientation (no rotation) and synchronizes USD stage, PhysX RigidPrim,
and cuMotion XformPrim obstacle tracking.
"""

from typing import Tuple, Any, Optional
import numpy as np
from scipy.spatial.transform import Rotation as R
from pxr import Gf
import isaacsim.core.experimental.utils.stage as stage_utils
from constants import (
    BIN_HALF_EXTENTS,
    BIN_PRIM_PATH,
    DEFAULT_BIN_POS_MAX,
    DEFAULT_BIN_POS_MIN,
    WORKSPACE_HEIGHT,
)

# Fixed bin orientation matching real table placement (long side along Y)
DEFAULT_BIN_YAW_DEG: float = 90.0


class BinRandomisation:
    """
    Randomizes the Bin XY position with small uniform jitter around the real
    tabletop bin location and a fixed Z yaw (no rotation).
    """

    def __init__(
        self,
        bin_prim_path: str = BIN_PRIM_PATH,
        rigid_prim: Any = None,
        xform_prim: Any = None,
        pos_min: Tuple[float, float, float] = DEFAULT_BIN_POS_MIN,
        pos_max: Tuple[float, float, float] = DEFAULT_BIN_POS_MAX,
        yaw_deg: float = DEFAULT_BIN_YAW_DEG,
        table_z: float = WORKSPACE_HEIGHT + 0.001,
        half_extents: Optional[np.ndarray] = None,
        randomize_pos: bool = True,
        debug_draw: bool = False,
        **_: Any,
    ):
        self.bin_prim_path = bin_prim_path
        self.rigid_prim = rigid_prim
        self.xform_prim = xform_prim
        self.pos_min = pos_min
        self.pos_max = pos_max
        self.yaw_deg = float(yaw_deg)
        self.table_z = float(table_z)
        self.half_extents = np.asarray(
            half_extents if half_extents is not None else BIN_HALF_EXTENTS,
            dtype=np.float32,
        )
        self.randomize_pos = randomize_pos
        self.debug_draw = debug_draw
        self.last_cell_idx: Optional[int] = None

        self.last_pos: Optional[np.ndarray] = None
        self.last_quat_wxyz: Optional[list] = None
        self.last_yaw_deg: Optional[float] = None

    def get_cell_label(self, cell_idx: Optional[int]) -> str:
        return "FixedBinJitter"

    def draw_grid(self, active_cell_idx: Optional[int] = None) -> None:
        """Draws the bin sampling bounds and current bin footprint."""
        self.draw_bounding_box()

    def draw_bounding_box(
        self,
        box_color: Tuple[float, float, float, float] = (0.0, 0.9, 1.0, 1.0),
        bin_color: Tuple[float, float, float, float] = (0.0, 1.0, 0.0, 1.0),
        z_offset: float = 0.004,
    ) -> None:
        """Draws the bin sampling bounds and current bin footprint in the viewport."""
        try:
            from isaacsim.util.debug_draw import _debug_draw
            draw = _debug_draw.acquire_debug_draw_interface()
        except Exception as e:
            print(f"[BinRandomisation] Could not acquire debug draw interface: {e}")
            return

        z_draw = float(self.table_z) + float(z_offset)
        starts, ends, colors, widths = [], [], [], []

        # 1. Bin center sampling bounds (pos_min..pos_max)
        x_min, y_min = float(self.pos_min[0]), float(self.pos_min[1])
        x_max, y_max = float(self.pos_max[0]), float(self.pos_max[1])
        bounds_corners = [
            (x_min, y_min, z_draw),
            (x_max, y_min, z_draw),
            (x_max, y_max, z_draw),
            (x_min, y_max, z_draw),
        ]
        for i in range(4):
            starts.append(bounds_corners[i])
            ends.append(bounds_corners[(i + 1) % 4])
            colors.append(box_color)
            widths.append(3.0)

        # 2. Current bin footprint OBB + center crosshair
        if self.last_pos is not None:
            cx, cy = float(self.last_pos[0]), float(self.last_pos[1])
            hx, hy = float(self.half_extents[0]), float(self.half_extents[1])
            rad = np.deg2rad(self.yaw_deg)
            c, s = float(np.cos(rad)), float(np.sin(rad))
            local_corners = [(-hx, -hy), (hx, -hy), (hx, hy), (-hx, hy)]
            obb_corners = [
                (cx + c * lx - s * ly, cy + s * lx + c * ly, z_draw + 0.0005)
                for lx, ly in local_corners
            ]
            for i in range(4):
                starts.append(obb_corners[i])
                ends.append(obb_corners[(i + 1) % 4])
                colors.append(bin_color)
                widths.append(3.0)

            arm = 0.008
            starts.extend([(cx - arm, cy, z_draw + 0.001), (cx, cy - arm, z_draw + 0.001)])
            ends.extend([(cx + arm, cy, z_draw + 0.001), (cx, cy + arm, z_draw + 0.001)])
            colors.extend([bin_color, bin_color])
            widths.extend([2.5, 2.5])

        draw.draw_lines(starts, ends, colors, widths)

    def clear_bounding_box(self) -> None:
        """Clears debug draw lines from the viewport."""
        try:
            from isaacsim.util.debug_draw import _debug_draw
            _debug_draw.acquire_debug_draw_interface().clear_lines()
        except Exception as e:
            print(f"[BinRandomisation] Could not clear debug draw lines: {e}")

    def step(
        self,
        cell_idx: Optional[int] = None,
        avoid_point: Optional[dict] = None,
        max_attempts: int = 200,
    ) -> None:
        """Applies small uniform XY jitter around the real bin pose with fixed yaw."""
        stage = stage_utils.get_current_stage()
        if stage is None:
            return

        bin_prim = stage.GetPrimAtPath(self.bin_prim_path)
        if not (bin_prim and bin_prim.IsValid()):
            return

        if self.randomize_pos:
            x = float(np.random.uniform(self.pos_min[0], self.pos_max[0]))
            y = float(np.random.uniform(self.pos_min[1], self.pos_max[1]))
        else:
            x = float((self.pos_min[0] + self.pos_max[0]) / 2.0)
            y = float((self.pos_min[1] + self.pos_max[1]) / 2.0)

        yaw_z = self.yaw_deg
        quat_xyzw = R.from_euler("xyz", [0.0, 0.0, yaw_z], degrees=True).as_quat()
        quat_wxyz = [float(quat_xyzw[3]), float(quat_xyzw[0]), float(quat_xyzw[1]), float(quat_xyzw[2])]

        center_z = float(self.table_z)
        center_pos = np.array([x, y, center_z], dtype=np.float32)

        self.last_pos = center_pos
        self.last_quat_wxyz = quat_wxyz
        self.last_yaw_deg = yaw_z

        if self.rigid_prim is None:
            try:
                from isaacsim.core.experimental.prims import RigidPrim
                self.rigid_prim = RigidPrim(self.bin_prim_path)
            except Exception:
                raise RuntimeError(f"[BinRandomisation] Could not acquire RigidPrim for {self.bin_prim_path}")

        if self.xform_prim is None:
            try:
                from isaacsim.core.experimental.prims import XformPrim
                self.xform_prim = XformPrim(self.bin_prim_path)
            except Exception:
                raise RuntimeError(f"[BinRandomisation] Could not acquire XformPrim for {self.bin_prim_path}")

        if self.rigid_prim is not None:
            self.rigid_prim.set_world_poses(
                positions=[center_pos.tolist()],
                orientations=[quat_wxyz],
            )
            self.rigid_prim.set_velocities(
                linear_velocities=[[0.0, 0.0, 0.0]],
                angular_velocities=[[0.0, 0.0, 0.0]],
            )

        if self.xform_prim is not None:
            self.xform_prim.set_world_poses(
                positions=[center_pos.tolist()],
                orientations=[quat_wxyz],
            )

        translate_attr = bin_prim.GetAttribute("xformOp:translate")
        if translate_attr and translate_attr.IsValid():
            t_type = str(translate_attr.GetTypeName()).lower()
            vec = (
                Gf.Vec3d(float(x), float(y), float(center_z))
                if ("vec3d" in t_type or "double" in t_type)
                else Gf.Vec3f(float(x), float(y), float(center_z))
            )
            translate_attr.Set(vec)

        orient_attr = bin_prim.GetAttribute("xformOp:orient")
        if orient_attr and orient_attr.IsValid():
            o_type = str(orient_attr.GetTypeName()).lower()
            if "quatd" in o_type or "double" in o_type:
                orient_attr.Set(Gf.Quatd(quat_wxyz[0], Gf.Vec3d(quat_wxyz[1], quat_wxyz[2], quat_wxyz[3])))
            else:
                orient_attr.Set(Gf.Quatf(quat_wxyz[0], Gf.Vec3f(quat_wxyz[1], quat_wxyz[2], quat_wxyz[3])))

        print(
            f"[BinRandomisation] Center=[{center_pos[0]:.4f}, {center_pos[1]:.4f}, {center_pos[2]:.4f}], "
            f"Yaw={yaw_z:.1f}°, Quaternion=[{quat_wxyz[0]:.4f}, {quat_wxyz[1]:.4f}, {quat_wxyz[2]:.4f}, {quat_wxyz[3]:.4f}]"
        )
        if self.debug_draw:
            self.draw_bounding_box()
