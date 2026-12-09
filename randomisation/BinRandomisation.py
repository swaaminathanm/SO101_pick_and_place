"""
Direct Math and Prim Domain Randomizer for Bin in SO-101 Pick and Place.
Samples tabletop yaw rotation (0-360 deg) and position in the +Y quadrant workspace
using pure NumPy/SciPy math, updating USD stage attributes, PhysX RigidPrim, and cuMotion
XformPrim obstacle tracking without Omniverse Replicator.
"""

from typing import Tuple, Any, Optional
import numpy as np
from scipy.spatial.transform import Rotation as R
from pxr import Usd, UsdGeom, Gf
import isaacsim.core.experimental.utils.stage as stage_utils
from envs.constants import (
    BIN_PRIM_PATH,
    WORKSPACE_HEIGHT,
    BIN_HALF_EXTENTS,
    BIN_HALF_LENGTH,
    BIN_HALF_WIDTH,
    BIN_HALF_HEIGHT,
    ROBOT_SHOULDER_XY,
)
from envs.env_utils import (
    is_point_clear_of_obb,
    is_point_within_reach,
)

# Continuous tabletop yaw rotation range around Z-axis (degrees)
DEFAULT_BIN_Z_ROT_RANGE: Tuple[float, float] = (0.0, 360.0)

DEFAULT_BIN_POS_MIN: Tuple[float, float, float] = (0.22, 0.13, WORKSPACE_HEIGHT)
DEFAULT_BIN_POS_MAX: Tuple[float, float, float] = (0.30, 0.18, WORKSPACE_HEIGHT)


class BinRandomisation:
    """
    Randomizes the Bin position within the +Y workspace quadrant and orientation
    around the Z-axis (tabletop yaw: 0-360 deg) using direct math.
    Synchronizes the authored USD transform into the PhysX simulation buffer
    and cuMotion obstacle tracking directly without Omniverse Replicator.
    """

    def __init__(
        self,
        bin_prim_path: str = BIN_PRIM_PATH,
        rigid_prim: Any = None,
        xform_prim: Any = None,
        pos_min: Tuple[float, float, float] = DEFAULT_BIN_POS_MIN,
        pos_max: Tuple[float, float, float] = DEFAULT_BIN_POS_MAX,
        z_rot_range: Tuple[float, float] = DEFAULT_BIN_Z_ROT_RANGE,
        table_z: float = WORKSPACE_HEIGHT + 0.001,
        half_extents: Optional[np.ndarray] = None,
        randomize_pos: bool = True,
        debug_draw: bool = False,
        stratify: bool = False,
        grid_cells_x: int = 3,
        grid_cells_y: int = 3,
        max_reach_radius: Optional[float] = None,
        reach_center_xy: Tuple[float, float] = ROBOT_SHOULDER_XY,
    ):
        self.bin_prim_path = bin_prim_path
        self.rigid_prim = rigid_prim
        self.xform_prim = xform_prim
        self.pos_min = pos_min
        self.pos_max = pos_max
        self.z_rot_range = z_rot_range
        self.table_z = float(table_z)
        self.half_extents = np.asarray(
            half_extents if half_extents is not None else BIN_HALF_EXTENTS,
            dtype=np.float32,
        )
        self.randomize_pos = randomize_pos
        self.debug_draw = debug_draw

        # Cell-based grid stratification for bin position
        self.stratify = stratify
        self.grid_cells_x = max(1, int(grid_cells_x))
        self.grid_cells_y = max(1, int(grid_cells_y))
        self.total_cells = self.grid_cells_x * self.grid_cells_y
        self._current_cell_idx = 0
        self.last_cell_idx: Optional[int] = None

        # Optional planar reach radius constraint around robot shoulder
        self.max_reach_radius = float(max_reach_radius) if max_reach_radius is not None else None
        self.reach_center_xy = (float(reach_center_xy[0]), float(reach_center_xy[1]))

        # Centroid planar bounds match pos bounds directly
        self._center_min = self.pos_min
        self._center_max = self.pos_max

        # Cached last state
        self.last_pos: Optional[np.ndarray] = None
        self.last_quat_wxyz: Optional[list] = None
        self.last_yaw_deg: Optional[float] = None

        stage = stage_utils.get_current_stage()
        if stage and stage.GetPrimAtPath(self.bin_prim_path).IsValid():
            if self.debug_draw:
                self.draw_grid()

    def get_cell_bounds(self, cell_idx: int) -> Tuple[float, float, float, float]:
        """
        Returns (cx_min, cx_max, cy_min, cy_max) for the given flat cell_idx in [0, total_cells - 1].
        Row i = cell_idx // grid_cells_y (along X: 0=Near, 1=Mid, 2=Far)
        Col j = cell_idx % grid_cells_y  (along +Y: 0=Inner, 1=Center, 2=Outer)
        """
        nx = self.grid_cells_x
        ny = self.grid_cells_y
        idx = int(cell_idx) % (nx * ny)

        i = idx // ny
        j = idx % ny

        dx = (self.pos_max[0] - self.pos_min[0]) / float(nx)
        dy = (self.pos_max[1] - self.pos_min[1]) / float(ny)

        cx_min = self.pos_min[0] + i * dx
        cx_max = cx_min + dx
        cy_min = self.pos_min[1] + j * dy
        cy_max = cy_min + dy

        return float(cx_min), float(cx_max), float(cy_min), float(cy_max)

    def get_cell_label(self, cell_idx: int) -> str:
        """Returns human-readable region label for bin cell_idx, e.g. 'Near-Inner (Cell 0)'."""
        nx = self.grid_cells_x
        ny = self.grid_cells_y
        idx = int(cell_idx) % (nx * ny)
        i = idx // ny
        j = idx % ny

        row_names = ["Near", "Mid", "Far"] if nx == 3 else [f"Row{r}" for r in range(nx)]
        col_names = ["Inner", "Center", "Outer"] if ny == 3 else [f"Col{c}" for c in range(ny)]

        r_name = row_names[i] if i < len(row_names) else f"Row{i}"
        c_name = col_names[j] if j < len(col_names) else f"Col{j}"
        return f"{r_name}-{c_name} (Cell {idx})"

    def _sample_valid_pose(
        self,
        cell_idx: Optional[int] = None,
        avoid_point: Optional[dict] = None,
        max_attempts: int = 200,
    ) -> Tuple[float, float, float, list, Optional[int]]:
        """
        Samples bin planar (X, Y) and yaw (degrees) within configured bounds,
        enforcing optional reach radius and clearance from a fixed brick point.
        """
        if self.randomize_pos and (self.stratify or cell_idx is not None):
            if cell_idx is None:
                target_cell = self._current_cell_idx
                self._current_cell_idx = (self._current_cell_idx + 1) % self.total_cells
            else:
                target_cell = int(cell_idx) % self.total_cells
            cx_min, cx_max, cy_min, cy_max = self.get_cell_bounds(target_cell)
        elif self.randomize_pos:
            target_cell = None
            cx_min, cx_max = float(self.pos_min[0]), float(self.pos_max[0])
            cy_min, cy_max = float(self.pos_min[1]), float(self.pos_max[1])
        else:
            target_cell = None
            cx_min = cx_max = float((self.pos_min[0] + self.pos_max[0]) / 2.0)
            cy_min = cy_max = float((self.pos_min[1] + self.pos_max[1]) / 2.0)

        for _ in range(max(1, int(max_attempts))):
            x = float(np.random.uniform(cx_min, cx_max)) if self.randomize_pos else cx_min
            y = float(np.random.uniform(cy_min, cy_max)) if self.randomize_pos else cy_min
            yaw_z = float(np.random.uniform(self.z_rot_range[0], self.z_rot_range[1]))
            quat_xyzw = R.from_euler("xyz", [0.0, 0.0, yaw_z], degrees=True).as_quat()
            quat_wxyz = [float(quat_xyzw[3]), float(quat_xyzw[0]), float(quat_xyzw[1]), float(quat_xyzw[2])]

            if not is_point_within_reach((x, y), self.reach_center_xy, self.max_reach_radius):
                continue
            if avoid_point is not None and not is_point_clear_of_obb(
                avoid_point["center_xy"],
                (x, y),
                quat_wxyz,
                self.half_extents[:2],
                float(avoid_point["pad_radius"]),
            ):
                continue
            return x, y, yaw_z, quat_wxyz, target_cell

        raise RuntimeError(
            f"[BinRandomisation] Could not sample collision-free reachable bin pose within "
            f"{max_attempts} attempts (bounds X=[{cx_min:.3f}, {cx_max:.3f}], Y=[{cy_min:.3f}, {cy_max:.3f}], "
            f"max_reach_radius={self.max_reach_radius}, avoid_point={avoid_point})."
        )

    def step(
        self,
        cell_idx: Optional[int] = None,
        avoid_point: Optional[dict] = None,
        max_attempts: int = 200,
    ) -> None:
        """
        Samples Bin position (uniform or stratified grid cell) and Z tabletop yaw
        orientation with math, and synchronizes directly to USD stage, PhysX simulation buffer,
        and cuMotion XformPrim.
        """
        stage = stage_utils.get_current_stage()
        if stage is None:
            return

        bin_prim = stage.GetPrimAtPath(self.bin_prim_path)
        if not (bin_prim and bin_prim.IsValid()):
            return

        # 1. Sample planar position (X, Y) and yaw Z respecting reach & brick clearance
        x, y, yaw_z, quat_wxyz, self.last_cell_idx = self._sample_valid_pose(
            cell_idx=cell_idx,
            avoid_point=avoid_point,
            max_attempts=max_attempts,
        )

        center_z = float(self.table_z)
        center_pos = np.array([x, y, center_z], dtype=np.float32)

        self.last_pos = center_pos
        self.last_quat_wxyz = quat_wxyz
        self.last_yaw_deg = yaw_z

        # 3. Lazy acquire RigidPrim and XformPrim handles if not yet bound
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

        # 4. Synchronize to PhysX simulation tensor buffer
        if self.rigid_prim is not None:
            self.rigid_prim.set_world_poses(
                positions=[center_pos.tolist()],
                orientations=[quat_wxyz],
            )
            self.rigid_prim.set_velocities(
                linear_velocities=[[0.0, 0.0, 0.0]],
                angular_velocities=[[0.0, 0.0, 0.0]],
            )

        # 5. Synchronize XformPrim so cuMotion's SceneQuery / WorldBinding tracks the obstacle
        if self.xform_prim is not None:
            self.xform_prim.set_world_poses(
                positions=[center_pos.tolist()],
                orientations=[quat_wxyz],
            )

        # 6. Update USD stage attributes so USD stage matches PhysX exactly
        translate_attr = bin_prim.GetAttribute("xformOp:translate")
        if translate_attr and translate_attr.IsValid():
            t_type = str(translate_attr.GetTypeName()).lower()
            vec = Gf.Vec3d(float(x), float(y), float(center_z)) if ("vec3d" in t_type or "double" in t_type) else Gf.Vec3f(float(x), float(y), float(center_z))
            translate_attr.Set(vec)

        orient_attr = bin_prim.GetAttribute("xformOp:orient")
        if orient_attr and orient_attr.IsValid():
            o_type = str(orient_attr.GetTypeName()).lower()
            if "quatd" in o_type or "double" in o_type:
                orient_attr.Set(Gf.Quatd(quat_wxyz[0], Gf.Vec3d(quat_wxyz[1], quat_wxyz[2], quat_wxyz[3])))
            else:
                orient_attr.Set(Gf.Quatf(quat_wxyz[0], Gf.Vec3f(quat_wxyz[1], quat_wxyz[2], quat_wxyz[3])))

        strat_cell_info = f", BinCell={self.get_cell_label(self.last_cell_idx)}" if self.last_cell_idx is not None else ""
        print(
            f"[BinRandomisation] Center=[{center_pos[0]:.4f}, {center_pos[1]:.4f}, {center_pos[2]:.4f}]{strat_cell_info}, "
            f"Yaw={yaw_z:.1f}°, Quaternion=[{quat_wxyz[0]:.4f}, {quat_wxyz[1]:.4f}, {quat_wxyz[2]:.4f}, {quat_wxyz[3]:.4f}]"
        )

        # 7. Redraw the bin debug box/grid after randomization. The brick randomizer
        # clears the shared debug-draw batch first, so this must run after it.
        if self.debug_draw:
            self.draw_grid(active_cell_idx=self.last_cell_idx)

    def draw_grid(
        self,
        active_cell_idx: Optional[int] = None,
        color: Tuple[float, float, float, float] = (0.0, 1.0, 0.0, 1.0),
        centroid_color: Tuple[float, float, float, float] = (0.2, 0.8, 0.8, 0.7),
        active_color: Tuple[float, float, float, float] = (1.0, 0.9, 0.0, 1.0),
        point_color: Tuple[float, float, float, float] = (1.0, 0.1, 0.1, 1.0),
        width: float = 3.0,
        z_offset: float = 0.001,
    ) -> None:
        """
        Visualizes the bin randomization outer footprint box, centroid sampling region,
        optional stratified grid cells, active cell highlight, and centroid crosshair.
        Note: Does not clear existing debug lines so it coexists with brick grid lines.
        """
        if not self.debug_draw:
            return

        try:
            from isaacsim.util.debug_draw import _debug_draw
            draw = _debug_draw.acquire_debug_draw_interface()
        except Exception as e:
            print(f"[BinRandomisation] Could not acquire debug draw interface: {e}")
            return

        x_min, y_min = float(self.pos_min[0]), float(self.pos_min[1])
        x_max, y_max = float(self.pos_max[0]), float(self.pos_max[1])
        z_draw = float(self.table_z + z_offset)
        # Draw centroid grid & crosshair just above the bin rim so the bin mesh never occludes them
        z_grid = float(self.table_z + 2.0 * float(self.half_extents[2]) + 0.003)

        hx = float(self.half_extents[0])
        hy = float(self.half_extents[1])
        ox_min, ox_max = x_min - hx, x_max + hx
        oy_min, oy_max = y_min - hy, y_max + hy

        starts = []
        ends = []
        colors = []
        widths = []

        # 1. Outer footprint bounding box [pos_min - half_extents, pos_max + half_extents] on table
        outer_corners = [
            (ox_min, oy_min, z_draw),
            (ox_max, oy_min, z_draw),
            (ox_max, oy_max, z_draw),
            (ox_min, oy_max, z_draw),
        ]
        for i in range(4):
            starts.append(outer_corners[i])
            ends.append(outer_corners[(i + 1) % 4])
            colors.append(color)
            widths.append(width)

        # 2. Centroid grid perimeter and internal partition lines when stratified
        if self.stratify:
            centroid_corners = [
                (x_min, y_min, z_grid),
                (x_max, y_min, z_grid),
                (x_max, y_max, z_grid),
                (x_min, y_max, z_grid),
            ]
            for i in range(4):
                starts.append(centroid_corners[i])
                ends.append(centroid_corners[(i + 1) % 4])
                colors.append(centroid_color)
                widths.append(2.0)

            dx = (x_max - x_min) / float(self.grid_cells_x)
            dy = (y_max - y_min) / float(self.grid_cells_y)

            for i in range(1, self.grid_cells_x):
                line_x = x_min + i * dx
                starts.append((line_x, y_min, z_grid))
                ends.append((line_x, y_max, z_grid))
                colors.append(centroid_color)
                widths.append(1.5)

            for j in range(1, self.grid_cells_y):
                line_y = y_min + j * dy
                starts.append((x_min, line_y, z_grid))
                ends.append((x_max, line_y, z_grid))
                colors.append(centroid_color)
                widths.append(1.5)

            # 3. Highlight active centroid cell in yellow
            if active_cell_idx is not None:
                cx_min, cx_max, cy_min, cy_max = self.get_cell_bounds(active_cell_idx)
                cell_corners = [
                    (cx_min, cy_min, z_grid + 0.0005),
                    (cx_max, cy_min, z_grid + 0.0005),
                    (cx_max, cy_max, z_grid + 0.0005),
                    (cx_min, cy_max, z_grid + 0.0005),
                ]
                for i in range(4):
                    starts.append(cell_corners[i])
                    ends.append(cell_corners[(i + 1) % 4])
                    colors.append(active_color)
                    widths.append(3.5)

        # 4. Bin centroid crosshair (+)
        if self.last_pos is not None:
            px = float(self.last_pos[0])
            py = float(self.last_pos[1])
            pz = z_grid + 0.001
            arm = 0.005
            starts.append((px - arm, py, pz))
            ends.append((px + arm, py, pz))
            colors.append(point_color)
            widths.append(2.5)

            starts.append((px, py - arm, pz))
            ends.append((px, py + arm, pz))
            colors.append(point_color)
            widths.append(2.5)

        draw.draw_lines(starts, ends, colors, widths)

    def draw_bounding_box(
        self,
        color: Tuple[float, float, float, float] = (0.0, 1.0, 0.0, 1.0),
        width: float = 3.0,
        z_offset: float = 0.001,
    ) -> None:
        """Compatibility wrapper for draw_grid()."""
        self.draw_grid(
            active_cell_idx=self.last_cell_idx,
            color=color,
            width=width,
            z_offset=z_offset,
        )

    def clear_bounding_box(self) -> None:
        """Clears debug draw lines from the viewport."""
        try:
            from isaacsim.util.debug_draw import _debug_draw
            draw = _debug_draw.acquire_debug_draw_interface()
            draw.clear_lines()
        except Exception as e:
            print(f"[BinRandomisation] Could not clear debug draw lines: {e}")


