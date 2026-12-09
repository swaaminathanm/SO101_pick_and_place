"""
Direct Math and Prim Domain Randomizer for SO-101 Pick and Place Lego Brick.
Samples poses and resting face orientations directly using NumPy/SciPy math,
computes dynamic table-flush elevations, and updates USD stage attributes and
PhysX simulation tensor buffers without Omniverse Replicator.
"""

from typing import Tuple, Any, List, Optional
import numpy as np
from scipy.spatial.transform import Rotation as R
from pxr import Usd, UsdGeom, Gf
import isaacsim.core.experimental.utils.stage as stage_utils
from envs.constants import (
    RED_BRICK_PRIM_PATH,
    WORKSPACE_HEIGHT,
    LEGO_BRICK_HALF_EXTENTS,
    LEGO_BRICK_HALF_HEIGHT,
    ROBOT_SHOULDER_XY,
)
from envs.env_utils import (
    is_point_clear_of_obb,
    is_point_within_reach,
)

# Discrete pitch (Y) rotation choices corresponding to stable resting faces (degrees):
# 0° (flat up, studs +Z), 90° (right side, studs +X), 180° (flat upside down, studs -Z), 270° (left side, studs -X)
DEFAULT_Y_ROT_CHOICES: List[float] = [0.0, 90.0, 180.0, 270.0]
DEFAULT_X_ROT_CHOICES: List[float] = [0.0, 90.0, 180.0, 270.0]
DEFAULT_Z_ROT_RANGE: Tuple[float, float] = (0.0, 360.0)

# Standard Lego brick RGB colors for discrete albedo sampling
DEFAULT_LEGO_COLORS: List[Tuple[float, float, float]] = [
    (0.85, 0.10, 0.10),  # Red
    (0.10, 0.35, 0.85),  # Blue
    (0.10, 0.75, 0.20),  # Green
    (0.95, 0.85, 0.10),  # Yellow
    (0.95, 0.50, 0.10),  # Orange
    (0.60, 0.15, 0.70),  # Purple
    (0.10, 0.80, 0.80),  # Cyan
    (0.90, 0.90, 0.90),  # White
]


class LegoBrickRandomisation:
    """
    Randomizes the Lego brick position, orientation (resting face pitch and tabletop yaw),
    and material albedo (diffuse color) using direct math and updates the USD prim
    and PhysX simulation buffer without Omniverse Replicator.
    """

    def __init__(
        self,
        brick_prim_path: str = RED_BRICK_PRIM_PATH,
        rigid_prim: Any = None,
        pos_min: Tuple[float, float, float] = (0.19, -0.14, WORKSPACE_HEIGHT),
        pos_max: Tuple[float, float, float] = (0.29, -0.00, WORKSPACE_HEIGHT),
        y_rot_choices: Optional[List[float]] = None,
        x_rot_choices: Optional[List[float]] = None,
        z_rot_range: Tuple[float, float] = DEFAULT_Z_ROT_RANGE,
        table_z: float = WORKSPACE_HEIGHT + 0.003,
        half_extents: Optional[np.ndarray] = None,
        rot_min: Optional[Tuple[float, float, float]] = None,
        rot_max: Optional[Tuple[float, float, float]] = None,
        randomize_pos: bool = True,
        randomize_color: bool = True,
        color_choices: Optional[List[Tuple[float, float, float]]] = DEFAULT_LEGO_COLORS,
        color_min: Tuple[float, float, float] = (0.0, 0.0, 0.0),
        color_max: Tuple[float, float, float] = (1.0, 1.0, 1.0),
        shader_prim_path: Optional[str] = None,
        debug_draw: bool = False,
        stratify: bool = False,
        grid_cells_x: int = 3,
        grid_cells_y: int = 3,
        stratify_yaw: bool = False,
        num_yaw_bins: int = 8,
        stratify_rot: bool = False,
        stratify_yrot: bool = False,
        max_reach_radius: Optional[float] = None,
        reach_center_xy: Tuple[float, float] = ROBOT_SHOULDER_XY,
    ):
        self.brick_prim_path = brick_prim_path
        self.rigid_prim = rigid_prim
        self.pos_min = pos_min
        self.pos_max = pos_max
        self.table_z = float(table_z)
        self.half_extents = np.asarray(
            half_extents if half_extents is not None else LEGO_BRICK_HALF_EXTENTS,
            dtype=np.float32,
        )

        # Discrete pitch Y choices [0, 90, 180, 270 deg] and continuous yaw Z range [0-360 deg]
        self.y_rot_choices = list(y_rot_choices) if y_rot_choices is not None else list(DEFAULT_Y_ROT_CHOICES)
        self.x_rot_choices = list(x_rot_choices) if x_rot_choices is not None else list(DEFAULT_X_ROT_CHOICES)
        self.z_rot_range = z_rot_range
        self.rot_min = rot_min
        self.rot_max = rot_max
        self.randomize_pos = randomize_pos

        self.randomize_color = randomize_color
        self.color_choices = color_choices
        self.color_min = color_min
        self.color_max = color_max
        self.shader_prim_path = shader_prim_path
        self.debug_draw = debug_draw

        # Cell-based grid stratification for position
        self.stratify = stratify
        self.grid_cells_x = max(1, int(grid_cells_x))
        self.grid_cells_y = max(1, int(grid_cells_y))
        self.total_cells = self.grid_cells_x * self.grid_cells_y
        self._current_cell_idx = 0
        self.last_cell_idx: Optional[int] = None

        # Octant-based stratification for tabletop yaw rotation
        self.stratify_yaw = stratify_yaw
        self.num_yaw_bins = max(1, int(num_yaw_bins))
        self._current_yaw_bin = 0
        self.last_yaw_bin: Optional[int] = None
        self.last_yaw_deg: Optional[float] = None

        # Discrete rotation bin stratification (e.g. X-axis resting faces 0°, 90°, 180°, 270°)
        self.stratify_rot = stratify_rot
        self._current_rot_bin = 0
        self.last_rot_bin: Optional[int] = None
        self.last_rot_deg: Optional[float] = None

        # Discrete Y-axis (pitch) rotation bin stratification (e.g. resting faces 0°, 90°, 180°, 270°)
        self.stratify_yrot = stratify_yrot
        self._current_yrot_bin = 0
        self.last_yrot_bin: Optional[int] = None

        # Optional planar reach radius constraint around robot shoulder
        self.max_reach_radius = float(max_reach_radius) if max_reach_radius is not None else None
        self.reach_center_xy = (float(reach_center_xy[0]), float(reach_center_xy[1]))

        # Centroid planar bounds match pos bounds directly:
        self._center_min = self.pos_min
        self._center_max = self.pos_max

        # Cached state of last randomized parameters
        self.last_center_pos: Optional[np.ndarray] = None
        self.last_quat_wxyz: Optional[List[float]] = None
        self.last_color: Optional[Tuple[float, float, float]] = None

        stage = stage_utils.get_current_stage()
        if stage and stage.GetPrimAtPath(self.brick_prim_path).IsValid():
            self._resolve_shader_path()
            if self.debug_draw:
                self.draw_grid()

    def get_cell_bounds(self, cell_idx: int) -> Tuple[float, float, float, float]:
        """
        Returns (cx_min, cx_max, cy_min, cy_max) for the given flat cell_idx in [0, total_cells - 1].
        Row i = cell_idx // grid_cells_y (along X: 0=Near, 1=Mid, 2=Far)
        Col j = cell_idx % grid_cells_y  (along Y: 0=Left, 1=Center, 2=Right)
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
        """Returns human-readable region label for cell_idx, e.g. 'Near-Left (Cell 0)'."""
        nx = self.grid_cells_x
        ny = self.grid_cells_y
        idx = int(cell_idx) % (nx * ny)
        i = idx // ny
        j = idx % ny

        row_names = ["Near", "Mid", "Far"] if nx == 3 else [f"Row{i}"]
        col_names = ["Left", "Center", "Right"] if ny == 3 else [f"Col{j}"]

        r_name = row_names[i] if i < len(row_names) else f"Row{i}"
        c_name = col_names[j] if j < len(col_names) else f"Col{j}"
        return f"{r_name}-{c_name} (Cell {idx})"

    def get_yaw_bin_bounds(self, yaw_bin: int) -> Tuple[float, float]:
        """Returns (yaw_min, yaw_max) in degrees for the given yaw_bin."""
        k = int(yaw_bin) % self.num_yaw_bins
        bin_width = 360.0 / float(self.num_yaw_bins)
        return float(k * bin_width), float((k + 1) * bin_width)

    def get_yaw_bin_label(self, yaw_bin: int) -> str:
        """Returns human-readable semantic label for yaw_bin (e.g. 'Octant 1 (45°-90° | Diagonal-NE)')."""
        k = int(yaw_bin) % self.num_yaw_bins
        y_min, y_max = self.get_yaw_bin_bounds(k)
        octant_names = [
            "East-Aligned",
            "Diagonal-NE",
            "North-Perp",
            "Diagonal-NW",
            "West-Aligned",
            "Diagonal-SW",
            "South-Perp",
            "Diagonal-SE",
        ]
        semantic = octant_names[k] if (self.num_yaw_bins == 8 and k < len(octant_names)) else f"Bin{k}"
        return f"Octant {k} ({y_min:.0f}°- {y_max:.0f}° | {semantic})"

    def get_rot_bin_label(self, rot_bin: int) -> str:
        """Returns human-readable semantic label for discrete rotation bin."""
        if not self.x_rot_choices:
            return f"RotBin {rot_bin}"
        k = int(rot_bin) % len(self.x_rot_choices)
        angle = self.x_rot_choices[k]
        face_names = {
            0.0: "Studs-Up (0° Flat)",
            90.0: "Right-Side (90° Tilt)",
            180.0: "Inverted (180° Flip)",
            270.0: "Left-Side (270° Tilt)",
        }
        face = face_names.get(float(angle), f"X-Rot {angle:.0f}°")
        return f"Bin {k} ({angle:.0f}° | {face})"

    def get_yrot_bin_label(self, yrot_bin: int) -> str:
        """Returns human-readable semantic label for discrete Y-axis rotation bin."""
        if not self.y_rot_choices:
            return f"YRotBin {yrot_bin}"
        k = int(yrot_bin) % len(self.y_rot_choices)
        angle = self.y_rot_choices[k]
        face_names = {
            0.0: "Studs-Up (0° Flat)",
            90.0: "Studs +X (90° Pitch)",
            180.0: "Inverted (180° Flip)",
            270.0: "Studs -X (270° Pitch)",
        }
        face = face_names.get(float(angle), f"Y-Rot {angle:.0f}°")
        return f"Bin {k} ({angle:.0f}° | {face})"

    def _resolve_shader_path(self) -> None:
        """Finds the OmniPBR Shader prim containing inputs:diffuse_color_constant."""
        if self.shader_prim_path is not None:
            return

        stage = stage_utils.get_current_stage()
        if stage is None:
            return

        root_prim = stage.GetPrimAtPath(self.brick_prim_path)
        if root_prim.IsValid():
            for prim in Usd.PrimRange(root_prim):
                if prim.GetTypeName() == "Shader" and prim.HasAttribute("inputs:diffuse_color_constant"):
                    self.shader_prim_path = str(prim.GetPath())
                    break

    def _get_shader_prim(self, stage: Usd.Stage) -> Optional[Usd.Prim]:
        """Returns the Shader prim responsible for the brick's diffuse albedo color."""
        if self.shader_prim_path:
            prim = stage.GetPrimAtPath(self.shader_prim_path)
            if prim and prim.IsValid():
                return prim

        root_prim = stage.GetPrimAtPath(self.brick_prim_path)
        if root_prim and root_prim.IsValid():
            for prim in Usd.PrimRange(root_prim):
                if prim.GetTypeName() == "Shader" and prim.HasAttribute("inputs:diffuse_color_constant"):
                    self.shader_prim_path = str(prim.GetPath())
                    return prim
        return None

    def set_brick_color(self, rgb: Tuple[float, float, float]) -> None:
        """Directly sets the brick's diffuse albedo color in USD."""
        stage = stage_utils.get_current_stage()
        if stage is None:
            return
        shader_prim = self._get_shader_prim(stage)
        if shader_prim and shader_prim.IsValid():
            attr = shader_prim.GetAttribute("inputs:diffuse_color_constant")
            if attr and attr.IsValid():
                attr.Set(Gf.Vec3f(*rgb))
                self.last_color = rgb
                print(f"[LegoBrickRandomisation] Set Brick Color (Albedo): RGB=[{rgb[0]:.4f}, {rgb[1]:.4f}, {rgb[2]:.4f}]")

    def get_brick_color(self) -> Optional[Tuple[float, float, float]]:
        """Returns the current diffuse albedo color RGB tuple from USD."""
        stage = stage_utils.get_current_stage()
        if stage is None:
            return self.last_color
        shader_prim = self._get_shader_prim(stage)
        if shader_prim and shader_prim.IsValid():
            attr = shader_prim.GetAttribute("inputs:diffuse_color_constant")
            if attr and attr.IsValid():
                c = attr.Get()
                if c is not None:
                    return (float(c[0]), float(c[1]), float(c[2]))
        return self.last_color

    def _sample_valid_xy(
        self,
        cell_idx: Optional[int] = None,
        avoid_obb: Optional[dict] = None,
        max_attempts: int = 200,
    ) -> Tuple[float, float, Optional[int]]:
        """
        Samples planar (X, Y) within configured bounds (or active stratified cell),
        enforcing optional reach radius and bin-frame OBB clearance.
        """
        if not self.randomize_pos:
            return (
                float((self.pos_min[0] + self.pos_max[0]) / 2.0),
                float((self.pos_min[1] + self.pos_max[1]) / 2.0),
                None,
            )

        if self.stratify:
            if cell_idx is None:
                target_cell = self._current_cell_idx
                self._current_cell_idx = (self._current_cell_idx + 1) % self.total_cells
            else:
                target_cell = int(cell_idx) % self.total_cells
            cx_min, cx_max, cy_min, cy_max = self.get_cell_bounds(target_cell)
        else:
            target_cell = None
            cx_min, cx_max = float(self.pos_min[0]), float(self.pos_max[0])
            cy_min, cy_max = float(self.pos_min[1]), float(self.pos_max[1])

        brick_radius = float(np.hypot(self.half_extents[0], self.half_extents[1]))
        pad_radius = (
            brick_radius + float(avoid_obb.get("margin", 0.0))
            if avoid_obb is not None
            else 0.0
        )

        for _ in range(max(1, int(max_attempts))):
            x = float(np.random.uniform(cx_min, cx_max))
            y = float(np.random.uniform(cy_min, cy_max))
            if not is_point_within_reach((x, y), self.reach_center_xy, self.max_reach_radius):
                continue
            if avoid_obb is not None and not is_point_clear_of_obb(
                (x, y),
                avoid_obb["center_xy"],
                avoid_obb["quat_wxyz"],
                avoid_obb["half_extents_xy"],
                pad_radius,
            ):
                continue
            return x, y, target_cell

        raise RuntimeError(
            f"[LegoBrickRandomisation] Could not sample collision-free reachable brick pose within "
            f"{max_attempts} attempts (bounds X=[{cx_min:.3f}, {cx_max:.3f}], Y=[{cy_min:.3f}, {cy_max:.3f}], "
            f"max_reach_radius={self.max_reach_radius}, avoid_obb={avoid_obb})."
        )

    def step(
        self,
        cell_idx: Optional[int] = None,
        yaw_bin: Optional[int] = None,
        rot_bin: Optional[int] = None,
        yrot_bin: Optional[int] = None,
        avoid_obb: Optional[dict] = None,
        max_attempts: int = 200,
    ) -> None:
        """
        Performs domain randomization using direct math and prim updates:
        1. Samples planar position (X, Y) within [pos_min, pos_max] or stratified cell,
           respecting optional reach radius and bin OBB clearance.
        2. Samples roll X, pitch Y (resting faces: 0, 90, 180, 270 deg) and yaw (0-360 deg or
           stratified octants); roll X and pitch Y can be sampled per discrete rotation bin.
        3. Computes dynamic resting elevation (Z = table_z + half_h) flush on table.
        4. Updates PhysX simulation buffer directly and resets velocities to zero.
        5. Updates USD stage transform attributes (xformOp:translate, xformOp:orient).
        6. Samples and applies discrete or continuous albedo color directly to shader prim.
        7. Redraws debug visualization lines in viewport when debug_draw is active.
        """
        stage = stage_utils.get_current_stage()
        if stage is None:
            return

        brick_prim = stage.GetPrimAtPath(self.brick_prim_path)
        if not (brick_prim and brick_prim.IsValid()):
            return

        self._resolve_shader_path()

        # 1. Sample planar position (X, Y)
        x, y, self.last_cell_idx = self._sample_valid_xy(
            cell_idx=cell_idx,
            avoid_obb=avoid_obb,
            max_attempts=max_attempts,
        )

        # 2. Sample orientation using pitch Y resting faces, roll X, and tabletop yaw Z
        if self.stratify_rot or rot_bin is not None:
            if rot_bin is None:
                target_rot = self._current_rot_bin
                self._current_rot_bin = (self._current_rot_bin + 1) % len(self.x_rot_choices)
            else:
                target_rot = int(rot_bin) % len(self.x_rot_choices)
            self.last_rot_bin = target_rot
            roll_x = float(self.x_rot_choices[target_rot])
        else:
            self.last_rot_bin = None
            roll_x = float(np.random.choice(self.x_rot_choices))

        self.last_rot_deg = roll_x

        # 2b. Sample pitch Y using stratified discrete bins (Y-axis resting faces)
        if self.stratify_yrot or yrot_bin is not None:
            if yrot_bin is None:
                target_yrot = self._current_yrot_bin
                self._current_yrot_bin = (self._current_yrot_bin + 1) % len(self.y_rot_choices)
            else:
                target_yrot = int(yrot_bin) % len(self.y_rot_choices)
            self.last_yrot_bin = target_yrot
            pitch_y = float(self.y_rot_choices[target_yrot])
        else:
            self.last_yrot_bin = None
            pitch_y = float(np.random.choice(self.y_rot_choices))

        if self.stratify_yaw:
            if yaw_bin is None:
                target_yaw_bin = self._current_yaw_bin
                self._current_yaw_bin = (self._current_yaw_bin + 1) % self.num_yaw_bins
            else:
                target_yaw_bin = int(yaw_bin) % self.num_yaw_bins

            self.last_yaw_bin = target_yaw_bin
            yaw_min, yaw_max = self.get_yaw_bin_bounds(target_yaw_bin)
            yaw_z = float(np.random.uniform(yaw_min, yaw_max))
        else:
            self.last_yaw_bin = None
            yaw_z = float(np.random.uniform(self.z_rot_range[0], self.z_rot_range[1]))

        self.last_yaw_deg = yaw_z

        # Euler angles in degrees (roll X, pitch Y, yaw Z)
        rot = R.from_euler("xyz", [roll_x, pitch_y, yaw_z], degrees=True)
        quat_xyzw = rot.as_quat()  # [qx, qy, qz, qw]
        quat_wxyz = [float(quat_xyzw[3]), float(quat_xyzw[0]), float(quat_xyzw[1]), float(quat_xyzw[2])]

        # 3. Dynamic half-height keeps bottom face resting flush on table for ANY orientation
        rot_mat = rot.as_matrix()
        half_h = float(np.abs(rot_mat[2, :]) @ self.half_extents)
        center_z = float(self.table_z + half_h)
        center_pos = np.array([x, y, center_z], dtype=np.float32)

        self.last_center_pos = center_pos
        self.last_quat_wxyz = quat_wxyz

        # 4. Synchronize to PhysX simulation tensor buffer
        if self.rigid_prim is None:
            try:
                from isaacsim.core.experimental.prims import RigidPrim
                self.rigid_prim = RigidPrim(self.brick_prim_path)
            except Exception:
                pass

        if self.rigid_prim is not None:
            self.rigid_prim.set_world_poses(
                positions=[center_pos.tolist()],
                orientations=[quat_wxyz],
            )
            self.rigid_prim.set_velocities(
                linear_velocities=[[0.0, 0.0, 0.0]],
                angular_velocities=[[0.0, 0.0, 0.0]],
            )

        # 5. Synchronize USD stage transform attributes
        translate_attr = brick_prim.GetAttribute("xformOp:translate")
        if translate_attr and translate_attr.IsValid():
            t_type = str(translate_attr.GetTypeName())
            vec = Gf.Vec3d(float(x), float(y), float(center_z)) if ("Vec3d" in t_type or "double" in t_type) else Gf.Vec3f(float(x), float(y), float(center_z))
            translate_attr.Set(vec)

        orient_attr = brick_prim.GetAttribute("xformOp:orient")
        if orient_attr and orient_attr.IsValid():
            o_type = str(orient_attr.GetTypeName())
            if "Quatd" in o_type:
                orient_attr.Set(Gf.Quatd(quat_wxyz[0], Gf.Vec3d(quat_wxyz[1], quat_wxyz[2], quat_wxyz[3])))
            else:
                orient_attr.Set(Gf.Quatf(quat_wxyz[0], Gf.Vec3f(quat_wxyz[1], quat_wxyz[2], quat_wxyz[3])))

        # 6. Randomize material diffuse albedo directly
        if self.randomize_color:
            if self.color_choices is not None and len(self.color_choices) > 0:
                color_idx = int(np.random.choice(len(self.color_choices)))
                chosen_color = self.color_choices[color_idx]
            else:
                chosen_color = (
                    float(np.random.uniform(self.color_min[0], self.color_max[0])),
                    float(np.random.uniform(self.color_min[1], self.color_max[1])),
                    float(np.random.uniform(self.color_min[2], self.color_max[2])),
                )
            self.set_brick_color(chosen_color)

        strat_pos_info = f", PosCell={self.get_cell_label(self.last_cell_idx)}" if self.last_cell_idx is not None else ""
        strat_yaw_info = f", YawOctant={self.get_yaw_bin_label(self.last_yaw_bin)}" if self.last_yaw_bin is not None else ""
        strat_yrot_info = f", YRotBin={self.get_yrot_bin_label(self.last_yrot_bin)}" if self.last_yrot_bin is not None else ""
        print(
            f"[LegoBrickRandomisation] Center=[{center_pos[0]:.4f}, {center_pos[1]:.4f}, {center_pos[2]:.4f}]{strat_pos_info}{strat_yaw_info}{strat_yrot_info}, "
            f"Half-H={half_h*1000:.1f}mm, Yaw={yaw_z:.1f}°, Pitch={pitch_y:.1f}°, "
            f"Quaternion=[{quat_wxyz[0]:.4f}, {quat_wxyz[1]:.4f}, {quat_wxyz[2]:.4f}, {quat_wxyz[3]:.4f}]"
        )

        # 7. Redraw real-time debug visualization in viewport
        if self.debug_draw:
            self.draw_grid(active_cell_idx=self.last_cell_idx)

    def draw_grid(
        self,
        active_cell_idx: Optional[int] = None,
        outer_color: Tuple[float, float, float, float] = (0.0, 1.0, 0.0, 1.0),      # Bright Green
        divider_color: Tuple[float, float, float, float] = (0.2, 0.8, 0.8, 0.7),    # Dim Cyan
        active_color: Tuple[float, float, float, float] = (1.0, 0.9, 0.0, 1.0),     # Bright Yellow
        point_color: Tuple[float, float, float, float] = (1.0, 0.1, 0.1, 1.0),      # Red
        z_offset: float = 0.003,
    ) -> None:
        """
        Visualizes the entire workspace envelope, internal grid dividers, active target cell,
        and centroid crosshair in the Isaac Sim viewport via the debug draw interface.
        """
        if not self.debug_draw:
            return

        try:
            from isaacsim.util.debug_draw import _debug_draw
            draw = _debug_draw.acquire_debug_draw_interface()
            draw.clear_lines()
        except Exception as e:
            print(f"[LegoBrickRandomisation] Could not acquire debug draw interface: {e}")
            return

        x_min, y_min = float(self.pos_min[0]), float(self.pos_min[1])
        x_max, y_max = float(self.pos_max[0]), float(self.pos_max[1])
        z_draw = float(self.table_z + z_offset)

        starts = []
        ends = []
        colors = []
        widths = []

        # 1. Outer perimeter bounding box (Green, width 3.0)
        outer_corners = [
            (x_min, y_min, z_draw),
            (x_max, y_min, z_draw),
            (x_max, y_max, z_draw),
            (x_min, y_max, z_draw),
        ]
        for i in range(4):
            starts.append(outer_corners[i])
            ends.append(outer_corners[(i + 1) % 4])
            colors.append(outer_color)
            widths.append(3.0)

        # 2. Internal Grid Partition Lines (Dim Cyan, width 1.5)
        if self.stratify and self.grid_cells_x > 1 and self.grid_cells_y > 1:
            dx = (x_max - x_min) / float(self.grid_cells_x)
            dy = (y_max - y_min) / float(self.grid_cells_y)

            # Rows along X (lines parallel to Y axis)
            for i in range(1, self.grid_cells_x):
                line_x = x_min + i * dx
                starts.append((line_x, y_min, z_draw))
                ends.append((line_x, y_max, z_draw))
                colors.append(divider_color)
                widths.append(1.5)

            # Columns along Y (lines parallel to X axis)
            for j in range(1, self.grid_cells_y):
                line_y = y_min + j * dy
                starts.append((x_min, line_y, z_draw))
                ends.append((x_max, line_y, z_draw))
                colors.append(divider_color)
                widths.append(1.5)

        # 3. Highlight Active Cell (Bright Yellow, width 3.5)
        if self.stratify and active_cell_idx is not None:
            cx_min, cx_max, cy_min, cy_max = self.get_cell_bounds(active_cell_idx)
            cell_corners = [
                (cx_min, cy_min, z_draw + 0.0005),
                (cx_max, cy_min, z_draw + 0.0005),
                (cx_max, cy_max, z_draw + 0.0005),
                (cx_min, cy_max, z_draw + 0.0005),
            ]
            for i in range(4):
                starts.append(cell_corners[i])
                ends.append(cell_corners[(i + 1) % 4])
                colors.append(active_color)
                widths.append(3.5)

        # 4. Brick Centroid Marker (+) (Red crosshair, width 2.5)
        if self.last_center_pos is not None:
            px = float(self.last_center_pos[0])
            py = float(self.last_center_pos[1])
            pz = z_draw + 0.001
            arm = 0.005  # 5 mm crosshair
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
        z_offset: float = 0.003,
    ) -> None:
        """Compatibility wrapper for draw_grid()."""
        self.draw_grid(active_cell_idx=self.last_cell_idx, outer_color=color, z_offset=z_offset)

    def clear_bounding_box(self) -> None:
        """Clears debug draw lines from the viewport."""
        try:
            from isaacsim.util.debug_draw import _debug_draw
            draw = _debug_draw.acquire_debug_draw_interface()
            draw.clear_lines()
        except Exception as e:
            print(f"[LegoBrickRandomisation] Could not clear debug draw lines: {e}")

