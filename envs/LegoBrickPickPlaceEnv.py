import os
import random
from typing import Any, List, Optional
import numpy as np
from scipy.spatial.transform import Rotation as R

import isaacsim.core.experimental.utils.stage as stage_utils
from isaacsim.core.experimental.objects import GroundPlane, DomeLight, Cube
from isaacsim.core.experimental.prims import Articulation, RigidPrim, XformPrim, GeomPrim
from isaacsim.core.utils.viewports import set_camera_view
from isaacsim.storage.native import get_assets_root_path
import omni.replicator.core as rep
from pxr import Usd, UsdPhysics, UsdGeom, Gf
from cameras import SO101CameraRig
from randomisation import LegoBrickRandomisation, BinRandomisation
from envs.constants import (
    ROBOT_PRIM_PATH,
    ROBOT_ARTICULATION_PATH,
    WORKSPACE_BASE_PRIM_PATH,
    WORKSPACE_MAT_PRIM_PATH,
    WALLS_PRIM_PATH,
    WALL_BACK_PRIM_PATH,
    WALL_RIGHT_PRIM_PATH,
    BIN_PRIM_PATH,
    RED_BRICK_PRIM_PATH,
    GROUND_PLANE_PRIM_PATH,
    DOME_LIGHT_PRIM_PATH,
    WORKSPACE_HEIGHT,
    WORKSPACE_LENGTH,
    WORKSPACE_WIDTH,
    MAT_HEIGHT,
    WORKSPACE_BASE_HEIGHT,
    WALL_FRONT_PRIM_PATH,
    WALL_CEILING_PRIM_PATH,
    WALL_HEIGHT,
    WALL_THICKNESS,
    LEGO_BRICK_HALF_HEIGHT,
    LEGO_BRICK_HALF_EXTENTS,
    WALL_COLOR,
    BIN_HALF_LENGTH,
    BIN_HALF_WIDTH,
    BIN_HALF_HEIGHT,
    BIN_HALF_EXTENTS,
)

# ==================== ASSET & WORKSPACE CONFIGURATION ====================
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(CURRENT_DIR)

# Path to assembled SO-101 USD
ROBOT_USD_PATH = os.path.join(PROJECT_ROOT, "assets", "so101_new_calib", "so101_new_calib.usda")

# SimReady D00620 black silicone work mat asset
WORKSPACE_MAT_USD_PATH = os.path.join(PROJECT_ROOT, "assets", "D00620", "simready_usd", "D00620.usd")

# Lego brick assets
LEGO_RED_USD_PATH = os.path.join(PROJECT_ROOT, "assets", "lego_brick_red.usd")
LEGO_HALF_HEIGHT: float = LEGO_BRICK_HALF_HEIGHT      # Half-height at scale 0.10 (keeps bottom resting on mat)
LEGO_RED_INIT_POS = [0.245, -0.065, WORKSPACE_HEIGHT + LEGO_HALF_HEIGHT]

BIN_USD_PATH = os.path.join(PROJECT_ROOT, "assets", "Bin.usd")
BIN_SCALE = 1.0  # Bin.usd is baked to 108x72x36 mm in meters

LEGO_SCALE = [0.10, 0.10, 0.10]
# =========================================================================


class LegoBrickPickPlaceEnv:
    """
    Randomized pick-and-place environment for the SO-101 manipulator
    and a single red Lego brick with domain randomization (brick pose, bin pose, lighting).
    """
    WORKSPACE_HEIGHT: float = WORKSPACE_HEIGHT
    WORKSPACE_LENGTH: float = WORKSPACE_LENGTH
    WORKSPACE_WIDTH: float = WORKSPACE_WIDTH

    def __init__(
        self,
        simulation_app=None,
        world_interface=None,
        enable_cameras: bool = True,
        enable_overhead: bool = True,
        enable_wrist: bool = True,
        camera_resolution: tuple[int, int] = (1280, 720),
        randomizers: list[Any] | None = None,
        show_walls: bool = True,
        brick_bin_margin: float | None = None,
    ):
        self.simulation_app = simulation_app
        self.world_interface = world_interface
        self.enable_cameras = enable_cameras
        self.enable_overhead = enable_overhead
        self.enable_wrist = enable_wrist
        self.camera_resolution = camera_resolution
        self.randomizers: list[Any] = list(randomizers) if randomizers is not None else []
        self.show_walls: bool = show_walls
        self.brick_bin_margin: float | None = (
            float(brick_bin_margin) if brick_bin_margin is not None else None
        )

        self._camera_rig: SO101CameraRig | None = None
        if self.enable_cameras:
            self._camera_rig = SO101CameraRig(
                resolution=self.camera_resolution,
                enable_overhead=self.enable_overhead,
                enable_wrist=self.enable_wrist,
            )

        # Prim paths bound from constants
        self._ROBOT_PRIM_PATH = ROBOT_PRIM_PATH
        self._ARTICULATION_PATH = ROBOT_ARTICULATION_PATH
        self._WORKSPACE_BASE_PRIM_PATH = WORKSPACE_BASE_PRIM_PATH
        self._WORKSPACE_MAT_PRIM_PATH = WORKSPACE_MAT_PRIM_PATH
        self._WALLS_PRIM_PATH = WALLS_PRIM_PATH
        self._WALL_BACK_PRIM_PATH = WALL_BACK_PRIM_PATH
        self._WALL_RIGHT_PRIM_PATH = WALL_RIGHT_PRIM_PATH
        self._WALL_FRONT_PRIM_PATH = WALL_FRONT_PRIM_PATH
        self._WALL_CEILING_PRIM_PATH = WALL_CEILING_PRIM_PATH
        self._BIN_PRIM_PATH = BIN_PRIM_PATH
        self._RED_BRICK_PATH = RED_BRICK_PRIM_PATH

        self._articulation: Articulation | None = None
        self.robot_xform: XformPrim | None = None
        
        self._lego_prims: list[RigidPrim] = []
        self.workspace_base_obj: Cube | None = None
        self.workspace_mat_obj: XformPrim | None = None
        self.wall_back_obj: Cube | None = None
        self.wall_right_obj: Cube | None = None
        self.wall_front_obj: Cube | None = None
        self.wall_ceiling_obj: Cube | None = None
        self.bin_obj = None
        self.bin_xform: XformPrim | None = None
        self._episode_id: int = 0

    def add_randomizer(self, randomizer: Any) -> None:
        """Appends a replicator domain randomizer to the environment's randomizer list."""
        self.randomizers.append(randomizer)

    @property
    def randomizer(self) -> Any | None:
        """Returns the first randomizer if present for backwards compatibility."""
        return self.randomizers[0] if self.randomizers else None

    @randomizer.setter
    def randomizer(self, value: Any) -> None:
        if value is None:
            self.randomizers = []
        elif isinstance(value, list):
            self.randomizers = value
        else:
            self.randomizers = [value]

    @property
    def camera_rig(self) -> SO101CameraRig | None:
        """Handle to the camera rig."""
        return self._camera_rig

    @property
    def lego_prims(self) -> list[RigidPrim]:
        """List of target objects in the scene."""
        return self._lego_prims

    @lego_prims.setter
    def lego_prims(self, value: list[RigidPrim]) -> None:
        self._lego_prims = value

    @property
    def episode_id(self) -> int:
        """Returns current episode ID."""
        return self._episode_id

    def set_walls_visibility(self, visible: bool) -> None:
        """Sets the rendering visibility of the workspace cardboard box walls."""
        self.show_walls = visible
        walls = [self.wall_back_obj, self.wall_right_obj, self.wall_front_obj, self.wall_ceiling_obj]
        for wall in walls:
            if wall is not None:
                wall.set_visibilities([visible])

        # Also update visibility on the parent /World/Walls USD prim if present
        try:
            stage = stage_utils.get_current_stage()
            walls_prim = stage.GetPrimAtPath(self._WALLS_PRIM_PATH)
            if walls_prim.IsValid():
                imageable = UsdGeom.Imageable(walls_prim)
                if visible:
                    imageable.MakeVisible()
                else:
                    imageable.MakeInvisible()
        except Exception:
            pass

    @property
    def articulation(self) -> Articulation | None:
        """Handle to the robot Articulation."""
        return self._articulation

    @property
    def bin_prim(self) -> RigidPrim | None:
        """Handle to the bin RigidPrim to query world poses."""
        return self.bin_obj

    @bin_prim.setter
    def bin_prim(self, value: RigidPrim | None) -> None:
        self.bin_obj = value

    @property
    def half_width(self) -> float:
        """Half-width of the Lego brick along grasp axis."""
        return 0.0194

    def update(self):
        """Helper to step Isaac Sim application updates."""
        self.simulation_app.update()

    def spawn_lego_brick(self, prim_path: str, usd_path: str, initial_pos: list[float]):
        """Spawns and registers a physics-enabled Lego brick directly at prim_path."""
        stage_utils.add_reference_to_stage(
            usd_path=usd_path,
            path=prim_path
        )
        self.update()
        scale = LEGO_SCALE
        rigid = RigidPrim(
            paths=prim_path,
            scales=[scale],
            positions=[initial_pos],
            reset_xform_op_properties=True,
            masses=0.0023
        )
        self.lego_prims.append(rigid)
        return rigid

    def spawn_robot(
        self,
        prim_path: str = ROBOT_PRIM_PATH,
        usd_path: str = ROBOT_USD_PATH,
        position: list[float] | None = None,
        orientation: list[float] | None = None,
    ) -> tuple[Articulation, XformPrim]:
        """Spawns the SO-101 robot, configures PhysX, and returns (articulation, robot_xform)."""
        if not os.path.exists(usd_path):
            raise FileNotFoundError(f"Robot USD not found at: {usd_path}")
        
        if position is None:
            position = [0.0, 0.0, 0.0]
        if orientation is None:
            orientation = [1.0, 0.0, 0.0, 0.0]

        stage_utils.add_reference_to_stage(
            usd_path=usd_path,
            path=prim_path
        )
        
        robot_xform = XformPrim(prim_path, reset_xform_op_properties=True)
        robot_xform.set_world_poses(positions=[position], orientations=[orientation])
        self.update()
        
        # Set Physics variant to PhysX
        stage = stage_utils.get_current_stage()
        robot_prim = stage.GetPrimAtPath(prim_path)
        robot_prim.GetVariantSets().GetVariantSet("Physics").SetVariantSelection("physx")
        
        # Fix root_joint relationship so base is locked to the robot root
        root_joint = stage.GetPrimAtPath(f"{prim_path}/Physics/root_joint")
        if root_joint.IsValid():
            root_joint.GetRelationship("physics:body0").SetTargets([prim_path])
            
        # Initialize Articulation handle
        articulation = Articulation(self._ARTICULATION_PATH)
        self.update()
        
        return articulation, robot_xform

    def spawn_workspace(
        self,
        base_prim_path: str = WORKSPACE_BASE_PRIM_PATH,
        mat_prim_path: str = WORKSPACE_MAT_PRIM_PATH,
        mat_usd_path: str = WORKSPACE_MAT_USD_PATH,
        base_color: str = WALL_COLOR,
        wall_color: str = WALL_COLOR,
        wall_height: float = WALL_HEIGHT,
        wall_thickness: float = WALL_THICKNESS,
    ) -> tuple[Cube, XformPrim, Cube, Cube, Cube, Cube]:
        """
        Spawns the composite workspace:
          1. Floor cardboard base cube: Sits directly on the floor from Z=0 to Z=WORKSPACE_BASE_HEIGHT,
             colored to match the cardboard box walls.
          2. Black silicone work mat (D00620.usd): Sits on top of the base cube from
             Z=WORKSPACE_BASE_HEIGHT to Z=WORKSPACE_HEIGHT.
          3. Cardboard box walls: Enclosing 3 sides (left, right, and back) at a realistic
             cardboard box depth (~30 cm total, ~25 cm above mat) plus ceiling wall (top cover)
             with the front side open for the robot arm to reach in.
        
        Ensures: MAT_HEIGHT + WORKSPACE_BASE_HEIGHT == WORKSPACE_HEIGHT
        """
        # Floor Cardboard Base Cube
        base_pos = [WORKSPACE_LENGTH / 2.0, 0.0, WORKSPACE_BASE_HEIGHT / 2.0]
        base_scale = [
            0.3,
            0.3,
            0.02,
        ]

        workspace_base = Cube(
            paths=base_prim_path,
            positions=[base_pos],
            scales=[base_scale],
            colors=base_color,
        )
        GeomPrim(paths=workspace_base.paths, apply_collision_apis=True)

        # Black Silicone Work Mat (D00620.usd)
        mat_offset_x = 0.05
        mat_pos = [WORKSPACE_LENGTH / 2.0 + mat_offset_x, 0.0, WORKSPACE_BASE_HEIGHT]
        mat_ori = [0.7071068, 0.0, 0.0, 0.7071068]

        mat_scale = [1.2, 0.8, 1.2]

        stage_utils.add_reference_to_stage(
            usd_path=mat_usd_path,
            path=mat_prim_path,
        )
        self.update()

        # Remove dynamic RigidBodyAPI from child prims so the mat remains static
        stage = stage_utils.get_current_stage()
        mat_prim = stage.GetPrimAtPath(mat_prim_path)
        for child in mat_prim.GetChildren():
            if child.HasAPI(UsdPhysics.RigidBodyAPI):
                child.RemoveAPI(UsdPhysics.RigidBodyAPI)

        workspace_mat = XformPrim(mat_prim_path, reset_xform_op_properties=True)
        workspace_mat.set_world_poses(positions=[mat_pos], orientations=[mat_ori])
        workspace_mat.set_local_scales(scales=[mat_scale])
        self.update()

        # Cardboard box walls enclosing 3 sides (left, right, back) with open front
        wall_half_h = wall_height / 2.0
        wall_half_thick = wall_thickness / 2.0
        wall_base_half_len = 0.30
        wall_base_half_wid = 0.30

        # Back Wall (+Y side)
        back_pos = [WORKSPACE_LENGTH / 2.0, wall_base_half_wid + wall_half_thick, wall_half_h]
        back_scale = [wall_base_half_len + wall_thickness, wall_half_thick, wall_half_h]
        wall_back = Cube(
            paths=WALL_BACK_PRIM_PATH,
            positions=[back_pos],
            scales=[back_scale],
            colors=wall_color,
        )

        # Right Wall (+X far side)
        right_pos = [WORKSPACE_LENGTH / 2.0 + wall_base_half_len + wall_half_thick, 0.0, wall_half_h]
        right_scale = [wall_half_thick, wall_base_half_wid + wall_thickness, wall_half_h]
        wall_right = Cube(
            paths=WALL_RIGHT_PRIM_PATH,
            positions=[right_pos],
            scales=[right_scale],
            colors=wall_color,
        )

        # Front Wall (-Y side)
        front_pos = [WORKSPACE_LENGTH / 2.0, -(wall_base_half_wid + wall_half_thick), wall_half_h]
        front_scale = [wall_base_half_len + wall_thickness, wall_half_thick, wall_half_h]
        wall_front = Cube(
            paths=WALL_FRONT_PRIM_PATH,
            positions=[front_pos],
            scales=[front_scale],
            colors=wall_color,
        )

        # Ceiling Wall (Top Cover)
        ceiling_pos = [WORKSPACE_LENGTH / 2.0 + wall_half_thick, 0.0, wall_height + wall_half_thick]
        ceiling_scale = [wall_base_half_len + wall_thickness, wall_base_half_wid + wall_thickness, wall_half_thick]
        wall_ceiling = Cube(
            paths=WALL_CEILING_PRIM_PATH,
            positions=[ceiling_pos],
            scales=[ceiling_scale],
            colors=wall_color,
        )

        self.update()

        return workspace_base, workspace_mat, wall_back, wall_right, wall_front, wall_ceiling

    def spawn_bin(
        self,
        prim_path: str = BIN_PRIM_PATH,
        usd_path: str = BIN_USD_PATH,
        position: list[float] | None = None,
        orientation: list[float] | None = None,
        scale: list[float] | None = None,
    ) -> RigidPrim:
        """Spawns the bin asset onto the stage as a collision-aware kinematic rigid body."""
        if position is None:
            position = [0.25, 0.13, WORKSPACE_HEIGHT]
        if orientation is None:
            orientation = [1.0, 0.0, 0.0, 0.0]
        if scale is None:
            scale = [BIN_SCALE, BIN_SCALE, BIN_SCALE]

        stage_utils.add_reference_to_stage(
            usd_path=usd_path,
            path=prim_path
        )
        self.update()
        
        # Remove duplicate RigidBodyAPI from child prims to prevent conflicts
        stage = stage_utils.get_current_stage()
        bin_prim = stage.GetPrimAtPath(prim_path)
        
        for child in bin_prim.GetChildren():
            if child.HasAPI(UsdPhysics.RigidBodyAPI):
                child.RemoveAPI(UsdPhysics.RigidBodyAPI)
                child_rb = UsdPhysics.RigidBodyAPI(child)
                if child_rb:
                    child_rb.CreateRigidBodyEnabledAttr(False)
        
        # Ensure root Xform does NOT have CollisionAPI (cuMotion requires supported shape types like Mesh)
        if bin_prim.HasAPI(UsdPhysics.CollisionAPI):
            bin_prim.RemoveAPI(UsdPhysics.CollisionAPI)
        if bin_prim.HasAPI(UsdPhysics.MeshCollisionAPI):
            bin_prim.RemoveAPI(UsdPhysics.MeshCollisionAPI)
        
        # Apply collision API to child mesh prims so PhysX and cuMotion recognize obstacles
        for p in stage.Traverse():
            if str(p.GetPath()).startswith(prim_path) and p.IsA(UsdGeom.Mesh):
                UsdPhysics.CollisionAPI.Apply(p)
                mesh_api = UsdPhysics.MeshCollisionAPI.Apply(p)
                mesh_api.CreateApproximationAttr().Set("convexDecomposition")

        # Save an XformPrim handle to directly update the USD stage transforms when the bin moves
        self.bin_xform = XformPrim(prim_path, reset_xform_op_properties=True)
        self.bin_xform.set_world_poses(positions=[position], orientations=[orientation])
        self.bin_xform.set_local_scales(scales=[scale])

        bin_rigid = RigidPrim(
            paths=prim_path,
            scales=[scale],
            positions=[position],
            orientations=[orientation],
            reset_xform_op_properties=True
        )
        self.update()
        return bin_rigid

    def setup_scene(self):
        """Creates the stage, lights, workspace, walls, bin, robot, and Lego bricks."""
        stage_utils.create_new_stage()
        
        GroundPlane(GROUND_PLANE_PRIM_PATH)   
        
        self.light = DomeLight(DOME_LIGHT_PRIM_PATH)
        self.light.set_intensities(1000)

        # Spawn Workspace (Base + Mat), Walls, and Bin using constants
        self.workspace_base_obj, self.workspace_mat_obj, self.wall_back_obj, self.wall_right_obj, self.wall_front_obj, self.wall_ceiling_obj = self.spawn_workspace()
        if not self.show_walls:
            self.set_walls_visibility(False)
        self.bin_obj = self.spawn_bin(prim_path=self._BIN_PRIM_PATH)
        
        # Spawn SO-101 Robot Articulation
        self._articulation, self.robot_xform = self.spawn_robot(
            prim_path=self._ROBOT_PRIM_PATH,
            usd_path=ROBOT_USD_PATH,
            position=[0.05, 0.0, WORKSPACE_BASE_HEIGHT],
            orientation=[1.0, 0.0, 0.0, 0.0]
        )
        
        # Spawn Red Lego Brick only (single brick)
        self.spawn_lego_brick(
            prim_path=self._RED_BRICK_PATH,
            usd_path=LEGO_RED_USD_PATH,
            initial_pos=LEGO_RED_INIT_POS
        )
        
        # Setup Camera Rig if enabled
        if self._camera_rig is not None:
            self._camera_rig.setup_cameras(
                robot_prim_path=self._ROBOT_PRIM_PATH,
                robot_articulation_path=self._ARTICULATION_PATH,
            )

        # Position viewport camera view
        set_camera_view(
            eye=[-0.35, 0.0, 0.40], 
            target=[0.22, 0.0, 0.08], 
            camera_prim_path="/OmniverseKit_Persp"
        )
    
    def initialize_after_play(self):
        """Initializes joint positions, world interface, and cameras after simulation play."""
        dof_count = self._articulation.num_dofs
        # Default ready stance: Elbow-Up [pan=0, lift=-20°, elbow=+40°, wrist_flex=90°, wrist_roll=0, gripper=open]
        init_pos = [0.0, -0.3491, 0.6981, 1.5708, 0.0, 1.7453]
        if dof_count > len(init_pos):
            init_pos += [0.0] * (dof_count - len(init_pos))
        else:
            init_pos = init_pos[:dof_count]
        self._articulation.set_dof_positions(init_pos)
        self._articulation.set_dof_position_targets(init_pos)
        self._articulation.set_dof_velocities([0.0] * dof_count)

        # Initialize injected WorldInterface with robot base pose
        if self.world_interface is not None:
            robot_pos, robot_ori = self._articulation.get_world_poses()
            self.world_interface.initialize(robot_pos, robot_ori)

        # Initialize Camera Rig annotators
        if self._camera_rig is not None:
            self._camera_rig.initialize()

    def apply_action(self, action: np.ndarray) -> None:
        """
        Applies 6-DoF joint position targets to the robot articulation.

        Args:
            action: Commanded joint target positions [pan, lift, elbow, w_flex, w_roll, gripper] (6,) in radians.
        """
        if self._articulation is not None:
            targets = np.asarray(action, dtype=np.float32).flatten()[:6]
            self._articulation.set_dof_position_targets(targets)

    def get_observations(self) -> dict:
        """
        Retrieves synchronized multimodal observations:
          - 'joint_positions': np.ndarray of current robot joint angles
          - 'joint_velocities': np.ndarray of current robot joint velocities
          - 'overhead_rgb', 'overhead_depth'
          - 'wrist_rgb', 'wrist_depth'
        """
        obs = {}
        if self._articulation is not None:
            d_pos = self._articulation.get_dof_positions()
            d_vel = self._articulation.get_dof_velocities()
            obs["joint_positions"] = d_pos.numpy() if hasattr(d_pos, "numpy") else np.asarray(d_pos)
            obs["joint_velocities"] = d_vel.numpy() if hasattr(d_vel, "numpy") else np.asarray(d_vel)
        if self._camera_rig is not None:
            obs.update(self._camera_rig.get_observations())
        return obs

    def is_brick_in_bin(
        self,
        brick_idx: int = 0,
        margin: float = 0.005,
        brick_pos: np.ndarray | None = None,
        bin_pos: np.ndarray | None = None,
        bin_ori: np.ndarray | None = None,
    ) -> bool:
        """
        Determines whether the specified Lego brick is physically located inside the bin.
        
        Evaluates the brick centroid against the 3D oriented bounding box (OBB) of the bin,
        accounting for arbitrary tabletop yaw rotations.

        Args:
            brick_idx: Index of target Lego brick in self.lego_prims (default: 0).
            margin: Inward boundary margin (meters) inside the bin rim.
            brick_pos: Optional pre-fetched [x, y, z] world coordinates of the brick.
            bin_pos: Optional pre-fetched [x, y, z] world coordinates of the bin.
            bin_ori: Optional pre-fetched [w, x, y, z] world quaternion of the bin.

        Returns:
            bool: True if the brick is within the interior bounds of the bin, False otherwise.
        """
        # Fetch bin world pose if not provided
        if bin_pos is None or bin_ori is None:
            if self.bin_prim is None:
                return False
            raw_b_pos, raw_b_ori = self.bin_prim.get_world_poses()
            if bin_pos is None:
                bin_pos = raw_b_pos.numpy()[0] if hasattr(raw_b_pos, "numpy") else np.asarray(raw_b_pos)[0]
            if bin_ori is None:
                bin_ori = raw_b_ori.numpy()[0] if hasattr(raw_b_ori, "numpy") else np.asarray(raw_b_ori)[0]

        # Fetch brick world pose if not provided
        if brick_pos is None:
            if not self.lego_prims or brick_idx >= len(self.lego_prims):
                return False
            raw_br_pos, _ = self.lego_prims[brick_idx].get_world_poses()
            brick_pos = raw_br_pos.numpy()[0] if hasattr(raw_br_pos, "numpy") else np.asarray(raw_br_pos)[0]

        b_pos = np.asarray(bin_pos, dtype=np.float32).flatten()[:3]
        br_pos = np.asarray(brick_pos, dtype=np.float32).flatten()[:3]
        b_ori = np.asarray(bin_ori, dtype=np.float32).flatten()[:4]

        # Delta vector in world frame
        delta_world = br_pos - b_pos

        # Rotate delta into bin local coordinate frame
        # Isaac Sim quaternion is [w, x, y, z], Scipy Rotation expects [x, y, z, w]
        w, x, y, z = b_ori
        rot_mat = R.from_quat([x, y, z, w]).as_matrix()
        local_pos = rot_mat.T @ delta_world

        # Check planar extents (X and Y) within bin interior
        in_x = abs(local_pos[0]) <= (BIN_HALF_LENGTH - margin)
        in_y = abs(local_pos[1]) <= (BIN_HALF_WIDTH - margin)

        # Check vertical bounds (Z): brick must be resting inside the bin (below the 36mm rim), not hovering in gripper
        # Bin base sits on table at b_pos[2], rim height is ~2 * BIN_HALF_HEIGHT (0.036m)
        z_min = b_pos[2] - 0.01
        z_max = b_pos[2] + 2.0 * BIN_HALF_HEIGHT - 0.006  # 30 mm (6 mm below the 36 mm rim)
        in_z = (z_min <= br_pos[2] <= z_max)

        return bool(in_x and in_y and in_z)

    def is_success(self, brick_idx: int = 0) -> bool:
        """Alias for is_brick_in_bin() to evaluate pick-and-place task success."""
        return self.is_brick_in_bin(brick_idx=brick_idx)

    def _get_bin_avoid_obb(self, bin_rand: BinRandomisation | None) -> dict | None:
        """Builds the bin's current planar OBB descriptor for collision-free brick sampling."""
        if self.brick_bin_margin is None:
            return None
        if bin_rand is not None and bin_rand.last_pos is not None:
            return {
                "center_xy": (float(bin_rand.last_pos[0]), float(bin_rand.last_pos[1])),
                "quat_wxyz": bin_rand.last_quat_wxyz or [1.0, 0.0, 0.0, 0.0],
                "half_extents_xy": bin_rand.half_extents[:2],
                "margin": self.brick_bin_margin,
            }
        if self.bin_obj is None:
            return None
        b_pos, b_ori = self.bin_obj.get_world_poses()
        bp = b_pos.numpy()[0] if hasattr(b_pos, "numpy") else np.asarray(b_pos)[0]
        bo = b_ori.numpy()[0] if hasattr(b_ori, "numpy") else np.asarray(b_ori)[0]
        return {
            "center_xy": (float(bp[0]), float(bp[1])),
            "quat_wxyz": bo[:4],
            "half_extents_xy": BIN_HALF_EXTENTS[:2],
            "margin": self.brick_bin_margin,
        }

    def _get_brick_avoid_point(self, brick_rand: LegoBrickRandomisation | None) -> dict | None:
        """Builds the brick's planar clearance descriptor for collision-free bin sampling."""
        if self.brick_bin_margin is None:
            return None
        half_extents = (
            brick_rand.half_extents
            if brick_rand is not None
            else LEGO_BRICK_HALF_EXTENTS
        )
        brick_radius = float(np.hypot(half_extents[0], half_extents[1]))
        if brick_rand is not None and brick_rand.last_center_pos is not None:
            bx, by = float(brick_rand.last_center_pos[0]), float(brick_rand.last_center_pos[1])
        elif len(self.lego_prims) > 0:
            pos, _ = self.lego_prims[0].get_world_poses()
            p = pos.numpy()[0] if hasattr(pos, "numpy") else np.asarray(pos)[0]
            bx, by = float(p[0]), float(p[1])
        else:
            return None
        return {
            "center_xy": (bx, by),
            "pad_radius": brick_radius + self.brick_bin_margin,
        }

    def reset_domain(
        self,
        episode_id: int | None = None,
        cell_idx: int | None = None,
        yaw_bin: int | None = None,
        rot_bin: int | None = None,
        yrot_bin: int | None = None,
        bin_cell_idx: int | None = None,
    ):
        """Domain randomization applied at each episode reset for single red brick."""
        if episode_id is not None:
            self._episode_id = episode_id
        else:
            self._episode_id += 1

        print(f"\n>>> [Episode {self._episode_id}] [RESET] Randomizing Workspace & Domain (Single Red Lego Brick)...")
        
        # 1. BASELINE RESET: Clean slate (nominal tabletop positions & zero velocities)
        if len(self.lego_prims) > 0:
            init_brick_pos = list(LEGO_RED_INIT_POS)
            init_brick_ori = [1.0, 0.0, 0.0, 0.0]

            self.lego_prims[0].set_world_poses(
                positions=[init_brick_pos],
                orientations=[init_brick_ori],
            )
            self.lego_prims[0].set_velocities(
                linear_velocities=[[0.0, 0.0, 0.0]],
                angular_velocities=[[0.0, 0.0, 0.0]],
            )

            stage = stage_utils.get_current_stage()
            brick_prim = stage.GetPrimAtPath(self._RED_BRICK_PATH)
            if brick_prim and brick_prim.IsValid():
                trans_attr = brick_prim.GetAttribute("xformOp:translate")
                if trans_attr and trans_attr.IsValid():
                    t_type = str(trans_attr.GetTypeName())
                    vec = (
                        Gf.Vec3d(*init_brick_pos)
                        if ("Vec3d" in t_type or "double" in t_type)
                        else Gf.Vec3f(*init_brick_pos)
                    )
                    trans_attr.Set(vec)
                orient_attr = brick_prim.GetAttribute("xformOp:orient")
                if orient_attr and orient_attr.IsValid():
                    o_type = str(orient_attr.GetTypeName())
                    if "Quatd" in o_type:
                        orient_attr.Set(Gf.Quatd(1.0, Gf.Vec3d(0.0, 0.0, 0.0)))
                    else:
                        orient_attr.Set(Gf.Quatf(1.0, Gf.Vec3f(0.0, 0.0, 0.0)))

        if self.bin_obj is not None:
            init_bin_pos = [0.25, 0.13, WORKSPACE_HEIGHT]
            init_bin_ori = [1.0, 0.0, 0.0, 0.0]
            self.bin_obj.set_world_poses(
                positions=[init_bin_pos],
                orientations=[init_bin_ori],
            )
            self.bin_obj.set_velocities(
                linear_velocities=[[0.0, 0.0, 0.0]],
                angular_velocities=[[0.0, 0.0, 0.0]],
            )
            if hasattr(self, "bin_xform") and self.bin_xform is not None:
                self.bin_xform.set_world_poses(
                    positions=[init_bin_pos],
                    orientations=[init_bin_ori],
                )

        # 2. DOMAIN RANDOMIZATION: Step randomizers to override baseline poses if active
        brick_rand = next((r for r in self.randomizers if isinstance(r, LegoBrickRandomisation)), None)
        bin_rand = next((r for r in self.randomizers if isinstance(r, BinRandomisation)), None)
        for r in self.randomizers:
            if not isinstance(r, (LegoBrickRandomisation, BinRandomisation)):
                r.step()

        if brick_rand is not None and brick_rand.randomize_pos:
            # Sample bin first so the brick can check OBB + gripper clearance against the placed bin
            max_pair_retries = 5 if bin_rand is not None else 1
            for attempt in range(max_pair_retries):
                if bin_rand is not None:
                    bin_rand.step(cell_idx=bin_cell_idx)
                try:
                    brick_rand.step(
                        cell_idx=cell_idx,
                        yaw_bin=yaw_bin,
                        rot_bin=rot_bin,
                        yrot_bin=yrot_bin,
                        avoid_obb=self._get_bin_avoid_obb(bin_rand),
                    )
                    break
                except RuntimeError:
                    if attempt == max_pair_retries - 1:
                        raise
            # Re-draw bin debug grid after brick_rand cleared the shared debug-draw lines
            if bin_rand is not None and bin_rand.debug_draw:
                bin_rand.draw_grid(active_cell_idx=bin_rand.last_cell_idx)
        else:
            if brick_rand is not None:
                brick_rand.step(cell_idx=cell_idx, yaw_bin=yaw_bin, rot_bin=rot_bin, yrot_bin=yrot_bin)
            if bin_rand is not None:
                bin_rand.step(
                    cell_idx=bin_cell_idx,
                    avoid_point=self._get_brick_avoid_point(brick_rand),
                )

        # Log final Bin position
        if self.bin_obj is not None:
            b_pos, b_ori = self.bin_obj.get_world_poses()
            bp = b_pos.numpy()[0] if hasattr(b_pos, "numpy") else np.asarray(b_pos)[0]
            bo = b_ori.numpy()[0] if hasattr(b_ori, "numpy") else np.asarray(b_ori)[0]
            print(f"  [Episode {self._episode_id}] [Reset] Bin Pos: [{bp[0]:.4f}, {bp[1]:.4f}, {bp[2]:.4f}], Ori: [{bo[0]:.4f}, {bo[1]:.4f}, {bo[2]:.4f}, {bo[3]:.4f}]")

        # Reset Robot Arm joints to Elbow-Up ready stance with slight noise (+- 2 degrees)
        dof_count = self._articulation.num_dofs
        elbow_up_home = [0.0, -0.3491, 0.6981, 1.5708, 0.0, 1.7453]
        if dof_count > len(elbow_up_home):
            elbow_up_home += [0.0] * (dof_count - len(elbow_up_home))
        else:
            elbow_up_home = elbow_up_home[:dof_count]
        noisy_pose = [elbow_up_home[i] + random.uniform(-0.035, 0.035) for i in range(dof_count)]
        if dof_count > 5:
            # Keep gripper fully open on reset (+100 deg = 1.7453 rad)
            noisy_pose[5] = 1.7453
        self._articulation.set_dof_positions(noisy_pose)
        self._articulation.set_dof_position_targets(noisy_pose)
        self._articulation.set_dof_velocities([0.0] * dof_count)
        
        # Randomize Lighting Intensity
        self.light.set_intensities(random.uniform(700, 1500))

        # Synchronize cuMotion world interface when obstacles change position
        if self.world_interface is not None:
            robot_pos, robot_ori = self._articulation.get_world_poses()
            self.world_interface.update_robot_transform_and_sync(robot_pos, robot_ori)

        # Print final block position
        pos, _ = self.lego_prims[0].get_world_poses()
        p = pos.numpy()[0] if hasattr(pos, "numpy") else np.asarray(pos)[0]
        print(f"  [Episode {self._episode_id}] [Reset] Lego Brick Red Pos: [{p[0]:.4f}, {p[1]:.4f}, {p[2]:.4f}]")

