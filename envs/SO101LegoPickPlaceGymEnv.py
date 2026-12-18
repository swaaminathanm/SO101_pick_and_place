"""
Standard Farama Gymnasium Environment for SO-101 Lego Brick Pick-and-Place in Isaac Sim.
"""

import os
import sys
import numpy as np
import gymnasium as gym
from gymnasium import spaces
from typing import Dict, Any, Tuple, Optional, Union, Sequence, List
import cv2

# Ensure project root is in sys.path
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(CURRENT_DIR)
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from cameras import OVERHEAD_CROPPED_SHAPE


class SO101LegoPickPlaceGymEnv(gym.Env):
    """
    Gymnasium-compliant environment for SO-101 robot arm pick-and-place.

    Action Space:
        Box(6,) in radians: [shoulder_pan, shoulder_lift, elbow_flex, wrist_flex, wrist_roll, gripper]

    Observation Space (Dict):
        - 'overhead_rgb': Box(224, 224, 3) uint8 [0, 255]
        - 'wrist_rgb': Box(224, 224, 3) uint8 [0, 255]
        - 'joint_positions': Box(6,) float32 in radians
    """
    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 30}

    def __init__(
        self,
        simulation_app,
        img_size: Optional[Tuple[int, int]] = (224, 224),
        decimation: int = 2,           # 60 Hz physics / 2 = 30 Hz policy frequency
        max_episode_steps: int = 600,   # 20 seconds at 30 Hz
        render_mode: Optional[str] = "human",
        randomize: bool = False,
        brick_rot: Union[str, Sequence[str]] = "full",
        randomize_color: bool = True,
        randomize_bin: bool = True,
        randomize_lighting: bool = True,
        lighting_state: Optional[str] = None,
        randomize_table: bool = True,
        randomize_walls: bool = True,
        randomize_wires: bool = True,
        randomize_pd: bool = True,
        pd_stiffness_scale_range: Tuple[float, float] = (0.75, 1.25),
        pd_damping_scale_range: Tuple[float, float] = (0.75, 1.25),
        gripper_max_force_range: Optional[Tuple[float, float]] = (0.25, 1.5),
        randomize_brick_friction: bool = True,
        brick_static_friction_range: Tuple[float, float] = (0.20, 0.70),
        brick_dynamic_friction_ratio_range: Tuple[float, float] = (0.75, 0.85),
        brick_friction_combine_mode: str = "min",
        randomize_brick_mass: bool = True,
        brick_mass_range: Tuple[float, float] = (0.0025, 0.0040),
        randomize_proprio: bool = True,
        proprio_pos_noise_range: float = 0.005,
        proprio_vel_noise_range: float = 0.05,
        proprio_pos_bias_range: float = 0.008,
        randomize_brick_pos: bool = True,
        enable_cameras: bool = True,
        enable_overhead: bool = True,
        enable_wrist: bool = True,
        debug_draw: bool = False,
        stratify_brick_pos: bool = False,
        grid_cells_x: int = 3,
        grid_cells_y: int = 3,
        stratify_yaw: bool = False,
        num_yaw_bins: int = 8,
        stratify_rot: bool = False,
        num_xrot_bins: int = 4,
        stratify_yrot: bool = False,
        num_yrot_bins: int = 4,
        stratify_bin_pos: bool = False,
        bin_grid_cells_x: int = 3,
        bin_grid_cells_y: int = 3,
        bin_z_rot_range: Optional[Tuple[float, float]] = None,
        full_workspace: bool = False,
        brick_pos_min: Optional[Tuple[float, float, float]] = None,
        brick_pos_max: Optional[Tuple[float, float, float]] = None,
        bin_pos_min: Optional[Tuple[float, float, float]] = None,
        bin_pos_max: Optional[Tuple[float, float, float]] = None,
        brick_bin_margin: Optional[float] = None,
        max_reach_radius: Optional[float] = None,
    ):
        super().__init__()
        self.simulation_app = simulation_app
        self.img_size = img_size
        self.decimation = decimation
        self.max_episode_steps = max_episode_steps
        self.render_mode = render_mode
        self.randomize = randomize
        self.brick_rot = brick_rot
        self.randomize_color = randomize_color
        self.randomize_bin = randomize_bin
        self.randomize_lighting = randomize_lighting
        self.lighting_state = lighting_state
        self.randomize_table = randomize_table
        self.randomize_walls = randomize_walls
        self.randomize_wires = randomize_wires
        self.randomize_pd = randomize_pd
        self.pd_stiffness_scale_range = pd_stiffness_scale_range
        self.pd_damping_scale_range = pd_damping_scale_range
        self.gripper_max_force_range = gripper_max_force_range
        self.randomize_brick_friction = randomize_brick_friction
        self.brick_static_friction_range = brick_static_friction_range
        self.brick_dynamic_friction_ratio_range = brick_dynamic_friction_ratio_range
        self.brick_friction_combine_mode = brick_friction_combine_mode
        self.randomize_brick_mass = randomize_brick_mass
        self.brick_mass_range = brick_mass_range
        self.randomize_proprio = bool(randomize_proprio)
        self.proprio_pos_noise_range = float(proprio_pos_noise_range)
        self.proprio_vel_noise_range = float(proprio_vel_noise_range)
        self.proprio_pos_bias_range = float(proprio_pos_bias_range)
        self._proprio_pos_bias = np.zeros(6, dtype=np.float32)
        self._proprio_rng = np.random.default_rng()
        self.randomize_brick_pos = randomize_brick_pos
        self.enable_cameras = enable_cameras
        self.enable_overhead = enable_overhead
        self.enable_wrist = enable_wrist
        self.debug_draw = debug_draw
        self.stratify_brick_pos = stratify_brick_pos
        self.grid_cells_x = grid_cells_x
        self.grid_cells_y = grid_cells_y
        self.stratify_yaw = stratify_yaw
        self.num_yaw_bins = num_yaw_bins
        self.stratify_rot = stratify_rot
        self.num_xrot_bins = num_xrot_bins
        self.stratify_yrot = stratify_yrot
        self.num_yrot_bins = num_yrot_bins
        self.stratify_bin_pos = stratify_bin_pos
        self.bin_grid_cells_x = bin_grid_cells_x
        self.bin_grid_cells_y = bin_grid_cells_y
        self.bin_z_rot_range = bin_z_rot_range
        self.full_workspace = bool(full_workspace)
        self.brick_pos_min = brick_pos_min
        self.brick_pos_max = brick_pos_max
        self.bin_pos_min = bin_pos_min
        self.bin_pos_max = bin_pos_max
        self.brick_bin_margin = brick_bin_margin
        self.max_reach_radius = max_reach_radius

        self._current_step = 0
        self._episode_count = 0

        # -------------------------------------------------------------
        # Action & Observation Spaces
        # -------------------------------------------------------------
        # 6 DoF: shoulder_pan, shoulder_lift, elbow_flex, wrist_flex, wrist_roll, gripper
        self.action_space = spaces.Box(
            low=np.array([-1.57, -1.0, -1.0, 0.0, -2.5, -0.1745], dtype=np.float32),
            high=np.array([1.57, 1.0, 1.0, 1.8, 2.5, 1.5], dtype=np.float32),
            dtype=np.float32,
        )

        ov_img_shape = (
            (self.img_size[0], self.img_size[1], 3)
            if self.img_size is not None
            else (*OVERHEAD_CROPPED_SHAPE, 3)
        )
        wr_img_shape = (
            (self.img_size[0], self.img_size[1], 3)
            if self.img_size is not None
            else (1080, 1920, 3)
        )

        self.observation_space = spaces.Dict({
            "overhead_rgb": spaces.Box(
                low=0, high=255, shape=ov_img_shape, dtype=np.uint8
            ),
            "wrist_rgb": spaces.Box(
                low=0, high=255, shape=wr_img_shape, dtype=np.uint8
            ),
            "joint_positions": spaces.Box(
                low=-np.pi, high=np.pi, shape=(6,), dtype=np.float32
            ),
            "joint_velocities": spaces.Box(
                low=-np.inf, high=np.inf, shape=(6,), dtype=np.float32
            ),
        })

        # -------------------------------------------------------------
        # Lazy imports for Isaac Sim (requires active SimulationApp)
        # -------------------------------------------------------------
        import isaacsim.core.experimental.utils.app as app_utils
        from isaacsim.core.simulation_manager import SimulationManager
        from envs.LegoBrickPickPlaceEnv import LegoBrickPickPlaceEnv
        from envs.constants import (
            ROBOT_PRIM_PATH,
            RED_BRICK_PRIM_PATH,
            BLUE_BRICK_PRIM_PATH,
            BIN_PRIM_PATH,
            WALLS_PRIM_PATH,
            WALL_RIGHT_PRIM_PATH,
            FULL_WORKSPACE_POS_MIN,
            FULL_WORKSPACE_POS_MAX,
            FULL_WORKSPACE_MAX_RADIUS,
            DEFAULT_BRICK_BIN_CLEARANCE,
            RED_BRICK_PRIM_PATH,
        )
        from motion import SO101WorldInterface
        from randomisation import (
            LegoBrickRandomisation,
            BinRandomisation,
            TabletopLightingRandomisation,
            TabletopTextureRandomisation,
            WallTextureRandomisation,
            RobotWireRandomisation,
            JointPDRandomisation,
            BrickFrictionRandomisation,
            BrickMassRandomisation,
        )

        self._app_utils = app_utils
        self._sim_manager = SimulationManager

        # Setup 60 Hz physics
        SimulationManager.setup_simulation(dt=1.0 / 60.0, device="cuda")

        self.world_interface = SO101WorldInterface(
            robot_prim_path=ROBOT_PRIM_PATH,
            exclude_prim_paths=[
                ROBOT_PRIM_PATH, RED_BRICK_PRIM_PATH, BLUE_BRICK_PRIM_PATH,
                WALLS_PRIM_PATH, WALL_RIGHT_PRIM_PATH,
            ],
            search_box_min=[-10.0, -10.0, -10.0],
            search_box_max=[10.0, 10.0, 10.0],
            safety_margin=0.01,
        )

        eff_brick_pos_min = self.brick_pos_min if self.brick_pos_min is not None else (
            FULL_WORKSPACE_POS_MIN if self.full_workspace else None
        )
        eff_brick_pos_max = self.brick_pos_max if self.brick_pos_max is not None else (
            FULL_WORKSPACE_POS_MAX if self.full_workspace else None
        )
        eff_bin_pos_min = self.bin_pos_min if self.bin_pos_min is not None else (
            FULL_WORKSPACE_POS_MIN if self.full_workspace else None
        )
        eff_bin_pos_max = self.bin_pos_max if self.bin_pos_max is not None else (
            FULL_WORKSPACE_POS_MAX if self.full_workspace else None
        )
        eff_margin = self.brick_bin_margin if self.brick_bin_margin is not None else (
            DEFAULT_BRICK_BIN_CLEARANCE if self.full_workspace else None
        )
        eff_reach_radius = self.max_reach_radius if self.max_reach_radius is not None else (
            FULL_WORKSPACE_MAX_RADIUS if self.full_workspace else None
        )

        if self.randomize:
            self.randomizers = []

            # 1. Lego Brick Randomizer - Parse active rotation modes (array/list or string)
            active_modes = set()
            if self.brick_rot is not None:
                if isinstance(self.brick_rot, (list, tuple)) or (hasattr(self.brick_rot, "__iter__") and not isinstance(self.brick_rot, str)):
                    active_modes = {str(item).strip().lower() for item in self.brick_rot if str(item).strip()}
                elif isinstance(self.brick_rot, str):
                    s = self.brick_rot.strip().lower()
                    active_modes = {item.strip() for item in s.split(",") if item.strip()}

            active_modes.discard("none")

            if "full" in active_modes:
                x_choices = None
                y_choices = None
                z_range = (0.0, 360.0)
            else:
                x_choices = [0.0, 90.0, 180.0, 270.0] if "xrot" in active_modes else [0.0]
                y_choices = [0.0, 90.0, 180.0, 270.0] if "yrot" in active_modes else [0.0]
                z_range = (0.0, 360.0) if "yaw" in active_modes else (0.0, 0.0)

            brick_rand_kwargs = {
                "brick_prim_path": RED_BRICK_PRIM_PATH,
                "x_rot_choices": x_choices,
                "y_rot_choices": y_choices,
                "z_rot_range": z_range,
                "randomize_color": self.randomize_color,
                "randomize_pos": self.randomize_brick_pos,
                "debug_draw": self.debug_draw,
                "stratify": self.stratify_brick_pos,
                "grid_cells_x": self.grid_cells_x,
                "grid_cells_y": self.grid_cells_y,
                "stratify_yaw": self.stratify_yaw,
                "num_yaw_bins": self.num_yaw_bins,
                "stratify_rot": self.stratify_rot,
                "stratify_yrot": self.stratify_yrot,
                "max_reach_radius": eff_reach_radius,
            }
            if eff_brick_pos_min is not None:
                brick_rand_kwargs["pos_min"] = eff_brick_pos_min
            if eff_brick_pos_max is not None:
                brick_rand_kwargs["pos_max"] = eff_brick_pos_max
            self.randomizers.append(LegoBrickRandomisation(**brick_rand_kwargs))

            # 2. Bin Randomizer
            if self.randomize_bin or self.stratify_bin_pos:
                bin_rand_kwargs = {
                    "bin_prim_path": BIN_PRIM_PATH,
                    "debug_draw": self.debug_draw,
                    "stratify": self.stratify_bin_pos,
                    "grid_cells_x": self.bin_grid_cells_x,
                    "grid_cells_y": self.bin_grid_cells_y,
                    "max_reach_radius": eff_reach_radius,
                }
                if eff_bin_pos_min is not None:
                    bin_rand_kwargs["pos_min"] = eff_bin_pos_min
                if eff_bin_pos_max is not None:
                    bin_rand_kwargs["pos_max"] = eff_bin_pos_max
                if self.bin_z_rot_range is not None:
                    bin_rand_kwargs["z_rot_range"] = self.bin_z_rot_range
                self.randomizers.append(BinRandomisation(**bin_rand_kwargs))

            # 3. Tabletop Lighting Randomizer
            if self.randomize_lighting:
                self.randomizers.append(TabletopLightingRandomisation(default_state=self.lighting_state))

            # 4. Tabletop Texture Randomizer
            if self.randomize_table:
                self.randomizers.append(TabletopTextureRandomisation())

            # 5. Wall Texture Randomizer
            if self.randomize_walls:
                self.randomizers.append(WallTextureRandomisation())

            # 6. Robot Wire / Cable Randomizer
            if self.randomize_wires:
                self.randomizers.append(RobotWireRandomisation())

            # 7. Joint PD Stiffness, Damping & Gripper Max Force Randomizer
            if self.randomize_pd:
                self.randomizers.append(
                    JointPDRandomisation(
                        stiffness_scale_range=self.pd_stiffness_scale_range,
                        damping_scale_range=self.pd_damping_scale_range,
                        gripper_max_force_range=self.gripper_max_force_range,
                    )
                )

            # 8. Brick Friction Randomizer (with frictionCombineMode="min")
            if self.randomize_brick_friction:
                self.randomizers.append(
                    BrickFrictionRandomisation(
                        brick_prim_path=RED_BRICK_PRIM_PATH,
                        static_friction_range=self.brick_static_friction_range,
                        dynamic_friction_ratio_range=self.brick_dynamic_friction_ratio_range,
                        friction_combine_mode=self.brick_friction_combine_mode,
                    )
                )

            # 9. Brick Mass Randomizer
            if self.randomize_brick_mass:
                self.randomizers.append(
                    BrickMassRandomisation(
                        mass_range=self.brick_mass_range,
                    )
                )
        else:
            self.randomizers = []

        self.sim_env = LegoBrickPickPlaceEnv(
            simulation_app=self.simulation_app,
            world_interface=self.world_interface,
            enable_cameras=self.enable_cameras,
            enable_overhead=self.enable_overhead,
            enable_wrist=self.enable_wrist,
            randomizers=self.randomizers,
            brick_bin_margin=eff_margin,
        )
        self.sim_env.setup_scene()

        # Start simulation playback
        self._app_utils.play()
        self.simulation_app.update()
        self.sim_env.initialize_after_play()

    @property
    def articulation(self):
        """Returns the SO-101 Articulation prim wrapper."""
        return self.sim_env._articulation

    def is_brick_in_bin(
        self,
        margin: float = 0.005,
        brick_pos: Optional[np.ndarray] = None,
        bin_pos: Optional[np.ndarray] = None,
        bin_ori: Optional[np.ndarray] = None,
    ) -> bool:
        """Determines whether the target Lego brick is physically located inside the bin."""
        return self.sim_env.is_brick_in_bin(
            margin=margin,
            brick_pos=brick_pos,
            bin_pos=bin_pos,
            bin_ori=bin_ori,
        )

    def _get_obs(self) -> Dict[str, np.ndarray]:
        """Fetches raw observations from sensors and formats them into observation_space."""
        raw_obs = self.sim_env.get_observations()

        # Joint positions [6]
        q_pos = raw_obs.get("joint_positions", np.zeros(6, dtype=np.float32))
        q_pos = np.asarray(q_pos, dtype=np.float32).flatten()[:6]

        # Joint velocities [6]
        q_vel = raw_obs.get("joint_velocities", np.zeros(6, dtype=np.float32))
        q_vel = np.asarray(q_vel, dtype=np.float32).flatten()[:6]

        # Proprioceptive noise (applied to observations only, not physics)
        if self.randomize and self.randomize_proprio:
            if self.proprio_pos_noise_range > 0.0:
                q_pos = q_pos + self._proprio_rng.uniform(
                    -self.proprio_pos_noise_range, self.proprio_pos_noise_range, size=6
                ).astype(np.float32)
            q_pos = np.clip(q_pos + self._proprio_pos_bias, -np.pi, np.pi).astype(np.float32)
            if self.proprio_vel_noise_range > 0.0:
                q_vel = q_vel + self._proprio_rng.uniform(
                    -self.proprio_vel_noise_range, self.proprio_vel_noise_range, size=6
                ).astype(np.float32)

        ov_default_shape = (
            (self.img_size[0], self.img_size[1], 3)
            if self.img_size is not None
            else (*OVERHEAD_CROPPED_SHAPE, 3)
        )
        wr_default_shape = (
            (self.img_size[0], self.img_size[1], 3)
            if self.img_size is not None
            else (1080, 1920, 3)
        )

        # Overhead Camera Image
        ov_raw = raw_obs.get("overhead_rgb")
        if ov_raw is not None:
            if ov_raw.ndim == 3 and ov_raw.shape[-1] == 4:
                ov_raw = ov_raw[..., :3]
            if self.img_size is not None:
                ov_img = cv2.resize(ov_raw, (self.img_size[1], self.img_size[0]), interpolation=cv2.INTER_AREA)
            else:
                ov_img = ov_raw
        else:
            ov_img = np.zeros(ov_default_shape, dtype=np.uint8)

        # Wrist Camera Image
        wr_raw = raw_obs.get("wrist_rgb")
        if wr_raw is not None:
            if wr_raw.ndim == 3 and wr_raw.shape[-1] == 4:
                wr_raw = wr_raw[..., :3]
            if self.img_size is not None:
                wr_img = cv2.resize(wr_raw, (self.img_size[1], self.img_size[0]), interpolation=cv2.INTER_AREA)
            else:
                wr_img = wr_raw
        else:
            wr_img = np.zeros(wr_default_shape, dtype=np.uint8)

        return {
            "overhead_rgb": ov_img.astype(np.uint8),
            "wrist_rgb": wr_img.astype(np.uint8),
            "joint_positions": q_pos.astype(np.float32),
            "joint_velocities": q_vel.astype(np.float32),
        }

    def reset(
        self,
        *,
        seed: Optional[int] = None,
        options: Optional[Dict[str, Any]] = None,
    ) -> Tuple[Dict[str, np.ndarray], Dict[str, Any]]:
        """
        Resets environment to a new randomized episode state.
        Returns:
            obs: Dict matching self.observation_space
            info: Diagnostics dict
        """
        super().reset(seed=seed)
        if seed is not None:
            np.random.seed(seed)
            self._proprio_rng = np.random.default_rng(seed)
        self._current_step = 0
        self._episode_count += 1

        if self.randomize and self.randomize_proprio and self.proprio_pos_bias_range > 0.0:
            self._proprio_pos_bias = self._proprio_rng.uniform(
                -self.proprio_pos_bias_range, self.proprio_pos_bias_range, size=6
            ).astype(np.float32)
        else:
            self._proprio_pos_bias = np.zeros(6, dtype=np.float32)

        episode_id = options.get("episode_id", self._episode_count) if options else self._episode_count
        cell_idx = options.get("cell_idx", None) if options else None
        yaw_bin = options.get("yaw_bin", None) if options else None
        rot_bin = options.get("rot_bin", None) if options else None
        yrot_bin = options.get("yrot_bin", None) if options else None
        bin_cell_idx = options.get("bin_cell_idx", None) if options else None
        quadrant = options.get("quadrant", None) if options else None

        # Domain randomization (brick position, bin position, light intensity, arm home pose, and
        # optional stratified brick cell / yaw octant / X-rotation / Y-rotation / bin cell / quadrant bins)
        self.sim_env.reset_domain(
            episode_id=episode_id,
            cell_idx=cell_idx,
            yaw_bin=yaw_bin,
            rot_bin=rot_bin,
            yrot_bin=yrot_bin,
            bin_cell_idx=bin_cell_idx,
            quadrant=quadrant,
        )

        # Step physics a few frames to let objects settle on the tabletop
        for _ in range(10):
            self.simulation_app.update()
            if self.world_interface:
                self.world_interface.sync()

        obs = self._get_obs()

        from randomisation import LegoBrickRandomisation, BinRandomisation
        brick_rand = next((r for r in self.randomizers if isinstance(r, LegoBrickRandomisation)), None)
        bin_rand = next((r for r in self.randomizers if isinstance(r, BinRandomisation)), None)
        active_cell = getattr(brick_rand, "last_cell_idx", None) if brick_rand else None
        active_yaw_bin = getattr(brick_rand, "last_yaw_bin", None) if brick_rand else None
        active_yaw_deg = getattr(brick_rand, "last_yaw_deg", None) if brick_rand else None
        active_yaw_label = brick_rand.get_yaw_bin_label(active_yaw_bin) if (brick_rand and active_yaw_bin is not None) else None
        active_rot_bin = getattr(brick_rand, "last_rot_bin", None) if brick_rand else None
        active_rot_deg = getattr(brick_rand, "last_rot_deg", None) if brick_rand else None
        active_rot_label = brick_rand.get_rot_bin_label(active_rot_bin) if (brick_rand and active_rot_bin is not None) else None
        active_yrot_bin = getattr(brick_rand, "last_yrot_bin", None) if brick_rand else None
        active_yrot_label = brick_rand.get_yrot_bin_label(active_yrot_bin) if (brick_rand and active_yrot_bin is not None) else None
        active_bin_cell = getattr(bin_rand, "last_cell_idx", None) if bin_rand else None
        active_bin_cell_label = bin_rand.get_cell_label(active_bin_cell) if (bin_rand and active_bin_cell is not None) else None
        active_bin_yaw_deg = getattr(bin_rand, "last_yaw_deg", None) if bin_rand else None
        active_bin_pos = getattr(bin_rand, "last_pos", None) if bin_rand else None

        info = {
            "is_success": False,
            "episode": self._episode_count,
            "step": self._current_step,
            "cell_idx": active_cell,
            "yaw_bin": active_yaw_bin,
            "yaw_deg": active_yaw_deg,
            "yaw_label": active_yaw_label,
            "rot_bin": active_rot_bin,
            "rot_deg": active_rot_deg,
            "rot_label": active_rot_label,
            "yrot_bin": active_yrot_bin,
            "yrot_label": active_yrot_label,
            "bin_cell_idx": active_bin_cell,
            "bin_cell_label": active_bin_cell_label,
            "bin_yaw_deg": active_bin_yaw_deg,
            "bin_pos": active_bin_pos.tolist() if active_bin_pos is not None else None,
            "quadrant_bin": getattr(self.sim_env, "last_quadrant_bin", None),
            "quadrant_label": getattr(self.sim_env, "last_quadrant_label", None),
        }
        return obs, info

    def step(
        self, action: np.ndarray
    ) -> Tuple[Dict[str, np.ndarray], float, bool, bool, Dict[str, Any]]:
        """
        Executes one control step (decimated across physics sub-steps).

        Args:
            action: Command joint targets (6,) in radians.

        Returns:
            obs: Observation dict
            reward: 1.0 if brick is successfully in bin, 0.0 otherwise
            terminated: True if goal reached (brick inside bin)
            truncated: True if max_episode_steps exceeded
            info: Diagnostics dict
        """
        self._current_step += 1
        target_joints = np.asarray(action, dtype=np.float32).flatten()[:6]

        # Send target joint position commands to the SO-101 articulation
        self.sim_env._articulation.set_dof_position_targets(target_joints)

        # Step physics for `decimation` steps (e.g. 2 physics frames at 60 Hz = 30 Hz control)
        for _ in range(self.decimation):
            self.simulation_app.update()
            if self.world_interface:
                self.world_interface.sync()

        # Check task completion
        is_success = self.sim_env.is_brick_in_bin()

        reward = 1.0 if is_success else 0.0
        terminated = bool(is_success)
        truncated = bool(self._current_step >= self.max_episode_steps)

        obs = self._get_obs()
        info = {
            "is_success": is_success,
            "step": self._current_step,
            "episode": self._episode_count,
        }

        return obs, reward, terminated, truncated, info

    def get_object_poses(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        Returns world poses for target Lego brick and Bin:
            (brick_pos [3], brick_ori [4], bin_pos [3], bin_ori [4]) as float32 numpy arrays.
        """
        def _to_np(val):
            if hasattr(val, "cpu"):
                return val.cpu().numpy()
            elif hasattr(val, "numpy"):
                return val.numpy()
            return np.asarray(val)

        brick_pos_raw, brick_ori_raw = self.sim_env.lego_prims[0].get_world_poses()
        bin_pos_raw, bin_ori_raw = self.sim_env.bin_prim.get_world_poses()

        b_pos = _to_np(brick_pos_raw).flatten()[:3].astype(np.float32)
        b_ori = _to_np(brick_ori_raw).flatten()[:4].astype(np.float32)
        b_bin = _to_np(bin_pos_raw).flatten()[:3].astype(np.float32)
        b_bin_ori = _to_np(bin_ori_raw).flatten()[:4].astype(np.float32)

        return b_pos, b_ori, b_bin, b_bin_ori

    def get_articulation_targets(self) -> np.ndarray:
        """Returns the current commanded DOF position targets from the articulation (6,) float32."""
        targets = self.sim_env._articulation.get_dof_position_targets()
        if hasattr(targets, "cpu"):
            t_np = targets.cpu().numpy()
        elif hasattr(targets, "numpy"):
            t_np = targets.numpy()
        else:
            t_np = np.asarray(targets)
        return t_np.flatten()[:6].astype(np.float32)

    def render(self):
        """Returns visual frame if render_mode is 'rgb_array'."""
        if self.render_mode == "rgb_array":
            obs = self._get_obs()
            return obs.get("overhead_rgb")
        return None

    def close(self):
        """Cleanup handler."""
        pass


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Test SO-101 Gymnasium Environment Standalone")
    parser.add_argument("--headless", action="store_true", default=True, help="Run headless or GUI")
    parser.add_argument("--test-steps", type=int, default=20, help="Number of steps to test")
    cli_args, _ = parser.parse_known_args()

    print("\n--- Initializing SimulationApp for Gym Test ---")
    from isaacsim import SimulationApp
    sim_app = SimulationApp({"headless": cli_args.headless})

    print("\n--- Instantiating SO101LegoPickPlaceGymEnv ---")
    env = SO101LegoPickPlaceGymEnv(simulation_app=sim_app, decimation=2)

    print(f"Action Space:      {env.action_space}")
    print(f"Observation Space: {env.observation_space}")

    # 1. Test Reset
    print("\n--- Testing env.reset() ---")
    obs, info = env.reset()
    print(f"Reset returned:")
    print(f"  - Overhead RGB: shape={obs['overhead_rgb'].shape}, dtype={obs['overhead_rgb'].dtype}")
    print(f"  - Wrist RGB:    shape={obs['wrist_rgb'].shape}, dtype={obs['wrist_rgb'].dtype}")
    print(f"  - Joints:       shape={obs['joint_positions'].shape}, values={np.round(obs['joint_positions'], 3)}")
    print(f"  - Info:         {info}")

    assert obs["overhead_rgb"].shape == (224, 224, 3)
    assert obs["wrist_rgb"].shape == (224, 224, 3)
    assert obs["joint_positions"].shape == (6,)
    assert obs["joint_velocities"].shape == (6,)

    # 2. Test Step with hold-position action
    print(f"\n--- Testing env.step() for {cli_args.test_steps} steps ---")
    hold_action = obs["joint_positions"]  # Command current joint angles to hold steady

    for s in range(cli_args.test_steps):
        obs, reward, terminated, truncated, step_info = env.step(hold_action)
        if s % 5 == 0 or s == cli_args.test_steps - 1:
            print(f"  Step {step_info['step']:2d} | Reward: {reward:.1f} | Terminated: {terminated} | Truncated: {truncated}")

    print("\n[SUCCESS] SO101LegoPickPlaceGymEnv passed all Gymnasium interface tests!")

    env.close()
    sim_app.close()
