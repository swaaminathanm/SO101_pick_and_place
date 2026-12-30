"""
Pick-and-place controller for the SO-101 manipulator using cuMotion RMPflow.
"""

import os
from enum import IntEnum
import numpy as np
from scipy.spatial.transform import Rotation as R
import warp as wp

from isaacsim.core.experimental.prims import Articulation
import isaacsim.robot_motion.experimental.motion_generation as mg
from isaacsim.robot_motion.cumotion import load_cumotion_robot, RmpFlowController
from motion.world_interface import SO101WorldInterface
from constants import LEGO_BRICK_HALF_EXTENTS, ROBOT_SHOULDER_XY


class PickPlacePhase(IntEnum):
    """
    Named execution phases for the SO-101 pick-and-place state machine:
      - INITIAL_POSITION (1): Pitches wrist downward to 90 deg [0, 0, 0, 1.5708, 0].
      - MOVE_ON_TOP_OF_BRICK (2): Moves directly on top of the brick (+25cm hover).
      - ORIENT_TO_BRICK_POS (3): Orients gripper to grasp target pose beside the brick.
      - LOWER_DOWNWARD_TO_GRASP (4): Lowers gripper vertically down to brick center height.
      - GRASP (5): Closes gripper jaw firmly onto the brick.
      - MOVE_TO_BIN (6): Navigates smoothly to hover on top of the bin center (+Z).
      - DESCEND (7): Lowers the grasped brick from the hover down into the bin opening.
      - DROP (8): Opens gripper jaw to release the brick into the bin.
      - RETRACT_HOME (9): Returns the robot arm to its default home posture [0, 0, 0, 0, 0].
    """
    INITIAL_POSITION = 1
    MOVE_ON_TOP_OF_BRICK = 2
    ORIENT_TO_BRICK_POS = 3
    LOWER_DOWNWARD_TO_GRASP = 4
    GRASP = 5
    MOVE_TO_BIN = 6
    DESCEND = 7
    DROP = 8
    RETRACT_HOME = 9


class SO101PickPlaceController:
    _GRIPPER_JOINT_NAME: str = "gripper"
    _TOOL_FRAME_NAME: str = "gripper_frame_link"

    # Gripper limits in radians: -10 deg close (-0.1745 rad), 100 deg open
    _OPEN_POS: float = 1.2
    _CLOSED_POS: float = -0.14

    _PRE_GRASP_OFFSET_Z: float = 0.08   # 8 cm above brick
    _BIN_OFFSET_Z: float = 0.085        # 8.5 cm vertical offset (+Z) on top of bin center (clear of 3.6 cm bin rim)
    _DESCEND_OFFSET_Z: float = 0.085    # unused when dropping directly from MOVE_TO_BIN
    _DROP_WRIST_FLEX_TILT_RAD: float = 0.35  # downward wrist_flex tilt (+20 deg) during DROP so brick slides off cleanly
    # Phase dwells (control steps @ 30 Hz). Moving phases advance on joint
    # convergence; these floors only guarantee a minimum settle time.
    _START_STEPS: int = 1               # INITIAL_POSITION: arm is already at the target
    _MOTION_STEPS: int = 3              # MOVE_ON_TOP / ORIENT / LOWER / MOVE_TO_BIN / RETRACT
    _GRASP_STEPS: int = 10              # minimum jaw closing dwell before lifting
    _RELEASE_STEPS: int = 4             # minimum jaw opening steps before checking angle
    _JOINT_CONVERGE_THRESH: float = 0.05 # 0.05 rad (~2.8 deg) tracking error
    _PHYSICS_DT: float = 1.0 / 60.0

    def __init__(
        self,
        articulation: Articulation,
        world_interface: SO101WorldInterface,
        config_dir: str | None = None,
        robot_prim_path: str = "/World/so101",
        half_width: float | None = None,
        closed_pos: float = _CLOSED_POS,
        gripper_max_effort: float = 1.2,
        bin_offset_z: float | None = None,
        descend_offset_z: float | None = None,
    ):
        self._articulation = articulation
        self._world_interface = world_interface
        self._robot_prim_path = robot_prim_path
        self._closed_pos = float(closed_pos)
        self._gripper_max_effort = float(gripper_max_effort)
        self._bin_offset_z = (
            float(bin_offset_z) if bin_offset_z is not None else self._BIN_OFFSET_Z
        )
        self._descend_offset_z = (
            float(descend_offset_z) if descend_offset_z is not None else self._DESCEND_OFFSET_Z
        )

        if config_dir is None:
            project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
            config_dir = os.path.join(project_root, "assets", "config")
        self._config_dir = config_dir

        self._cumotion_robot = None
        self._controller = None
        self._site_space = None
        self._finger_idx = None

        self._phase: PickPlacePhase = PickPlacePhase.INITIAL_POSITION
        self._step: int = 0
        self._t: float = 0.0
        self._is_initialized: bool = False
        self._phase_converged: dict[PickPlacePhase, bool] = {
            PickPlacePhase.INITIAL_POSITION: False,
            PickPlacePhase.MOVE_ON_TOP_OF_BRICK: False,
            PickPlacePhase.ORIENT_TO_BRICK_POS: False,
            PickPlacePhase.LOWER_DOWNWARD_TO_GRASP: False,
            PickPlacePhase.GRASP: False,
            PickPlacePhase.MOVE_TO_BIN: False,
            PickPlacePhase.DESCEND: False,
            PickPlacePhase.DROP: False,
            PickPlacePhase.RETRACT_HOME: False,
        }
        self._episode_id: int = 0
        self._grasp_lift_target: np.ndarray | None = None
        self._grasp_q_target: np.ndarray | None = None
        self._current_arm_target: np.ndarray = np.array([0.0, -0.3491, 0.6981, 1.5708, 0.0], dtype=np.float32)
        self._gripper_target: float = self._OPEN_POS
        self._base_T: np.ndarray = np.eye(4, dtype=np.float64)
        self._retract_lifted: bool = False
        self._retract_pan: float = 0.0

    @property
    def episode_id(self) -> int:
        """Returns the current episode ID."""
        return self._episode_id

    @property
    def phase(self) -> PickPlacePhase:
        """Returns the current execution phase enum."""
        return self._phase

    def is_phase_converged(self, phase: PickPlacePhase) -> bool:
        """Returns True if the specified phase has converged."""
        return self._phase_converged.get(phase, False)

    def initialize(self) -> None:
        """Initializes cuMotion robot description, RmpFlowController, and joint indices."""
        print("[SO101PickPlaceController] Initializing cuMotion RMPflow Controller...")

        # Load cuMotion robot configuration
        self._cumotion_robot = load_cumotion_robot(
            directory=self._config_dir,
            urdf_filename="robot.urdf",
            xrdf_filename="robot.xrdf",
        )
        tool_frames = self._cumotion_robot.robot_description.tool_frame_names()
        if not tool_frames:
            raise ValueError("No tool frames found in SO-101 robot description.")
        self._site_space = tool_frames
        print(f"[SO101PickPlaceController] Tool frame: {tool_frames[0]}")

        # Identify gripper joint index in articulation
        dof_names = self._articulation.dof_names
        if self._GRIPPER_JOINT_NAME in dof_names:
            self._finger_idx = dof_names.index(self._GRIPPER_JOINT_NAME)
            print(f"[SO101PickPlaceController] Gripper joint index: {self._finger_idx} ('{self._GRIPPER_JOINT_NAME}')")

            # Configure gripper max effort to gentle grip torque to prevent mesh penetration
            efforts = self._articulation.get_dof_max_efforts()
            eff_np = efforts.numpy().flatten() if hasattr(efforts, "numpy") else np.asarray(efforts).flatten()
            eff_np = np.copy(eff_np)
            eff_np[self._finger_idx] = self._gripper_max_effort
            self._articulation.set_dof_max_efforts(eff_np.tolist())
            print(f"[SO101PickPlaceController] Configured gripper max effort to {self._gripper_max_effort} N*m")
        else:
            raise ValueError(f"Gripper joint '{self._GRIPPER_JOINT_NAME}' not found in {dof_names}")

        # Create RmpFlowController referencing CumotionWorldInterface
        cwi = self._world_interface.world_interface
        if cwi is None:
            raise RuntimeError("SO101WorldInterface must be initialized before creating RmpFlowController.")

        self._controller = RmpFlowController(
            cumotion_robot=self._cumotion_robot,
            cumotion_world_interface=cwi,
            robot_joint_space=dof_names,
            robot_site_space=self._site_space,
            tool_frame=self._TOOL_FRAME_NAME,
        )

        # Cache robot base-to-world transform for FK convergence checks
        try:
            b_pos, b_ori = self._articulation.get_world_poses()
            bp = b_pos.cpu().numpy() if hasattr(b_pos, "cpu") else (b_pos.numpy() if hasattr(b_pos, "numpy") else np.asarray(b_pos))
            bo = b_ori.cpu().numpy() if hasattr(b_ori, "cpu") else (b_ori.numpy() if hasattr(b_ori, "numpy") else np.asarray(b_ori))
            w, x, y, z = np.asarray(bo, dtype=np.float64).flatten()[:4]
            self._base_T[:3, :3] = R.from_quat([x, y, z, w]).as_matrix()
            self._base_T[:3, 3] = np.asarray(bp, dtype=np.float64).flatten()[:3]
        except Exception:
            self._base_T = np.eye(4, dtype=np.float64)

        # Set initial gripper target to open (+100 degrees)
        self._set_gripper(self._OPEN_POS)

        self._is_initialized = True
        print("[SO101PickPlaceController] Controller initialized successfully.")

    def reset(self, episode_id: int | None = None) -> None:
        """Resets the state machine back to PickPlacePhase.INITIAL_POSITION."""
        if episode_id is not None:
            self._episode_id = episode_id
        elif self._episode_id == 0:
            self._episode_id = 1
        else:
            self._episode_id += 1
        self._phase = PickPlacePhase.INITIAL_POSITION
        self._step = 0
        self._t = 0.0
        self._phase_converged = {
            PickPlacePhase.INITIAL_POSITION: False,
            PickPlacePhase.MOVE_ON_TOP_OF_BRICK: False,
            PickPlacePhase.ORIENT_TO_BRICK_POS: False,
            PickPlacePhase.LOWER_DOWNWARD_TO_GRASP: False,
            PickPlacePhase.GRASP: False,
            PickPlacePhase.MOVE_TO_BIN: False,
            PickPlacePhase.DESCEND: False,
            PickPlacePhase.DROP: False,
            PickPlacePhase.RETRACT_HOME: False,
        }
        self._grasp_lift_target = None
        self._grasp_pos = None
        self._grasp_q_target = None
        self._current_arm_target = np.array([0.0, -0.3491, 0.6981, 1.5708, 0.0], dtype=np.float32)
        self._gripper_target = self._OPEN_POS
        self._retract_lifted = False
        self._retract_pan = 0.0

    def compute_gripper_pos_ori_for_grasp(
        self,
        brick_pos: np.ndarray,
        brick_ori: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """Computes hover and grasp poses for a yaw-only brick, tilting outward for far bricks."""
        w, x, y, z = brick_ori
        rot_matrix = R.from_quat([x, y, z, w]).as_matrix()
        b_x = rot_matrix[:, 0].astype(np.float64)

        # Radial direction & distance from shoulder pivot to brick
        dx = float(brick_pos[0]) - float(ROBOT_SHOULDER_XY[0])
        dy = float(brick_pos[1]) - float(ROBOT_SHOULDER_XY[1])
        dist = float(np.hypot(dx, dy))
        radial = (
            np.array([dx / dist, dy / dist, 0.0], dtype=np.float64)
            if dist > 1e-6
            else np.array([1.0, 0.0, 0.0], dtype=np.float64)
        )

        # Tilt gripper outward toward the brick when beyond comfortable straight-down reach
        tilt_deg = float(np.clip((dist - 0.23) / (0.38 - 0.23), 0.0, 1.0) * 55.0)
        rad = np.deg2rad(tilt_deg)
        z_gripper = np.sin(rad) * radial + np.cos(rad) * np.array([0.0, 0.0, -1.0], dtype=np.float64)
        z_gripper /= np.linalg.norm(z_gripper)

        # Align jaw-opening axis (x_gripper) with brick's thin axis (b_x) projected onto plane ⟂ z_gripper
        x_proj = b_x - np.dot(b_x, z_gripper) * z_gripper
        if np.linalg.norm(x_proj) < 1e-5:
            x_proj = -radial - np.dot(-radial, z_gripper) * z_gripper
        if np.dot(x_proj, -radial) < 0.0:
            x_proj = -x_proj
        x_gripper = x_proj / np.linalg.norm(x_proj)

        y_gripper = np.cross(z_gripper, x_gripper)
        y_gripper /= np.linalg.norm(y_gripper)
        x_gripper = np.cross(y_gripper, z_gripper)
        x_gripper /= np.linalg.norm(x_gripper)

        rot_gripper_mat = np.column_stack((x_gripper, y_gripper, z_gripper))
        qx, qy, qz, qw = R.from_matrix(rot_gripper_mat).as_quat()
        q_target = np.array([qw, qx, qy, qz], dtype=np.float32)

        # Center brick in the jaw gap: stat jaw is at x=0 in gripper_frame_link, mov jaw closes from -x.
        # 4.5 mm clearance avoids clipping stat jaw on descent while keeping mov jaw push minimal.
        pinch_half_extent = float(LEGO_BRICK_HALF_EXTENTS[0])
        clearance = 0.0045
        x_horiz = np.array([x_gripper[0], x_gripper[1], 0.0], dtype=np.float64)
        xh_norm = float(np.linalg.norm(x_horiz))
        if xh_norm > 1e-5:
            x_horiz /= xh_norm
        else:
            x_horiz = x_gripper
        grasp_pos = np.asarray(brick_pos, dtype=np.float64) + (pinch_half_extent + clearance) * x_horiz
        grasp_pos[2] = float(brick_pos[2]) - 0.001
        self._grasp_pos = np.array(grasp_pos, dtype=np.float32)

        hover_height = float(LEGO_BRICK_HALF_EXTENTS[2]) + 0.05
        target_pos = grasp_pos - hover_height * z_gripper

        return np.array(target_pos, dtype=np.float32), q_target

    def _make_setpoint(self, position: np.ndarray, orientation: np.ndarray) -> mg.RobotState:
        return mg.RobotState(
            sites=mg.SpatialState.from_name(
                spatial_space=self._site_space,
                positions=([self._TOOL_FRAME_NAME], wp.array([position.tolist()], dtype=wp.float32)),
                orientations=([self._TOOL_FRAME_NAME], wp.array([orientation.tolist()], dtype=wp.float32)),
            ),
        )

    def _estimated_state(self) -> mg.RobotState:
        names = self._articulation.dof_names
        return mg.RobotState(
            joints=mg.JointState.from_name(
                robot_joint_space=names,
                positions=(names, self._articulation.get_dof_positions()),
                velocities=(names, self._articulation.get_dof_velocities()),
            )
        )

    def _set_gripper(self, pos: float) -> None:
        self._gripper_target = float(pos)

    def get_arm_positions(self) -> np.ndarray:
        """Returns the current positions of the 5 arm DOFs as a 1D numpy array."""
        curr_dofs = self._articulation.get_dof_positions()
        curr_np = (
            curr_dofs.cpu().numpy()
            if hasattr(curr_dofs, "cpu")
            else (curr_dofs.numpy() if hasattr(curr_dofs, "numpy") else np.asarray(curr_dofs))
        )
        return curr_np.flatten()[:5]

    def get_joint_error(self, desired_arm_positions: np.ndarray) -> float:
        """
        Computes the maximum absolute error across all 5 arm DOFs.

        Args:
            desired_arm_positions: Target positions for the arm DOFs.

        Returns:
            float: Maximum tracking error in radians.
        """
        curr_arm = self.get_arm_positions()
        des_np = np.asarray(desired_arm_positions).flatten()[:5]
        return float(np.max(np.abs(curr_arm - des_np)))

    def get_tool_world_pos(self) -> np.ndarray:
        """Computes world-frame [x, y, z] position of gripper_frame_link via FK."""
        curr_arm = self.get_arm_positions().astype(np.float64)
        tool_base = np.asarray(
            self._cumotion_robot.kinematics.position(curr_arm, self._TOOL_FRAME_NAME),
            dtype=np.float64,
        ).flatten()[:3]
        return self._base_T[:3, :3] @ tool_base + self._base_T[:3, 3]

    def _is_rmp_phase_converged(
        self,
        desired_arm_positions: np.ndarray,
        target_world_pos: np.ndarray,
        pos_tol: float = 0.015,
        max_steps: int = 75,
        joint_err_thresh: float | None = None,
    ) -> bool:
        """
        Checks both joint velocity settling (joint_err) and end-effector 3D proximity
        so RMPflow phases do not exit prematurely when accelerating or near obstacles.
        """
        if self._step >= max_steps:
            return True
        if self._step < self._MOTION_STEPS:
            return False
        err_thresh = self._JOINT_CONVERGE_THRESH if joint_err_thresh is None else float(joint_err_thresh)
        if self.get_joint_error(desired_arm_positions) >= err_thresh:
            return False
        tool_pos = self.get_tool_world_pos()
        tgt = np.asarray(target_world_pos, dtype=np.float64).flatten()[:3]
        return float(np.linalg.norm(tool_pos - tgt)) <= pos_tol

    def _step_initial_position(self, brick_pos: np.ndarray, brick_ori: np.ndarray) -> None:
        """
        Phase INITIAL_POSITION (1):
        Pitches the gripper down [0, 0, 0, 1.5708, 0].
        """
        target_joints = np.array([0.0, -0.3491, 0.6981, 1.5708, 0.0], dtype=np.float32)

        if self._step == 0:
            print(f"\n==================== [Episode {self._episode_id} | Phase: {self._phase.name}] ====================")
            print(f"  Target Joints (Downward): {np.round(target_joints, 4).tolist()} (Pitch DOWN 90 deg)")
            print(f"  Gripper Jaw State:        FULL OPEN (+100.0 deg)")
            print(f"========================================================================================\n")

        self._current_arm_target = target_joints

        self._t += self._PHYSICS_DT
        self._step += 1

        joint_err = self.get_joint_error(target_joints)
        curr_arm = self.get_arm_positions()

        if (self._step >= self._START_STEPS and joint_err < 0.06) or self._step >= 15:
            self._phase_converged[PickPlacePhase.INITIAL_POSITION] = True
            print(f">>> [Episode {self._episode_id} | {self._phase.name} CONVERGED at Step {self._step}!] Gripper oriented downward at initial position.")
            print(f"    Joint positions: {np.round(curr_arm, 3)} (joint error: {joint_err:.4f} rad)")
            print(f"    >>> Transitioning to Phase: {PickPlacePhase.MOVE_ON_TOP_OF_BRICK.name} (Moving on top of brick)...\n")
            self._phase = PickPlacePhase.MOVE_ON_TOP_OF_BRICK
            self._step = 0
            self._t = 0.0

    def _step_move_on_top_of_brick(self, brick_pos: np.ndarray, brick_ori: np.ndarray) -> None:
        """
        Phase MOVE_ON_TOP_OF_BRICK (2):
        Moves the gripper directly on top of the brick with height, oriented downward.
        """
        high_z_offset = 0.09  # meters above the brick (clears bin rim within reachable envelope)
        target_pos = np.array([brick_pos[0], brick_pos[1], brick_pos[2] + high_z_offset], dtype=np.float32)

        rot_down = R.from_euler("y", np.pi)  # 180 deg pitch points gripper straight down (-Z)
        qx, qy, qz, qw = rot_down.as_quat()
        q_target = np.array([qw, qx, qy, qz], dtype=np.float32)

        if self._step == 0:
            print(f"\n==================== [Episode {self._episode_id} | Phase: {self._phase.name}] ====================")
            print(f"  Target Pose (On Top of Brick): [{target_pos[0]:.4f}, {target_pos[1]:.4f}, {target_pos[2]:.4f}] (Height +{high_z_offset*100:.0f}cm)")
            print(f"  Gripper Jaw State:             FULL OPEN (+100.0 deg)")
            print(f"========================================================================================\n")

            self._current_setpoint = self._make_setpoint(target_pos, q_target)

            if not self._controller.reset(self._estimated_state(), self._current_setpoint, t=0.0):
                raise RuntimeError("[SO101PickPlaceController] RmpFlowController reset failed.")
            self._t = 0.0

        desired = self._controller.forward(self._estimated_state(), self._current_setpoint, self._t)
        desired_joint_pos = None
        if desired is not None and desired.joints.positions is not None:
            desired_joint_pos = np.asarray(desired.joints.positions).flatten()[:5]
            self._current_arm_target = desired_joint_pos.astype(np.float32)

        self._t += self._PHYSICS_DT
        self._step += 1

        if desired_joint_pos is not None:
            if self._is_rmp_phase_converged(
                desired_joint_pos,
                target_pos,
                pos_tol=0.05,
                max_steps=60,
                joint_err_thresh=0.15,
            ):
                self._phase_converged[PickPlacePhase.MOVE_ON_TOP_OF_BRICK] = True
                print(f">>> [Episode {self._episode_id} | {self._phase.name} CONVERGED at Step {self._step}!] Gripper reached top of brick.")
                print(f"    >>> Transitioning to Phase: {PickPlacePhase.ORIENT_TO_BRICK_POS.name} (Orienting to brick position)...\n")
                self._phase = PickPlacePhase.ORIENT_TO_BRICK_POS
                self._step = 0
                self._t = 0.0

    def _step_orient_to_brick_pos(self, brick_pos: np.ndarray, brick_ori: np.ndarray) -> None:
        """
        Phase ORIENT_TO_BRICK_POS (3):
        Orients the gripper to the grasp target pose beside the brick.
        """
        
        if self._step == 0:
            
            self._grasp_lift_target, self._grasp_q_target = self.compute_gripper_pos_ori_for_grasp(brick_pos, brick_ori)

            self._current_setpoint = self._make_setpoint(self._grasp_lift_target, self._grasp_q_target)
            
            if not self._controller.reset(self._estimated_state(), self._current_setpoint, t=0.0):
                raise RuntimeError("[SO101PickPlaceController] RmpFlowController reset failed.")
            
            self._t = 0.0

            print(f"==================== [Episode {self._episode_id} | Phase: {self._phase.name}] ====================")
            print(f"  Target Pose:           [{self._grasp_lift_target[0]:.4f}, {self._grasp_lift_target[1]:.4f}, {self._grasp_lift_target[2]:.4f}]")
            print(f"  Gripper Jaw State:     FULL OPEN (+100.0 deg)")
            print(f"========================================================================================\n")

        desired = self._controller.forward(self._estimated_state(), self._current_setpoint, self._t)
        desired_joint_pos = None
        if desired is not None and desired.joints.positions is not None:
            desired_joint_pos = np.asarray(desired.joints.positions).flatten()[:5]
            self._current_arm_target = desired_joint_pos.astype(np.float32)

        self._t += self._PHYSICS_DT
        self._step += 1

        if desired_joint_pos is not None:
            joint_err = self.get_joint_error(desired_joint_pos)
            curr_arm = self.get_arm_positions()

            if (
                not self.is_phase_converged(PickPlacePhase.ORIENT_TO_BRICK_POS)
                and self._is_rmp_phase_converged(desired_joint_pos, self._grasp_lift_target, pos_tol=0.015, max_steps=60)
            ):
                self._phase_converged[PickPlacePhase.ORIENT_TO_BRICK_POS] = True
                print(f">>> [Episode {self._episode_id} | {self._phase.name} CONVERGED at Step {self._step}!] Gripper oriented to brick grasp target!")
                print(f"    Joint positions: {np.round(curr_arm, 3)} (joint error: {joint_err:.4f} rad)")
                print(f"    >>> Transitioning to Phase: {PickPlacePhase.LOWER_DOWNWARD_TO_GRASP.name} (Lowering downward to grasp)...\n")
                self._phase = PickPlacePhase.LOWER_DOWNWARD_TO_GRASP
                self._step = 0
                self._t = 0.0
            elif self._step % 10 == 0 and not self.is_phase_converged(PickPlacePhase.ORIENT_TO_BRICK_POS):
                print(f"  [Episode {self._episode_id} | {self._phase.name} Step {self._step:2d}] Orienting to brick position... Joint error: {joint_err:.3f} rad | Arm: {np.round(curr_arm, 2)}")

    def _step_lower_downward_to_grasp(self, brick_pos: np.ndarray, brick_ori: np.ndarray) -> None:
        """
        Phase LOWER_DOWNWARD_TO_GRASP (4):
        Lowers the gripper to center from the previous position.
        """

        if self._step == 0:
            if self._grasp_pos is not None:
                self._grasp_lift_target = self._grasp_pos.copy()
            else:
                self._grasp_lift_target[2] = brick_pos[2]

            self._current_setpoint = self._make_setpoint(self._grasp_lift_target, self._grasp_q_target)
            
            if not self._controller.reset(self._estimated_state(), self._current_setpoint, t=0.0):
                raise RuntimeError("[SO101PickPlaceController] RmpFlowController reset failed.")
            
            self._t = 0.0

            print(f"==================== [Episode {self._episode_id} | Phase: {self._phase.name}] ====================")
            print(f"  Target Pose (Center):  [{self._grasp_lift_target[0]:.4f}, {self._grasp_lift_target[1]:.4f}, {self._grasp_lift_target[2]:.4f}]")
            print(f"  Gripper Jaw State:     FULL OPEN (+100.0 deg)")
            print(f"========================================================================================\n")

        desired = self._controller.forward(self._estimated_state(), self._current_setpoint, self._t)
        desired_joint_pos = None
        if desired is not None and desired.joints.positions is not None:
            desired_joint_pos = np.asarray(desired.joints.positions).flatten()[:5]
            self._current_arm_target = desired_joint_pos.astype(np.float32)

        self._t += self._PHYSICS_DT
        self._step += 1

        if desired_joint_pos is not None:
            joint_err = self.get_joint_error(desired_joint_pos)
            curr_arm = self.get_arm_positions()

            if (
                not self.is_phase_converged(PickPlacePhase.LOWER_DOWNWARD_TO_GRASP)
                and self._is_rmp_phase_converged(desired_joint_pos, self._grasp_lift_target, pos_tol=0.006, max_steps=60)
            ):
                self._phase_converged[PickPlacePhase.LOWER_DOWNWARD_TO_GRASP] = True
                print(f">>> [Episode {self._episode_id} | {self._phase.name} CONVERGED at Step {self._step}!] Gripper lowered to center position!")
                print(f"    Joint positions: {np.round(curr_arm, 3)} (joint error: {joint_err:.4f} rad)")
                print(f"    >>> Transitioning to Phase: {PickPlacePhase.GRASP.name} (Closing gripper onto brick)...\n")
                self._phase = PickPlacePhase.GRASP
                self._step = 0
                self._t = 0.0
            elif self._step % 10 == 0 and not self.is_phase_converged(PickPlacePhase.LOWER_DOWNWARD_TO_GRASP):
                print(f"  [Episode {self._episode_id} | {self._phase.name} Step {self._step:2d}] Lowering to center... Joint error: {joint_err:.3f} rad | Arm: {np.round(curr_arm, 2)}")

    def _step_grasp(self, brick_pos: np.ndarray, brick_ori: np.ndarray) -> None:
        """
        Phase GRASP (5):
        Closes the gripper jaw firmly onto the object while maintaining the arm at the grasp target.
        """
        dofs = self._articulation.get_dof_positions()
        dofs_np = (
            dofs.cpu().numpy()
            if hasattr(dofs, "cpu")
            else (dofs.numpy() if hasattr(dofs, "numpy") else np.asarray(dofs))
        )
        grip_angle = float(dofs_np.flatten()[self._finger_idx]) if self._finger_idx is not None else 0.0

        if self._step == 0:
            self._grasp_start_angle = grip_angle
            print(f"==================== [Episode {self._episode_id} | Phase: {self._phase.name}] ====================")
            print(f"  Target:             Red Lego Brick")
            print(f"  Gripper Jaw Target: {np.degrees(self._closed_pos):.1f} deg ({self._closed_pos:.3f} rad)")
            print(f"  Gripper Max Effort: {self._gripper_max_effort:.1f} N*m")
            print(f"========================================================================================\n")

        # Ramp gripper smoothly toward closed position so the jaw doesn't snap and pop the brick
        ramp_steps = max(1, self._GRASP_STEPS - 2)
        alpha = min(1.0, float(self._step + 1) / float(ramp_steps))
        grip_target = (1.0 - alpha) * self._grasp_start_angle + alpha * float(self._closed_pos)
        self._set_gripper(grip_target)

        self._t += self._PHYSICS_DT
        self._step += 1

        # Wait until jaw has closed onto the brick (not just fixed steps) before lifting
        vels = self._articulation.get_dof_velocities()
        vels_np = (
            vels.cpu().numpy()
            if hasattr(vels, "cpu")
            else (vels.numpy() if hasattr(vels, "numpy") else np.asarray(vels))
        )
        grip_vel = float(vels_np.flatten()[self._finger_idx]) if self._finger_idx is not None else 0.0

        jaw_closed = grip_angle <= float(self._closed_pos) + 0.06 or (
            self._step >= self._GRASP_STEPS and abs(grip_vel) < 0.04
        )
        if ((self._step >= 10 and jaw_closed) or self._step >= 18) and not self.is_phase_converged(PickPlacePhase.GRASP):
            self._phase_converged[PickPlacePhase.GRASP] = True
            print(f">>> [Episode {self._episode_id} | {self._phase.name} CONVERGED at Step {self._step}!] Object firmly gripped!")
            print(f"    Gripper joint angle: {np.degrees(grip_angle):.1f} deg ({grip_angle:.3f} rad)")
            print(f"    >>> Transitioning to Phase: {PickPlacePhase.MOVE_TO_BIN.name} (Moving on top of bin center)...\n")
            self._phase = PickPlacePhase.MOVE_TO_BIN
            self._step = 0
            self._t = 0.0
        elif self._step % 10 == 0 and not self.is_phase_converged(PickPlacePhase.GRASP):
            print(f"  [Episode {self._episode_id} | {self._phase.name} Step {self._step:2d}] Gripper closing... Angle: {np.degrees(grip_angle):.1f} deg")

    @staticmethod
    def _compute_bin_drop_quat(bin_center: np.ndarray, tilt_deg: float = 25.0) -> np.ndarray:
        """Computes a 5-DOF-reachable gripper quaternion [w, x, y, z] pitched forward toward the bin
        with y_gripper along the wrist_flex axis (wrist_roll = 0)."""
        dx = float(bin_center[0]) - float(ROBOT_SHOULDER_XY[0])
        dy = float(bin_center[1]) - float(ROBOT_SHOULDER_XY[1])
        norm = float(np.hypot(dx, dy))
        radial = (
            np.array([dx / norm, dy / norm, 0.0], dtype=np.float64)
            if norm > 1e-6
            else np.array([1.0, 0.0, 0.0], dtype=np.float64)
        )
        rad = np.deg2rad(tilt_deg)
        z_gripper = np.sin(rad) * radial + np.cos(rad) * np.array([0.0, 0.0, -1.0], dtype=np.float64)
        z_gripper /= np.linalg.norm(z_gripper)
        y_gripper = np.cross(np.array([0.0, 0.0, 1.0], dtype=np.float64), radial)
        y_gripper /= np.linalg.norm(y_gripper)
        x_gripper = np.cross(y_gripper, z_gripper)
        x_gripper /= np.linalg.norm(x_gripper)
        qx, qy, qz, qw = R.from_matrix(np.column_stack((x_gripper, y_gripper, z_gripper))).as_quat()
        return np.array([qw, qx, qy, qz], dtype=np.float32)

    def _step_move_to_bin(self, bin_pos: np.ndarray | None = None) -> None:
        """
        Phase MOVE_TO_BIN (6):
        Moves the grasped object with a +Z offset on top of the bin center using cuMotion RMPflow.
        """
        if bin_pos is None:
            bin_pos = np.array([0.25, 0.12, 0.05], dtype=np.float32)

        bin_center = np.asarray(bin_pos, dtype=np.float32).flatten()[:3]
        target_pos = np.array(
            [bin_center[0], bin_center[1], bin_center[2] + self._bin_offset_z],
            dtype=np.float32,
        )

        if self._grasp_q_target is not None:
            q_lift = self._grasp_q_target
        else:
            rot_down = R.from_euler("y", np.pi)
            qx, qy, qz, qw = rot_down.as_quat()
            q_lift = np.array([qw, qx, qy, qz], dtype=np.float32)
        q_drop = self._compute_bin_drop_quat(bin_center)

        if self._step == 0:
            self._move_to_bin_lifted = False
            tool_xy = self.get_tool_world_pos()[:2]
            self._lift_target_pos = np.array(
                [float(tool_xy[0]), float(tool_xy[1]), float(target_pos[2])],
                dtype=np.float32,
            )
            print(f"==================== [Episode {self._episode_id} | Phase: {self._phase.name}] ====================")
            print(f"  Target:            Bin Center (+Z offset: +{self._bin_offset_z*100.0:.1f} cm)")
            print(f"  Bin Center Pos:    [{bin_center[0]:.4f}, {bin_center[1]:.4f}, {bin_center[2]:.4f}]")
            print(f"  Target Pose:       [{target_pos[0]:.4f}, {target_pos[1]:.4f}, {target_pos[2]:.4f}]")
            print(f"  Gripper Jaw State: CLOSED ({np.degrees(self._closed_pos):.1f} deg)")
            print(f"========================================================================================\n")

            self._current_setpoint = self._make_setpoint(self._lift_target_pos, q_lift)

            if not self._controller.reset(self._estimated_state(), self._current_setpoint, t=0.0):
                raise RuntimeError("[SO101PickPlaceController] RmpFlowController reset failed.")
            self._t = 0.0

        if not self._move_to_bin_lifted and (
            self.get_tool_world_pos()[2] >= float(target_pos[2]) - 0.02 or self._step >= 25
        ):
            self._move_to_bin_lifted = True
            self._current_setpoint = self._make_setpoint(target_pos, q_drop)
            if not self._controller.reset(self._estimated_state(), self._current_setpoint, t=0.0):
                raise RuntimeError("[SO101PickPlaceController] RmpFlowController reset failed.")
            self._step = 0
            self._t = 0.0

        # Keep gripper firmly closed around the object
        self._set_gripper(self._closed_pos)

        desired = self._controller.forward(self._estimated_state(), self._current_setpoint, self._t)
        desired_joint_pos = None
        if desired is not None and desired.joints.positions is not None:
            desired_joint_pos = np.asarray(desired.joints.positions).flatten()[:5]
            self._current_arm_target = desired_joint_pos.astype(np.float32)

        self._t += self._PHYSICS_DT
        self._step += 1

        if desired_joint_pos is not None:
            joint_err = self.get_joint_error(desired_joint_pos)
            curr_arm = self.get_arm_positions()

            if (
                self._move_to_bin_lifted
                and not self.is_phase_converged(PickPlacePhase.MOVE_TO_BIN)
                and self._is_rmp_phase_converged(
                    desired_joint_pos,
                    target_pos,
                    pos_tol=0.04,
                    max_steps=55,
                    joint_err_thresh=0.20,
                )
            ):
                self._phase_converged[PickPlacePhase.MOVE_TO_BIN] = True
                print(f">>> [Episode {self._episode_id} | {self._phase.name} CONVERGED at Step {self._step}!] End-effector moved above bin center successfully!")
                print(f"    Joint positions: {np.round(curr_arm, 3)} (joint error: {joint_err:.4f} rad)")
                print(f"    >>> Transitioning to Phase: {PickPlacePhase.DROP.name} (Dropping brick from +{self._bin_offset_z*100.0:.1f} cm above bin)...\n")
                self._phase = PickPlacePhase.DROP
                self._step = 0
                self._t = 0.0
            elif self._step % 10 == 0 and not self.is_phase_converged(PickPlacePhase.MOVE_TO_BIN):
                print(f"  [Episode {self._episode_id} | {self._phase.name} Step {self._step:2d}] Moving on top of bin center... Joint error: {joint_err:.3f} rad | Arm: {np.round(curr_arm, 2)}")

    def _step_descend(self, bin_pos: np.ndarray | None = None) -> None:
        """
        Phase DESCEND (7):
        Lowers the grasped object from the bin hover down to the release height,
        keeping the grasp orientation, so the brick is dropped into the bin
        rather than from 20 cm above it.
        """
        if bin_pos is None:
            bin_pos = np.array([0.25, 0.12, 0.05], dtype=np.float32)

        bin_center = np.asarray(bin_pos, dtype=np.float32).flatten()[:3]
        target_pos = np.array(
            [bin_center[0], bin_center[1], bin_center[2] + self._descend_offset_z],
            dtype=np.float32,
        )

        if self._grasp_q_target is not None:
            q_target = self._grasp_q_target
        else:
            rot_down = R.from_euler("y", np.pi)
            qx, qy, qz, qw = rot_down.as_quat()
            q_target = np.array([qw, qx, qy, qz], dtype=np.float32)

        if self._step == 0:
            print(f"==================== [Episode {self._episode_id} | Phase: {self._phase.name}] ====================")
            print(f"  Target:            Bin opening (+{self._descend_offset_z*100.0:.1f} cm above bin center)")
            print(f"  Target Pose:       [{target_pos[0]:.4f}, {target_pos[1]:.4f}, {target_pos[2]:.4f}]")
            print(f"  Gripper Jaw State: CLOSED ({np.degrees(self._closed_pos):.1f} deg)")
            print(f"========================================================================================\n")

            self._current_setpoint = self._make_setpoint(target_pos, q_target)

            if not self._controller.reset(self._estimated_state(), self._current_setpoint, t=0.0):
                raise RuntimeError("[SO101PickPlaceController] RmpFlowController reset failed.")
            self._t = 0.0

        # Keep holding the object while lowering
        self._set_gripper(self._closed_pos)

        desired = self._controller.forward(self._estimated_state(), self._current_setpoint, self._t)
        desired_joint_pos = None
        if desired is not None and desired.joints.positions is not None:
            desired_joint_pos = np.asarray(desired.joints.positions).flatten()[:5]
            self._current_arm_target = desired_joint_pos.astype(np.float32)

        self._t += self._PHYSICS_DT
        self._step += 1

        if desired_joint_pos is not None:
            joint_err = self.get_joint_error(desired_joint_pos)
            curr_arm = self.get_arm_positions()

            if (
                not self.is_phase_converged(PickPlacePhase.DESCEND)
                and self._is_rmp_phase_converged(desired_joint_pos, target_pos, pos_tol=0.015, max_steps=60)
            ):
                self._phase_converged[PickPlacePhase.DESCEND] = True
                print(f">>> [Episode {self._episode_id} | {self._phase.name} CONVERGED at Step {self._step}!] Brick lowered to the bin opening.")
                print(f"    Joint positions: {np.round(curr_arm, 3)} (joint error: {joint_err:.4f} rad)")
                print(f"    >>> Transitioning to Phase: {PickPlacePhase.DROP.name} (Releasing object into bin)...\n")
                self._phase = PickPlacePhase.DROP
                self._step = 0
                self._t = 0.0
            elif self._step % 10 == 0 and not self.is_phase_converged(PickPlacePhase.DESCEND):
                print(f"  [Episode {self._episode_id} | {self._phase.name} Step {self._step:2d}] Lowering into bin... Joint error: {joint_err:.3f} rad | Arm: {np.round(curr_arm, 2)}")

    def _step_drop(self) -> None:
        """
        Phase DROP (8):
        Opens the gripper and pitches wrist_flex slightly downward so the brick slides cleanly off the jaw into the bin.
        """
        if self._step == 0:
            self._drop_hold_arm_target = self._current_arm_target.copy()
            self._drop_arm_target = self._current_arm_target.copy()
            self._drop_arm_target[3] += self._DROP_WRIST_FLEX_TILT_RAD
            print(f"==================== [Episode {self._episode_id} | Phase: {self._phase.name}] ====================")
            print(f"  Target:            Red Object")
            print(f"  Wrist Flex Tilt:   +{np.degrees(self._DROP_WRIST_FLEX_TILT_RAD):.1f} deg downward")
            print(f"  Gripper Jaw State: OPEN (+68.8 deg)")
            print(f"========================================================================================\n")

        self._set_gripper(self._OPEN_POS)
        # Wait 2 steps for jaw to unpinch, then tilt wrist downward so brick slides off stationary jaw
        self._current_arm_target = self._drop_hold_arm_target if self._step < 2 else self._drop_arm_target

        self._step += 1

        dofs = self._articulation.get_dof_positions()
        dofs_np = (
            dofs.cpu().numpy()
            if hasattr(dofs, "cpu")
            else (dofs.numpy() if hasattr(dofs, "numpy") else np.asarray(dofs))
        )
        grip_angle = float(dofs_np.flatten()[self._finger_idx]) if self._finger_idx is not None else self._OPEN_POS

        if (
            (self._step >= self._RELEASE_STEPS and grip_angle >= 0.55) or self._step >= 12
        ) and not self.is_phase_converged(PickPlacePhase.DROP):
            self._phase_converged[PickPlacePhase.DROP] = True
            print(f">>> [Episode {self._episode_id} | {self._phase.name} CONVERGED at Step {self._step}!] Object released (jaw={np.degrees(grip_angle):.1f} deg)!")
            print(f"    >>> Transitioning to Phase: {PickPlacePhase.RETRACT_HOME.name} (Retracting to default home posture)...\n")
            self._phase = PickPlacePhase.RETRACT_HOME
            self._step = 0
            self._t = 0.0
        elif self._step % 10 == 0 and not self.is_phase_converged(PickPlacePhase.DROP):
            print(f"  [Episode {self._episode_id} | {self._phase.name} Step {self._step:2d}] Releasing object... Jaw: {np.degrees(grip_angle):.1f} deg")

    def _step_retract_home(self) -> None:
        """
        Phase RETRACT_HOME (9):
        Lifts the open gripper clear above the bin rim at the current shoulder pan angle
        before retracting the robot arm back to its default home posture.
        """
        from constants import REAL_TO_SIM_JOINT_OFFSET_RAD, ROBOT_HOME_Q_RAD
        home_joints = np.asarray((ROBOT_HOME_Q_RAD + REAL_TO_SIM_JOINT_OFFSET_RAD)[:5], dtype=np.float32)

        if self._step == 0:
            self._retract_lifted = False
            self._retract_pan = float(self.get_arm_positions()[0])
            print(f"==================== [Episode {self._episode_id} | Phase: {self._phase.name}] ====================")
            print(f"  Target Posture:    {home_joints.tolist()} (Home Posture)")
            print(f"  Gripper State:     OPEN (+100.0 deg)")
            print(f"========================================================================================\n")

        curr_arm = self.get_arm_positions()
        if not self._retract_lifted:
            if self.get_tool_world_pos()[2] >= 0.17 or self._step >= 12:
                self._retract_lifted = True
            else:
                self._current_arm_target = np.array(
                    [self._retract_pan, -0.45, 0.25, 1.5708, 0.0],
                    dtype=np.float32,
                )

        if self._retract_lifted:
            self._current_arm_target = home_joints

        self._t += self._PHYSICS_DT
        self._step += 1

        joint_err = self.get_joint_error(home_joints)

        if (
            self._retract_lifted
            and self._step >= self._MOTION_STEPS
            and joint_err < self._JOINT_CONVERGE_THRESH
            and not self.is_phase_converged(PickPlacePhase.RETRACT_HOME)
        ):
            self._phase_converged[PickPlacePhase.RETRACT_HOME] = True
            print(f">>> [Episode {self._episode_id} | {self._phase.name} CONVERGED at Step {self._step}!] Arm returned to default home posture!")
            print(f"    Joint positions: {np.round(curr_arm, 3)} (joint error: {joint_err:.4f} rad)")
            print(f"    >>> Pick-and-place cycle complete!\n")
            self._step = 0
            self._t = 0.0
        elif self._step % 10 == 0 and not self.is_phase_converged(PickPlacePhase.RETRACT_HOME):
            print(f"  [Episode {self._episode_id} | {self._phase.name} Step {self._step:2d}] Retracting home... Joint error: {joint_err:.3f} rad | Arm: {np.round(curr_arm, 2)}")

    def step(self, brick_pos: np.ndarray, brick_ori: np.ndarray, bin_pos: np.ndarray | None = None) -> np.ndarray:
        """
        Executes one controller cycle and returns the 6-DoF target joint positions.
        Does NOT directly apply targets to the articulation, allowing external callers
        to decide when and whether to apply them.

        Returns:
            np.ndarray: Commanded joint target positions [pan, lift, elbow, w_flex, w_roll, gripper] (6,) in radians.
        """
        if not self._is_initialized:
            return np.zeros(6, dtype=np.float32)

        # Keep gripper fully open during Initial Position, Move On Top, Orient To Brick Pos, Lower Downward To Grasp, Drop, and Retract phases
        if self._phase in (
            PickPlacePhase.INITIAL_POSITION,
            PickPlacePhase.MOVE_ON_TOP_OF_BRICK,
            PickPlacePhase.ORIENT_TO_BRICK_POS,
            PickPlacePhase.LOWER_DOWNWARD_TO_GRASP,
            PickPlacePhase.DROP,
            PickPlacePhase.RETRACT_HOME,
        ):
            self._set_gripper(self._OPEN_POS)

        if self._phase == PickPlacePhase.INITIAL_POSITION:
            self._step_initial_position(brick_pos, brick_ori)
        elif self._phase == PickPlacePhase.MOVE_ON_TOP_OF_BRICK:
            self._step_move_on_top_of_brick(brick_pos, brick_ori)
        elif self._phase == PickPlacePhase.ORIENT_TO_BRICK_POS:
            self._step_orient_to_brick_pos(brick_pos, brick_ori)
        elif self._phase == PickPlacePhase.LOWER_DOWNWARD_TO_GRASP:
            self._step_lower_downward_to_grasp(brick_pos, brick_ori)
        elif self._phase == PickPlacePhase.GRASP:
            self._step_grasp(brick_pos, brick_ori)
        elif self._phase == PickPlacePhase.MOVE_TO_BIN:
            self._step_move_to_bin(bin_pos)
        elif self._phase == PickPlacePhase.DESCEND:
            self._step_descend(bin_pos)
        elif self._phase == PickPlacePhase.DROP:
            self._step_drop()
        elif self._phase == PickPlacePhase.RETRACT_HOME:
            self._step_retract_home()

        action = np.zeros(6, dtype=np.float32)
        action[:5] = self._current_arm_target
        action[5] = self._gripper_target
        return action

    def get_action(self, brick_pos: np.ndarray, brick_ori: np.ndarray, bin_pos: np.ndarray | None = None) -> np.ndarray:
        """Alias for step(brick_pos, brick_ori, bin_pos)."""
        return self.step(brick_pos, brick_ori, bin_pos)

