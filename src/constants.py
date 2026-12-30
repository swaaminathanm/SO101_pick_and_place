"""
Single project-wide constants for SO-101 pick-and-place (real hardware & Isaac Sim).
Pure Python/NumPy definitions without Isaac Sim runtime dependencies.
"""

from pathlib import Path
from typing import Tuple

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent

# ==================== Shared (Real & Sim) ====================
WORKSPACE_HEIGHT: float = 0.0408     # Table top surface elevation (meters)

DEFAULT_OVERHEAD_CALIB_PATH: Path = PROJECT_ROOT / "out" / "camera_previews" / "overhead_camera_intrinsics.npz"
OVERHEAD_CROP_BOX: Tuple[int, int, int, int] = (488, 190, 1488, 1080)  # 1920x1080 undistorted (x1, y1, x2, y2)
OVERHEAD_CROPPED_SHAPE: Tuple[int, int] = (
    OVERHEAD_CROP_BOX[3] - OVERHEAD_CROP_BOX[1],
    OVERHEAD_CROP_BOX[2] - OVERHEAD_CROP_BOX[0],
)

# Brick sampling bounds (meters): [x, y, z] matching ~(150, 380)-(750, 750) in cropped overhead view
LEGO_WORKSPACE_POS_MIN: Tuple[float, float, float] = (0.110, -0.217, WORKSPACE_HEIGHT)
LEGO_WORKSPACE_POS_MAX: Tuple[float, float, float] = (0.282, 0.045, WORKSPACE_HEIGHT)

# Robot home joint pose (real calibrated space):
# [shoulder_pan, shoulder_lift, elbow_flex, wrist_flex, wrist_roll, gripper] (radians)
ROBOT_HOME_Q_RAD: np.ndarray = np.array(
    [-0.5600, -1.4937, 1.7944, 0.9129, -1.3894, -1.1362],
    dtype=np.float32,
)

# ==================== Real ====================
# Real bin zone in 1920x1080 undistorted pixels (x1, y1, x2, y2): (118, 150) to (362, 280) in cropped view.
REAL_BIN_ZONE_PX_FULL: Tuple[int, int, int, int] = (
    OVERHEAD_CROP_BOX[0] + 118,
    OVERHEAD_CROP_BOX[1] + 150,
    OVERHEAD_CROP_BOX[0] + 362,
    OVERHEAD_CROP_BOX[1] + 280,
)

# ==================== Sim ====================
# USD Prim Paths
ROBOT_PRIM_PATH = "/World/so101"
ROBOT_ARTICULATION_PATH = "/World/so101/Geometry/base_link"
WORKSPACE_BASE_PRIM_PATH = "/World/Workspace/Base"
WALLS_PRIM_PATH = "/World/Walls"
WALL_LEFT_PRIM_PATH = "/World/Walls/Wall_Left"
BIN_PRIM_PATH = "/World/Bin"
GROUND_PLANE_PRIM_PATH = "/World/GroundPlane"
DOME_LIGHT_PRIM_PATH = "/World/DomeLight"
CEILING_LIGHT_PRIM_PATH = "/World/Lighting/CeilingLight"
WINDOW_LIGHT_PRIM_PATH = "/World/Lighting/WindowSun"
RED_BRICK_PRIM_PATH = "/World/Legos/LegoBrick_Red"
BLUE_BRICK_PRIM_PATH = "/World/Legos/LegoBrick_Blue"

# Workspace & Wall Dimensions (meters)
WORKSPACE_LENGTH: float = 0.42       # Table footprint depth along X axis
WORKSPACE_WIDTH: float = 0.50        # Table footprint width along Y axis (-0.35 to +0.15 m)
MAT_HEIGHT: float = 0.0
WORKSPACE_BASE_HEIGHT: float = WORKSPACE_HEIGHT
BASE_COLOR: str = "#C19A6B"          # Bottom table surface color

WALL_HEIGHT: float = 0.55
WALL_THICKNESS: float = 0.015            # Wall thickness (1.5 cm)
WALL_OPPOSITE_WIDTH: float = 1.2         # Wall length along X (1.2 m)
WALL_ROBOT_CLEARANCE_POS_Y: float = 0.15 # Distance from robot center (y=0) to +Y (left) wall inner face (15 cm)
WORKSPACE_EXTENT_NEG_Y: float = 0.35     # Distance from robot center (y=0) to -Y (right) table edge (35 cm)
WALL_COLOR: str = "#FFFFFF"              # White wall

# Lego Brick Dimensions at scale 0.101 (~15.7 x 31.8 x 11.5 mm): [half_width (X), half_length (Y), half_height (Z)]
LEGO_BRICK_HALF_EXTENTS: np.ndarray = np.array([0.0078275, 0.0159075, 0.00573175], dtype=np.float32)
LEGO_BRICK_HALF_HEIGHT: float = 0.00573175

# Bin half-dimensions at scale 2/3: [half_length (X), half_width (Y), half_height (Z)]
# Mesh base size (assets/Bin.usd): [0.162, 0.108, 0.054] -> scaled at 2/3: [0.108, 0.072, 0.036]
BIN_HALF_EXTENTS: np.ndarray = np.array([0.054, 0.036, 0.018], dtype=np.float32)
BIN_HALF_LENGTH: float = 0.054
BIN_HALF_WIDTH: float = 0.036
BIN_HALF_HEIGHT: float = 0.018

# Reachability & Bin Placement Bounds (meters)
# Robot base is at [0.0, 0.0]; shoulder_pan axis is +0.0388 m along +X.
ROBOT_SHOULDER_XY: Tuple[float, float] = (0.0388, 0.0)
FULL_WORKSPACE_MAX_RADIUS: float = 0.260
DEFAULT_BRICK_BIN_CLEARANCE: float = 0.03

# Sim & Real bin position bounds: +/- 0.5 cm around (0.381, 0.019), matching y0=150 (~(118, 150)-(362, 280))
DEFAULT_BIN_POS_MIN: Tuple[float, float, float] = (0.376, 0.014, WORKSPACE_HEIGHT)
DEFAULT_BIN_POS_MAX: Tuple[float, float, float] = (0.386, 0.024, WORKSPACE_HEIGHT)

# Sim-only joint offset added to ROBOT_HOME_Q_RAD to align with URDF zero (straight +X, gripper clear above table)
REAL_TO_SIM_JOINT_OFFSET_RAD: np.ndarray = np.array(
    [0.5600, -0.0219, -0.2637, 0.0219, -0.1806, 0.9800],
    dtype=np.float32,
)
