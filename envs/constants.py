"""
Constants for SO-101 pick-and-place simulation.
Pure Python definitions without Isaac Sim runtime dependencies to avoid circular imports.
"""

import numpy as np

# Prim Path Constants
ROBOT_PRIM_PATH = "/World/so101"
ROBOT_ARTICULATION_PATH = "/World/so101/Geometry/base_link"
WORKSPACE_PRIM_PATH = "/World/Workspace"
WORKSPACE_BASE_PRIM_PATH = "/World/Workspace/Base"
WALLS_PRIM_PATH = "/World/Walls"
WALL_RIGHT_PRIM_PATH = "/World/Walls/Wall_Right"
BIN_PRIM_PATH = "/World/Bin"
GROUND_PLANE_PRIM_PATH = "/World/GroundPlane"
DOME_LIGHT_PRIM_PATH = "/World/DomeLight"
CEILING_LIGHT_PRIM_PATH = "/World/Lighting/CeilingLight"
WINDOW_LIGHT_PRIM_PATH = "/World/Lighting/WindowSun"
RED_BRICK_PRIM_PATH = "/World/Legos/LegoBrick_Red"
BLUE_BRICK_PRIM_PATH = "/World/Legos/LegoBrick_Blue"

# Workspace Dimensions (meters): top of bottom table only (no mat)
WORKSPACE_HEIGHT: float = 0.0408     # Bottom table top surface elevation
WORKSPACE_LENGTH: float = 0.42       # Table footprint depth along X axis
WORKSPACE_WIDTH: float = 0.56        # Table footprint width along Y axis

MAT_HEIGHT: float = 0.0
WORKSPACE_BASE_HEIGHT: float = WORKSPACE_HEIGHT
BASE_COLOR: str = "#C19A6B"          # Bottom table surface color

# Wall Dimensions & Appearance (Wide Opposite Backdrop Wall Only)
WALL_HEIGHT: float = 0.55
WALL_THICKNESS: float = 0.015        # Wall thickness (1.5 cm)
WALL_OPPOSITE_WIDTH: float = 1.2     # Backdrop & table width along Y (1.2 m)
WALL_COLOR: str = "#FFFFFF"          # White wall

# Lego Brick Dimensions at scale 0.101 (~15.7 x 31.8 x 11.5 mm): [half_width (X), half_length (Y), half_height (Z)] (meters)
LEGO_BRICK_HALF_EXTENTS: np.ndarray = np.array([0.0078275, 0.0159075, 0.00573175], dtype=np.float32)
LEGO_BRICK_HALF_HEIGHT: float = 0.00573175

# Bin half-dimensions at scale 2/3: [half_length (X), half_width (Y), half_height (Z)] (meters)
# Mesh base size (assets/Bin.usd): [0.162, 0.108, 0.054] -> scaled at 2/3: [0.108, 0.072, 0.036]
BIN_HALF_EXTENTS: np.ndarray = np.array([0.054, 0.036, 0.018], dtype=np.float32)
BIN_HALF_LENGTH: float = 0.054
BIN_HALF_WIDTH: float = 0.036
BIN_HALF_HEIGHT: float = 0.018

# Full Robot-Reachable Shared Workspace Bounds (meters)
# Robot base is at [0.05, 0.0]; shoulder_pan axis is +0.0388 m along +X.
ROBOT_SHOULDER_XY: tuple[float, float] = (0.0888, 0.0)
FULL_WORKSPACE_POS_MIN: tuple[float, float, float] = (0.19, -0.16, WORKSPACE_HEIGHT)
FULL_WORKSPACE_POS_MAX: tuple[float, float, float] = (0.30, 0.16, WORKSPACE_HEIGHT)
FULL_WORKSPACE_MAX_RADIUS: float = 0.260
DEFAULT_BRICK_BIN_CLEARANCE: float = 0.03


