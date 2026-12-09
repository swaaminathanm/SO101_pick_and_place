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
WORKSPACE_MAT_PRIM_PATH = "/World/Workspace/Mat"
WALLS_PRIM_PATH = "/World/Walls"
WALL_BACK_PRIM_PATH = "/World/Walls/Wall_Back"
WALL_FRONT_PRIM_PATH = "/World/Walls/Wall_Front"
WALL_RIGHT_PRIM_PATH = "/World/Walls/Wall_Right"
WALL_CEILING_PRIM_PATH = "/World/Walls/Wall_Ceiling"
BIN_PRIM_PATH = "/World/Bin"
GROUND_PLANE_PRIM_PATH = "/World/GroundPlane"
DOME_LIGHT_PRIM_PATH = "/World/DomeLight"
CEILING_LIGHT_PRIM_PATH = "/World/Lighting/CeilingLight"
WINDOW_LIGHT_PRIM_PATH = "/World/Lighting/WindowSun"
RED_BRICK_PRIM_PATH = "/World/Legos/LegoBrick_Red"
BLUE_BRICK_PRIM_PATH = "/World/Legos/LegoBrick_Blue"

# Workspace & Mat Dimensions (meters)
# Note: MAT_HEIGHT + WORKSPACE_BASE_HEIGHT == WORKSPACE_HEIGHT
WORKSPACE_HEIGHT: float = 0.05       # Total working surface elevation (5 cm)
WORKSPACE_LENGTH: float = 0.42       # Work mat depth along X axis
WORKSPACE_WIDTH: float = 0.56        # Work mat width along Y axis

MAT_HEIGHT: float = 0.0092           # Thickness of D00620 silicone work mat
WORKSPACE_BASE_HEIGHT: float = WORKSPACE_HEIGHT - MAT_HEIGHT

# Wall Dimensions & Appearance (Cardboard Box with Front Side Open)
WALL_HEIGHT: float = 0.55            # Cardboard box height (elevated slightly above arm standing straight up)
WALL_THICKNESS: float = 0.015        # Realistic cardboard thickness (1.5 cm)
WALL_COLOR: str = "#C19A6B"          # Classic kraft cardboard box brown

# Lego Brick Dimensions at scale 0.10: [half_width (X), half_length (Y), half_height (Z)] (meters)
LEGO_BRICK_HALF_EXTENTS: np.ndarray = np.array([0.00775, 0.01575, 0.005675], dtype=np.float32)
LEGO_BRICK_HALF_HEIGHT: float = 0.0057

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


