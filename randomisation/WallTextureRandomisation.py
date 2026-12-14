"""
Direct USD OmniPBR Wall Texture Domain Randomizer for SO-101 Pick and Place.

Randomizes the texture, tint, roughness, and world-space UV mapping on all
wall prims under /World/Walls using OmniPBR with world-space UV projection.
"""

from pathlib import Path
from typing import Dict, Optional, Sequence, Tuple

from envs.constants import WALLS_PRIM_PATH
from .TextureRandomisation import TextureRandomisation


DEFAULT_WALL_TEXTURE_DIR: Path = Path(__file__).resolve().parents[1] / "assets" / "wall_textures"
DEFAULT_WALL_MATERIAL_PATH: str = "/World/Looks/WallMaterial"

DEFAULT_WALL_TEXTURE_WEIGHTS: Dict[str, float] = {
    "real_offwhite_plaster.png": 0.40,
    "warm_cream_paint.png": 0.20,
    "cool_lightgrey_paint.png": 0.20,
    "pure_matte_white.png": 0.20,
}


class WallTextureRandomisation(TextureRandomisation):
    """
    Randomizes the texture, tint, roughness, and UV mapping on all wall prims
    under /World/Walls using OmniPBR with world-space UV projection.
    """

    def __init__(
        self,
        walls_prim_path: str = WALLS_PRIM_PATH,
        material_path: str = DEFAULT_WALL_MATERIAL_PATH,
        texture_dir: Optional[Path | str] = None,
        texture_weights: Optional[Dict[str, float]] = None,
        brightness_range: Tuple[float, float] = (0.70, 1.10),
        channel_jitter_range: Tuple[float, float] = (0.94, 1.06),
        roughness_range: Tuple[float, float] = (0.55, 0.95),
        uv_scale_range: Tuple[float, float] = (1.5, 4.0),
        uv_rotations_deg: Sequence[float] = (0.0, 90.0, 180.0, 270.0),
        auto_setup: bool = True,
    ):
        super().__init__(
            prim_path=walls_prim_path,
            material_path=material_path,
            texture_dir=texture_dir if texture_dir is not None else DEFAULT_WALL_TEXTURE_DIR,
            texture_weights=texture_weights if texture_weights is not None else DEFAULT_WALL_TEXTURE_WEIGHTS,
            brightness_range=brightness_range,
            channel_jitter_range=channel_jitter_range,
            roughness_range=roughness_range,
            uv_scale_range=uv_scale_range,
            uv_rotations_deg=uv_rotations_deg,
            log_prefix="WallTextureRandomisation",
            auto_setup=auto_setup,
        )
