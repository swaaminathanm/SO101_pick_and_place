"""
Tabletop Texture Domain Randomizer for SO-101 Pick and Place.

Inherits from TextureRandomisation with real_mahogany_wood.png as the sole
supported tabletop texture, randomizing tint, roughness, and UV mapping.
"""

from pathlib import Path
from typing import Dict, Optional, Sequence, Tuple

from constants import WORKSPACE_BASE_PRIM_PATH
from .TextureRandomisation import TextureRandomisation


DEFAULT_TEXTURE_DIR: Path = Path(__file__).resolve().parents[2] / "assets" / "table_textures"
DEFAULT_MATERIAL_PATH: str = "/World/Looks/TabletopMaterial"

DEFAULT_TEXTURE_WEIGHTS: Dict[str, float] = {
    "real_mahogany_wood.png": 1.0,
}


class TabletopTextureRandomisation(TextureRandomisation):
    """
    Randomizes the tabletop surface texture, tint, roughness, and UV mapping
    on /World/Workspace/Base.
    """

    def __init__(
        self,
        table_prim_path: str = WORKSPACE_BASE_PRIM_PATH,
        material_path: str = DEFAULT_MATERIAL_PATH,
        texture_dir: Optional[Path | str] = None,
        texture_weights: Optional[Dict[str, float]] = None,
        brightness_range: Tuple[float, float] = (0.75, 1.25),
        channel_jitter_range: Tuple[float, float] = (0.92, 1.08),
        roughness_range: Tuple[float, float] = (0.25, 0.75),
        uv_scale_range: Tuple[float, float] = (2.5, 5.0),
        uv_rotations_deg: Sequence[float] = (0.0, 90.0, 180.0, 270.0),
        auto_setup: bool = True,
    ):
        super().__init__(
            prim_path=table_prim_path,
            material_path=material_path,
            texture_dir=texture_dir if texture_dir is not None else DEFAULT_TEXTURE_DIR,
            texture_weights=texture_weights if texture_weights is not None else DEFAULT_TEXTURE_WEIGHTS,
            brightness_range=brightness_range,
            channel_jitter_range=channel_jitter_range,
            roughness_range=roughness_range,
            uv_scale_range=uv_scale_range,
            uv_rotations_deg=uv_rotations_deg,
            log_prefix="TabletopTextureRandomisation",
            auto_setup=auto_setup,
        )
