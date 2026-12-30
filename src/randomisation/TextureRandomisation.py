"""
Base USD OmniPBR Texture Domain Randomizer for SO-101 Pick and Place.

Provides a reusable OmniPBR material randomizer using world-space triplanar
UV projection (project_uvw=True) so textures tile isotropically in real-world
meters across any target USD Gprim(s).

Randomizes per episode:
  - Texture map selection (weighted or uniform over .png files in texture_dir)
  - Brightness and subtle RGB white-balance tint jitter
  - Surface roughness
  - World-space texture scale, rotation, and translation
"""

from pathlib import Path
from typing import Any, Dict, Optional, Sequence, Tuple
import numpy as np
from pxr import Gf, Sdf, Usd, UsdGeom, UsdShade

try:
    import isaacsim.core.experimental.utils.stage as stage_utils
except ImportError:
    import omni.usd as stage_utils


class TextureRandomisation:
    """
    Base class that randomizes surface texture, tint, roughness, and UV mapping
    on one or more target USD prims using OmniPBR with world-space UV projection.
    """

    def __init__(
        self,
        prim_path: str,
        material_path: str,
        texture_dir: Path | str,
        texture_weights: Optional[Dict[str, float]] = None,
        brightness_range: Tuple[float, float] = (0.75, 1.25),
        channel_jitter_range: Tuple[float, float] = (0.92, 1.08),
        roughness_range: Tuple[float, float] = (0.25, 0.75),
        uv_scale_range: Tuple[float, float] = (2.5, 5.0),
        uv_rotations_deg: Sequence[float] = (0.0, 90.0, 180.0, 270.0),
        log_prefix: Optional[str] = None,
        auto_setup: bool = True,
    ):
        self.prim_path = prim_path
        self.material_path = material_path
        self.texture_dir = Path(texture_dir)
        self.texture_weights = dict(texture_weights) if texture_weights is not None else {}
        self.brightness_range = brightness_range
        self.channel_jitter_range = channel_jitter_range
        self.roughness_range = roughness_range
        self.uv_scale_range = uv_scale_range
        self.uv_rotations_deg = tuple(float(r) for r in uv_rotations_deg)
        self.log_prefix = log_prefix or self.__class__.__name__

        self.texture_paths: list[Path] = sorted(self.texture_dir.glob("*.png"))
        if not self.texture_paths:
            raise FileNotFoundError(
                f"[{self.log_prefix}] No .png textures found in: {self.texture_dir}"
            )

        default_weight = 0.0 if self.texture_weights else (1.0 / len(self.texture_paths))
        weights = np.array(
            [self.texture_weights.get(p.name, default_weight) for p in self.texture_paths],
            dtype=np.float64,
        )
        if weights.sum() <= 0.0:
            raise ValueError(
                f"[{self.log_prefix}] texture_weights {self.texture_weights} matched none of {[p.name for p in self.texture_paths]}"
            )
        self._probs = weights / weights.sum()

        self._stage_ready = False
        self._shader: Optional[UsdShade.Shader] = None

        # Cached state from most recent step()
        self.last_texture_path: Optional[str] = None
        self.last_tint: Optional[Tuple[float, float, float]] = None
        self.last_roughness: Optional[float] = None
        self.last_uv_scale: Optional[float] = None
        self.last_uv_rotation_deg: Optional[float] = None
        self.last_uv_translation: Optional[Tuple[float, float]] = None

        if auto_setup:
            self.setup()

    def _get_stage(self) -> Optional[Usd.Stage]:
        try:
            if hasattr(stage_utils, "get_current_stage"):
                return stage_utils.get_current_stage()
            if hasattr(stage_utils, "get_context"):
                return stage_utils.get_context().get_stage()
        except Exception:
            pass
        return None

    def _resolve_target_prims(self, stage: Usd.Stage) -> list[Usd.Prim]:
        """Returns the target Gprim(s) at or under self.prim_path."""
        root = stage.GetPrimAtPath(self.prim_path)
        if not root or not root.IsValid():
            return []
        if root.IsA(UsdGeom.Gprim):
            return [root]
        return [p for p in Usd.PrimRange(root) if p.IsValid() and p.IsA(UsdGeom.Gprim)]

    def setup(self) -> bool:
        """Creates and binds an OmniPBR material onto the target prim(s)."""
        stage = self._get_stage()
        if stage is None:
            return False

        target_prims = self._resolve_target_prims(stage)
        if not target_prims:
            return False

        looks_path = str(Path(self.material_path).parent)
        if not stage.GetPrimAtPath(looks_path).IsValid():
            stage.DefinePrim(looks_path, "Scope")

        material = UsdShade.Material.Define(stage, self.material_path)
        shader = UsdShade.Shader.Define(stage, f"{self.material_path}/Shader")
        shader.CreateIdAttr("OmniPBR")
        shader.SetSourceAsset(Sdf.AssetPath("OmniPBR.mdl"), "mdl")
        shader.SetSourceAssetSubIdentifier("OmniPBR", "mdl")

        # Bind MDL surface/displacement/volume outputs
        mdl_out = material.CreateSurfaceOutput("mdl")
        mdl_out.ConnectToSource(shader.ConnectableAPI(), "out")
        disp_out = material.CreateDisplacementOutput("mdl")
        disp_out.ConnectToSource(shader.ConnectableAPI(), "out")
        vol_out = material.CreateVolumeOutput("mdl")
        vol_out.ConnectToSource(shader.ConnectableAPI(), "out")

        # Configure world-space triplanar UV projection so Cube prims tile cleanly
        shader.CreateInput("diffuse_texture", Sdf.ValueTypeNames.Asset).Set(
            Sdf.AssetPath(str(self.texture_paths[0]))
        )
        shader.CreateInput("diffuse_tint", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(1.0, 1.0, 1.0))
        shader.CreateInput("reflection_roughness_constant", Sdf.ValueTypeNames.Float).Set(0.45)
        shader.CreateInput("metallic_constant", Sdf.ValueTypeNames.Float).Set(0.0)
        shader.CreateInput("project_uvw", Sdf.ValueTypeNames.Bool).Set(True)
        shader.CreateInput("world_or_object", Sdf.ValueTypeNames.Bool).Set(True)
        shader.CreateInput("texture_scale", Sdf.ValueTypeNames.Float2).Set(Gf.Vec2f(3.0, 3.0))
        shader.CreateInput("texture_rotate", Sdf.ValueTypeNames.Float).Set(0.0)
        shader.CreateInput("texture_translate", Sdf.ValueTypeNames.Float2).Set(Gf.Vec2f(0.0, 0.0))

        for target_prim in target_prims:
            binding_api = UsdShade.MaterialBindingAPI.Apply(target_prim)
            binding_api.Bind(material, bindingStrength=UsdShade.Tokens.strongerThanDescendants)

        self._shader = shader
        self._stage_ready = True
        return True

    def step(self, **kwargs) -> Dict[str, Any]:
        """Samples and applies a randomized texture, tint, roughness, and UV transform."""
        if not self._stage_ready or self._shader is None:
            if not self.setup():
                return {}

        tex_idx = int(np.random.choice(len(self.texture_paths), p=self._probs))
        tex_path = self.texture_paths[tex_idx]

        brightness = float(np.random.uniform(*self.brightness_range))
        rgb_jitter = np.random.uniform(
            self.channel_jitter_range[0], self.channel_jitter_range[1], size=3
        )
        tint = np.clip(brightness * rgb_jitter, 0.4, 1.5)

        roughness = float(np.random.uniform(*self.roughness_range))
        uv_scale = float(np.random.uniform(*self.uv_scale_range))
        uv_rot = float(np.random.choice(self.uv_rotations_deg))
        if self.uv_scale_range[0] == self.uv_scale_range[1] and len(self.uv_rotations_deg) == 1:
            uv_tx, uv_ty = 0.0, 0.0
        else:
            uv_tx = float(np.random.uniform(0.0, 1.0))
            uv_ty = float(np.random.uniform(0.0, 1.0))

        self._shader.GetInput("diffuse_texture").Set(Sdf.AssetPath(str(tex_path)))
        self._shader.GetInput("diffuse_tint").Set(
            Gf.Vec3f(float(tint[0]), float(tint[1]), float(tint[2]))
        )
        self._shader.GetInput("reflection_roughness_constant").Set(roughness)
        self._shader.GetInput("texture_scale").Set(Gf.Vec2f(uv_scale, uv_scale))
        self._shader.GetInput("texture_rotate").Set(uv_rot)
        self._shader.GetInput("texture_translate").Set(Gf.Vec2f(uv_tx, uv_ty))

        self.last_texture_path = tex_path.name
        self.last_tint = (float(tint[0]), float(tint[1]), float(tint[2]))
        self.last_roughness = roughness
        self.last_uv_scale = uv_scale
        self.last_uv_rotation_deg = uv_rot
        self.last_uv_translation = (uv_tx, uv_ty)

        print(
            f"[{self.log_prefix}] Texture={tex_path.name} | "
            f"Roughness={roughness:.2f} | UVScale={uv_scale:.2f} | Rot={uv_rot:.0f}deg"
        )

        return {
            "texture": self.last_texture_path,
            "tint": self.last_tint,
            "roughness": self.last_roughness,
            "uv_scale": self.last_uv_scale,
            "uv_rotation_deg": self.last_uv_rotation_deg,
            "uv_translation": self.last_uv_translation,
        }

    def randomize(self) -> Dict[str, Any]:
        """Alias for step()."""
        return self.step()
