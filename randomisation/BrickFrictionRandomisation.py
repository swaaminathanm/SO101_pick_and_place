"""
Brick Friction Domain Randomizer for SO-101 Pick and Place.

Creates/updates a USD PhysicsMaterial with PhysxMaterialAPI (defaulting to
frictionCombineMode="min") and binds it with physics purpose to the Lego brick's
collision prims on each episode reset.
"""

from typing import Optional, Tuple
import numpy as np
import omni.usd
from pxr import PhysxSchema, Usd, UsdPhysics, UsdShade


class BrickFrictionRandomisation:
    """
    Randomizes the Lego brick's static and dynamic friction per episode.

    Uses PhysxMaterialAPI with `frictionCombineMode="min"` by default so the
    sampled friction is not pulled upward by default-material (0.5) contacts.
    """

    def __init__(
        self,
        brick_prim_path: str = "/World/Legos/LegoBrick_Red",
        static_friction_range: Tuple[float, float] = (0.20, 0.70),
        dynamic_friction_ratio_range: Tuple[float, float] = (0.75, 0.85),
        restitution: float = 0.0,
        friction_combine_mode: str = "min",
        material_path: str = "/World/PhysicsMaterials/BrickPhysicsMaterial",
        seed: Optional[int] = None,
    ):
        if static_friction_range[0] < 0.0 or static_friction_range[0] > static_friction_range[1]:
            raise ValueError(f"Invalid static_friction_range: {static_friction_range}")
        if (
            dynamic_friction_ratio_range[0] <= 0.0
            or dynamic_friction_ratio_range[0] > dynamic_friction_ratio_range[1]
            or dynamic_friction_ratio_range[1] > 1.0
        ):
            raise ValueError(f"Invalid dynamic_friction_ratio_range: {dynamic_friction_ratio_range}")

        self.brick_prim_path = brick_prim_path
        self.static_friction_range = (float(static_friction_range[0]), float(static_friction_range[1]))
        self.dynamic_friction_ratio_range = (
            float(dynamic_friction_ratio_range[0]),
            float(dynamic_friction_ratio_range[1]),
        )
        self.restitution = float(restitution)
        self.friction_combine_mode = str(friction_combine_mode)
        self.material_path = material_path
        self._rng = np.random.default_rng(seed)

    def _ensure_material(self, stage: Usd.Stage) -> Usd.Prim:
        """Creates and binds the physics material prim on first use."""
        mat_prim = stage.GetPrimAtPath(self.material_path)
        if not mat_prim.IsValid():
            material = UsdShade.Material.Define(stage, self.material_path)
            mat_prim = material.GetPrim()
            phys_mat = UsdPhysics.MaterialAPI.Apply(mat_prim)
            phys_mat.CreateStaticFrictionAttr(self.static_friction_range[1])
            phys_mat.CreateDynamicFrictionAttr(
                self.static_friction_range[1] * self.dynamic_friction_ratio_range[1]
            )
            phys_mat.CreateRestitutionAttr(self.restitution)

            physx_mat = PhysxSchema.PhysxMaterialAPI.Apply(mat_prim)
            physx_mat.CreateFrictionCombineModeAttr(self.friction_combine_mode)

            brick_prim = stage.GetPrimAtPath(self.brick_prim_path)
            UsdShade.MaterialBindingAPI.Apply(brick_prim).Bind(
                material,
                UsdShade.Tokens.strongerThanDescendants,
                "physics",
            )

        return mat_prim

    def step(self) -> Tuple[float, float]:
        """Samples and applies new static and dynamic friction for the current episode."""
        stage = omni.usd.get_context().get_stage()
        if stage is None:
            raise RuntimeError("BrickFrictionRandomisation requires an active USD stage.")

        mat_prim = self._ensure_material(stage)

        static_friction = float(
            self._rng.uniform(self.static_friction_range[0], self.static_friction_range[1])
        )
        dyn_ratio = float(
            self._rng.uniform(self.dynamic_friction_ratio_range[0], self.dynamic_friction_ratio_range[1])
        )
        dynamic_friction = static_friction * dyn_ratio

        phys_mat = UsdPhysics.MaterialAPI(mat_prim)
        phys_mat.GetStaticFrictionAttr().Set(static_friction)
        phys_mat.GetDynamicFrictionAttr().Set(dynamic_friction)

        physx_mat = PhysxSchema.PhysxMaterialAPI(mat_prim)
        physx_mat.GetFrictionCombineModeAttr().Set(self.friction_combine_mode)

        return static_friction, dynamic_friction
