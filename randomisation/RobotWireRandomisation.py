"""
Simple Procedural Robot Wire / Cable Randomizer for SO-101 Pick and Place.

Uses lightweight, collision-free UsdGeom.Capsule prims parented to the robot
link prims:
  - Left-side servo ribbon: 3 thin capsules side-by-side (red, black, white)
    running together along the left side of the upper arm, forearm, and wrist.
  - Top USB cable: thicker black capsule running along the top of the arm.
"""

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple
import numpy as np
from pxr import Gf, Sdf, Usd, UsdGeom, UsdShade

try:
    import isaacsim.core.experimental.utils.stage as stage_utils
except ImportError:
    import omni.usd as stage_utils

from envs.constants import ROBOT_PRIM_PATH


COLOR_BLACK: Tuple[float, float, float] = (0.03, 0.03, 0.03)
COLOR_RED: Tuple[float, float, float] = (0.72, 0.05, 0.05)
COLOR_WHITE: Tuple[float, float, float] = (0.88, 0.86, 0.82)
RIBBON_COLORS: Tuple[Tuple[float, float, float], ...] = (COLOR_RED, COLOR_BLACK, COLOR_WHITE)


@dataclass(frozen=True)
class SimpleWireSpec:
    """Definition of a simple capsule wire or 3-wire ribbon bundle."""

    name: str
    link_name: str
    axis: str  # "X", "Y", or "Z"
    pos_local: Tuple[float, float, float]
    rot_deg: Tuple[float, float, float]
    radius: float
    height: float
    kind: str = "servo_bundle"  # "servo_bundle" (3 wires: red/black/white) or "usb" (thick black)


# Calibrated to assets/so101_new_calib/so101_new_calib.usda link frames:
# In upper_arm_link and lower_arm_link, z=0 is one side wall,
# z ~ +0.020 is the centerline (top/back USB), and z ~ +0.052 is cleanly outside the opposite wall.
DEFAULT_SIMPLE_WIRES: Tuple[SimpleWireSpec, ...] = (
    # 3-wire servo ribbon (red, black, white) cleanly outside the left side of upper_arm_link
    SimpleWireSpec(
        name="wire_upper_left_ribbon",
        link_name="upper_arm_link",
        axis="X",
        pos_local=(-0.056, 0.000, 0.052),
        rot_deg=(0.0, 0.0, 0.0),
        radius=0.0014,
        height=0.095,
        kind="servo_bundle",
    ),
    # 3-wire servo ribbon (red, black, white) cleanly outside the left side of lower_arm_link
    SimpleWireSpec(
        name="wire_lower_left_ribbon",
        link_name="lower_arm_link",
        axis="X",
        pos_local=(-0.068, 0.000, 0.052),
        rot_deg=(0.0, 0.0, 0.0),
        radius=0.0014,
        height=0.110,
        kind="servo_bundle",
    ),
    # Main black USB cable: runs along the top of lower_arm_link
    SimpleWireSpec(
        name="wire_lower_top_usb",
        link_name="lower_arm_link",
        axis="X",
        pos_local=(-0.068, 0.025, 0.020),
        rot_deg=(0.0, 0.0, -4.0),
        radius=0.0026,
        height=0.128,
        kind="usb",
    ),
)


class RobotWireRandomisation:
    """
    Simple visual-only wire randomizer using UsdGeom.Capsule prims:
      - 3-wire servo bundles (red, black, white together) on the left side of the arm.
      - Thicker black USB cable running along the top of the arm.
    """

    def __init__(
        self,
        robot_prim_path: str = ROBOT_PRIM_PATH,
        wire_specs: Sequence[SimpleWireSpec] = DEFAULT_SIMPLE_WIRES,
        pos_jitter: float = 0.002,
        rot_jitter_deg: float = 4.0,
        seed: Optional[int] = None,
        auto_setup: bool = True,
    ):
        self.robot_prim_path = robot_prim_path
        self.wire_specs = tuple(wire_specs)
        self.pos_jitter = float(pos_jitter)
        self.rot_jitter_deg = float(rot_jitter_deg)
        self._rng = np.random.default_rng(seed)

        # Maps spec.name -> list of (capsule_prim_path, shader_prim_path)
        self._bundle_prims: Dict[str, List[Tuple[str, str]]] = {}
        self.last_active_wires: List[str] = []

        if auto_setup:
            self.setup()

    def _create_capsule(
        self,
        stage: Usd.Stage,
        prim_path: str,
        spec: SimpleWireSpec,
        color: Tuple[float, float, float],
    ) -> Tuple[str, str]:
        capsule = UsdGeom.Capsule.Define(stage, Sdf.Path(prim_path))
        capsule.CreateAxisAttr().Set(spec.axis)
        capsule.CreateRadiusAttr().Set(spec.radius)
        capsule.CreateHeightAttr().Set(spec.height)

        xform = UsdGeom.Xformable(capsule.GetPrim())
        xform.ClearXformOpOrder()
        xform.AddTranslateOp().Set(Gf.Vec3d(*spec.pos_local))
        xform.AddRotateXYZOp().Set(Gf.Vec3f(*spec.rot_deg))

        mat_path = f"{prim_path}/Material"
        shader_path = f"{mat_path}/PreviewSurface"
        material = UsdShade.Material.Define(stage, Sdf.Path(mat_path))
        shader = UsdShade.Shader.Define(stage, Sdf.Path(shader_path))
        shader.CreateIdAttr("UsdPreviewSurface")
        shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*color))
        shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.45)
        material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
        UsdShade.MaterialBindingAPI(capsule.GetPrim()).Bind(material)

        return prim_path, shader_path

    def setup(self) -> bool:
        """Creates UsdGeom.Capsule wire prims and materials under the robot link prims."""
        stage = stage_utils.get_current_stage()
        if stage is None:
            return False

        robot_prim = stage.GetPrimAtPath(self.robot_prim_path)
        if not robot_prim.IsValid():
            return False

        target_names = {s.link_name for s in self.wire_specs}
        link_paths: Dict[str, str] = {}
        for prim in Usd.PrimRange(robot_prim):
            name = prim.GetName()
            if name in target_names and name not in link_paths:
                link_paths[name] = prim.GetPath().pathString

        for spec in self.wire_specs:
            link_path = link_paths.get(spec.link_name)
            if link_path is None:
                continue

            if spec.kind == "servo_bundle":
                # 3 thin strands together: red, black, white
                strands: List[Tuple[str, str]] = []
                for idx, color in enumerate(RIBBON_COLORS):
                    strands.append(
                        self._create_capsule(
                            stage, f"{link_path}/{spec.name}_{idx}", spec, color
                        )
                    )
                self._bundle_prims[spec.name] = strands
            else:
                self._bundle_prims[spec.name] = [
                    self._create_capsule(
                        stage, f"{link_path}/{spec.name}", spec, COLOR_BLACK
                    )
                ]

        return len(self._bundle_prims) > 0

    def _ensure_ready(self, stage: Usd.Stage) -> bool:
        if not self._bundle_prims:
            return self.setup()
        first_path = next(iter(self._bundle_prims.values()))[0][0]
        if not stage.GetPrimAtPath(first_path).IsValid():
            self._bundle_prims.clear()
            return self.setup()
        return True

    def step(self) -> List[str]:
        """Executes one domain randomization step."""
        return self.randomize()

    def randomize(self) -> List[str]:
        """Randomizes wire bundle pose jitter and strand color ordering (red/black/white)."""
        stage = stage_utils.get_current_stage()
        if stage is None or not self._ensure_ready(stage):
            return []

        active_names: List[str] = []
        for spec in self.wire_specs:
            strands = self._bundle_prims.get(spec.name)
            if not strands:
                continue

            active_names.append(spec.name)

            # Shared pose jitter for the cable/bundle
            base_pos = np.asarray(spec.pos_local, dtype=np.float64) + self._rng.uniform(
                -self.pos_jitter, self.pos_jitter, size=3
            )
            base_rot = np.asarray(spec.rot_deg, dtype=np.float32) + self._rng.uniform(
                -self.rot_jitter_deg, self.rot_jitter_deg, size=3
            ).astype(np.float32)

            if spec.kind == "servo_bundle":
                # Permute red/black/white strand order and space them side-by-side
                colors = list(RIBBON_COLORS)
                self._rng.shuffle(colors)
                spacing = spec.radius * 2.1
                stack_idx = 1 if spec.axis == "X" else 0
                for idx, (prim_path, shader_path) in enumerate(strands):
                    offset = (idx - 1) * spacing
                    strand_pos = base_pos.copy()
                    strand_pos[stack_idx] += offset  # stack strands cleanly along the side face

                    prim = stage.GetPrimAtPath(prim_path)
                    ops = UsdGeom.Xformable(prim).GetOrderedXformOps()
                    if len(ops) >= 2:
                        ops[0].Set(Gf.Vec3d(*strand_pos.tolist()))
                        ops[1].Set(Gf.Vec3f(*base_rot.tolist()))

                    shader_prim = stage.GetPrimAtPath(shader_path)
                    if shader_prim.IsValid():
                        UsdShade.Shader(shader_prim).GetInput("diffuseColor").Set(
                            Gf.Vec3f(*colors[idx])
                        )
            else:
                # Top USB cable: always black
                prim_path, shader_path = strands[0]
                prim = stage.GetPrimAtPath(prim_path)
                ops = UsdGeom.Xformable(prim).GetOrderedXformOps()
                if len(ops) >= 2:
                    ops[0].Set(Gf.Vec3d(*base_pos.tolist()))
                    ops[1].Set(Gf.Vec3f(*base_rot.tolist()))

        self.last_active_wires = active_names
        return active_names
