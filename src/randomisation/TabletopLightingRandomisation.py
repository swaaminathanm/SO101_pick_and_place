"""
Direct USD Lux Tabletop Lighting Domain Randomizer for SO-101 Pick and Place.

Calibrated to the real webcam workspace feed (`camera_previews/`):
- Primary top white ceiling light (UsdLuxRectLight) always ON with moderate
  indoor intensity, neutral-to-cool white color temperature (4600K-5800K),
  and subtle ceiling XY position jitter.
- Morning window light behind the robot, slightly to its right (-X, -Y)
  (UsdLuxRectLight at 300 cm distance) with fixed pose set in setup_rig() and
  intensity/temperature randomized in 'sunny' mode (ceiling OFF in 'sunny', window OFF in 'night').
- Soft ambient room bounce (UsdLuxDomeLight) preventing harsh black shadows.
"""

from typing import Tuple, Optional, Any, Dict
import numpy as np
from scipy.spatial.transform import Rotation as R
from pxr import Usd, UsdLux, UsdGeom, Sdf, Gf

try:
    import isaacsim.core.experimental.utils.stage as stage_utils
except ImportError:
    import omni.usd as stage_utils

from constants import (
    CEILING_LIGHT_PRIM_PATH,
    WINDOW_LIGHT_PRIM_PATH,
    DOME_LIGHT_PRIM_PATH,
    WORKSPACE_HEIGHT,
)

# Default geometric positions (meters)
# Table center corresponds to the middle of the work area between robot and bin
DEFAULT_TABLE_CENTER: Tuple[float, float, float] = (0.25, 0.0, WORKSPACE_HEIGHT)
DEFAULT_CEILING_HEIGHT: float = 1.1
DEFAULT_CEILING_OFFSET_XY: Tuple[float, float] = (-0.34, -0.7)  # Slightly back in -X, further toward -Y quadrant
DEFAULT_CEILING_JITTER_XY: float = 0.12

# Real-webcam-calibrated physical lighting properties with natural jitter
DEFAULT_CEILING_INTENSITY_RANGE: Tuple[float, float] = (18000.0, 32000.0)
DEFAULT_CEILING_TEMP_RANGE: Tuple[float, float] = (4600.0, 5800.0)       # Neutral-cool indoor LED (Kelvin)
DEFAULT_CEILING_SIZE: Tuple[float, float] = (0.40, 0.40)                 # 40cm x 40cm panel

# Morning window RectLight placed directly behind the robot (-X, -Y) aiming at table_center
DEFAULT_SUN_INTENSITY_RANGE: Tuple[float, float] = (8000.0, 18000.0)     # Morning 3m window RectLight (ceiling OFF in sunny)
DEFAULT_SUN_TEMP_RANGE: Tuple[float, float] = (4800.0, 6200.0)           # Warm morning sun to cool sky (Kelvin)
DEFAULT_WINDOW_POS: Tuple[float, float, float] = (-2.10, -1.10, 1.54)    # ~3m behind robot (-X), slightly right (-Y)
DEFAULT_SUN_SIZE: Tuple[float, float] = (1.20, 1.20)                     # 1.2m x 1.2m window opening
DEFAULT_SUNNY_PROB: float = 0.5                                          # 50% sunny (morning window), 50% night

DEFAULT_AMBIENT_INTENSITY_RANGE: Tuple[float, float] = (400.0, 750.0)    # Soft indirect room bounce


class TabletopLightingRandomisation:
    """
    Randomizes scene lighting for tabletop pick-and-place manipulation
    around real-webcam indoor lighting with morning window-behind jitter.
    """

    def __init__(
        self,
        ceiling_prim_path: str = CEILING_LIGHT_PRIM_PATH,
        window_prim_path: str = WINDOW_LIGHT_PRIM_PATH,
        dome_prim_path: str = DOME_LIGHT_PRIM_PATH,
        table_center: Tuple[float, float, float] = DEFAULT_TABLE_CENTER,
        ceiling_height: float = DEFAULT_CEILING_HEIGHT,
        ceiling_offset_xy: Tuple[float, float] = DEFAULT_CEILING_OFFSET_XY,
        ceiling_jitter_xy: float = DEFAULT_CEILING_JITTER_XY,
        ceiling_intensity_range: Tuple[float, float] = DEFAULT_CEILING_INTENSITY_RANGE,
        ceiling_temp_range: Tuple[float, float] = DEFAULT_CEILING_TEMP_RANGE,
        ceiling_size: Tuple[float, float] = DEFAULT_CEILING_SIZE,
        sun_intensity_range: Tuple[float, float] = DEFAULT_SUN_INTENSITY_RANGE,
        sun_temp_range: Tuple[float, float] = DEFAULT_SUN_TEMP_RANGE,
        window_pos: Tuple[float, float, float] = DEFAULT_WINDOW_POS,
        sun_size: Tuple[float, float] = DEFAULT_SUN_SIZE,
        ambient_intensity_range: Tuple[float, float] = DEFAULT_AMBIENT_INTENSITY_RANGE,
        sunny_prob: float = DEFAULT_SUNNY_PROB,
        default_state: Optional[str] = None,
        fixed: bool = False,
        auto_setup: bool = True,
    ):
        self.ceiling_prim_path = ceiling_prim_path
        self.window_prim_path = window_prim_path
        self.dome_prim_path = dome_prim_path

        self.table_center = np.asarray(table_center, dtype=np.float32)
        self.ceiling_height = float(ceiling_height)
        self.ceiling_offset_xy = (float(ceiling_offset_xy[0]), float(ceiling_offset_xy[1]))
        self.ceiling_jitter_xy = float(ceiling_jitter_xy)

        self.ceiling_intensity_range = ceiling_intensity_range
        self.ceiling_temp_range = ceiling_temp_range
        self.ceiling_size = ceiling_size

        self.sun_intensity_range = sun_intensity_range
        self.sun_temp_range = sun_temp_range
        self.window_pos = np.asarray(window_pos, dtype=np.float64)
        self.sun_size = sun_size

        self.ambient_intensity_range = ambient_intensity_range
        self.sunny_prob = float(sunny_prob)
        if default_state is not None and default_state not in ("night", "sunny"):
            raise ValueError(f"Unknown default lighting state: '{default_state}'. Allowed states are None, 'night', 'sunny'.")
        self.default_state = default_state
        self.fixed = bool(fixed)
        self.auto_setup = auto_setup

        self._is_rig_setup: bool = False
        self._current_state: str = "init"
        self._last_params: Dict[str, Any] = {}

    def _get_stage(self) -> Optional[Usd.Stage]:
        """Resolves the current active USD stage."""
        if hasattr(stage_utils, "get_current_stage"):
            return stage_utils.get_current_stage()
        elif hasattr(stage_utils, "get_context"):
            return stage_utils.get_context().get_stage()
        return None

    def setup_rig(self, stage: Optional[Usd.Stage] = None) -> bool:
        """
        Instantiates or binds the 3 USD Lux lighting prims on the USD stage:
        - RectLight at CEILING_LIGHT_PRIM_PATH
        - DistantLight at WINDOW_LIGHT_PRIM_PATH
        - DomeLight at DOME_LIGHT_PRIM_PATH
        """
        if stage is None:
            stage = self._get_stage()
        if stage is None:
            print("[TabletopLightingRandomisation] [WARN] Stage not yet initialized. Rig setup deferred.")
            return False

        # Setup Ceiling Light (UsdLuxRectLight)
        ceiling_path = Sdf.Path(self.ceiling_prim_path)
        ceiling_prim = stage.GetPrimAtPath(ceiling_path)
        if not ceiling_prim.IsValid():
            ceiling_light = UsdLux.RectLight.Define(stage, ceiling_path)
        else:
            ceiling_light = UsdLux.RectLight(ceiling_prim)

        ceiling_light.CreateWidthAttr().Set(float(self.ceiling_size[0]))
        ceiling_light.CreateHeightAttr().Set(float(self.ceiling_size[1]))
        ceiling_light.CreateEnableColorTemperatureAttr().Set(True)
        ceiling_light.CreateColorTemperatureAttr().Set(5000.0)
        ceiling_light.CreateIntensityAttr().Set(float(self.ceiling_intensity_range[0]))

        # Ensure transform ops exist for ceiling light
        xform_ceiling = UsdGeom.Xformable(ceiling_light.GetPrim())
        translate_attr = xform_ceiling.GetPrim().GetAttribute("xformOp:translate")
        if not translate_attr or not translate_attr.IsValid():
            xform_ceiling.AddTranslateOp(UsdGeom.XformOp.PrecisionFloat)
        
        # Orient facing straight down (-Z emission in USD Lux)
        orient_attr = xform_ceiling.GetPrim().GetAttribute("xformOp:orient")
        if not orient_attr or not orient_attr.IsValid():
            xform_ceiling.AddOrientOp(UsdGeom.XformOp.PrecisionFloat)

        # Setup Window Sun Light (UsdLuxRectLight at 300 cm behind robot)
        window_path = Sdf.Path(self.window_prim_path)
        window_light = UsdLux.RectLight.Define(stage, window_path)

        window_light.CreateWidthAttr().Set(float(self.sun_size[0]))
        window_light.CreateHeightAttr().Set(float(self.sun_size[1]))
        window_light.CreateEnableColorTemperatureAttr().Set(True)
        window_light.CreateColorTemperatureAttr().Set(5500.0)
        window_light.CreateIntensityAttr().Set(0.0)  # Default off

        xform_window = UsdGeom.Xformable(window_light.GetPrim())
        window_pos = self.window_pos
        # Aim RectLight's local -Z axis from window_pos toward table_center
        forward = self.table_center.astype(np.float64) - window_pos
        z_axis = -forward / np.linalg.norm(forward)
        x_axis = np.cross(np.array([0.0, 0.0, 1.0]), z_axis)
        x_axis /= np.linalg.norm(x_axis)
        y_axis = np.cross(z_axis, x_axis)
        rot = R.from_matrix(np.column_stack([x_axis, y_axis, z_axis]))

        trans_attr_sun = xform_window.GetPrim().GetAttribute("xformOp:translate")
        if not trans_attr_sun or not trans_attr_sun.IsValid():
            trans_attr_sun = xform_window.AddTranslateOp(UsdGeom.XformOp.PrecisionFloat)
        if "Vec3d" in str(trans_attr_sun.GetTypeName()) or "double" in str(trans_attr_sun.GetTypeName()):
            trans_attr_sun.Set(Gf.Vec3d(float(window_pos[0]), float(window_pos[1]), float(window_pos[2])))
        else:
            trans_attr_sun.Set(Gf.Vec3f(float(window_pos[0]), float(window_pos[1]), float(window_pos[2])))

        orient_attr_sun = xform_window.GetPrim().GetAttribute("xformOp:orient")
        if not orient_attr_sun or not orient_attr_sun.IsValid():
            orient_attr_sun = xform_window.AddOrientOp(UsdGeom.XformOp.PrecisionFloat)

        q_xyzw = rot.as_quat()
        if "Quatd" in str(orient_attr_sun.GetTypeName()):
            orient_attr_sun.Set(Gf.Quatd(float(q_xyzw[3]), Gf.Vec3d(float(q_xyzw[0]), float(q_xyzw[1]), float(q_xyzw[2]))))
        else:
            orient_attr_sun.Set(Gf.Quatf(float(q_xyzw[3]), Gf.Vec3f(float(q_xyzw[0]), float(q_xyzw[1]), float(q_xyzw[2]))))

        # Setup Ambient Dome Light (UsdLuxDomeLight)
        dome_path = Sdf.Path(self.dome_prim_path)
        dome_prim = stage.GetPrimAtPath(dome_path)
        if not dome_prim.IsValid():
            dome_light = UsdLux.DomeLight.Define(stage, dome_path)
        else:
            dome_light = UsdLux.DomeLight(dome_prim)

        dome_light.CreateIntensityAttr().Set(float(self.ambient_intensity_range[0]))

        # Disable any other stage lights (e.g. Isaac Sim defaultLight) so only our rig lights the scene
        managed_paths = {self.ceiling_prim_path, self.window_prim_path, self.dome_prim_path}
        for prim in stage.Traverse():
            p_str = str(prim.GetPath())
            if p_str not in managed_paths and prim.HasAPI(UsdLux.LightAPI):
                UsdLux.LightAPI(prim).GetIntensityAttr().Set(0.0)
                UsdGeom.Imageable(prim).MakeInvisible()

        self._is_rig_setup = True
        print(f"[TabletopLightingRandomisation] Lighting rig successfully configured on stage:")
        print(f"  • Ceiling: {self.ceiling_prim_path}")
        print(f"  • Window:  {self.window_prim_path}")
        print(f"  • Dome:    {self.dome_prim_path}")
        return True

    def _compute_ceiling_position(self) -> Tuple[float, float, float]:
        """Computes ceiling light position in the -X, -Y quadrant with optional XY jitter."""
        if self.fixed:
            jx, jy = 0.0, 0.0
        else:
            jx = float(np.random.uniform(-self.ceiling_jitter_xy, self.ceiling_jitter_xy))
            jy = float(np.random.uniform(-self.ceiling_jitter_xy, self.ceiling_jitter_xy))
        return (
            float(self.table_center[0] + self.ceiling_offset_xy[0] + jx),
            float(self.table_center[1] + self.ceiling_offset_xy[1] + jy),
            float(self.table_center[2] + self.ceiling_height),
        )

    def _apply_lighting_to_stage(
        self,
        stage: Usd.Stage,
        state: str,
        ceil_pos: Tuple[float, float, float],
        c_intensity: float,
        c_temp: float,
        s_intensity: float,
        s_temp: float,
        d_intensity: float,
    ) -> Dict[str, Any]:
        """Applies evaluated light parameters to the USD stage prims and logs."""
        # Update Ceiling Light (RectLight)
        ceiling_prim = stage.GetPrimAtPath(Sdf.Path(self.ceiling_prim_path))
        if ceiling_prim.IsValid():
            c_light = UsdLux.RectLight(ceiling_prim)
            c_light.GetIntensityAttr().Set(float(c_intensity))
            c_light.GetColorTemperatureAttr().Set(float(c_temp))

            trans_attr = ceiling_prim.GetAttribute("xformOp:translate")
            if trans_attr and trans_attr.IsValid():
                t_type = str(trans_attr.GetTypeName())
                vec = Gf.Vec3d(*ceil_pos) if ("Vec3d" in t_type or "double" in t_type) else Gf.Vec3f(*ceil_pos)
                trans_attr.Set(vec)

            orient_attr = ceiling_prim.GetAttribute("xformOp:orient")
            if orient_attr and orient_attr.IsValid():
                orient_attr.Set(Gf.Quatf(1.0, Gf.Vec3f(0.0, 0.0, 0.0)))

        # Update Window Sun Light (RectLight) - pose is fixed in setup_rig()
        window_prim = stage.GetPrimAtPath(Sdf.Path(self.window_prim_path))
        if window_prim.IsValid():
            s_light = UsdLux.RectLight(window_prim)
            s_light.GetIntensityAttr().Set(float(s_intensity))
            s_light.GetColorTemperatureAttr().Set(float(s_temp))

        # Update Ambient Dome Light (DomeLight)
        dome_prim = stage.GetPrimAtPath(Sdf.Path(self.dome_prim_path))
        if dome_prim.IsValid():
            d_light = UsdLux.DomeLight(dome_prim)
            d_light.GetIntensityAttr().Set(float(d_intensity))

        self._last_params = {
            "state": state,
            "ceiling_intensity": float(c_intensity),
            "ceiling_temperature": float(c_temp),
            "ceiling_pos": ceil_pos,
            "sun_intensity": float(s_intensity),
            "sun_temperature": float(s_temp),
            "dome_intensity": float(d_intensity),
        }

        print(
            f"[TabletopLightingRandomisation] State={state.upper():<8} | "
            f"Ceiling: Int={c_intensity:>6.0f}, Temp={c_temp:>4.0f}K | "
            f"Sun: Int={s_intensity:>6.0f}, Temp={s_temp:>4.0f}K | "
            f"Dome: Int={d_intensity:>4.0f}"
        )
        return self._last_params

    def step(self, state: Optional[str] = None) -> Dict[str, Any]:
        """
        Executes one domain randomization step for scene lighting.
        Only one primary light is active at a time (plus soft ambient dome bounce):
          - 'night': Ceiling light ON, window light OFF.
          - 'sunny': Morning window (-X, -Y) ON, ceiling light OFF.

        If `state` is None, uses `self.default_state` if set, otherwise samples
        'sunny' with probability `self.sunny_prob` and 'night' otherwise.
        """
        stage = self._get_stage()
        if stage is None:
            return {}

        if not self._is_rig_setup:
            if not self.setup_rig(stage):
                return {}

        if state is None:
            state = self.default_state
        if state is None:
            state = "sunny" if np.random.random() < self.sunny_prob else "night"
        elif state not in ("night", "sunny"):
            raise ValueError(f"Unknown lighting state: '{state}'. Allowed states are 'night', 'sunny'.")

        ceil_pos = self._compute_ceiling_position()
        if self.fixed:
            c_intensity = (
                0.5 * (self.ceiling_intensity_range[0] + self.ceiling_intensity_range[1])
                if state == "night"
                else 0.0
            )
            c_temp = 0.5 * (self.ceiling_temp_range[0] + self.ceiling_temp_range[1])
            d_intensity = 0.5 * (self.ambient_intensity_range[0] + self.ambient_intensity_range[1])
            s_intensity = (
                0.5 * (self.sun_intensity_range[0] + self.sun_intensity_range[1])
                if state == "sunny"
                else 0.0
            )
            s_temp = 0.5 * (self.sun_temp_range[0] + self.sun_temp_range[1])
        else:
            c_intensity = (
                float(np.random.uniform(self.ceiling_intensity_range[0], self.ceiling_intensity_range[1]))
                if state == "night"
                else 0.0
            )
            c_temp = float(np.random.uniform(self.ceiling_temp_range[0], self.ceiling_temp_range[1]))
            d_intensity = float(np.random.uniform(self.ambient_intensity_range[0], self.ambient_intensity_range[1]))
            s_intensity = (
                float(np.random.uniform(self.sun_intensity_range[0], self.sun_intensity_range[1]))
                if state == "sunny"
                else 0.0
            )
            s_temp = float(np.random.uniform(self.sun_temp_range[0], self.sun_temp_range[1]))

        self._current_state = state
        return self._apply_lighting_to_stage(
            stage=stage,
            state=state,
            ceil_pos=ceil_pos,
            c_intensity=c_intensity,
            c_temp=c_temp,
            s_intensity=s_intensity,
            s_temp=s_temp,
            d_intensity=d_intensity,
        )

    def draw_bounding_box(self, *args, **kwargs) -> None:
        """Safe visualizer no-op interface for compatibility with other randomizers."""
        pass

    def randomize(self) -> Dict[str, Any]:
        """Alias for step()."""
        return self.step()
