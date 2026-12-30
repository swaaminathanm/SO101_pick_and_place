"""
Camera rig module for SO-101 pick-and-place task in Isaac Sim.
Uses clean, fixed poses for both Overhead and Wrist cameras.
"""

from pathlib import Path
from typing import Any, Dict, Optional, Tuple
import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from constants import (
    DEFAULT_OVERHEAD_CALIB_PATH,
    OVERHEAD_CROP_BOX,
    OVERHEAD_CROPPED_SHAPE,
    PROJECT_ROOT,
)

DEFAULT_WRIST_CALIB_PATH: Path = PROJECT_ROOT / "out" / "camera_previews" / "wrist_camera_intrinsics.npz"

# Calibrated Vitade AF overhead webcam (1920x1080 @ 30fps, PnP + OpenCV intrinsics)
DEFAULT_CAMERA_RESOLUTION: Tuple[int, int] = (1920, 1080)
DEFAULT_CAMERA_FPS: int = 30
DEFAULT_FOCAL_LENGTH_MM: float = 3.3093      # Calibrated fx=1225.7 px over 5.184 mm horizontal aperture
DEFAULT_HORIZONTAL_APERTURE_MM: float = 5.184  # 1920 px * 2.7 um
DEFAULT_VERTICAL_APERTURE_MM: float = 2.9005   # Calibrated fy=1232.2 px aspect-matched height (mm)


def crop_overhead_image(
    img: Optional[np.ndarray],
    crop_box: Tuple[int, int, int, int] = OVERHEAD_CROP_BOX,
) -> Optional[np.ndarray]:
    """
    Crops an undistorted overhead image (H, W[, C]) to the workspace ROI.
    Coordinates in `crop_box` (x1, y1, x2, y2) are defined for 1920x1080 and
    scaled proportionally if the input has a different resolution.
    """
    if img is None:
        return None
    h, w = img.shape[:2]
    x1, y1, x2, y2 = crop_box
    ref_w, ref_h = DEFAULT_CAMERA_RESOLUTION
    if (w, h) != (ref_w, ref_h):
        x1 = int(round(x1 * w / ref_w))
        x2 = int(round(x2 * w / ref_w))
        y1 = int(round(y1 * h / ref_h))
        y2 = int(round(y2 * h / ref_h))
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(w, x2), min(h, y2)
    return img[y1:y2, x1:x2]


def load_camera_intrinsics(
    calib_path: Path | str = DEFAULT_OVERHEAD_CALIB_PATH,
) -> Tuple[np.ndarray, np.ndarray, Tuple[int, int]]:
    """Loads calibrated camera matrix K, distortion coefficients, and (width, height)."""
    path = Path(calib_path)
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    if not path.exists():
        raise FileNotFoundError(f"Camera calibration file not found: {path}")

    calib = np.load(str(path))
    K = np.asarray(calib["K"], dtype=np.float64)
    dist = np.asarray(calib["dist"], dtype=np.float64)
    img_w, img_h = [int(v) for v in calib["img_shape"]]
    return K, dist, (img_w, img_h)


class CameraUndistortPreprocessor:
    """
    Fast, stateful preprocessor for real-time camera inference.
    Precomputes cv2.initUndistortRectifyMap tables once for low-latency remap + optional crop.
    """

    def __init__(
        self,
        calib_path: Path | str,
        crop_box: Optional[Tuple[int, int, int, int]] = None,
    ):
        self.K, self.dist, self.calib_resolution = load_camera_intrinsics(calib_path)
        self.crop_box = crop_box
        self._map_size: Optional[Tuple[int, int]] = None
        self._map1: Optional[np.ndarray] = None
        self._map2: Optional[np.ndarray] = None
        self._init_maps(self.calib_resolution)

    def _init_maps(self, resolution_wh: Tuple[int, int]) -> None:
        w, h = resolution_wh
        self._map1, self._map2 = cv2.initUndistortRectifyMap(
            self.K, self.dist, None, self.K, (w, h), cv2.CV_16SC2
        )
        self._map_size = (w, h)

    def undistort(self, frame: np.ndarray) -> np.ndarray:
        """Undistorts a single camera frame using the precomputed cv2.remap tables."""
        h, w = frame.shape[:2]
        if self._map_size != (w, h):
            self._init_maps((w, h))
        return cv2.remap(frame, self._map1, self._map2, interpolation=cv2.INTER_LINEAR)

    def __call__(self, frame: np.ndarray) -> np.ndarray:
        """Undistorts and optionally crops a single camera frame."""
        out = self.undistort(frame)
        if self.crop_box is not None:
            out = crop_overhead_image(out, crop_box=self.crop_box)
        return out


class OverheadImagePreprocessor(CameraUndistortPreprocessor):
    """Real-time undistort + workspace crop preprocessor for the physical overhead camera."""

    def __init__(
        self,
        calib_path: Path | str = DEFAULT_OVERHEAD_CALIB_PATH,
        crop_box: Optional[Tuple[int, int, int, int]] = OVERHEAD_CROP_BOX,
    ):
        super().__init__(calib_path=calib_path, crop_box=crop_box)

    def crop(self, undistorted_frame: np.ndarray) -> np.ndarray:
        """Crops an already-undistorted overhead frame to self.crop_box."""
        if self.crop_box is None:
            return undistorted_frame
        return crop_overhead_image(undistorted_frame, crop_box=self.crop_box)


class WristImagePreprocessor(CameraUndistortPreprocessor):
    """Real-time undistort preprocessor for the physical wrist camera."""

    def __init__(
        self,
        calib_path: Path | str = DEFAULT_WRIST_CALIB_PATH,
    ):
        super().__init__(calib_path=calib_path, crop_box=None)

# Calibrated Pixmoteur PM-U23220-A80 wrist webcam (1920x1080 @ 30fps, OpenCV intrinsics)
WRIST_FOCAL_LENGTH_MM: float = 2.4           # Tuned from calibrated 3.2237 mm to match real wrist FOV
WRIST_HORIZONTAL_APERTURE_MM: float = 5.184  # 1920 px * 2.7 um
WRIST_VERTICAL_APERTURE_MM: float = 2.9160   # Calibrated fy=1194.0 px aspect-matched height (mm)
WRIST_HORIZONTAL_APERTURE_OFFSET_MM: float = -0.1614  # Calibrated cx=900.2 px vs 960.0 px center
WRIST_VERTICAL_APERTURE_OFFSET_MM: float = -0.0036     # Calibrated cy=541.3 px vs 540.0 px center


def compute_overhead_camera_pose() -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Returns position, quaternion [w, x, y, z], and Euler angles (XYZ degrees)
    for the physical overhead camera (20-sample DANIILIDIS eye-to-hand calibration
    with REAL_TO_SIM_JOINT_OFFSET_RAD applied, trans_rms=6.22 mm, rot_rms=2.46 deg).
    """
    pos = np.array([-0.0116, -0.088866, 0.536145], dtype=np.float32)
    quat = np.array([-0.68201621, -0.17767114, 0.17693835, 0.68700777], dtype=np.float64)
    quat = (quat / np.linalg.norm(quat)).astype(np.float32)
    euler_deg = Rotation.from_quat(quat, scalar_first=True).as_euler("XYZ", degrees=True).astype(np.float32)
    return pos, quat, euler_deg

def compute_wrist_camera_pose() -> Tuple[np.ndarray, np.ndarray]:
    """     
Computes the local pose of the wrist camera relative to the gripper link.

    Args:
        translation: np.ndarray shape (3,) -> [x, y, z] in meters
        rotation: np.ndarray shape (4,) -> quaternion [w, x, y, z]

    Returns:
        translation: np.ndarray shape (3,)
        rotation: np.ndarray shape (4,)
    """
    # Wrist camera pose in sim camera-parent mesh frame (wrist_roll_follower_so101_v1):
    # 20-sample HORAUD hand-eye calibration (trans_rms=7.12 mm, rot_rms=1.58 deg).
    translation = np.array([-0.00270431, -0.05369441, 0.04754575], dtype=np.float32)
    rotation = np.array([0.19635837, 0.97944706, -0.03045503, 0.03463155], dtype=np.float32)
    return translation, rotation


# ==================== FIXED CAMERA POSES ====================
OVERHEAD_CAM_POS, OVERHEAD_CAM_QUAT, OVERHEAD_CAM_EULER = compute_overhead_camera_pose()
WRIST_CAM_POS, WRIST_CAM_QUAT = compute_wrist_camera_pose()
# ============================================================


def _sample_jittered_pose(
    base_pos: np.ndarray,
    base_quat: np.ndarray,
    pos_range_m: float,
    rot_range_deg: float,
    rng: np.random.Generator,
) -> Tuple[np.ndarray, np.ndarray]:
    """Samples a uniform position and local-Euler orientation perturbation around a nominal pose."""
    pos = base_pos + rng.uniform(-pos_range_m, pos_range_m, size=3).astype(np.float32)
    delta_deg = rng.uniform(-rot_range_deg, rot_range_deg, size=3)
    base_rot = Rotation.from_quat(base_quat, scalar_first=True)
    delta_rot = Rotation.from_euler("xyz", delta_deg, degrees=True)
    quat = (base_rot * delta_rot).as_quat(scalar_first=True).astype(np.float32)
    return pos, quat


class SO101CameraRig:
    """
    Manages camera sensors for the SO-101 workspace:
      1. Overhead Camera: Fixed overview of the workspace and bin.
      2. Wrist Camera: Mounted on gripper link, moves with the hand.
    """

    def __init__(
        self,
        resolution: Tuple[int, int] = DEFAULT_CAMERA_RESOLUTION,
        frequency: int = DEFAULT_CAMERA_FPS,
        enable_overhead: bool = True,
        enable_wrist: bool = True,
        overhead_focal_length: float = DEFAULT_FOCAL_LENGTH_MM,
        overhead_horizontal_aperture: float = DEFAULT_HORIZONTAL_APERTURE_MM,
        overhead_vertical_aperture: float = DEFAULT_VERTICAL_APERTURE_MM,
        wrist_focal_length: float = WRIST_FOCAL_LENGTH_MM,
        wrist_horizontal_aperture: float = WRIST_HORIZONTAL_APERTURE_MM,
        wrist_vertical_aperture: float = WRIST_VERTICAL_APERTURE_MM,
        near_clipping_plane: float = 0.01,
        far_clipping_plane: float = 10000.0,
        crop_overhead: bool = True,
        overhead_crop_box: Optional[Tuple[int, int, int, int]] = OVERHEAD_CROP_BOX,
        enable_pose_jitter: bool = True,
        overhead_pos_jitter_m: float = 0.003,
        overhead_rot_jitter_deg: float = 0.5,
        wrist_pos_jitter_m: float = 0.005,
        wrist_rot_jitter_deg: float = 1.0,
    ):
        self.resolution = resolution
        self.frequency = frequency
        self.enable_overhead = enable_overhead
        self.enable_wrist = enable_wrist
        self.crop_overhead = crop_overhead
        self.overhead_crop_box = overhead_crop_box
        self.enable_pose_jitter = enable_pose_jitter
        self.overhead_pos_jitter_m = overhead_pos_jitter_m
        self.overhead_rot_jitter_deg = overhead_rot_jitter_deg
        self.wrist_pos_jitter_m = wrist_pos_jitter_m
        self.wrist_rot_jitter_deg = wrist_rot_jitter_deg
        self._rng = np.random.default_rng()

        # Calibrated overhead camera optical parameters
        self.overhead_focal_length = overhead_focal_length
        self.overhead_horizontal_aperture = overhead_horizontal_aperture
        self.overhead_vertical_aperture = overhead_vertical_aperture

        # Calibrated PM-U23220-A80 wrist camera optical parameters
        self.wrist_focal_length = wrist_focal_length
        self.wrist_horizontal_aperture = wrist_horizontal_aperture
        self.wrist_vertical_aperture = wrist_vertical_aperture

        self.near_clipping_plane = near_clipping_plane
        self.far_clipping_plane = far_clipping_plane

        self.overhead_cam: Optional[Any] = None
        self.wrist_cam: Optional[Any] = None

    def _apply_camera_optics(
        self,
        cam_prim: Any,
        focal_length: float,
        horizontal_aperture: float,
        vertical_aperture: float,
        horizontal_aperture_offset: float = 0.0,
        vertical_aperture_offset: float = 0.0,
    ) -> None:
        """Applies sensor aperture, offset, focal length, and clipping plane attributes to a USD camera."""
        from pxr import Gf

        cam_prim.GetAttribute("horizontalAperture").Set(horizontal_aperture)
        cam_prim.GetAttribute("verticalAperture").Set(vertical_aperture)
        cam_prim.GetAttribute("horizontalApertureOffset").Set(horizontal_aperture_offset)
        cam_prim.GetAttribute("verticalApertureOffset").Set(vertical_aperture_offset)
        cam_prim.GetAttribute("focalLength").Set(focal_length)
        cam_prim.GetAttribute("clippingRange").Set(
            Gf.Vec2f(self.near_clipping_plane, self.far_clipping_plane)
        )

    def _compute_overhead_optics_and_resolution(
        self,
    ) -> Tuple[Tuple[int, int], float, float, float, float]:
        """Computes USD resolution, apertures, and aperture offsets for the overhead crop."""
        if not self.crop_overhead or self.overhead_crop_box is None:
            return (
                DEFAULT_CAMERA_RESOLUTION,
                self.overhead_horizontal_aperture,
                self.overhead_vertical_aperture,
                0.0,
                0.0,
            )

        ref_w, ref_h = DEFAULT_CAMERA_RESOLUTION
        x1, y1, x2, y2 = self.overhead_crop_box
        crop_w, crop_h = x2 - x1, y2 - y1

        h_ap = self.overhead_horizontal_aperture * (crop_w / ref_w)
        v_ap = self.overhead_vertical_aperture * (crop_h / ref_h)

        cx_crop, cy_crop = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
        h_off = ((cx_crop - 0.5 * ref_w) / ref_w) * self.overhead_horizontal_aperture
        v_off = ((0.5 * ref_h - cy_crop) / ref_h) * self.overhead_vertical_aperture
        return (crop_w, crop_h), h_ap, v_ap, h_off, v_off

    def setup_cameras(
        self,
        robot_prim_path: str = "/World/so101",
        robot_articulation_path: str = "/World/so101/Geometry/base_link",
    ) -> None:
        """Creates the camera prims on the USD stage with fixed poses."""
        from isaacsim.sensors.camera import Camera

        # Static Overhead Camera (calibrated Vitade AF, 1080p or USD-cropped ROI)
        if self.enable_overhead:
            ov_res, ov_h_ap, ov_v_ap, ov_h_off, ov_v_off = (
                self._compute_overhead_optics_and_resolution()
            )
            self.overhead_cam = Camera(
                prim_path="/World/Camera_Overhead",
                name="overhead_camera",
                resolution=ov_res,
                frequency=self.frequency,
            )
            # Set pose using camera_axes="usd" so Isaac Sim doesn't add the default +90° world conversion
            self.overhead_cam.set_world_pose(
                position=OVERHEAD_CAM_POS,
                orientation=OVERHEAD_CAM_QUAT,
                camera_axes="usd",
            )
            self._apply_camera_optics(
                self.overhead_cam.prim,
                self.overhead_focal_length,
                ov_h_ap,
                ov_v_ap,
                horizontal_aperture_offset=ov_h_off,
                vertical_aperture_offset=ov_v_off,
            )

            print(f"Overhead Camera Pose: Position={OVERHEAD_CAM_POS}, Quaternion={OVERHEAD_CAM_QUAT}, Euler={OVERHEAD_CAM_EULER}")

        # Moving Wrist Camera (PM-U23220-A80, child of gripper_link)
        if self.enable_wrist:
            wrist_prim_path = (
                f"{robot_articulation_path}/shoulder_link/upper_arm_link/lower_arm_link/wrist_link/gripper_link/wrist_roll_follower_so101_v1/wrist_roll_follower_so101_v1/wrist_camera"
            )
            self.wrist_cam = Camera(
                prim_path=wrist_prim_path,
                name="wrist_camera",
                resolution=self.resolution,
                frequency=self.frequency,
            )
            self.wrist_cam.set_local_pose(
                translation=WRIST_CAM_POS,
                orientation=WRIST_CAM_QUAT,
                camera_axes="usd",
            )
            self._apply_camera_optics(
                self.wrist_cam.prim,
                self.wrist_focal_length,
                self.wrist_horizontal_aperture,
                self.wrist_vertical_aperture,
                horizontal_aperture_offset=WRIST_HORIZONTAL_APERTURE_OFFSET_MM,
                vertical_aperture_offset=WRIST_VERTICAL_APERTURE_OFFSET_MM,
            )

    def initialize(self) -> None:
        """Initializes sensors and attaches RGB & Depth annotators."""
        for cam in [self.overhead_cam, self.wrist_cam]:
            if cam is not None:
                cam.initialize()
                cam.add_rgb_to_frame()
                cam.add_distance_to_image_plane_to_frame()

    @staticmethod
    def _to_prim_view_pose(cam: Any, arr: np.ndarray) -> Any:
        """Converts a 1D pose vector to a (1, N) array/tensor matching the camera prim view's backend."""
        batched = np.asarray(arr, dtype=np.float32)[None, :]
        prim_view = getattr(cam, "_prim_view", None)
        backend_utils = getattr(prim_view, "_backend_utils", None) or getattr(cam, "_backend_utils", None)
        if backend_utils is not None:
            device = getattr(prim_view, "_device", getattr(cam, "_device", "cpu"))
            return backend_utils.convert(batched, device=device)
        return batched

    def randomize_poses(self, rng: Optional[np.random.Generator] = None) -> None:
        """Applies uniform per-episode position and orientation jitter around nominal camera poses."""
        if not self.enable_pose_jitter:
            return
        generator = rng if rng is not None else self._rng

        if self.overhead_cam is not None:
            ov_pos, ov_quat = _sample_jittered_pose(
                OVERHEAD_CAM_POS,
                OVERHEAD_CAM_QUAT,
                self.overhead_pos_jitter_m,
                self.overhead_rot_jitter_deg,
                generator,
            )
            self.overhead_cam._prim_view.set_world_poses(
                positions=self._to_prim_view_pose(self.overhead_cam, ov_pos),
                orientations=self._to_prim_view_pose(self.overhead_cam, ov_quat),
            )

        if self.wrist_cam is not None:
            wr_pos, wr_quat = _sample_jittered_pose(
                WRIST_CAM_POS,
                WRIST_CAM_QUAT,
                self.wrist_pos_jitter_m,
                self.wrist_rot_jitter_deg,
                generator,
            )
            self.wrist_cam._prim_view.set_local_poses(
                translations=self._to_prim_view_pose(self.wrist_cam, wr_pos),
                orientations=self._to_prim_view_pose(self.wrist_cam, wr_quat),
            )

    def get_observations(self) -> Dict[str, Optional[np.ndarray]]:
        """Retrieves the latest RGB and Depth frames from both cameras."""
        obs = {
            "overhead_rgb": None,
            "overhead_depth": None,
            "wrist_rgb": None,
            "wrist_depth": None,
        }

        if self.overhead_cam is not None:
            self.overhead_cam.get_current_frame()
            obs["overhead_rgb"] = self.overhead_cam.get_rgb()
            obs["overhead_depth"] = self.overhead_cam.get_depth()

        if self.wrist_cam is not None:
            self.wrist_cam.get_current_frame()
            obs["wrist_rgb"] = self.wrist_cam.get_rgb()
            obs["wrist_depth"] = self.wrist_cam.get_depth()

        return obs
