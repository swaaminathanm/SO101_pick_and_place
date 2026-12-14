"""
Steps 3 & 4: Estimate exact overhead camera pose in Isaac Sim /World via solvePnP.

Workflow when you move the camera to a new mount:
  # 1. Snap a table photo and inspect which corner OpenCV labels as 0 (Origin), 1 (+col), 8 (+row):
  python scripts/other/estimate_camera_pose_pnp.py --capture --check-corners

  # 2. Measure (dx, dy) in meters from SO-101 shoulder-pan center to Corner 0, then solve PnP:
  python scripts/other/estimate_camera_pose_pnp.py --dx 0.20 --dy -0.19
"""

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from cameras.camera_rig import DEFAULT_CAMERA_RESOLUTION, DEFAULT_HORIZONTAL_APERTURE_MM
from envs.constants import ROBOT_SHOULDER_XY, WORKSPACE_HEIGHT


def capture_single_frame(device: str, width: int, height: int, out_path: Path, warmup_frames: int = 15) -> None:
    """Captures one settled frame from the webcam and saves it to out_path."""
    cap = cv2.VideoCapture(device, cv2.CAP_V4L2)
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open camera device: {device}")

    frame = None
    try:
        for _ in range(warmup_frames + 1):
            ret, frame = cap.read()
            if not ret:
                frame = None
    finally:
        cap.release()

    if frame is None:
        raise RuntimeError(f"Failed to capture frame from {device}")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), frame)
    print(f"Captured frame saved to: {out_path}")


def detect_subpixel_corners(img: np.ndarray, pattern: tuple[int, int]) -> np.ndarray:
    """Finds and refines checkerboard inner corners; returns shape (N, 2)."""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    found, corners = cv2.findChessboardCorners(gray, pattern, None)
    if not found:
        raise RuntimeError(f"Checkerboard {pattern} not detected in image!")
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
    corners_sub = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), criteria)
    return corners_sub.reshape(-1, 2)


def draw_corner_labels(vis: np.ndarray, img_pts: np.ndarray, cols: int) -> None:
    """Draws checkerboard order and highlights 0 (Origin), 1 (+col), and cols (+row)."""
    for idx, label, dy in [(0, "0 (Origin)", 35), (1, "1 (+col)", -20), (cols, f"{cols} (+row)", -20)]:
        pt = tuple(img_pts[idx].astype(int))
        cv2.circle(vis, pt, 10, (0, 255, 255), -1)
        cv2.putText(vis, label, (pt[0] + 14, pt[1] + dy), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 255), 3)


def draw_world_axes_at_origin(
    vis: np.ndarray,
    origin_world: np.ndarray,
    rvec: np.ndarray,
    tvec: np.ndarray,
    K: np.ndarray,
    dist: np.ndarray,
    axis_len: float = 0.10,
) -> None:
    """Projects 3D /World +X (red), +Y (green), +Z (blue) axes starting at origin_world (Corner 0)."""
    axes_3d = np.array(
        [
            origin_world,
            origin_world + np.array([axis_len, 0.0, 0.0]),
            origin_world + np.array([0.0, axis_len, 0.0]),
            origin_world + np.array([0.0, 0.0, axis_len]),
        ],
        dtype=np.float64,
    )
    pts_2d, _ = cv2.projectPoints(axes_3d, rvec, tvec, K, dist)
    pts = [tuple(p.ravel().astype(int)) for p in pts_2d]
    for tip, color in zip(pts[1:], [(0, 0, 255), (0, 255, 0), (255, 0, 0)]):
        cv2.line(vis, pts[0], tip, color, 4)


def normalize_vec(vec: list[float], name: str) -> np.ndarray:
    """Converts a 3-element list into a unit float64 vector."""
    arr = np.asarray(vec, dtype=np.float64)
    norm = np.linalg.norm(arr)
    if norm < 1e-8:
        raise ValueError(f"{name} cannot be a zero vector")
    return arr / norm


def solve_world_pose(
    img: np.ndarray,
    img_pts: np.ndarray,
    calib_npz: Path,
    pattern: tuple[int, int],
    square_size_m: float,
    origin_world: np.ndarray,
    col_dir: np.ndarray,
    row_dir: np.ndarray,
    horiz_aperture_mm: float,
    overlay_out: Path | None,
) -> None:
    """Runs solvePnP, converts OpenCV camera frame to Isaac Sim USD axes, and prints results."""
    calib = np.load(str(calib_npz))
    K = calib["K"]
    dist = calib["dist"]
    img_w, img_h = calib["img_shape"]

    if (img.shape[1], img.shape[0]) != (int(img_w), int(img_h)):
        raise ValueError(
            f"Image resolution {(img.shape[1], img.shape[0])} does not match "
            f"calibrated intrinsics resolution {(int(img_w), int(img_h))}!"
        )

    cols, rows = pattern
    grid = np.mgrid[0:cols, 0:rows].T.reshape(-1, 2)
    obj_pts_world = (
        origin_world
        + (grid[:, 0:1] * square_size_m) * col_dir
        + (grid[:, 1:2] * square_size_m) * row_dir
    )

    ok, rvec, tvec = cv2.solvePnP(obj_pts_world, img_pts, K, dist, flags=cv2.SOLVEPNP_ITERATIVE)
    if not ok:
        raise RuntimeError("cv2.solvePnP failed!")

    proj_pts, _ = cv2.projectPoints(obj_pts_world, rvec, tvec, K, dist)
    reproj_rms = float(np.sqrt(np.mean(np.sum((img_pts - proj_pts.reshape(-1, 2)) ** 2, axis=1))))

    # Invert T_cam_from_world -> T_world_from_cam (OpenCV camera axes)
    R_cam_world, _ = cv2.Rodrigues(rvec)
    R_world_cam_cv = R_cam_world.T
    cam_pos_world = (-R_world_cam_cv @ tvec).flatten()

    # OpenCV (+X right, +Y down, +Z fwd) -> Isaac Sim USD (+X right, +Y up, -Z fwd)
    R_world_cam_usd = R_world_cam_cv @ np.diag([1.0, -1.0, -1.0])
    rot = Rotation.from_matrix(R_world_cam_usd)
    quat_wxyz = rot.as_quat(scalar_first=True).astype(np.float32)
    euler_xyz_deg = rot.as_euler("XYZ", degrees=True).astype(np.float32)

    fx_px, fy_px = float(K[0, 0]), float(K[1, 1])
    focal_length_mm = fx_px * (horiz_aperture_mm / float(img_w))
    vert_aperture_mm = focal_length_mm * (float(img_h) / fy_px)

    print(f"ORIGIN_WORLD: {np.round(origin_world, 4).tolist()}")
    print(f"PnP Reprojection RMS Error: {reproj_rms:.3f} px (want < 1.0 px)")
    print("\n=== PASTE INTO cameras/camera_rig.py ===")
    print(f"DEFAULT_FOCAL_LENGTH_MM = {focal_length_mm:.4f}")
    print(f"DEFAULT_VERTICAL_APERTURE_MM = {vert_aperture_mm:.4f}  # or keep 2.916 for square pixels")
    print(f"OVERHEAD_CAM_POS = np.array({np.round(cam_pos_world, 4).tolist()}, dtype=np.float32)")
    print(
        f"OVERHEAD_CAM_QUAT = np.array({np.round(quat_wxyz, 5).tolist()}, dtype=np.float32)"
        "  # [w, x, y, z] for camera_axes='usd'"
    )
    print(f"Euler XYZ (deg): {np.round(euler_xyz_deg, 2).tolist()}")

    if overlay_out is not None:
        vis = img.copy()
        draw_corner_labels(vis, img_pts, cols)
        draw_world_axes_at_origin(vis, origin_world, rvec, tvec, K, dist, axis_len=0.10)
        overlay_out.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(overlay_out), vis)
        print(f"Saved PnP verification overlay to: {overlay_out}")


def parse_args() -> argparse.Namespace:
    default_intrinsics = PROJECT_ROOT / "camera_previews" / "overhead_camera_intrinsics.npz"
    default_image = PROJECT_ROOT / "camera_previews" / "pnp_table.png"
    default_overlay = PROJECT_ROOT / "camera_previews" / "pnp_overlay.png"

    parser = argparse.ArgumentParser(description="Estimate Isaac Sim overhead camera pose using solvePnP.")
    parser.add_argument("--intrinsics", type=Path, default=default_intrinsics, help="Path to overhead_camera_intrinsics.npz.")
    parser.add_argument("--image", type=Path, default=default_image, help="Path to tabletop checkerboard photo.")
    parser.add_argument("--capture", action="store_true", help="Capture a fresh photo from --device into --image.")
    parser.add_argument("--device", default="/dev/video0", help="V4L2 camera device path (used with --capture).")
    parser.add_argument("--width", type=int, default=DEFAULT_CAMERA_RESOLUTION[0], help="Capture width in px.")
    parser.add_argument("--height", type=int, default=DEFAULT_CAMERA_RESOLUTION[1], help="Capture height in px.")
    parser.add_argument("--check-corners", action="store_true", help="Only detect and label corners 0, 1, cols.")
    parser.add_argument("--dx", type=float, default=None, help="Meters forward (+X) from shoulder-pan center to Corner 0.")
    parser.add_argument("--dy", type=float, default=None, help="Meters sideways (+Y left, -Y right) to Corner 0.")
    parser.add_argument("--z", type=float, default=WORKSPACE_HEIGHT, help="Tabletop elevation in /World meters.")
    parser.add_argument("--col-dir", nargs=3, type=float, default=[0.0, 1.0, 0.0], help="Unit dir from Corner 0 -> 1.")
    parser.add_argument("--row-dir", nargs=3, type=float, default=[1.0, 0.0, 0.0], help="Unit dir from Corner 0 -> cols.")
    parser.add_argument("--cols", type=int, default=8, help="Inner corners horizontally.")
    parser.add_argument("--rows", type=int, default=5, help="Inner corners vertically.")
    parser.add_argument("--square-size", type=float, default=0.025, help="Checkerboard square size in meters.")
    parser.add_argument("--horiz-aperture", type=float, default=DEFAULT_HORIZONTAL_APERTURE_MM, help="USD sensor width (mm).")
    parser.add_argument("--overlay-out", type=Path, default=default_overlay, help="Output verification overlay path.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    pattern = (args.cols, args.rows)

    if args.capture:
        capture_single_frame(args.device, args.width, args.height, args.image)

    img = cv2.imread(str(args.image))
    if img is None:
        raise FileNotFoundError(f"Could not read image: {args.image} (pass --capture to snap one)")

    img_pts = detect_subpixel_corners(img, pattern)

    if args.check_corners:
        vis = img.copy()
        draw_corner_labels(vis, img_pts, args.cols)
        args.overlay_out.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(args.overlay_out), vis)
        print(f"Saved corner order check to: {args.overlay_out}")
        print("Inspect the image, measure (dx, dy) to Corner 0, and re-run without --check-corners.")
        return

    if args.dx is None or args.dy is None:
        raise ValueError("Please provide --dx and --dy (in meters from SO-101 shoulder-pan center), or pass --check-corners.")

    origin_world = np.array([ROBOT_SHOULDER_XY[0] + args.dx, ROBOT_SHOULDER_XY[1] + args.dy, args.z], dtype=np.float64)
    col_dir = normalize_vec(args.col_dir, "--col-dir")
    row_dir = normalize_vec(args.row_dir, "--row-dir")

    solve_world_pose(
        img=img,
        img_pts=img_pts,
        calib_npz=args.intrinsics,
        pattern=pattern,
        square_size_m=args.square_size,
        origin_world=origin_world,
        col_dir=col_dir,
        row_dir=row_dir,
        horiz_aperture_mm=args.horiz_aperture,
        overlay_out=args.overlay_out,
    )


if __name__ == "__main__":
    main()
