"""
Step 2: Capture checkerboard photos and calibrate camera intrinsics (K, dist).

Examples:
  # 1. Capture ~20 tilted photos live from webcam, then calibrate automatically:
  python scripts/other/calibrate_camera_intrinsics.py --capture

  # 2. Re-run calibration on existing photos (optionally skipping an outlier):
  python scripts/other/calibrate_camera_intrinsics.py --skip calib_10.png
"""

import argparse
import glob
import os
import sys
from pathlib import Path

import cv2
import numpy as np

SRC_DIR = Path(__file__).resolve().parents[2]
PROJECT_ROOT = SRC_DIR.parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from cameras.camera_rig import DEFAULT_CAMERA_RESOLUTION


def open_camera(device: str, width: int, height: int) -> cv2.VideoCapture:
    """Opens a V4L2 camera device configured for MJPG at the requested resolution."""
    cap = cv2.VideoCapture(device, cv2.CAP_V4L2)
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open camera device: {device}")
    return cap


def capture_calibration_images(
    device: str,
    width: int,
    height: int,
    out_dir: Path,
    pattern: tuple[int, int],
) -> None:
    """Runs a live preview window; SPACE saves full-res frames when corners are detected."""
    out_dir.mkdir(parents=True, exist_ok=True)
    cap = open_camera(device, width, height)
    saved_pts: list[tuple[int, int]] = []
    count = len(list(out_dir.glob("*.png")))

    print(f"Saving calibration images to: {out_dir}")
    print("Controls: SPACE = save photo (when GREEN) | Q or ESC = finish & calibrate")

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                continue

            small = cv2.resize(frame, (960, 540))
            gray_small = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
            found, corners_small = cv2.findChessboardCorners(
                gray_small,
                pattern,
                cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE | cv2.CALIB_CB_FAST_CHECK,
            )

            vis = small.copy()
            for pt in saved_pts:
                cv2.circle(vis, pt, 3, (255, 180, 0), -1)

            if found:
                cv2.drawChessboardCorners(vis, pattern, corners_small, found)
                status = f"READY ({count} saved) - Press SPACE to capture"
                color = (0, 220, 0)
            else:
                status = f"Not detected ({count} saved) - Show full flat board"
                color = (0, 0, 255)

            cv2.rectangle(vis, (0, 0), (960, 44), (20, 20, 20), -1)
            cv2.putText(vis, status, (15, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.75, color, 2)
            cv2.imshow("Calibration Capture", vis)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            if key == 32 and found:
                gray_full = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                ok_full, _ = cv2.findChessboardCorners(gray_full, pattern, None)
                if not ok_full:
                    print("Hold steady and press SPACE again (full-res corner check missed).")
                    continue
                out_path = out_dir / f"calib_{count:02d}.png"
                cv2.imwrite(str(out_path), frame)
                saved_pts.extend((int(c[0][0]), int(c[0][1])) for c in corners_small)
                count += 1
                print(f"Saved {out_path.name} ({frame.shape[1]}x{frame.shape[0]})")
    finally:
        cap.release()
        cv2.destroyAllWindows()


def calibrate_from_directory(
    images_dir: Path,
    out_npz: Path,
    pattern: tuple[int, int],
    square_size_m: float,
    skip_files: set[str],
    compare_out: Path | None,
    fix_aspect_ratio: bool = False,
    allow_anisotropic: bool = False,
    max_aspect_deviation: float = 0.015,
) -> None:
    """Detects sub-pixel checkerboard corners across images and solves (K, dist)."""
    cols, rows = pattern
    objp = np.zeros((cols * rows, 3), np.float32)
    objp[:, :2] = np.mgrid[0:cols, 0:rows].T.reshape(-1, 2) * square_size_m

    objpoints: list[np.ndarray] = []
    imgpoints: list[np.ndarray] = []
    used_files: list[Path] = []
    img_shape: tuple[int, int] | None = None
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)

    image_paths = sorted(
        Path(p) for ext in ("*.png", "*.jpg", "*.jpeg") for p in glob.glob(str(images_dir / ext))
    )
    if not image_paths:
        raise FileNotFoundError(f"No calibration images found in {images_dir}")

    for path in image_paths:
        if path.name in skip_files:
            print(f"Skipping outlier: {path.name}")
            continue
        img = cv2.imread(str(path))
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        img_shape = gray.shape[::-1]  # (width, height)

        found, corners = cv2.findChessboardCorners(gray, pattern, None)
        if not found:
            print(f"Warning: checkerboard not found in {path.name}")
            continue

        corners_sub = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), criteria)
        objpoints.append(objp)
        imgpoints.append(corners_sub)
        used_files.append(path)

    if len(used_files) < 5 or img_shape is None:
        raise RuntimeError(f"Need at least 5 valid checkerboard images, found {len(used_files)}")

    flags = cv2.CALIB_FIX_ASPECT_RATIO if fix_aspect_ratio else 0
    ret, K, dist, rvecs, tvecs = cv2.calibrateCamera(
        objpoints, imgpoints, img_shape, None, None, flags=flags
    )

    print(f"\nUsed {len(used_files)}/{len(image_paths)} images at {img_shape}")
    print(f"Overall Reprojection RMS Error: {ret:.4f} px (ideal < 0.5 px)")
    print("Camera Matrix K:\n", np.round(K, 3))
    print("Distortion coeffs:\n", np.round(dist, 6))

    # Print worst per-image RMS errors so outliers are easy to identify
    errs = []
    for i, path in enumerate(used_files):
        proj, _ = cv2.projectPoints(objpoints[i], rvecs[i], tvecs[i], K, dist)
        rms = float(np.sqrt(np.mean(np.sum((imgpoints[i] - proj) ** 2, axis=2))))
        errs.append((rms, path.name))
    print("\nTop 5 highest-error images:")
    for rms, name in sorted(errs, reverse=True)[:5]:
        print(f"  {name}: {rms:.3f} px")

    # Sanity checks ---------------------------------------------------------
    fx, fy = float(K[0, 0]), float(K[1, 1])
    aspect = fx / fy if fy != 0 else float("nan")
    print(f"\nFocal aspect ratio fx/fy = {aspect:.4f} (square pixels should be ~1.000)")
    if fix_aspect_ratio:
        print("  (aspect ratio constrained during calibration)")
    if abs(aspect - 1.0) > max_aspect_deviation and not allow_anisotropic:
        raise RuntimeError(
            f"Calibration rejected: fx/fy = {aspect:.4f} deviates from 1.0 by "
            f"{abs(aspect - 1.0) * 100:.2f}% (limit {max_aspect_deviation * 100:.1f}%). "
            "This usually means the checkerboard had too little tilt diversity. "
            "Recapture with board tilts of roughly +/-30-45 deg in BOTH axes, "
            "or rerun with --fix-aspect-ratio (square-pixel cameras), "
            "or override with --allow-anisotropic. No .npz was written."
        )

    normals = []
    for rvec in rvecs:
        R, _ = cv2.Rodrigues(rvec)
        normals.append(R[:, 2])
    if normals:
        normals_arr = np.asarray(normals, dtype=np.float64)
        normals_arr /= np.linalg.norm(normals_arr, axis=1, keepdims=True)
        dots = np.abs(normals_arr @ normals_arr.T)
        max_tilt_deg = float(np.degrees(np.arccos(np.clip(dots.min(), -1.0, 1.0))))
        nx_span = float(normals_arr[:, 0].max() - normals_arr[:, 0].min())
        ny_span = float(normals_arr[:, 1].max() - normals_arr[:, 1].min())
        print(
            f"Board normal spread: nx span={nx_span:.3f}, ny span={ny_span:.3f}, "
            f"max pairwise tilt={max_tilt_deg:.1f} deg"
        )
        if max_tilt_deg < 20.0 or min(nx_span, ny_span) < 0.10:
            print(
                "  WARNING: low checkerboard tilt diversity. For reliable intrinsics, "
                "tilt the board strongly in BOTH axes (roughly +/-30-45 deg)."
            )

    out_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez(str(out_npz), K=K, dist=dist, img_shape=np.array(img_shape))
    print(f"\nSaved intrinsics to: {out_npz}")

    if compare_out is not None:
        sample = cv2.imread(str(used_files[0]))
        undist = cv2.undistort(sample, K, dist)
        comp = np.hstack([cv2.resize(sample, (960, 540)), cv2.resize(undist, (960, 540))])
        compare_out.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(compare_out), comp)
        print(f"Saved undistortion comparison to: {compare_out}")


def parse_args() -> argparse.Namespace:
    default_dir = PROJECT_ROOT / "out" / "camera_previews" / "calib_images"
    default_out = PROJECT_ROOT / "out" / "camera_previews" / "overhead_camera_intrinsics.npz"

    parser = argparse.ArgumentParser(
        description="Calibrate camera intrinsics (K, dist) for the overhead or wrist camera."
    )
    parser.add_argument("--capture", action="store_true", help="Capture calibration photos live before calibrating.")
    parser.add_argument("--capture-only", action="store_true", help="Only capture photos without running calibration.")
    parser.add_argument("--device", default="/dev/video0", help="V4L2 camera device path.")
    parser.add_argument("--width", type=int, default=DEFAULT_CAMERA_RESOLUTION[0], help="Capture width in px.")
    parser.add_argument("--height", type=int, default=DEFAULT_CAMERA_RESOLUTION[1], help="Capture height in px.")
    parser.add_argument("--images-dir", type=Path, default=default_dir, help="Directory of calibration images.")
    parser.add_argument("--out", type=Path, default=default_out, help="Output .npz path for K and dist.")
    parser.add_argument("--cols", type=int, default=8, help="Number of inner corners horizontally.")
    parser.add_argument("--rows", type=int, default=5, help="Number of inner corners vertically.")
    parser.add_argument("--square-size", type=float, default=0.025, help="Checkerboard square size in meters.")
    parser.add_argument("--skip", nargs="*", default=[], help="Image filenames to exclude (e.g. calib_10.png).")
    parser.add_argument("--compare-out", type=Path, default=None, help="Optional side-by-side undistortion image path.")
    parser.add_argument(
        "--fix-aspect-ratio",
        action="store_true",
        help="Constrain fx=fy during calibration (use for square-pixel cameras).",
    )
    parser.add_argument(
        "--allow-anisotropic",
        action="store_true",
        help="Save even when fx/fy deviates more than --max-aspect-deviation.",
    )
    parser.add_argument(
        "--max-aspect-deviation",
        type=float,
        default=0.015,
        help="Maximum allowed |fx/fy - 1| before refusing to save (default 0.015 = 1.5%%).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    pattern = (args.cols, args.rows)

    if args.capture or args.capture_only:
        capture_calibration_images(args.device, args.width, args.height, args.images_dir, pattern)
    if not args.capture_only:
        calibrate_from_directory(
            args.images_dir,
            args.out,
            pattern,
            args.square_size,
            set(args.skip),
            args.compare_out,
            args.fix_aspect_ratio,
            args.allow_anisotropic,
            args.max_aspect_deviation,
        )


if __name__ == "__main__":
    main()
