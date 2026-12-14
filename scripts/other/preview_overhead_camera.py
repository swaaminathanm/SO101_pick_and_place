"""
Live overhead camera preview with lens undistortion and workspace cropping.

Run standalone to preview a camera device (e.g. /dev/video0):
  python scripts/other/preview_overhead_camera.py --device /dev/video0
  python scripts/other/preview_overhead_camera.py --device /dev/video0 --show-raw

All undistortion and cropping helpers live in `cameras.camera_rig` (re-exported by `cameras`)
so the same preprocessing can be imported directly in inference scripts.
"""

import argparse
import sys
from pathlib import Path

import cv2

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from cameras import (
    DEFAULT_CAMERA_FPS,
    DEFAULT_CAMERA_RESOLUTION,
    DEFAULT_OVERHEAD_CALIB_PATH,
    OverheadImagePreprocessor,
)


def open_camera(device: str, width: int, height: int, fps: int) -> cv2.VideoCapture:
    """Opens a V4L2 camera device configured for MJPG at the requested resolution and FPS."""
    cap = cv2.VideoCapture(device, cv2.CAP_V4L2)
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    cap.set(cv2.CAP_PROP_FPS, fps)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open camera device: {device}")
    return cap


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Preview overhead camera feed with undistortion and workspace cropping."
    )
    parser.add_argument("--device", required=True, help="V4L2 camera device path (e.g. /dev/video0).")
    parser.add_argument(
        "--calib",
        type=Path,
        default=DEFAULT_OVERHEAD_CALIB_PATH,
        help="Path to overhead_camera_intrinsics.npz.",
    )
    parser.add_argument("--width", type=int, default=DEFAULT_CAMERA_RESOLUTION[0])
    parser.add_argument("--height", type=int, default=DEFAULT_CAMERA_RESOLUTION[1])
    parser.add_argument("--fps", type=int, default=DEFAULT_CAMERA_FPS)
    parser.add_argument(
        "--show-undistorted",
        action="store_true",
        help="Also display the full uncropped undistorted feed in a second window.",
    )
    parser.add_argument(
        "--show-raw",
        action="store_true",
        help="Also display the raw distorted feed in another window.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    preprocessor = OverheadImagePreprocessor(calib_path=args.calib)
    cap = open_camera(args.device, args.width, args.height, args.fps)

    win_cropped = "Overhead (Undistorted + Cropped)"
    cv2.namedWindow(win_cropped, cv2.WINDOW_NORMAL)
    if args.show_undistorted:
        win_undist = "Overhead (Undistorted)"
        cv2.namedWindow(win_undist, cv2.WINDOW_NORMAL)
    if args.show_raw:
        win_raw = "Overhead (Raw)"
        cv2.namedWindow(win_raw, cv2.WINDOW_NORMAL)

    print(f"Streaming {args.device} ({args.width}x{args.height} @ {args.fps}fps). Press 'q' or ESC to quit.")
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                print("Warning: failed to read frame from camera.")
                continue

            undistorted = preprocessor.undistort(frame)
            cropped = preprocessor.crop(undistorted)
            cv2.imshow(win_cropped, cropped)
            if args.show_undistorted:
                cv2.imshow(win_undist, undistorted)
            if args.show_raw:
                cv2.imshow(win_raw, frame)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
