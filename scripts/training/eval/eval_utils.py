"""
Shared evaluation utilities for SO-101 policy evaluation scripts:
  - Common CLI flags (mandatory --exp-name, --video-dir, --save-videos, etc.)
  - Experiment name validation from --exp-name
  - Side-by-side (Overhead + Wrist) MP4 video saving under eval_videos/<exp_name>/<timestamp>
"""

import os
import argparse
import datetime
import numpy as np

_PROCESS_RUN_TIMESTAMP = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")


def make_run_timestamp() -> str:
    """Returns a formatted timestamp string (YYYYMMDD_HHMMSS) for an eval run."""
    return datetime.datetime.now().strftime("%Y%m%d_%H%M%S")


def _non_empty_exp_name(value: str) -> str:
    """Validates that --exp-name is non-empty and not a relative path token."""
    cleaned = value.strip()
    if not cleaned or cleaned in (".", ".."):
        raise argparse.ArgumentTypeError("--exp-name must be a non-empty experiment name.")
    return cleaned


def add_common_eval_args(parser: argparse.ArgumentParser) -> None:
    """Registers standardized experiment and video flags."""
    parser.add_argument(
        "--exp-name",
        type=_non_empty_exp_name,
        required=True,
        help="Mandatory experiment name for eval_videos/<exp_name>/<timestamp>",
    )
    parser.add_argument(
        "--video-dir",
        type=str,
        default="eval_videos",
        help="Base directory for evaluation videos; stored in <video-dir>/<exp_name>/<timestamp>/ (default: 'eval_videos')",
    )
    parser.add_argument(
        "--log-dir",
        type=str,
        default="eval_logs",
        help="Base directory for per-episode precision metric CSVs; stored in <log-dir>/<exp_name>/<timestamp>/episodes.csv (default: 'eval_logs')",
    )
    parser.add_argument(
        "--save-videos",
        type=str,
        choices=["failures", "all", "none"],
        default="failures",
        help="Which episodes to save as MP4 videos (default: 'failures')",
    )
    parser.add_argument(
        "--hide-overhead",
        action="store_true",
        default=False,
        help="Disable and hide the overhead camera (policy receives black frames)",
    )
    parser.add_argument(
        "--hide-wrist",
        action="store_true",
        default=False,
        help="Disable and hide the wrist camera (policy receives black frames)",
    )


def format_camera_status(args: argparse.Namespace) -> str:
    """Returns a human-readable summary of which cameras are active vs. hidden."""
    overhead_state = "HIDDEN" if getattr(args, "hide_overhead", False) else "ON"
    wrist_state = "HIDDEN" if getattr(args, "hide_wrist", False) else "ON"
    return f"Overhead={overhead_state} | Wrist={wrist_state}"


def resolve_path(path: str, project_root: str) -> str:
    """Resolves a path relative to project_root when not already absolute."""
    if os.path.isabs(path):
        return path
    return os.path.join(project_root, path)


def resolve_exp_name(checkpoint_path: str, exp_name: str | None) -> str:
    """Validates and returns the mandatory explicit exp_name (never falls back to model dir)."""
    del checkpoint_path  # Unused; kept in signature for caller compatibility.
    cleaned = exp_name.strip() if exp_name else ""
    if not cleaned or cleaned in (".", ".."):
        raise ValueError("--exp-name is required and must be non-empty.")
    return cleaned


def should_save_video(save_videos_mode: str, is_success: bool) -> bool:
    """Determines whether an episode video should be written based on policy mode."""
    if save_videos_mode == "all":
        return True
    if save_videos_mode == "failures":
        return not is_success
    return False


def make_eval_video_path(
    video_dir: str,
    exp_name: str,
    suite: str,
    mode: str,
    tag: str,
    ep_num: int,
    is_success: bool,
    project_root: str,
    run_timestamp: str | None = None,
) -> str:
    """Builds a descriptive MP4 output path inside <video_dir>/<exp_name>/<timestamp>/."""
    base_video = resolve_path(video_dir, project_root)
    ts_dir = (run_timestamp or _PROCESS_RUN_TIMESTAMP).strip()
    exp_video_dir = os.path.join(base_video, exp_name, ts_dir)
    os.makedirs(exp_video_dir, exist_ok=True)

    status = "SUCCESS" if is_success else "FAIL"
    dt_str = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    tag_part = f"_{tag}" if tag else ""
    filename = f"{suite}_{mode}{tag_part}_ep{ep_num:03d}_{status}_{dt_str}.mp4"
    return os.path.join(exp_video_dir, filename)


def save_eval_video(
    overhead_frames: list[np.ndarray],
    wrist_frames: list[np.ndarray],
    output_path: str,
    fps: int = 30,
) -> str | None:
    """Encodes side-by-side Overhead + Wrist RGB frames into an H.264 MP4 video."""
    if not overhead_frames or not wrist_frames:
        return None

    import imageio.v2 as imageio

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    num_frames = min(len(overhead_frames), len(wrist_frames))
    h = overhead_frames[0].shape[0]
    divider = np.full((h, 4, 3), 30, dtype=np.uint8)

    try:
        writer = imageio.get_writer(
            output_path,
            fps=fps,
            codec="libx264",
            pixelformat="yuv420p",
            macro_block_size=1,
            ffmpeg_params=["-g", "15"],
        )
        for i in range(num_frames):
            ov = np.asarray(overhead_frames[i], dtype=np.uint8)
            wr = np.asarray(wrist_frames[i], dtype=np.uint8)
            combined = np.concatenate([ov, divider, wr], axis=1)
            writer.append_data(combined)
        writer.close()
        size_kb = os.path.getsize(output_path) / 1024.0
        print(f"  [Video Saved] {output_path} ({num_frames} frames, {size_kb:.1f} KB)")
        return output_path
    except Exception as e:
        print(f"  [Warning] Failed to write eval video {output_path}: {e}")
        return None
