"""
Shared evaluation utilities for SO-101 policy evaluation scripts:
  - Common CLI flags (mandatory --exp-name, --video-dir, --save-videos, --tb-dir, etc.)
  - Experiment name validation from --exp-name
  - TensorBoard SummaryWriter initialization under runs/<exp_name>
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
    """Registers standardized experiment, video, TensorBoard, and plot flags."""
    parser.add_argument(
        "--exp-name",
        type=_non_empty_exp_name,
        required=True,
        help="Mandatory experiment name for eval_videos/<exp_name>/<timestamp>, TensorBoard runs/<exp_name>, and --plot-dir/<exp_name>",
    )
    parser.add_argument(
        "--video-dir",
        type=str,
        default="eval_videos",
        help="Base directory for evaluation videos; stored in <video-dir>/<exp_name>/<timestamp>/ (default: 'eval_videos')",
    )
    parser.add_argument(
        "--save-videos",
        type=str,
        choices=["failures", "all", "none"],
        default="failures",
        help="Which episodes to save as MP4 videos (default: 'failures')",
    )
    parser.add_argument(
        "--tb-dir",
        type=str,
        default="runs",
        help="Base TensorBoard directory; logs stored in <tb-dir>/<exp_name>/ (default: 'runs')",
    )
    parser.add_argument(
        "--save-episode-plots",
        action="store_true",
        default=False,
        help="Save per-episode observation/action PNGs to --plot-dir (disabled by default)",
    )
    parser.add_argument(
        "--save-summary-png",
        action="store_true",
        default=False,
        help="Also save summary heatmap PNG to --plot-dir in addition to TensorBoard",
    )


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


def create_tb_writer(tb_dir: str, exp_name: str, project_root: str):
    """Lazily creates a TensorBoard SummaryWriter at <tb_dir>/<exp_name>."""
    from torch.utils.tensorboard import SummaryWriter

    base_tb = resolve_path(tb_dir, project_root)
    log_dir = os.path.join(base_tb, exp_name)
    os.makedirs(log_dir, exist_ok=True)
    return SummaryWriter(log_dir=log_dir), log_dir


def log_eval_summary_scalars(
    writer,
    prefix: str,
    success_rate: float,
    all_episodes_mae: list[float],
    all_episodes_ee_err: list[float],
    global_step: int,
) -> None:
    """Logs standard overall evaluation scalar metrics to TensorBoard."""
    writer.add_scalar(f"{prefix}/success_rate", float(success_rate), global_step)
    if all_episodes_mae:
        writer.add_scalar(f"{prefix}/mean_joint_mae_deg", float(np.degrees(np.mean(all_episodes_mae))), global_step)
    if all_episodes_ee_err:
        writer.add_scalar(f"{prefix}/mean_ee_error_cm", float(np.mean(all_episodes_ee_err)), global_step)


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
