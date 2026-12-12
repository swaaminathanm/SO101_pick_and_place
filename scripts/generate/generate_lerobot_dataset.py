"""
Generate Demonstration Dataset in Hugging Face LeRobot v2.0 Parquet Format
for SO-101 Pick-and-Place task in Isaac Sim using SO101LegoPickPlaceGymEnv.

Dataset Structure Created:
  <output_dir>/
  ├── meta/
  │   ├── info.json
  │   └── episodes.jsonl
  ├── data/
  │   └── chunk-000/
  │       ├── episode_000000.parquet
  │       ├── episode_000001.parquet
  │       └── ...
  └── videos/
      ├── observation.images.overhead/
      │   └── episode_000000.mp4
      └── observation.images.wrist/
          └── episode_000000.mp4
"""

import os
import sys
import json
import time
import signal
import random
import argparse
import subprocess
import numpy as np
import imageio.v2 as imageio

# Ensure project root is in sys.path
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(os.path.dirname(CURRENT_DIR))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from envs.env_utils import (
    QUADRANT_LABELS,
    QUADRANT_ORDER,
    add_workspace_args,
    build_workspace_cli_flags,
    normalize_quadrant_spec,
    resolve_workspace_env_kwargs,
)

# Parse known CLI flags before SimulationApp startup
parser = argparse.ArgumentParser(description="SO-101 LeRobot Demonstration Dataset Generator")
parser.add_argument("--headless", action="store_true", default=True, help="Run simulation headlessly")
parser.add_argument("--workers", type=int, default=1, help="Number of parallel Isaac Sim workers to spawn (default: 1)")
parser.add_argument("--worker-id", type=int, default=0, help="Worker ID for parallel collection")
parser.add_argument("--schedule-offset", type=int, default=0, help="Episode offset for stratified schedules across parallel workers")
parser.add_argument("--keep-workers", action="store_true", default=False, help="Keep temporary worker_* directories after consolidation")
parser.add_argument("--num-episodes", type=int, default=10, help="Number of successful episodes to collect")
parser.add_argument("--max-steps", type=int, default=400, help="Max control steps per episode (default: 400 = ~13.3s at 30Hz)")
parser.add_argument("--record-interval", type=int, default=2, help="Subsample rate / decimation (2 = 30Hz from 60Hz physics)")
parser.add_argument("--output-dir", type=str, default="./lerobot_dataset", help="Output directory for this worker")

# Granular domain randomization flags
parser.add_argument("--brick-rot", nargs="+", default=["full"],
                    help="Brick rotation modes: none, yaw, xrot, yrot, full (e.g. --brick-rot xrot yaw. Default: full)")
parser.add_argument("--randomize-color", action="store_true", default=True, help="Randomize brick albedo color (default: True)")
parser.add_argument("--no-randomize-color", dest="randomize_color", action="store_false", help="Keep fixed single brick color")
parser.add_argument("--randomize-bin", action="store_true", default=True, help="Randomize bin position and yaw (default: True)")
parser.add_argument("--no-randomize-bin", dest="randomize_bin", action="store_false", help="Keep fixed bin pose")
parser.add_argument("--randomize-lighting", action="store_true", default=True, help="Randomize domestic tabletop lighting (default: True)")
parser.add_argument("--no-randomize-lighting", dest="randomize_lighting", action="store_false", help="Keep fixed ceiling light")
parser.add_argument("--randomize-brick-pos", "--randomize-pos", dest="randomize_brick_pos", action="store_true", default=True, help="Randomize brick tabletop position (default: True)")
parser.add_argument("--no-randomize-brick-pos", "--no-randomize-pos", dest="randomize_brick_pos", action="store_false", help="Keep fixed brick tabletop position")
parser.add_argument("--stratify-pos", action="store_true", default=False, help="Enable cell-based grid stratification for brick position (default: False)")
parser.add_argument("--target-cells", "--cells", type=int, nargs="+", default=None,
                    help="Specific grid cell indices to collect data for (e.g. --target-cells 6, or --target-cells 6 7)")
parser.add_argument("--grid-cells-x", type=int, default=3, help="Grid cells along X axis (default: 3)")
parser.add_argument("--grid-cells-y", type=int, default=3, help="Grid cells along Y axis (default: 3)")
parser.add_argument("--stratify-yaw", action="store_true", default=False,
                    help="Enable octant-based stratification for brick tabletop yaw rotation (default: False)")
parser.add_argument("--num-yaw-bins", type=int, default=8,
                    help="Number of yaw sectors across 360 degrees (default: 8 octants)")
parser.add_argument("--target-yaw-bins", "--yaw-bins", type=int, nargs="+", default=None,
                    help="Specific yaw octant indices to collect data for (e.g. --target-yaw-bins 0 1 2)")
parser.add_argument("--stratify-xrot", "--stratify-rot", dest="stratify_rot", action="store_true", default=False,
                    help="Enable stratification across discrete brick X-rotation bins (default: False)")
parser.add_argument("--num-xrot-bins", type=int, default=4,
                    help="Number of discrete X-rotation bins (default: 4: [0, 90, 180, 270])")
parser.add_argument("--target-xrot-bins", "--xrot-bins", dest="target_xrot_bins", type=int, nargs="+", default=None,
                    help="Specific X-rotation bin indices to collect data for (e.g. --target-xrot-bins 1 2 3)")
parser.add_argument("--stratify-yrot", dest="stratify_yrot", action="store_true", default=False,
                    help="Enable stratification across discrete brick Y-rotation (pitch) bins (default: False)")
parser.add_argument("--num-yrot-bins", dest="num_yrot_bins", type=int, default=4,
                    help="Number of discrete Y-rotation bins (default: 4: [0, 90, 180, 270])")
parser.add_argument("--target-yrot-bins", dest="target_yrot_bins", type=int, nargs="+", default=None,
                    help="Specific Y-rotation bin indices to collect data for (e.g. --target-yrot-bins 1 2 3)")
parser.add_argument("--stratify-bin-pos", action="store_true", default=False,
                    help="Enable cell-based grid stratification for bin position (default: False)")
parser.add_argument("--target-bin-cells", "--bin-cells", dest="target_bin_cells", type=int, nargs="+", default=None,
                    help="Specific bin grid cell indices to collect data for (e.g. --target-bin-cells 0 1 2)")
parser.add_argument("--bin-grid-cells-x", type=int, default=3, help="Bin grid cells along X axis (default: 3)")
parser.add_argument("--bin-grid-cells-y", type=int, default=3, help="Bin grid cells along Y axis (default: 3)")
parser.add_argument("--randomize-bin-yaw", dest="randomize_bin_yaw", action="store_true", default=True,
                    help="Randomize bin tabletop yaw rotation 0-360 deg (default: True)")
parser.add_argument("--no-randomize-bin-yaw", dest="randomize_bin_yaw", action="store_false",
                    help="Keep fixed bin tabletop yaw rotation (0 deg)")
parser.add_argument("--stratify-quadrants", action="store_true", default=False,
                    help="Enable balanced 4-quadrant (bin, brick) stratification: ll, lr, rl, rr (default: False)")
parser.add_argument("--target-quadrants", "--quadrants", dest="target_quadrants", nargs="+", default=None,
                    help="Specific (bin, brick) quadrants to collect: ll, lr, rl, rr or 0..3")
parser.add_argument("--debug-draw", action="store_true", default=False, help="Enable viewport debug draw lines (default: False)")
add_workspace_args(parser)
args, _ = parser.parse_known_args()

if args.target_quadrants is not None:
    try:
        args.target_quadrants = [normalize_quadrant_spec(q)[1] for q in args.target_quadrants]
    except ValueError as exc:
        parser.error(str(exc))

if (args.full_workspace or args.stratify_quadrants or args.target_quadrants is not None) and (
    args.stratify_pos
    or args.target_cells is not None
    or args.stratify_bin_pos
    or args.target_bin_cells is not None
):
    parser.error("--full-workspace and quadrant stratification cannot be combined with 3x3 cell stratification flags.")

if args.target_bin_cells is not None:
    _total_bin_cells = max(1, args.bin_grid_cells_x) * max(1, args.bin_grid_cells_y)
    _invalid_bin_cells = [c for c in args.target_bin_cells if not (0 <= int(c) < _total_bin_cells)]
    if _invalid_bin_cells:
        parser.error(
            f"--target-bin-cells {_invalid_bin_cells} out of range: valid indices are "
            f"0..{_total_bin_cells - 1} for a {args.bin_grid_cells_x}x{args.bin_grid_cells_y} bin grid."
        )


def _get_num_gpus() -> int:
    """Detects available NVIDIA GPUs via nvidia-smi."""
    try:
        output = subprocess.check_output(["nvidia-smi", "-L"], text=True, stderr=subprocess.DEVNULL)
        lines = [line.strip() for line in output.strip().splitlines() if line.strip()]
        return max(1, len(lines))
    except Exception:
        return 1


def _build_worker_flags(parsed_args: argparse.Namespace) -> list[str]:
    """Serializes dataset generation flags for spawning worker subprocesses."""
    flags = [
        "--max-steps", str(parsed_args.max_steps),
        "--record-interval", str(parsed_args.record_interval),
        "--brick-rot", *[str(m) for m in parsed_args.brick_rot],
        "--randomize-color" if parsed_args.randomize_color else "--no-randomize-color",
        "--randomize-bin" if parsed_args.randomize_bin else "--no-randomize-bin",
        "--randomize-lighting" if parsed_args.randomize_lighting else "--no-randomize-lighting",
        "--randomize-brick-pos" if parsed_args.randomize_brick_pos else "--no-randomize-brick-pos",
    ]
    if parsed_args.headless:
        flags.append("--headless")
    if parsed_args.debug_draw:
        flags.append("--debug-draw")
    if parsed_args.stratify_pos or parsed_args.target_cells is not None:
        flags.extend([
            "--stratify-pos",
            "--grid-cells-x", str(parsed_args.grid_cells_x),
            "--grid-cells-y", str(parsed_args.grid_cells_y),
        ])
        if parsed_args.target_cells is not None:
            flags.extend(["--target-cells", *[str(c) for c in parsed_args.target_cells]])
    if parsed_args.stratify_yaw or parsed_args.target_yaw_bins is not None:
        flags.extend(["--stratify-yaw", "--num-yaw-bins", str(parsed_args.num_yaw_bins)])
        if parsed_args.target_yaw_bins is not None:
            flags.extend(["--target-yaw-bins", *[str(b) for b in parsed_args.target_yaw_bins]])
    if parsed_args.stratify_rot or parsed_args.target_xrot_bins is not None:
        flags.extend(["--stratify-xrot", "--num-xrot-bins", str(parsed_args.num_xrot_bins)])
        if parsed_args.target_xrot_bins is not None:
            flags.extend(["--target-xrot-bins", *[str(b) for b in parsed_args.target_xrot_bins]])
    if parsed_args.stratify_yrot or parsed_args.target_yrot_bins is not None:
        flags.extend(["--stratify-yrot", "--num-yrot-bins", str(parsed_args.num_yrot_bins)])
        if parsed_args.target_yrot_bins is not None:
            flags.extend(["--target-yrot-bins", *[str(b) for b in parsed_args.target_yrot_bins]])
    if parsed_args.stratify_bin_pos or parsed_args.target_bin_cells is not None:
        flags.extend([
            "--stratify-bin-pos",
            "--bin-grid-cells-x", str(parsed_args.bin_grid_cells_x),
            "--bin-grid-cells-y", str(parsed_args.bin_grid_cells_y),
        ])
        if parsed_args.target_bin_cells is not None:
            flags.extend(["--target-bin-cells", *[str(c) for c in parsed_args.target_bin_cells]])
    if not parsed_args.randomize_bin_yaw:
        flags.append("--no-randomize-bin-yaw")
    if parsed_args.stratify_quadrants or parsed_args.target_quadrants is not None:
        flags.append("--stratify-quadrants")
        if parsed_args.target_quadrants is not None:
            flags.extend(["--target-quadrants", *[str(q) for q in parsed_args.target_quadrants]])
    flags.extend(build_workspace_cli_flags(parsed_args))
    return flags


def run_parallel_workers(parsed_args: argparse.Namespace) -> None:
    """Spawns parallel Isaac Sim workers and consolidates their outputs into one LeRobot dataset."""
    num_workers = max(1, int(parsed_args.workers))
    total_episodes = max(1, int(parsed_args.num_episodes))
    output_dir = parsed_args.output_dir
    if not os.path.isabs(output_dir):
        output_dir = os.path.join(PROJECT_ROOT, output_dir)
    output_dir = os.path.abspath(output_dir)

    num_gpus = _get_num_gpus()
    worker_flags = _build_worker_flags(parsed_args)

    # Distribute episodes evenly across workers so total equals --num-episodes exactly
    base_eps = total_episodes // num_workers
    rem_eps = total_episodes % num_workers
    worker_specs = []
    offset = int(parsed_args.schedule_offset)
    for i in range(num_workers):
        ep_count = base_eps + (1 if i < rem_eps else 0)
        if ep_count <= 0:
            continue
        worker_specs.append((i, ep_count, offset))
        offset += ep_count

    print("========================================================")
    print("  SO-101 LeRobot Parallel Dataset Generation")
    print(f"  Total Target Episodes: {total_episodes} across {len(worker_specs)} workers")
    print(f"  Detected GPUs:         {num_gpus}")
    print(f"  Output Directory:      {output_dir}")
    print(f"  Worker Flags:          {' '.join(worker_flags)}")
    print("========================================================\n")

    os.makedirs(output_dir, exist_ok=True)
    run_script = os.path.join(PROJECT_ROOT, "run.sh")
    generator_script = os.path.abspath(__file__)

    worker_procs: list[subprocess.Popen] = []
    worker_log_files = []

    def cleanup_procs(signum=None, frame=None):
        print("\n[Generator] Terminating all active worker processes...")
        for p in worker_procs:
            if p.poll() is None:
                try:
                    p.terminate()
                except Exception:
                    pass
        for p in worker_procs:
            if p.poll() is None:
                try:
                    p.kill()
                except Exception:
                    pass
        for lf in worker_log_files:
            try:
                lf.close()
            except Exception:
                pass
        if signum is not None:
            sys.exit(1)

    signal.signal(signal.SIGINT, cleanup_procs)
    signal.signal(signal.SIGTERM, cleanup_procs)

    try:
        for worker_id, ep_count, sched_offset in worker_specs:
            gpu_id = worker_id % num_gpus
            worker_dir = os.path.join(output_dir, f"worker_{worker_id}")
            log_path = os.path.join(output_dir, f"worker_{worker_id}.log")
            log_file = open(log_path, "w")
            worker_log_files.append(log_file)

            cmd = [
                run_script,
                generator_script,
                "--workers", "1",
                "--worker-id", str(worker_id),
                "--num-episodes", str(ep_count),
                "--schedule-offset", str(sched_offset),
                "--output-dir", worker_dir,
            ] + worker_flags

            env = os.environ.copy()
            env["CUDA_VISIBLE_DEVICES"] = str(gpu_id)

            p = subprocess.Popen(
                cmd,
                cwd=PROJECT_ROOT,
                stdout=log_file,
                stderr=subprocess.STDOUT,
                env=env,
            )
            worker_procs.append(p)
            print(
                f"  [Worker {worker_id}] Launched on GPU {gpu_id} "
                f"({ep_count} eps, offset={sched_offset}, PID={p.pid}) -> Log: {log_path}"
            )

        print(f"\nAll {len(worker_specs)} parallel workers running. Waiting for completion...")
        print(f"Monitor live progress with: tail -f {output_dir}/worker_*.log\n")

        start_time = time.time()
        while True:
            alive = [p for p in worker_procs if p.poll() is None]
            if not alive:
                break
            elapsed = time.time() - start_time
            print(f"  [Progress] {len(alive)}/{len(worker_specs)} workers active ({int(elapsed)}s elapsed)...", end="\r")
            time.sleep(3)

        print("\n")
        failed = [(worker_specs[idx][0], p.poll()) for idx, p in enumerate(worker_procs) if p.poll() != 0]
        if failed:
            print(f"[Error] Workers exited with errors: {failed}")
            print(f"Check worker logs in {output_dir}/")
            sys.exit(1)

        print("All worker processes completed successfully!")
    finally:
        for lf in worker_log_files:
            try:
                lf.close()
            except Exception:
                pass

    print("\n========================================================")
    print("  Consolidating worker datasets into unified format...")
    print("========================================================")
    try:
        from scripts.other.consolidate_dataset import consolidate
        consolidate(output_base=output_dir, keep_worker_dirs=parsed_args.keep_workers)
    except (ImportError, ModuleNotFoundError):
        consolidate_script = os.path.join(PROJECT_ROOT, "scripts", "other", "consolidate_dataset.py")
        consolidate_cmd = [run_script, consolidate_script, "--output-base", output_dir]
        if parsed_args.keep_workers:
            consolidate_cmd.append("--keep-workers")
        subprocess.check_call(consolidate_cmd, cwd=PROJECT_ROOT)


if args.workers > 1:
    run_parallel_workers(args)
    sys.exit(0)

# Initialize Isaac Sim SimulationApp (single-worker execution)
from isaacsim import SimulationApp

simulation_app = SimulationApp({"headless": args.headless})

import pyarrow as pa
import pyarrow.parquet as pq
from envs import SO101LegoPickPlaceGymEnv
from envs.constants import ROBOT_PRIM_PATH
from motion import SO101PickPlaceController


def write_video(frames: list[np.ndarray], output_mp4_path: str, fps: int = 30):
    """Encodes a list of RGB frames into an MP4 video using imageio (H.264)."""
    os.makedirs(os.path.dirname(output_mp4_path), exist_ok=True)
    if not frames:
        print(f"[Warning] No frames to write for {output_mp4_path}")
        return

    try:
        writer = imageio.get_writer(
            output_mp4_path,
            fps=fps,
            codec="libx264",
            pixelformat="yuv420p",
            ffmpeg_params=["-g", "15"],  # Fast random-access seeking for VLA dataloaders
        )
        for frame in frames:
            writer.append_data(frame.astype(np.uint8))
        writer.close()
        file_size_kb = os.path.getsize(output_mp4_path) / 1024.0
        print(f"  [Video] Written: {output_mp4_path} ({len(frames)} frames, {file_size_kb:.1f} KB)")
    except Exception as e:
        print(f"[Error writing video {output_mp4_path}]: {e}")


def main():
    # Distinct random seed per worker to guarantee diverse data
    worker_seed = 42 + args.worker_id * 1000
    np.random.seed(worker_seed)
    random.seed(worker_seed)

    print(f"\n=======================================================")
    print(f"  [Worker {args.worker_id}] SO-101 LeRobot Dataset Generator")
    print(f"  Target Successful Episodes: {args.num_episodes}")
    print(f"  Random Seed:               {worker_seed}")
    print(f"  Output Directory:          {os.path.abspath(args.output_dir)}")
    print(f"=======================================================\n")

    # Recording rate: 60Hz physics / record_interval (default 2 -> 30 FPS)
    FPS = int(60 / args.record_interval)

    ws_kwargs = resolve_workspace_env_kwargs(args)
    if args.stratify_quadrants or args.target_quadrants is not None:
        ws_kwargs["full_workspace"] = True

    # 1. Instantiate Clean Gymnasium Environment with granular randomizations
    env = SO101LegoPickPlaceGymEnv(
        simulation_app=simulation_app,
        img_size=None,  # Keep native 1080p (1920x1080) resolution for video encoding
        decimation=args.record_interval,
        max_episode_steps=args.max_steps,
        randomize=True,
        brick_rot=args.brick_rot,
        randomize_color=args.randomize_color,
        randomize_bin=args.randomize_bin or args.stratify_bin_pos or (args.target_bin_cells is not None) or args.stratify_quadrants or (args.target_quadrants is not None),
        randomize_lighting=args.randomize_lighting,
        randomize_brick_pos=args.randomize_brick_pos or (args.target_cells is not None) or args.stratify_quadrants or (args.target_quadrants is not None),
        debug_draw=args.debug_draw,
        stratify_brick_pos=args.stratify_pos or (args.target_cells is not None),
        grid_cells_x=args.grid_cells_x,
        grid_cells_y=args.grid_cells_y,
        stratify_yaw=args.stratify_yaw or (args.target_yaw_bins is not None),
        num_yaw_bins=args.num_yaw_bins,
        stratify_rot=args.stratify_rot or (args.target_xrot_bins is not None),
        num_xrot_bins=args.num_xrot_bins,
        stratify_yrot=args.stratify_yrot or (args.target_yrot_bins is not None),
        num_yrot_bins=args.num_yrot_bins,
        stratify_bin_pos=args.stratify_bin_pos or (args.target_bin_cells is not None),
        bin_grid_cells_x=args.bin_grid_cells_x,
        bin_grid_cells_y=args.bin_grid_cells_y,
        bin_z_rot_range=(0.0, 360.0) if args.randomize_bin_yaw else (0.0, 0.0),
        **ws_kwargs,
    )

    # 2. Setup cuMotion Pick-and-Place Expert Controller
    controller = SO101PickPlaceController(
        articulation=env.articulation,
        world_interface=env.world_interface,
        robot_prim_path=ROBOT_PRIM_PATH,
        half_width=getattr(env.sim_env, "half_width", None),
    )
    controller.initialize()
    controller._PHYSICS_DT = (1.0 / 60.0) * env.decimation

    # Output directory layout
    data_dir = os.path.join(args.output_dir, "data", "chunk-000")
    overhead_video_dir = os.path.join(args.output_dir, "videos", "observation.images.overhead")
    wrist_video_dir = os.path.join(args.output_dir, "videos", "observation.images.wrist")
    meta_dir = os.path.join(args.output_dir, "meta")
    os.makedirs(data_dir, exist_ok=True)
    os.makedirs(overhead_video_dir, exist_ok=True)
    os.makedirs(wrist_video_dir, exist_ok=True)
    os.makedirs(meta_dir, exist_ok=True)

    # LeRobot Arrow Schema for Parquet
    parquet_schema = pa.schema([
        ("timestamp", pa.float32()),
        ("frame_index", pa.int64()),
        ("episode_index", pa.int64()),
        ("index", pa.int64()),
        ("observation.state", pa.list_(pa.float32())),
        ("observation.velocity", pa.list_(pa.float32())),
        ("action", pa.list_(pa.float32())),
        ("next.reward", pa.float32()),
        ("next.done", pa.bool_()),
        ("next.success", pa.bool_()),
    ])

    global_frame_index = 0
    successful_episodes = 0
    attempt_idx = 0
    episodes_meta = []

    def _build_stratified_schedule(bins: list[int]) -> tuple[list[int], dict[int, int]]:
        schedule = [bins[(i + args.schedule_offset) % len(bins)] for i in range(args.num_episodes)]
        counts = {b: 0 for b in bins}
        return schedule, counts

    if args.stratify_pos or args.target_cells is not None:
        total_cells = args.grid_cells_x * args.grid_cells_y
        if args.target_cells:
            target_cell_list = [int(c) % total_cells for c in args.target_cells]
            cell_schedule, cell_success_counts = _build_stratified_schedule(target_cell_list)
            print(f"  [Worker {args.worker_id}] Targeted Cell Collection: Enabled for cells {target_cell_list}")
        else:
            cell_schedule, cell_success_counts = _build_stratified_schedule(list(range(total_cells)))
            print(f"  [Worker {args.worker_id}] Cell Stratification: Enabled ({args.grid_cells_x}x{args.grid_cells_y} = {total_cells} cells)")
    else:
        cell_schedule = None
        cell_success_counts = None

    if args.stratify_yaw or args.target_yaw_bins is not None:
        num_yaw_bins = args.num_yaw_bins
        if args.target_yaw_bins:
            target_yaw_list = [int(b) % num_yaw_bins for b in args.target_yaw_bins]
            yaw_schedule, yaw_success_counts = _build_stratified_schedule(target_yaw_list)
            print(f"  [Worker {args.worker_id}] Targeted Yaw Collection: Enabled for octants {target_yaw_list}")
        else:
            yaw_schedule, yaw_success_counts = _build_stratified_schedule(list(range(num_yaw_bins)))
            print(f"  [Worker {args.worker_id}] Yaw Stratification: Enabled ({num_yaw_bins} octants across 360°)")
    else:
        yaw_schedule = None
        yaw_success_counts = None

    if args.stratify_rot or args.target_xrot_bins is not None:
        num_xrot_bins = args.num_xrot_bins
        if args.target_xrot_bins:
            target_rot_list = [int(b) for b in args.target_xrot_bins]
            rot_schedule, rot_success_counts = _build_stratified_schedule(target_rot_list)
            print(f"  [Worker {args.worker_id}] Targeted X-Rotation Collection: Enabled for bins {target_rot_list}")
        else:
            rot_schedule, rot_success_counts = _build_stratified_schedule(list(range(num_xrot_bins)))
            print(f"  [Worker {args.worker_id}] X-Rotation Stratification: Enabled ({num_xrot_bins} bins)")
    else:
        rot_schedule = None
        rot_success_counts = None

    if args.stratify_yrot or args.target_yrot_bins is not None:
        num_yrot_bins = args.num_yrot_bins
        if args.target_yrot_bins:
            target_yrot_list = [int(b) for b in args.target_yrot_bins]
            yrot_schedule, yrot_success_counts = _build_stratified_schedule(target_yrot_list)
            print(f"  [Worker {args.worker_id}] Targeted Y-Rotation Collection: Enabled for bins {target_yrot_list}")
        else:
            yrot_schedule, yrot_success_counts = _build_stratified_schedule(list(range(num_yrot_bins)))
            print(f"  [Worker {args.worker_id}] Y-Rotation Stratification: Enabled ({num_yrot_bins} bins)")
    else:
        yrot_schedule = None
        yrot_success_counts = None

    if args.stratify_bin_pos or args.target_bin_cells is not None:
        total_bin_cells = args.bin_grid_cells_x * args.bin_grid_cells_y
        if args.target_bin_cells:
            target_bin_cell_list = [int(c) % total_bin_cells for c in args.target_bin_cells]
            bin_cell_schedule, bin_cell_success_counts = _build_stratified_schedule(target_bin_cell_list)
            print(f"  [Worker {args.worker_id}] Targeted Bin Cell Collection: Enabled for cells {target_bin_cell_list}")
        else:
            bin_cell_schedule, bin_cell_success_counts = _build_stratified_schedule(list(range(total_bin_cells)))
            print(f"  [Worker {args.worker_id}] Bin Cell Stratification: Enabled ({args.bin_grid_cells_x}x{args.bin_grid_cells_y} = {total_bin_cells} cells)")
    else:
        bin_cell_schedule = None
        bin_cell_success_counts = None

    if args.stratify_quadrants or args.target_quadrants is not None:
        if args.target_quadrants:
            target_quad_list = [normalize_quadrant_spec(q)[0] for q in args.target_quadrants]
            quadrant_schedule, quadrant_success_counts = _build_stratified_schedule(target_quad_list)
            q_names = [QUADRANT_ORDER[q] for q in target_quad_list]
            print(f"  [Worker {args.worker_id}] Targeted Quadrant Collection: Enabled for {q_names}")
        else:
            quadrant_schedule, quadrant_success_counts = _build_stratified_schedule(list(range(len(QUADRANT_ORDER))))
            print(f"  [Worker {args.worker_id}] Quadrant Stratification: Enabled {list(QUADRANT_ORDER)}")
    else:
        quadrant_schedule = None
        quadrant_success_counts = None

    try:
        while successful_episodes < args.num_episodes and simulation_app.is_running():
            ep_idx = successful_episodes
            current_seed = worker_seed + attempt_idx
            attempt_idx += 1

            reset_options = {"episode_id": ep_idx}
            if cell_schedule is not None:
                reset_options["cell_idx"] = cell_schedule[successful_episodes]
            if yaw_schedule is not None:
                reset_options["yaw_bin"] = yaw_schedule[successful_episodes]
            if rot_schedule is not None:
                reset_options["rot_bin"] = rot_schedule[successful_episodes]
            if yrot_schedule is not None:
                reset_options["yrot_bin"] = yrot_schedule[successful_episodes]
            if bin_cell_schedule is not None:
                reset_options["bin_cell_idx"] = bin_cell_schedule[successful_episodes]
            if quadrant_schedule is not None:
                reset_options["quadrant"] = quadrant_schedule[successful_episodes]

            obs, info = env.reset(seed=current_seed, options=reset_options)
            controller.reset(episode_id=ep_idx)

            active_cell = info.get("cell_idx")
            active_yaw_bin = info.get("yaw_bin")
            active_yaw_deg = info.get("yaw_deg")
            active_yaw_label = info.get("yaw_label")
            active_rot_bin = info.get("rot_bin")
            active_rot_deg = info.get("rot_deg")
            active_rot_label = info.get("rot_label")
            active_yrot_bin = info.get("yrot_bin")
            active_yrot_label = info.get("yrot_label")
            active_bin_cell = info.get("bin_cell_idx")
            active_bin_cell_label = info.get("bin_cell_label")
            active_bin_yaw_deg = info.get("bin_yaw_deg")
            active_quadrant_bin = info.get("quadrant_bin")
            active_quadrant_label = info.get("quadrant_label")

            cell_str = f" [Cell {active_cell}]" if active_cell is not None else ""
            yaw_str = f" [{active_yaw_label}]" if active_yaw_label is not None else (
                f" [Octant {active_yaw_bin} ({active_yaw_deg:.1f}°)]" if active_yaw_bin is not None else ""
            )
            rot_str = f" [{active_rot_label}]" if active_rot_label is not None else (
                f" [RotBin {active_rot_bin} ({active_rot_deg:.1f}°)]" if active_rot_bin is not None else ""
            )
            yrot_str = f" [{active_yrot_label}]" if active_yrot_label is not None else (
                f" [YRotBin {active_yrot_bin}]" if active_yrot_bin is not None else ""
            )
            bin_cell_str = f" [Bin {active_bin_cell_label}]" if active_bin_cell_label is not None else (
                f" [BinCell {active_bin_cell}]" if active_bin_cell is not None else ""
            )
            quadrant_str = f" [{active_quadrant_label}]" if active_quadrant_label is not None else (
                f" [Quadrant {active_quadrant_bin}]" if active_quadrant_bin is not None else ""
            )
            print(f"\n[Worker {args.worker_id}] >>> Starting Episode {ep_idx + 1}/{args.num_episodes}{quadrant_str}{cell_str}{yaw_str}{rot_str}{yrot_str}{bin_cell_str} (Attempt {attempt_idx})...")

            ep_overhead_frames = []
            ep_wrist_frames = []
            ep_states = []
            ep_vels = []
            ep_actions = []
            ep_timestamps = []

            step = 0
            is_success = False

            while simulation_app.is_running() and step < args.max_steps:
                # 1. Fetch live object poses
                b_pos, b_ori, b_bin, b_bin_ori = env.get_object_poses()

                # 2. Step expert controller to compute commanded targets
                action = controller.step(b_pos, b_ori, b_bin)

                # 3. Synchronized recording of state, velocity, action, and camera frames
                q_pos = obs["joint_positions"].flatten().tolist()
                q_vel = obs["joint_velocities"].flatten().tolist()
                act = np.asarray(action, dtype=np.float32).flatten()[:6].tolist()

                ep_states.append(q_pos)
                ep_vels.append(q_vel)
                ep_actions.append(act)
                ep_timestamps.append(float(len(ep_timestamps) * (1.0 / FPS)))
                ep_overhead_frames.append(obs["overhead_rgb"][:, :, :3])
                ep_wrist_frames.append(obs["wrist_rgb"][:, :, :3])

                # 4. Step environment with the commanded action
                next_obs, reward, terminated, truncated, step_info = env.step(action)
                obs = next_obs
                step += 1

                # 5. Check task completion: brick inside bin AND arm retracted home
                is_in_bin = env.is_brick_in_bin()
                arm_home = controller.is_phase_converged(controller.phase.RETRACT_HOME)

                if is_in_bin and arm_home:
                    is_success = True
                    break

            # Filter: Only keep successful episodes
            if is_success and len(ep_states) > 10:
                ep_length = len(ep_states)

                timestamps = np.array(ep_timestamps, dtype=np.float32)
                frame_indices = np.arange(ep_length, dtype=np.int64)
                episode_indices = np.full(ep_length, ep_idx, dtype=np.int64)
                global_indices = np.arange(global_frame_index, global_frame_index + ep_length, dtype=np.int64)

                rewards = np.zeros(ep_length, dtype=np.float32)
                rewards[-1] = 1.0

                dones = np.zeros(ep_length, dtype=bool)
                dones[-1] = True

                successes = np.ones(ep_length, dtype=bool)

                table_dict = {
                    "timestamp": timestamps,
                    "frame_index": frame_indices,
                    "episode_index": episode_indices,
                    "index": global_indices,
                    "observation.state": ep_states,
                    "observation.velocity": ep_vels,
                    "action": ep_actions,
                    "next.reward": rewards,
                    "next.done": dones,
                    "next.success": successes,
                }

                # 1. Save Parquet
                parquet_path = os.path.join(data_dir, f"episode_{ep_idx:06d}.parquet")
                table = pa.Table.from_pydict(table_dict, schema=parquet_schema)
                pq.write_table(table, parquet_path)

                # 2. Save Videos (H.264 via imageio)
                overhead_video_path = os.path.join(overhead_video_dir, f"episode_{ep_idx:06d}.mp4")
                wrist_video_path = os.path.join(wrist_video_dir, f"episode_{ep_idx:06d}.mp4")
                write_video(ep_overhead_frames, overhead_video_path, fps=FPS)
                write_video(ep_wrist_frames, wrist_video_path, fps=FPS)

                # 3. Record Metadata
                meta_record = {
                    "episode_index": ep_idx,
                    "tasks": ["Pick up the red Lego brick and place it into the bin."],
                    "length": ep_length,
                }
                from randomisation import LegoBrickRandomisation, BinRandomisation
                brick_rand = next((r for r in env.randomizers if isinstance(r, LegoBrickRandomisation)), None)
                bin_rand = next((r for r in env.randomizers if isinstance(r, BinRandomisation)), None)

                if active_cell is not None:
                    meta_record["cell_idx"] = int(active_cell)
                    if brick_rand:
                        meta_record["cell_label"] = brick_rand.get_cell_label(active_cell)

                if active_yaw_bin is not None:
                    meta_record["yaw_bin"] = int(active_yaw_bin)
                    if active_yaw_deg is not None:
                        meta_record["yaw_deg"] = float(active_yaw_deg)
                    if brick_rand:
                        meta_record["yaw_label"] = brick_rand.get_yaw_bin_label(active_yaw_bin)

                if active_rot_bin is not None:
                    meta_record["rot_bin"] = int(active_rot_bin)
                    if active_rot_deg is not None:
                        meta_record["rot_deg"] = float(active_rot_deg)
                    if brick_rand:
                        meta_record["rot_label"] = brick_rand.get_rot_bin_label(active_rot_bin)

                if active_yrot_bin is not None:
                    meta_record["yrot_bin"] = int(active_yrot_bin)
                    if brick_rand:
                        meta_record["yrot_label"] = brick_rand.get_yrot_bin_label(active_yrot_bin)

                if active_bin_cell is not None:
                    meta_record["bin_cell_idx"] = int(active_bin_cell)
                    if bin_rand:
                        meta_record["bin_cell_label"] = bin_rand.get_cell_label(active_bin_cell)
                if active_bin_yaw_deg is not None:
                    meta_record["bin_yaw_deg"] = float(active_bin_yaw_deg)
                if active_quadrant_bin is not None:
                    meta_record["quadrant_bin"] = int(active_quadrant_bin)
                    meta_record["quadrant_label"] = active_quadrant_label or QUADRANT_LABELS.get(int(active_quadrant_bin), f"Quadrant {active_quadrant_bin}")

                episodes_meta.append(meta_record)

                global_frame_index += ep_length
                successful_episodes += 1

                log_details = []
                if cell_schedule is not None and active_cell is not None:
                    cell_success_counts[active_cell] = cell_success_counts.get(active_cell, 0) + 1
                    log_details.append(f"Cell {active_cell}: {cell_success_counts[active_cell]} eps")
                if yaw_schedule is not None and active_yaw_bin is not None:
                    yaw_success_counts[active_yaw_bin] = yaw_success_counts.get(active_yaw_bin, 0) + 1
                    log_details.append(f"Octant {active_yaw_bin} ({active_yaw_deg:.1f}°): {yaw_success_counts[active_yaw_bin]} eps")
                if rot_schedule is not None and active_rot_bin is not None:
                    rot_success_counts[active_rot_bin] = rot_success_counts.get(active_rot_bin, 0) + 1
                    log_details.append(f"RotBin {active_rot_bin} ({active_rot_deg:.0f}°): {rot_success_counts[active_rot_bin]} eps")
                if yrot_schedule is not None and active_yrot_bin is not None:
                    yrot_success_counts[active_yrot_bin] = yrot_success_counts.get(active_yrot_bin, 0) + 1
                    log_details.append(f"YRotBin {active_yrot_bin}: {yrot_success_counts[active_yrot_bin]} eps")
                if bin_cell_schedule is not None and active_bin_cell is not None:
                    bin_cell_success_counts[active_bin_cell] = bin_cell_success_counts.get(active_bin_cell, 0) + 1
                    log_details.append(f"BinCell {active_bin_cell}: {bin_cell_success_counts[active_bin_cell]} eps")
                if quadrant_schedule is not None and active_quadrant_bin is not None:
                    quadrant_success_counts[active_quadrant_bin] = quadrant_success_counts.get(active_quadrant_bin, 0) + 1
                    log_details.append(f"{QUADRANT_ORDER[active_quadrant_bin].upper()}: {quadrant_success_counts[active_quadrant_bin]} eps")

                details_str = f" | {', '.join(log_details)}" if log_details else ""
                print(f"  [Worker {args.worker_id}] [SUCCESS] Episode {ep_idx:06d} saved ({ep_length} frames){details_str} -> {parquet_path}")
            else:
                print(f"  [Worker {args.worker_id}] [DISCARDED] Task incomplete within step limit. Discarded.")

    finally:
        # Write worker metadata
        if episodes_meta:
            with open(os.path.join(meta_dir, "episodes.jsonl"), "w") as f:
                for meta in episodes_meta:
                    f.write(json.dumps(meta) + "\n")

            H, W = ep_overhead_frames[0].shape[:2]
            info = {
                "codebase_version": "v2.0",
                "robot_type": "so101",
                "total_episodes": successful_episodes,
                "total_frames": global_frame_index,
                "total_tasks": 1,
                "fps": FPS,
                "features": {
                    "observation.state": {
                        "dtype": "float32",
                        "shape": [6],
                        "names": ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"],
                    },
                    "observation.velocity": {
                        "dtype": "float32",
                        "shape": [6],
                        "names": ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"],
                    },
                    "action": {
                        "dtype": "float32",
                        "shape": [6],
                        "names": ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"],
                    },
                    "observation.images.overhead": {
                        "dtype": "video",
                        "shape": [H, W, 3],
                        "names": ["height", "width", "channels"],
                    },
                    "observation.images.wrist": {
                        "dtype": "video",
                        "shape": [H, W, 3],
                        "names": ["height", "width", "channels"],
                    },
                },
            }
            with open(os.path.join(meta_dir, "info.json"), "w") as f:
                json.dump(info, f, indent=2)

            print(f"\n[Worker {args.worker_id}] Finished! Total Successful Episodes: {successful_episodes}")
            if args.stratify_pos and cell_success_counts:
                print(f"=======================================================")
                print(f"  [Worker {args.worker_id}] Stratified Cell Summary:")
                for c in range(args.grid_cells_x * args.grid_cells_y):
                    print(f"    - Cell {c:02d}: {cell_success_counts.get(c, 0)} episodes")
                print(f"=======================================================\n")

            if (args.stratify_yaw or args.target_yaw_bins is not None) and yaw_success_counts:
                from randomisation import LegoBrickRandomisation
                brick_rand = next((r for r in env.randomizers if isinstance(r, LegoBrickRandomisation)), None)
                print(f"=======================================================")
                print(f"  [Worker {args.worker_id}] Stratified Yaw Octant Summary:")
                sorted_bins = sorted(yaw_success_counts.keys())
                for b in sorted_bins:
                    label = brick_rand.get_yaw_bin_label(b) if brick_rand else f"Octant {b}"
                    print(f"    - {label}: {yaw_success_counts.get(b, 0)} episodes")
                print(f"=======================================================\n")

            if (args.stratify_rot or args.target_xrot_bins is not None) and rot_success_counts:
                from randomisation import LegoBrickRandomisation
                brick_rand = next((r for r in env.randomizers if isinstance(r, LegoBrickRandomisation)), None)
                print(f"=======================================================")
                print(f"  [Worker {args.worker_id}] Stratified Rotation Summary:")
                sorted_rot_bins = sorted(rot_success_counts.keys())
                for b in sorted_rot_bins:
                    label = brick_rand.get_rot_bin_label(b) if brick_rand else f"RotBin {b}"
                    print(f"    - {label}: {rot_success_counts.get(b, 0)} episodes")
                print(f"=======================================================\n")

            if (args.stratify_yrot or args.target_yrot_bins is not None) and yrot_success_counts:
                from randomisation import LegoBrickRandomisation
                brick_rand = next((r for r in env.randomizers if isinstance(r, LegoBrickRandomisation)), None)
                print(f"=======================================================")
                print(f"  [Worker {args.worker_id}] Stratified Y-Rotation Summary:")
                sorted_yrot_bins = sorted(yrot_success_counts.keys())
                for b in sorted_yrot_bins:
                    label = brick_rand.get_yrot_bin_label(b) if brick_rand else f"YRotBin {b}"
                    print(f"    - {label}: {yrot_success_counts.get(b, 0)} episodes")
                print(f"=======================================================\n")

            if (args.stratify_bin_pos or args.target_bin_cells is not None) and bin_cell_success_counts:
                from randomisation import BinRandomisation
                bin_rand = next((r for r in env.randomizers if isinstance(r, BinRandomisation)), None)
                print(f"=======================================================")
                print(f"  [Worker {args.worker_id}] Stratified Bin Cell Summary:")
                for c in sorted(bin_cell_success_counts.keys()):
                    label = bin_rand.get_cell_label(c) if bin_rand else f"BinCell {c:02d}"
                    print(f"    - {label}: {bin_cell_success_counts.get(c, 0)} episodes")
                print(f"=======================================================\n")

            if (args.stratify_quadrants or args.target_quadrants is not None) and quadrant_success_counts:
                print(f"=======================================================")
                print(f"  [Worker {args.worker_id}] Stratified Quadrant Summary:")
                for q in sorted(quadrant_success_counts.keys()):
                    label = QUADRANT_LABELS.get(q, f"Quadrant {q}")
                    print(f"    - {label}: {quadrant_success_counts.get(q, 0)} episodes")
                print(f"=======================================================\n")

        env.close()
        simulation_app.close()


if __name__ == "__main__":
    main()
