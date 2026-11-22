#!/usr/bin/env python3
"""
SO-101 Pick-and-Place Curriculum Training Workflow Orchestrator (Hydra-Powered).

Provides unified configuration management for:
  1. generate-dataset: Spawns parallel Isaac Sim workers in pure Python to collect
     demonstration data for the configured curriculum stage, then consolidates into LeRobot v2 format.
  2. train: Trains the ACT policy on the stage's demonstration dataset.
  3. all: Runs data generation followed immediately by ACT policy training.

Usage Examples:
  # Run entire Stage 1 workflow (generate dataset + train policy):
  ./run.sh scripts/training/training_workflow.py

  # Run only dataset generation for Stage 1:
  ./run.sh scripts/training/training_workflow.py mode=generate-dataset

  # Run only training for Stage 1:
  ./run.sh scripts/training/training_workflow.py mode=train

  # Override any parameter on the fly without editing files:
  ./run.sh scripts/training/training_workflow.py stage.episodes=50 training.epochs=100 training.batch_size=32
"""

import os
import sys
import time
import math
import signal
import subprocess
from typing import List

import hydra
from omegaconf import DictConfig, OmegaConf

# Determine PROJECT_ROOT reliably
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
p = CURRENT_DIR
while p != "/" and not os.path.exists(os.path.join(p, "run.sh")):
    p = os.path.dirname(p)
PROJECT_ROOT = p
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)


def get_num_gpus() -> int:
    """Detects available NVIDIA GPUs via nvidia-smi."""
    try:
        output = subprocess.check_output(["nvidia-smi", "-L"], text=True, stderr=subprocess.DEVNULL)
        lines = [line.strip() for line in output.strip().splitlines() if line.strip()]
        return max(1, len(lines))
    except Exception:
        return 1


def get_stage_dataset_flags(cfg: DictConfig) -> List[str]:
    """
    Translates declarative domain randomization settings from the stage YAML config
    into CLI flags for generate_lerobot_dataset.py.
    """
    rand = cfg.stage.randomization
    flags = ["--brick-rot", str(rand.brick_rot)]

    flags.append("--randomize-color" if rand.randomize_color else "--no-randomize-color")
    flags.append("--randomize-bin" if rand.randomize_bin else "--no-randomize-bin")
    flags.append("--randomize-lighting" if rand.randomize_lighting else "--no-randomize-lighting")
    flags.append("--randomize-brick-pos" if rand.randomize_brick_pos else "--no-randomize-brick-pos")

    if getattr(rand, "stratify_pos", False) or (hasattr(rand, "target_cells") and rand.target_cells is not None):
        flags.append("--stratify-pos")
        if hasattr(rand, "grid_cells_x"):
            flags.extend(["--grid-cells-x", str(rand.grid_cells_x)])
        if hasattr(rand, "grid_cells_y"):
            flags.extend(["--grid-cells-y", str(rand.grid_cells_y)])
        if hasattr(rand, "target_cells") and rand.target_cells is not None:
            cells = list(rand.target_cells) if not isinstance(rand.target_cells, (int, str)) else [rand.target_cells]
            flags.append("--target-cells")
            flags.extend([str(c) for c in cells])

    if getattr(rand, "stratify_yaw", False) or (hasattr(rand, "target_yaw_bins") and rand.target_yaw_bins is not None):
        flags.append("--stratify-yaw")
        if hasattr(rand, "num_yaw_bins"):
            flags.extend(["--num-yaw-bins", str(rand.num_yaw_bins)])
        if hasattr(rand, "target_yaw_bins") and rand.target_yaw_bins is not None:
            bins = list(rand.target_yaw_bins) if not isinstance(rand.target_yaw_bins, (int, str)) else [rand.target_yaw_bins]
            flags.append("--target-yaw-bins")
            flags.extend([str(b) for b in bins])

    return flags


def run_generate_dataset(cfg: DictConfig):
    """
    Launches parallel Isaac Sim workers in Python to generate demonstration episodes,
    tracks their progress, and consolidates the output into a single LeRobot dataset.
    """
    stage_name = cfg.stage.name
    num_workers = max(1, int(cfg.stage.workers))
    total_episodes = int(cfg.stage.episodes)
    record_interval = int(cfg.stage.record_interval)

    output_dir = cfg.dataset.output_dir
    if not os.path.isabs(output_dir):
        output_dir = os.path.join(PROJECT_ROOT, output_dir)
    output_dir = os.path.abspath(output_dir)

    episodes_per_worker = math.ceil(total_episodes / num_workers)
    actual_target = episodes_per_worker * num_workers
    num_gpus = get_num_gpus()

    stage_flags = get_stage_dataset_flags(cfg)

    print("========================================================")
    print(f"  Curriculum Workflow: {stage_name} Dataset Generation")
    print(f"  Total Target Episodes: {actual_target} ({num_workers} workers x {episodes_per_worker} eps)")
    print(f"  Detected GPUs:         {num_gpus}")
    print(f"  Output Directory:      {output_dir}")
    print(f"  Stage Flags:           {' '.join(stage_flags)}")
    print("========================================================\n")

    os.makedirs(output_dir, exist_ok=True)

    # Save exact resolved YAML snapshot with dataset for complete reproducibility
    config_snapshot_path = os.path.join(output_dir, "resolved_config.yaml")
    with open(config_snapshot_path, "w") as f:
        f.write(OmegaConf.to_yaml(cfg, resolve=True))
    print(f"  [Config] Saved resolved config snapshot to: {config_snapshot_path}\n")

    run_script = os.path.join(PROJECT_ROOT, "run.sh")
    generator_script = os.path.join(PROJECT_ROOT, "scripts", "generate", "generate_lerobot_dataset.py")
    if not os.path.exists(generator_script):
        generator_script = os.path.join(PROJECT_ROOT, "scripts", "generate_lerobot_dataset.py")

    worker_procs: List[subprocess.Popen] = []
    worker_log_files = []

    def cleanup_procs(signum=None, frame=None):
        print("\n[Workflow] Terminating all active worker processes...")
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
        for i in range(num_workers):
            gpu_id = i % num_gpus
            worker_dir = os.path.join(output_dir, f"worker_{i}")
            log_path = os.path.join(output_dir, f"worker_{i}.log")
            log_file = open(log_path, "w")
            worker_log_files.append(log_file)

            cmd = [
                run_script,
                generator_script,
                "--headless",
                "--worker-id", str(i),
                "--num-episodes", str(episodes_per_worker),
                "--output-dir", worker_dir,
                "--record-interval", str(record_interval),
            ] + stage_flags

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
            print(f"  [Worker {i}] Launched on GPU {gpu_id} (PID: {p.pid}) -> Log: {log_path}")

        print(f"\nAll {num_workers} parallel workers running. Waiting for completion...")
        print(f"Monitor live progress with: tail -f {output_dir}/worker_*.log\n")

        # Monitor loop
        start_time = time.time()
        while True:
            alive = [p for p in worker_procs if p.poll() is None]
            if not alive:
                break
            elapsed = time.time() - start_time
            print(f"  [Progress] {len(alive)}/{num_workers} workers active ({int(elapsed)}s elapsed)...", end="\r")
            time.sleep(3)

        print("\n")
        # Check return codes
        failed = []
        for i, p in enumerate(worker_procs):
            ret = p.poll()
            if ret != 0:
                failed.append((i, ret))

        if failed:
            print(f"[Error] The following workers exited with errors: {failed}")
            print(f"Please check the respective worker log files in {output_dir}/")
            sys.exit(1)

        print("All worker processes completed successfully!")

    finally:
        for lf in worker_log_files:
            try:
                lf.close()
            except Exception:
                pass

    # Consolidate worker parquet files into unified dataset
    print("\n========================================================")
    print("  Consolidating worker datasets into unified format...")
    print("========================================================")
    consolidated = False
    try:
        from scripts.other.consolidate_dataset import consolidate
        consolidate(output_base=output_dir, keep_worker_dirs=False)
        consolidated = True
    except (ImportError, ModuleNotFoundError):
        try:
            from scripts.consolidate_dataset import consolidate
            consolidate(output_base=output_dir, keep_worker_dirs=False)
            consolidated = True
        except (ImportError, ModuleNotFoundError):
            pass

    if not consolidated:
        # Fall back to running via Isaac Sim python runner
        consolidate_script = os.path.join(PROJECT_ROOT, "scripts", "other", "consolidate_dataset.py")
        if not os.path.exists(consolidate_script):
            consolidate_script = os.path.join(PROJECT_ROOT, "scripts", "consolidate_dataset.py")
        subprocess.check_call([run_script, consolidate_script, "--output-base", output_dir], cwd=PROJECT_ROOT)

    print("\n========================================================")
    print(f"  Stage '{stage_name}' Dataset Generation Complete!")
    print(f"  Location: {output_dir}")
    print("========================================================\n")


def run_train_policy(cfg: DictConfig):
    """
    Launches ACT policy training on the curriculum stage dataset.
    """
    stage_name = cfg.stage.name
    dataset_dir = cfg.dataset.output_dir
    output_dir = cfg.training.output_dir

    if not os.path.isabs(dataset_dir):
        dataset_dir = os.path.join(PROJECT_ROOT, dataset_dir)
    if not os.path.isabs(output_dir):
        output_dir = os.path.join(PROJECT_ROOT, output_dir)

    # Validate dataset exists
    parquet_check = os.path.join(dataset_dir, "data", "chunk-000")
    if not os.path.isdir(parquet_check) or not os.listdir(parquet_check):
        print(f"[Error] No dataset found at: {parquet_check}")
        print("Please run with mode=generate-dataset or mode=all first.")
        sys.exit(1)

    print("========================================================")
    print(f"  Curriculum Workflow: {stage_name} ACT Policy Training")
    print(f"  Dataset:      {dataset_dir}")
    print(f"  Checkpoints:  {output_dir}")
    print(f"  Epochs:       {cfg.training.epochs} | Batch Size: {cfg.training.batch_size}")
    print(f"  LR:           {cfg.training.lr} | Chunk Size: {cfg.training.chunk_size}")
    if cfg.training.checkpoint:
        print(f"  Fine-Tuning:  YES (Resuming from {cfg.training.checkpoint})")
    else:
        print(f"  Fine-Tuning:  NO (Training from scratch)")
    print("========================================================\n")

    os.makedirs(output_dir, exist_ok=True)

    # Save exact resolved config with checkpoints
    config_snapshot_path = os.path.join(output_dir, "resolved_config.yaml")
    with open(config_snapshot_path, "w") as f:
        f.write(OmegaConf.to_yaml(cfg, resolve=True))

    run_script = os.path.join(PROJECT_ROOT, "run.sh")
    train_script = os.path.join(PROJECT_ROOT, "scripts", "training", "train.py")
    if not os.path.exists(train_script):
        train_script = os.path.join(PROJECT_ROOT, "scripts", "train.py")

    cmd = [
        run_script,
        train_script,
        "--dataset-dir", dataset_dir,
        "--output-dir", output_dir,
        "--epochs", str(cfg.training.epochs),
        "--batch-size", str(cfg.training.batch_size),
        "--lr", str(cfg.training.lr),
        "--chunk-size", str(cfg.training.chunk_size),
        "--kl-weight", str(cfg.training.kl_weight),
    ]

    if cfg.training.checkpoint:
        checkpoint_path = str(cfg.training.checkpoint)
        if not os.path.isabs(checkpoint_path):
            checkpoint_path = os.path.join(PROJECT_ROOT, checkpoint_path)
        if not os.path.exists(checkpoint_path):
            print(f"[Error] Checkpoint not found at: {checkpoint_path}")
            sys.exit(1)
        cmd.extend(["--checkpoint", checkpoint_path])

    ret = subprocess.call(cmd, cwd=PROJECT_ROOT)
    if ret != 0:
        print(f"[Error] Training failed with exit code: {ret}")
        sys.exit(ret)

    print("\n========================================================")
    print(f"  Stage '{stage_name}' Training Complete!")
    print(f"  Saved Checkpoint: {os.path.join(output_dir, 'best_policy.pt')}")
    print(f"  Saved Stats:      {os.path.join(output_dir, 'stats.json')}")
    print(f"  Saved Config:     {config_snapshot_path}")
    print("========================================================\n")


@hydra.main(version_base=None, config_path="../../configs", config_name="config")
def main(cfg: DictConfig):
    mode = str(cfg.mode).lower()

    if mode in ["generate-dataset", "generate", "all"]:
        run_generate_dataset(cfg)

    if mode in ["train", "all"]:
        run_train_policy(cfg)

    if mode not in ["generate-dataset", "generate", "train", "all"]:
        print(f"[Error] Unknown mode '{cfg.mode}'. Supported modes: 'all', 'generate-dataset', 'train'")
        sys.exit(1)


if __name__ == "__main__":
    main()
