#!/usr/bin/env python3
"""
SO-101 Pick-and-Place ACT Policy Training Workflow Orchestrator (Hydra-Powered).

Provides unified configuration management for training the ACT policy on an
existing demonstration dataset.

Usage Examples:
  # Run training with default config (stage1):
  ./run.sh scripts/training/training_workflow.py

  # Train a specific stage / experiment:
  ./run.sh scripts/training/training_workflow.py stage=stage4 dataset.output_dir=dataset/raw/brick_xrot

  # Override any parameter on the fly without editing files:
  ./run.sh scripts/training/training_workflow.py exp_name=my_exp training.epochs=100 training.batch_size=32
"""

import os
import sys
import subprocess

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


def run_train_policy(cfg: DictConfig):
    """
    Launches ACT policy training on the curriculum stage dataset.
    """
    exp_name = str(cfg.exp_name)
    dataset_dir = cfg.dataset.output_dir
    output_dir = cfg.training.output_dir
    tb_dir = getattr(cfg.training, "tensorboard_dir", f"runs/{exp_name}")

    if not os.path.isabs(dataset_dir):
        dataset_dir = os.path.join(PROJECT_ROOT, dataset_dir)
    if not os.path.isabs(output_dir):
        output_dir = os.path.join(PROJECT_ROOT, output_dir)
    if not os.path.isabs(tb_dir):
        tb_dir = os.path.join(PROJECT_ROOT, tb_dir)

    # Validate dataset exists
    parquet_check = os.path.join(dataset_dir, "data", "chunk-000")
    if not os.path.isdir(parquet_check) or not os.listdir(parquet_check):
        print(f"[Error] No dataset found at: {parquet_check}")
        print("Please ensure the dataset exists or specify dataset.output_dir=<path>.")
        sys.exit(1)

    print("========================================================")
    print(f"  Curriculum Workflow: {exp_name} ACT Policy Training")
    print(f"  Experiment:   {exp_name}")
    print(f"  Dataset:      {dataset_dir}")
    print(f"  Checkpoints:  {output_dir}")
    print(f"  TensorBoard:  {tb_dir}")
    print(f"  Epochs:       {cfg.training.epochs} | Batch Size: {cfg.training.batch_size}")
    print(f"  LR:           {cfg.training.lr} | Chunk Size: {cfg.training.chunk_size}")
    if cfg.training.checkpoint:
        print(f"  Fine-Tuning:  YES (Resuming from {cfg.training.checkpoint})")
    else:
        print(f"  Fine-Tuning:  NO (Training from scratch)")
    print("========================================================\n")

    os.makedirs(output_dir, exist_ok=True)
    os.makedirs(tb_dir, exist_ok=True)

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
        "--exp-name", exp_name,
        "--dataset-dir", dataset_dir,
        "--output-dir", output_dir,
        "--tensorboard-dir", tb_dir,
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
    print(f"  Experiment '{exp_name}' Training Complete!")
    print(f"  Saved Checkpoint: {os.path.join(output_dir, 'best_policy.pt')}")
    print(f"  Saved Stats:      {os.path.join(output_dir, 'stats.json')}")
    print(f"  Saved Config:     {config_snapshot_path}")
    print("========================================================\n")


@hydra.main(version_base=None, config_path="../../configs", config_name="config")
def main(cfg: DictConfig):
    run_train_policy(cfg)


if __name__ == "__main__":
    main()
