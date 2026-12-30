#!/usr/bin/env python3
"""
SO-101 Pick-and-Place ACT Policy Training Workflow Orchestrator (Hydra-Powered).

Provides unified configuration management for training the ACT policy on an
existing demonstration dataset.

Usage Examples:
  # Run training with default config:
  ./run.sh scripts/training/training_workflow.py exp_name=my_exp

  # Train an experiment on a custom dataset:
  ./run.sh scripts/training/training_workflow.py exp_name=brick_xrot dataset.output_dir=dataset/raw/brick_xrot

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
SRC_DIR = os.path.join(PROJECT_ROOT, "src")
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)


def run_train_policy(cfg: DictConfig):
    """
    Launches ACT policy training on the configured dataset.
    """
    exp_name = str(cfg.exp_name)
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
        print("Please ensure the dataset exists or specify dataset.output_dir=<path>.")
        sys.exit(1)

    print("========================================================")
    print(f"  Curriculum Workflow: {exp_name} ACT Policy Training")
    print(f"  Experiment:   {exp_name}")
    print(f"  Dataset:      {dataset_dir}")
    print(f"  Checkpoints:  {output_dir}")
    print(f"  Epochs:       {cfg.training.epochs} | Batch Size: {cfg.training.batch_size}")
    print(f"  LR:           {cfg.training.lr} | Chunk Size: {cfg.training.chunk_size}")
    print(f"  Keep Best Loss: {cfg.training.get('keep_best_loss', False)}")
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

    policy_type = str(cfg.training.get("policy", "hf_act"))
    lerobot_python = "/home/swami/miniforge3/envs/lerobot/bin/python"
    runner = lerobot_python if (policy_type == "hf_act" and os.path.exists(lerobot_python)) else os.path.join(PROJECT_ROOT, "run.sh")
    train_script = os.path.join(PROJECT_ROOT, "src", "scripts", "training", "train.py")
    if not os.path.exists(train_script):
        train_script = os.path.join(PROJECT_ROOT, "src", "scripts", "train.py")

    cmd = [
        runner,
        train_script,
        "--exp-name", exp_name,
        "--dataset-dir", dataset_dir,
        "--output-dir", output_dir,
        "--policy", policy_type,
        "--epochs", str(cfg.training.epochs),
        "--batch-size", str(cfg.training.batch_size),
        "--lr", str(cfg.training.lr),
        "--chunk-size", str(cfg.training.chunk_size),
        "--kl-weight", str(cfg.training.kl_weight),
    ]

    if cfg.training.get("lr_backbone", None) is not None:
        cmd.extend(["--lr-backbone", str(cfg.training.lr_backbone)])

    if cfg.training.get("cache_max_gb", None) is not None:
        cmd.extend(["--cache-max-gb", str(cfg.training.cache_max_gb)])

    if cfg.training.get("num_workers", None) is not None:
        cmd.extend(["--num-workers", str(cfg.training.num_workers)])

    if cfg.training.get("keep_best_loss", False):
        cmd.append("--keep-best-loss")

    val_episodes = cfg.training.get("val_episodes", None)
    if val_episodes:
        cmd.append("--val-episodes")
        cmd.extend(str(int(ep)) for ep in val_episodes)

    if cfg.training.checkpoint:
        checkpoint_path = str(cfg.training.checkpoint)
        if not os.path.isabs(checkpoint_path):
            checkpoint_path = os.path.join(PROJECT_ROOT, checkpoint_path)
        if not os.path.exists(checkpoint_path):
            print(f"[Error] Checkpoint not found at: {checkpoint_path}")
            sys.exit(1)
        cmd.extend(["--checkpoint", checkpoint_path])

    sub_env = os.environ.copy()
    if policy_type == "hf_act" and os.path.exists(lerobot_python):
        # Strip Isaac Sim's PYTHONPATH / LD_LIBRARY_PATH so lerobot's conda packages don't collide
        for var in ("PYTHONPATH", "PYTHONHOME", "LD_LIBRARY_PATH"):
            val = sub_env.get(var, "")
            if val:
                cleaned = os.pathsep.join(p for p in val.split(os.pathsep) if "isaacsim" not in p)
                if cleaned:
                    sub_env[var] = cleaned
                else:
                    sub_env.pop(var, None)

    ret = subprocess.call(cmd, cwd=PROJECT_ROOT, env=sub_env)
    if ret != 0:
        print(f"[Error] Training failed with exit code: {ret}")
        sys.exit(ret)

    print("\n========================================================")
    print(f"  Experiment '{exp_name}' Training Complete!")
    print(f"  Saved Checkpoint: {os.path.join(output_dir, 'best_policy.pt')}")
    print(f"  Saved Stats:      {os.path.join(output_dir, 'stats.json')}")
    print(f"  Saved Config:     {config_snapshot_path}")
    print("========================================================\n")


@hydra.main(version_base=None, config_path="../../../config", config_name="config")
def main(cfg: DictConfig):
    run_train_policy(cfg)


if __name__ == "__main__":
    main()
