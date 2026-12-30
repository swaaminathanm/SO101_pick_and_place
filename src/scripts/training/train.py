import os
import sys
import csv
import json
import math
import time
import argparse
import numpy as np

# Ensure torch can be imported when running standalone under Isaac Sim
try:
    import torch
    from torch.utils.data import DataLoader
except (ModuleNotFoundError, OSError):
    try:
        from isaacsim import SimulationApp
        _sim_app = SimulationApp({"headless": True})
        import torch
        from torch.utils.data import DataLoader
    except Exception:
        raise

# Add src directory to sys.path
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
SRC_DIR = os.path.dirname(os.path.dirname(CURRENT_DIR))
PROJECT_ROOT = os.path.dirname(SRC_DIR)
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from models.hf_act import HFACTPolicy
from models.dataset import SO101LeRobotDataset

_LOSS_CSV_FIELDS = (
    "epoch",
    "lr",
    "train_total_loss",
    "train_l1_loss",
    "train_kl_loss",
    "val_total_loss",
    "val_l1_loss",
    "val_kl_loss",
    "best_val_loss",
    "is_best",
    "elapsed_sec",
)


def _write_loss_history_csv(history: list[dict], csv_path: str) -> None:
    """Writes per-epoch training and validation metrics to CSV."""
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=_LOSS_CSV_FIELDS)
        writer.writeheader()
        writer.writerows(history)


def _save_loss_plot(history: list[dict], plot_path: str, exp_name: str) -> None:
    """Renders training vs. validation Total, L1, and KL loss curves to PNG."""
    if not history:
        return
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as exc:
        print(f"[Warning] Skipping loss plot (matplotlib unavailable): {exc}")
        return

    epochs = [row["epoch"] for row in history]
    best_epochs = [row["epoch"] for row in history if row["is_best"]]
    best_ep = best_epochs[-1] if best_epochs else None

    panels = [
        ("Total Loss", "train_total_loss", "val_total_loss"),
        ("L1 Reconstruction Loss", "train_l1_loss", "val_l1_loss"),
        ("KL Divergence Loss", "train_kl_loss", "val_kl_loss"),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5), dpi=150)
    for ax, (title, train_key, val_key) in zip(axes, panels):
        ax.plot(epochs, [row[train_key] for row in history], label="Train", linewidth=1.8)
        ax.plot(epochs, [row[val_key] for row in history], label="Val", linewidth=1.8)
        if best_ep is not None:
            ax.axvline(best_ep, color="green", linestyle="--", alpha=0.6, linewidth=1.2, label=f"Best Val (Ep {best_ep})")
        ax.set_title(title)
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Loss")
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8)

    fig.suptitle(f"Training & Validation Loss - {exp_name}", fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(plot_path, dpi=150)
    plt.close(fig)


def parse_args():
    parser = argparse.ArgumentParser(description="Train ACT Policy for SO-101 Pick-and-Place")
    parser.add_argument("--exp-name", type=str, default=None, help="Experiment name for tracking (defaults to output-dir basename)")
    parser.add_argument("--dataset-dir", type=str, default="dataset/so101_pick_place_sim/lerobot_dataset", help="Path to LeRobot dataset")
    parser.add_argument("--output-dir", type=str, default="checkpoints", help="Directory to save model checkpoints and stats")
    parser.add_argument("--epochs", type=int, default=50, help="Number of training epochs")
    parser.add_argument("--batch-size", type=int, default=16, help="Batch size for training")
    parser.add_argument("--lr", type=float, default=1e-4, help="Learning rate for AdamW")
    parser.add_argument("--lr-backbone", type=float, default=None, help="Learning rate for ResNet-18 backbone body (default: 0.1 * lr when pretrained)")
    parser.add_argument("--weight-decay", type=float, default=1e-4, help="Weight decay for AdamW")
    parser.add_argument("--kl-weight", type=float, default=10.0, help="Beta weighting for KL divergence loss")
    parser.add_argument("--chunk-size", type=int, default=50, help="Action chunk length (K)")
    parser.add_argument("--hidden-dim", type=int, default=None, help="Transformer hidden dimension (default: 512)")
    parser.add_argument("--policy", type=str, choices=["hf_act"], default="hf_act",
                        help="Policy architecture: 'hf_act' (Hugging Face LeRobot ACTPolicy)")
    parser.add_argument("--pretrained-backbone", action="store_true", default=True, help="Use pretrained ImageNet ResNet-18 weights")
    parser.add_argument("--no-pretrained-backbone", dest="pretrained_backbone", action="store_false", help="Train ResNet-18 from scratch")
    parser.add_argument("--checkpoint", "--resume-checkpoint", dest="resume_checkpoint", type=str, default=None, help="Path to checkpoint (.pt) to resume/fine-tune from")
    parser.add_argument("--keep-best-loss", dest="keep_best_loss", action="store_true", default=False,
                        help="Seed best_val_loss from the resume checkpoint's val_loss instead of resetting to inf")
    parser.add_argument("--reset-best-loss", dest="keep_best_loss", action="store_false",
                        help="Reset best_val_loss to inf on resume (default)")
    parser.add_argument("--val-ratio", type=float, default=0.05, help="Fraction of episodes to reserve for validation (default: 0.05)")
    parser.add_argument("--split-seed", type=int, default=42, help="Random seed for train/val split (default: 42)")
    parser.add_argument("--val-episodes", type=int, nargs="+", default=None,
                        help="Specific 0-based episode indices to force into the validation split")
    parser.add_argument(
        "--cache-max-gb",
        type=float,
        default=20.0,
        help="Byte-capped LRU episode cache budget in GB (default: 20.0).",
    )
    parser.add_argument(
        "--num-workers",
        type=int,
        default=0,
        help="DataLoader worker processes for train_loader (0 or 1 recommended with LRU cache)",
    )
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu", help="Device to use")
    return parser.parse_known_args()[0]


def main():
    args = parse_args()
    output_dir = args.output_dir if os.path.isabs(args.output_dir) else os.path.join(PROJECT_ROOT, args.output_dir)
    os.makedirs(output_dir, exist_ok=True)
    args.output_dir = output_dir

    exp_name = args.exp_name or os.path.basename(os.path.abspath(output_dir)) or "default_exp"

    device = torch.device(args.device)

    print("========================================================")
    print("      ACT (Action Chunking with Transformers) Training  ")
    print(f"  Experiment:   {exp_name}")
    print(f"  Dataset:      {args.dataset_dir}")
    print(f"  Output Dir:   {args.output_dir}")
    print(f"  Epochs:       {args.epochs} | Batch Size: {args.batch_size}")
    print(f"  Chunk Size:   {args.chunk_size} steps (K)")
    print(f"  Device:       {device} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'})")
    print("========================================================\n")

    # -----------------------------------------------------------------
    # 1. Dataset Train/Val Split (Jointly stratified across metadata keys)
    # -----------------------------------------------------------------
    parquet_pattern = os.path.join(PROJECT_ROOT, args.dataset_dir, "data", "chunk-*", "*.parquet")
    import glob
    all_files = sorted(glob.glob(parquet_pattern))
    total_episodes = len(all_files)
    if total_episodes == 0:
        raise FileNotFoundError(f"No episodes found at {parquet_pattern}")

    _STRATA_KEYS = ("cell_idx", "bin_cell_idx", "yaw_bin", "rot_bin", "yrot_bin")
    meta_path = os.path.join(PROJECT_ROOT, args.dataset_dir, "meta", "episodes.jsonl")
    strata_to_episodes = {}
    ep_meta = {}
    unstratified_episodes = []
    seen_episodes = set()

    if os.path.exists(meta_path):
        try:
            with open(meta_path, "r") as f:
                for line in f:
                    if line.strip():
                        rec = json.loads(line)
                        ep_idx = rec.get("episode_index")
                        if ep_idx is not None and ep_idx < total_episodes:
                            seen_episodes.add(ep_idx)
                            ep_meta[ep_idx] = rec
                            key = tuple((k, rec[k]) for k in _STRATA_KEYS if rec.get(k) is not None)
                            if key:
                                strata_to_episodes.setdefault(key, []).append(ep_idx)
                            else:
                                unstratified_episodes.append(ep_idx)
        except Exception as e:
            print(f"[Warning] Could not parse metadata for stratification: {e}")

    # Catch any episodes in files that weren't in metadata
    for ep in range(total_episodes):
        if ep not in seen_episodes:
            unstratified_episodes.append(ep)

    rng = np.random.RandomState(args.split_seed)
    train_indices = []
    val_indices = []

    if strata_to_episodes:
        print(
            f"[Stratified Split] Partitioning {total_episodes} episodes across "
            f"{len(strata_to_episodes)} joint strata (val_ratio={args.val_ratio}):"
        )
        val_acc = 0.0
        for key in sorted(strata_to_episodes.keys()):
            eps = list(strata_to_episodes[key])
            rng.shuffle(eps)
            if args.val_ratio > 0 and len(eps) > 3:
                n_val = min(len(eps) - 1, max(1, int(round(len(eps) * args.val_ratio))))
            elif args.val_ratio > 0 and len(eps) >= 2:
                val_acc += len(eps) * args.val_ratio
                n_val = min(len(eps) - 1, max(0, int(round(val_acc))))
                val_acc -= n_val
            else:
                n_val = 0
            val_indices.extend(eps[:n_val])
            train_indices.extend(eps[n_val:])

        if unstratified_episodes:
            eps = list(unstratified_episodes)
            rng.shuffle(eps)
            u_val_count = max(1, int(round(len(eps) * args.val_ratio))) if args.val_ratio > 0 else 0
            val_indices.extend(eps[:u_val_count])
            train_indices.extend(eps[u_val_count:])

        train_indices = sorted(train_indices)
        val_indices = sorted(val_indices)

        # Print per-axis coverage summary
        for k in _STRATA_KEYS:
            vals = {ep_meta[i][k] for i in ep_meta if k in ep_meta[i]}
            if vals:
                tr_counts = {v: sum(1 for i in train_indices if ep_meta.get(i, {}).get(k) == v) for v in sorted(vals)}
                va_counts = {v: sum(1 for i in val_indices if ep_meta.get(i, {}).get(k) == v) for v in sorted(vals)}
                print(f"  - {k}: train={tr_counts} | val={va_counts}")
    else:
        # Fallback to random shuffled split across all episodes
        all_indices = list(range(total_episodes))
        rng.shuffle(all_indices)
        val_count = max(1, int(round(total_episodes * args.val_ratio)))
        val_indices = sorted(all_indices[:val_count])
        train_indices = sorted(all_indices[val_count:])

    if args.val_episodes:
        invalid = [i for i in args.val_episodes if not (0 <= i < total_episodes)]
        if invalid:
            raise ValueError(f"--val-episodes {invalid} out of range [0, {total_episodes - 1}].")
        pinned_val = set(args.val_episodes)
        train_indices = [i for i in train_indices if i not in pinned_val]
        val_indices = sorted(set(val_indices) | pinned_val)
        print(f"[Split] Pinned {len(pinned_val)} episode(s) to Val: {sorted(pinned_val)}")

    # Guarantee at least 1 episode in val if total_episodes > 1
    if not val_indices and total_episodes > 1:
        val_indices = [train_indices.pop()]

    print(f"[Split] Total: {total_episodes} episodes | Train: {len(train_indices)} eps | Val: {len(val_indices)} eps (seed={args.split_seed})")

    num_workers = max(0, int(args.num_workers))
    cache_max_gb = float(args.cache_max_gb)
    if cache_max_gb <= 0:
        raise ValueError(f"--cache-max-gb must be > 0, got {cache_max_gb}.")
    if val_indices:
        val_frac = len(val_indices) / max(1, len(train_indices) + len(val_indices))
        val_cache_gb = min(cache_max_gb * 0.25, max(0.5, cache_max_gb * val_frac))
    else:
        val_cache_gb = 0.5
    total_train_cache_gb = max(0.5, cache_max_gb - val_cache_gb)
    train_cache_gb = total_train_cache_gb / max(1, num_workers)
    print(
        f"[Cache] Total budget: {cache_max_gb:.2f} GB | "
        f"Train: {train_cache_gb:.2f} GB/worker (workers={num_workers}) | Val: {val_cache_gb:.2f} GB"
    )

    # Load Train Dataset (computes normalization stats)
    train_dataset = SO101LeRobotDataset(
        dataset_dir=os.path.join(PROJECT_ROOT, args.dataset_dir),
        chunk_size=args.chunk_size,
        img_size=(224, 224),
        cache_max_gb=train_cache_gb,
        episode_indices=train_indices,
    )

    # Load Val Dataset (uses same stats as train!)
    val_dataset = SO101LeRobotDataset(
        dataset_dir=os.path.join(PROJECT_ROOT, args.dataset_dir),
        chunk_size=args.chunk_size,
        img_size=(224, 224),
        cache_max_gb=val_cache_gb,
        stats=train_dataset.stats,
        episode_indices=val_indices,
    )

    # Save Normalization Stats to output_dir for inference
    stats_path = os.path.join(args.output_dir, "stats.json")
    with open(stats_path, "w") as f:
        json.dump(train_dataset.stats, f, indent=2)
    print(f"[Stats] Saved dataset normalization stats to: {stats_path}")

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        drop_last=True,
        num_workers=num_workers,
        persistent_workers=(num_workers > 0),
    )
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False, num_workers=0)

    # -----------------------------------------------------------------
    # 2. Instantiate Model & Optimizer
    # -----------------------------------------------------------------
    hidden_dim = args.hidden_dim if args.hidden_dim is not None else 512
    policy = HFACTPolicy(
        state_dim=6,
        action_dim=6,
        chunk_size=args.chunk_size,
        hidden_dim=hidden_dim,
        latent_dim=32,
        camera_names=("overhead", "wrist"),
        pretrained_backbone=args.pretrained_backbone,
        kl_weight=args.kl_weight,
    ).to(device)

    best_val_loss = float("inf")
    if args.resume_checkpoint:
        resume_path = args.resume_checkpoint
        if not os.path.isabs(resume_path) and not os.path.exists(resume_path):
            resume_path = os.path.join(PROJECT_ROOT, resume_path)
        if os.path.exists(resume_path):
            ckpt = torch.load(resume_path, map_location=device)
            policy.load_state_dict(ckpt["model_state_dict"])
            prev_val_loss = ckpt.get("val_loss", None)
            loss_str = f" (Previous Stage Val Loss: {prev_val_loss:.4f})" if prev_val_loss is not None else ""
            print(f"[Resume] Successfully loaded model weights from: {resume_path}{loss_str}")
            if args.keep_best_loss and prev_val_loss is not None:
                best_val_loss = float(prev_val_loss)
                print(f"[Resume] Keeping checkpoint validation baseline (best_val_loss = {best_val_loss:.4f}); "
                      f"best_policy.pt is only overwritten if an epoch beats it.")
            else:
                print(f"[Resume] Resetting validation baseline for new dataset stage (best_val_loss = inf).")
        else:
            print(f"[Warning] Resume checkpoint {resume_path} not found! Training from scratch.")

    lr_backbone = (
        args.lr_backbone
        if args.lr_backbone is not None
        else (args.lr * 0.1 if args.pretrained_backbone else args.lr)
    )
    backbone_params = [
        p for n, p in policy.named_parameters()
        if p.requires_grad and ("backbone.body." in n or "hf_policy.model.backbone." in n)
    ]
    other_params = [
        p for n, p in policy.named_parameters()
        if p.requires_grad and not ("backbone.body." in n or "hf_policy.model.backbone." in n)
    ]
    param_groups = [{"params": other_params, "lr": args.lr}]
    if backbone_params:
        param_groups.append({"params": backbone_params, "lr": lr_backbone})
    print(f"[Optimizer] AdamW | lr={args.lr:.2e} | lr_backbone={lr_backbone:.2e} ({len(backbone_params)} backbone tensors)")

    optimizer = torch.optim.AdamW(param_groups, lr=args.lr, weight_decay=args.weight_decay)
    t_max = max(1, args.epochs)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lr_lambda=lambda ep: 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(ep, t_max) / t_max)),
    )

    # -----------------------------------------------------------------
    # 3. Training Loop
    # -----------------------------------------------------------------
    best_checkpoint_path = os.path.join(args.output_dir, "best_policy.pt")
    last_checkpoint_path = os.path.join(args.output_dir, "last_policy.pt")
    loss_history_path = os.path.join(args.output_dir, "loss_history.csv")
    loss_plot_path = os.path.join(args.output_dir, "loss_curve.png")
    history = []

    for epoch in range(1, args.epochs + 1):
        epoch_start = time.time()
        epoch_lr = float(optimizer.param_groups[0]["lr"])

        # Training Phase
        policy.train()
        train_total_loss = 0.0
        train_l1_loss = 0.0
        train_kl_loss = 0.0

        for batch in train_loader:
            images = {
                "overhead": batch["images"]["overhead"].to(device),
                "wrist": batch["images"]["wrist"].to(device),
            }
            state = batch["state"].to(device)
            actions = batch["actions"].to(device)

            optimizer.zero_grad()
            _, loss_dict = policy(images=images, state=state, actions=actions)
            loss = loss_dict["loss"]
            loss.backward()
            optimizer.step()

            train_total_loss += loss.item()
            train_l1_loss += loss_dict["l1_loss"].item()
            train_kl_loss += loss_dict["kl_loss"].item()

        scheduler.step()

        num_train_batches = len(train_loader)
        avg_train_total = train_total_loss / num_train_batches
        avg_train_l1 = train_l1_loss / num_train_batches
        avg_train_kl = train_kl_loss / num_train_batches

        # Validation Phase
        policy.eval()
        val_total_loss = 0.0
        val_l1_loss = 0.0
        val_kl_loss = 0.0

        with torch.no_grad():
            for batch in val_loader:
                images = {
                    "overhead": batch["images"]["overhead"].to(device),
                    "wrist": batch["images"]["wrist"].to(device),
                }
                state = batch["state"].to(device)
                actions = batch["actions"].to(device)

                _, loss_dict = policy(images=images, state=state, actions=actions)
                val_total_loss += loss_dict["loss"].item()
                val_l1_loss += loss_dict["l1_loss"].item()
                val_kl_loss += loss_dict["kl_loss"].item()

        num_val_batches = max(1, len(val_loader))
        avg_val_total = val_total_loss / num_val_batches
        avg_val_l1 = val_l1_loss / num_val_batches
        avg_val_kl = val_kl_loss / num_val_batches

        elapsed = time.time() - epoch_start
        print(f"Epoch [{epoch:2d}/{args.epochs:2d}] ({elapsed:.1f}s) | "
              f"Train Loss: {avg_train_total:.4f} (L1: {avg_train_l1:.4f}, KL: {avg_train_kl:.4f}) | "
              f"Val Loss: {avg_val_total:.4f} (Val L1: {avg_val_l1:.4f})")

        is_best = avg_val_total < best_val_loss
        if is_best:
            best_val_loss = avg_val_total

        ckpt_payload = {
            "epoch": epoch,
            "policy_type": args.policy,
            "config": {
                "state_dim": 6,
                "action_dim": 6,
                "chunk_size": args.chunk_size,
                "hidden_dim": hidden_dim,
                "camera_names": ["overhead", "wrist"],
                "kl_weight": args.kl_weight,
            },
            "model_state_dict": policy.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "train_loss": avg_train_total,
            "train_l1": avg_train_l1,
            "val_loss": avg_val_total,
            "val_l1": avg_val_l1,
            "val_kl": avg_val_kl,
            "lr": epoch_lr,
            "stats": train_dataset.stats,
        }
        torch.save(ckpt_payload, last_checkpoint_path)

        if is_best:
            torch.save(ckpt_payload, best_checkpoint_path)
            print(f"  >>> [*] Best model saved to {best_checkpoint_path} (Val Loss: {best_val_loss:.4f})")

        history.append({
            "epoch": epoch,
            "lr": epoch_lr,
            "train_total_loss": avg_train_total,
            "train_l1_loss": avg_train_l1,
            "train_kl_loss": avg_train_kl,
            "val_total_loss": avg_val_total,
            "val_l1_loss": avg_val_l1,
            "val_kl_loss": avg_val_kl,
            "best_val_loss": best_val_loss,
            "is_best": int(is_best),
            "elapsed_sec": round(elapsed, 2),
        })
        _write_loss_history_csv(history, loss_history_path)
        _save_loss_plot(history, loss_plot_path, exp_name)

    print("\n========================================================")
    print("                 Training Complete!                     ")
    print(f"  Experiment:    {exp_name}")
    print(f"  Best Val Loss: {best_val_loss:.4f}")
    print(f"  Best Model:    {best_checkpoint_path}")
    print(f"  Last Model:    {last_checkpoint_path}")
    print(f"  Saved Stats:   {stats_path}")
    print(f"  Loss CSV:      {loss_history_path}")
    print(f"  Loss Plot:     {loss_plot_path}")
    print("========================================================\n")

    if "_sim_app" in locals() or "_sim_app" in globals():
        _sim_app.close()


if __name__ == "__main__":
    main()
