import os
import sys
import csv
import json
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

# Add project root to sys.path
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(os.path.dirname(CURRENT_DIR))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from models.act import ACTPolicy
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
    parser.add_argument("--weight-decay", type=float, default=1e-4, help="Weight decay for AdamW")
    parser.add_argument("--kl-weight", type=float, default=10.0, help="Beta weighting for KL divergence loss")
    parser.add_argument("--chunk-size", type=int, default=50, help="Action chunk length (K)")
    parser.add_argument("--hidden-dim", type=int, default=256, help="Transformer hidden dimension")
    parser.add_argument("--pretrained-backbone", action="store_true", default=True, help="Use pretrained ImageNet ResNet-18 weights")
    parser.add_argument("--no-pretrained-backbone", dest="pretrained_backbone", action="store_false", help="Train ResNet-18 from scratch")
    parser.add_argument("--checkpoint", "--resume-checkpoint", dest="resume_checkpoint", type=str, default=None, help="Path to checkpoint (.pt) to resume/fine-tune from")
    parser.add_argument("--keep-best-loss", dest="keep_best_loss", action="store_true", default=False,
                        help="Seed best_val_loss from the resume checkpoint's val_loss instead of resetting to inf")
    parser.add_argument("--reset-best-loss", dest="keep_best_loss", action="store_false",
                        help="Reset best_val_loss to inf on resume (default)")
    parser.add_argument("--val-ratio", type=float, default=0.05, help="Fraction of episodes to reserve for validation (default: 0.05)")
    parser.add_argument("--split-seed", type=int, default=42, help="Random seed for train/val split (default: 42)")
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
    # 1. Dataset Train/Val Split (Stratified by grid cell if metadata available)
    # -----------------------------------------------------------------
    # We find how many parquet files exist in the dataset
    parquet_pattern = os.path.join(PROJECT_ROOT, args.dataset_dir, "data", "chunk-*", "*.parquet")
    import glob
    all_files = sorted(glob.glob(parquet_pattern))
    total_episodes = len(all_files)
    if total_episodes == 0:
        raise FileNotFoundError(f"No episodes found at {parquet_pattern}")

    # Inspect meta/episodes.jsonl for rotation, cell, or yaw stratification info
    meta_path = os.path.join(PROJECT_ROOT, args.dataset_dir, "meta", "episodes.jsonl")
    rot_to_episodes = {}
    cell_to_episodes = {}
    yaw_to_episodes = {}
    yrot_to_episodes = {}
    bin_cell_to_episodes = {}
    quadrant_to_episodes = {}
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
                            if rec.get("rot_bin") is not None:
                                rot_to_episodes.setdefault(rec["rot_bin"], []).append(ep_idx)
                            elif rec.get("cell_idx") is not None:
                                cell_to_episodes.setdefault(rec["cell_idx"], []).append(ep_idx)
                            elif rec.get("yaw_bin") is not None:
                                yaw_to_episodes.setdefault(rec["yaw_bin"], []).append(ep_idx)
                            elif rec.get("yrot_bin") is not None:
                                yrot_to_episodes.setdefault(rec["yrot_bin"], []).append(ep_idx)
                            elif rec.get("bin_cell_idx") is not None:
                                bin_cell_to_episodes.setdefault(rec["bin_cell_idx"], []).append(ep_idx)
                            elif rec.get("quadrant_bin") is not None:
                                quadrant_to_episodes.setdefault(rec["quadrant_bin"], []).append(ep_idx)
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

    has_stratification = bool(
        rot_to_episodes
        or cell_to_episodes
        or yaw_to_episodes
        or yrot_to_episodes
        or bin_cell_to_episodes
        or quadrant_to_episodes
    )
    if has_stratification:
        print(f"[Stratified Split] Partitioning {total_episodes} episodes across metadata strata (val_ratio={args.val_ratio}):")

        # 1. Stratify by discrete rotation bins (e.g. Stage 4 X-rotation episodes)
        if rot_to_episodes:
            rot_total = sum(len(v) for v in rot_to_episodes.values())
            print(f"  --- Discrete Rotation Strata ({rot_total} eps across {len(rot_to_episodes)} bins) ---")
            for r in sorted(rot_to_episodes.keys()):
                eps = list(rot_to_episodes[r])
                rng.shuffle(eps)
                r_val_count = max(1, int(round(len(eps) * args.val_ratio))) if len(eps) > 3 and args.val_ratio > 0 else 0
                r_val = eps[:r_val_count]
                r_train = eps[r_val_count:]
                val_indices.extend(r_val)
                train_indices.extend(r_train)
                rot_names = {0: "0° Flat", 1: "90° Tilt", 2: "180° Flip", 3: "270° Tilt"}
                r_label = rot_names.get(r, f"Bin {r}")
                print(f"    - RotBin {r} [{r_label}]: {len(r_train)} train, {len(r_val)} val (Total: {len(eps)})")

        # 2. Stratify by position cells (e.g. Stage 2 episodes)
        if cell_to_episodes:
            cell_total = sum(len(v) for v in cell_to_episodes.values())
            print(f"  --- Position Cell Strata ({cell_total} eps across {len(cell_to_episodes)} cells) ---")
            for c in sorted(cell_to_episodes.keys()):
                eps = list(cell_to_episodes[c])
                rng.shuffle(eps)
                c_val_count = max(1, int(round(len(eps) * args.val_ratio))) if len(eps) > 3 and args.val_ratio > 0 else 0
                c_val = eps[:c_val_count]
                c_train = eps[c_val_count:]
                val_indices.extend(c_val)
                train_indices.extend(c_train)
                print(f"    - Cell {c:02d}: {len(c_train)} train, {len(c_val)} val (Total: {len(eps)})")

        # 2. Stratify by yaw octants (e.g. Stage 3 episodes)
        if yaw_to_episodes:
            yaw_total = sum(len(v) for v in yaw_to_episodes.values())
            print(f"  --- Yaw Octant Strata ({yaw_total} eps across {len(yaw_to_episodes)} octants) ---")
            for y in sorted(yaw_to_episodes.keys()):
                eps = list(yaw_to_episodes[y])
                rng.shuffle(eps)
                y_val_count = max(1, int(round(len(eps) * args.val_ratio))) if len(eps) > 3 and args.val_ratio > 0 else 0
                y_val = eps[:y_val_count]
                y_train = eps[y_val_count:]
                val_indices.extend(y_val)
                train_indices.extend(y_train)
                print(f"    - Octant {y}: {len(y_train)} train, {len(y_val)} val (Total: {len(eps)})")

        # 3. Stratify by discrete Y-rotation (pitch) bins (e.g. Y-rotation episodes)
        if yrot_to_episodes:
            yrot_total = sum(len(v) for v in yrot_to_episodes.values())
            print(f"  --- Discrete Y-Rotation Strata ({yrot_total} eps across {len(yrot_to_episodes)} bins) ---")
            for yr in sorted(yrot_to_episodes.keys()):
                eps = list(yrot_to_episodes[yr])
                rng.shuffle(eps)
                yr_val_count = max(1, int(round(len(eps) * args.val_ratio))) if len(eps) > 3 and args.val_ratio > 0 else 0
                yr_val = eps[:yr_val_count]
                yr_train = eps[yr_val_count:]
                val_indices.extend(yr_val)
                train_indices.extend(yr_train)
                yrot_names = {0: "0° Flat", 1: "90° Pitch", 2: "180° Flip", 3: "270° Pitch"}
                yr_label = yrot_names.get(yr, f"Bin {yr}")
                print(f"    - YRotBin {yr} [{yr_label}]: {len(yr_train)} train, {len(yr_val)} val (Total: {len(eps)})")

        # 4. Stratify by bin position cells
        if bin_cell_to_episodes:
            bin_total = sum(len(v) for v in bin_cell_to_episodes.values())
            print(f"  --- Bin Position Cell Strata ({bin_total} eps across {len(bin_cell_to_episodes)} cells) ---")
            for bc in sorted(bin_cell_to_episodes.keys()):
                eps = list(bin_cell_to_episodes[bc])
                rng.shuffle(eps)
                bc_val_count = max(1, int(round(len(eps) * args.val_ratio))) if len(eps) > 3 and args.val_ratio > 0 else 0
                bc_val = eps[:bc_val_count]
                bc_train = eps[bc_val_count:]
                val_indices.extend(bc_val)
                train_indices.extend(bc_train)
                print(f"    - BinCell {bc:02d}: {len(bc_train)} train, {len(bc_val)} val (Total: {len(eps)})")

        # 5. Stratify by (bin, brick) quadrant (ll, lr, rl, rr)
        if quadrant_to_episodes:
            q_total = sum(len(v) for v in quadrant_to_episodes.values())
            print(f"  --- Bin-Brick Quadrant Strata ({q_total} eps across {len(quadrant_to_episodes)} quadrants) ---")
            quad_names = {0: "LL (Bin L, Brick L)", 1: "LR (Bin L, Brick R)", 2: "RL (Bin R, Brick L)", 3: "RR (Bin R, Brick R)"}
            for q in sorted(quadrant_to_episodes.keys()):
                eps = list(quadrant_to_episodes[q])
                rng.shuffle(eps)
                q_val_count = max(1, int(round(len(eps) * args.val_ratio))) if len(eps) > 3 and args.val_ratio > 0 else 0
                q_val = eps[:q_val_count]
                q_train = eps[q_val_count:]
                val_indices.extend(q_val)
                train_indices.extend(q_train)
                q_label = quad_names.get(q, f"Quadrant {q}")
                print(f"    - Q{q} [{q_label}]: {len(q_train)} train, {len(q_val)} val (Total: {len(eps)})")

        # 6. Handle unstratified episodes if any
        if unstratified_episodes:
            eps = list(unstratified_episodes)
            rng.shuffle(eps)
            u_val_count = max(1, int(round(len(eps) * args.val_ratio))) if args.val_ratio > 0 else 0
            val_indices.extend(eps[:u_val_count])
            train_indices.extend(eps[u_val_count:])

        train_indices = sorted(train_indices)
        val_indices = sorted(val_indices)
    else:
        # Fallback to random shuffled split across all episodes
        all_indices = list(range(total_episodes))
        rng.shuffle(all_indices)
        val_count = max(1, int(round(total_episodes * args.val_ratio)))
        val_indices = sorted(all_indices[:val_count])
        train_indices = sorted(all_indices[val_count:])

    # Guarantee at least 1 episode in val if total_episodes > 1
    if not val_indices and total_episodes > 1:
        val_indices = [train_indices.pop()]

    print(f"[Split] Total: {total_episodes} episodes | Train: {len(train_indices)} eps | Val: {len(val_indices)} eps (seed={args.split_seed})")

    # Load Train Dataset (computes normalization stats)
    train_dataset = SO101LeRobotDataset(
        dataset_dir=os.path.join(PROJECT_ROOT, args.dataset_dir),
        chunk_size=args.chunk_size,
        img_size=(224, 224),
        cache_in_memory=True,
        episode_indices=train_indices,
    )

    # Load Val Dataset (uses same stats as train!)
    val_dataset = SO101LeRobotDataset(
        dataset_dir=os.path.join(PROJECT_ROOT, args.dataset_dir),
        chunk_size=args.chunk_size,
        img_size=(224, 224),
        cache_in_memory=True,
        stats=train_dataset.stats,
        episode_indices=val_indices,
    )

    # Save Normalization Stats to output_dir for inference
    stats_path = os.path.join(args.output_dir, "stats.json")
    with open(stats_path, "w") as f:
        json.dump(train_dataset.stats, f, indent=2)
    print(f"[Stats] Saved dataset normalization stats to: {stats_path}")

    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, drop_last=True)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False)

    # -----------------------------------------------------------------
    # 2. Instantiate Model & Optimizer
    # -----------------------------------------------------------------
    policy = ACTPolicy(
        state_dim=6,
        action_dim=6,
        chunk_size=args.chunk_size,
        hidden_dim=args.hidden_dim,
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

    optimizer = torch.optim.AdamW(policy.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=args.lr * 0.1)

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
