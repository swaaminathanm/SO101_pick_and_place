import os
import sys
import json
import glob
import cv2
import numpy as np
import pyarrow.parquet as pq
import imageio.v2 as iio

# Ensure torch can be imported when running standalone under Isaac Sim
try:
    import torch
    from torch.utils.data import Dataset, DataLoader
except (ModuleNotFoundError, OSError):
    try:
        from isaacsim import SimulationApp
        _sim_app = SimulationApp({"headless": True})
        import torch
        from torch.utils.data import Dataset, DataLoader
    except Exception:
        raise

import torch.nn.functional as F

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(CURRENT_DIR)
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from models.processor import RobotObservationProcessor


class SO101LeRobotDataset(Dataset):
    """
    PyTorch Dataset for SO-101 Pick-and-Place in LeRobot v2.0 format.

    Features:
      - Reads parquet files for joint states and actions.
      - Decodes MP4 videos for overhead and wrist cameras using imageio.
      - Slices K-step action chunks with end-of-episode padding.
      - Normalizes state and action values into [-1, 1].
      - Fast in-memory caching for lightning-fast GPU training iterations.
    """
    def __init__(
        self,
        dataset_dir: str,
        chunk_size: int = 50,
        img_size: tuple = (224, 224),
        cache_in_memory: bool = True,
        stats: dict = None,
        episode_indices: list = None,
    ):
        super().__init__()
        self.dataset_dir = dataset_dir
        self.chunk_size = chunk_size
        self.img_size = img_size
        self.cache_in_memory = cache_in_memory

        # Find all parquet episode files
        parquet_pattern = os.path.join(dataset_dir, "data", "chunk-*", "*.parquet")
        all_parquet_files = sorted(glob.glob(parquet_pattern))
        if not all_parquet_files:
            raise FileNotFoundError(f"No parquet files found matching: {parquet_pattern}")

        if episode_indices is not None:
            self.parquet_files = [all_parquet_files[i] for i in episode_indices if i < len(all_parquet_files)]
        else:
            self.parquet_files = all_parquet_files

        self.overhead_dir = os.path.join(dataset_dir, "videos", "observation.images.overhead")
        self.wrist_dir = os.path.join(dataset_dir, "videos", "observation.images.wrist")

        # -------------------------------------------------------------
        # 1. Index All Valid (episode, timestep) Samples
        # -------------------------------------------------------------
        self.episodes = []
        self.samples = []  # List of (ep_idx, timestep)

        print(f"[Dataset] Loading metadata for {len(self.parquet_files)} episodes...")
        for ep_idx, pq_path in enumerate(self.parquet_files):
            table = pq.read_table(pq_path)
            states = np.array(table["observation.state"].to_pylist(), dtype=np.float32)
            actions = np.array(table["action"].to_pylist(), dtype=np.float32)

            ep_name = os.path.splitext(os.path.basename(pq_path))[0]
            overhead_mp4 = os.path.join(self.overhead_dir, f"{ep_name}.mp4")
            wrist_mp4 = os.path.join(self.wrist_dir, f"{ep_name}.mp4")

            ep_data = {
                "name": ep_name,
                "states": states,
                "actions": actions,
                "length": len(states),
                "overhead_path": overhead_mp4,
                "wrist_path": wrist_mp4,
                "cached_overhead": None,
                "cached_wrist": None,
            }
            self.episodes.append(ep_data)

            # Every timestep in the episode is a valid training start point
            for t in range(len(states)):
                self.samples.append((ep_idx, t))

        # -------------------------------------------------------------
        # 2. Compute or Apply Normalization Statistics & Processor
        # -------------------------------------------------------------
        if stats is None:
            self.stats = self._compute_stats()
        else:
            self.stats = stats

        # Reusable processor handling standardized data conversions
        self.processor = RobotObservationProcessor(
            stats=self.stats,
            img_size=self.img_size,
            device="cpu",
        )

        # -------------------------------------------------------------
        # 3. Optional In-Memory Caching (Pre-decode and resize videos)
        # -------------------------------------------------------------
        if self.cache_in_memory:
            self._preload_videos()

    def _compute_stats(self) -> dict:
        """Computes min/max and mean/std for state and action across all episodes."""
        all_states = np.concatenate([ep["states"] for ep in self.episodes], axis=0)
        all_actions = np.concatenate([ep["actions"] for ep in self.episodes], axis=0)

        eps = 1e-4
        stats = {
            "state_min": all_states.min(axis=0).tolist(),
            "state_max": all_states.max(axis=0).tolist(),
            "state_mean": all_states.mean(axis=0).tolist(),
            "state_std": (all_states.std(axis=0) + eps).tolist(),
            "action_min": all_actions.min(axis=0).tolist(),
            "action_max": all_actions.max(axis=0).tolist(),
            "action_mean": all_actions.mean(axis=0).tolist(),
            "action_std": (all_actions.std(axis=0) + eps).tolist(),
        }
        return stats

    def _preload_videos(self):
        """Pre-decodes and resizes video frames to [3, H, W] uint8 in memory via RobotObservationProcessor."""
        total = len(self.episodes)
        print(f"[Dataset] Pre-loading and resizing {total} episodes to {self.img_size} into RAM via RobotObservationProcessor...")
        for i, ep in enumerate(self.episodes):
            ep["cached_overhead"] = self.processor.read_and_process_video(ep["overhead_path"], as_uint8=True)
            ep["cached_wrist"] = self.processor.read_and_process_video(ep["wrist_path"], as_uint8=True)
            if (i + 1) % 25 == 0 or (i + 1) == total:
                print(f"  [Dataset] Cached {i + 1}/{total} episodes in RAM...")
        print("[Dataset] Video pre-loading complete!")

    def normalize_state(self, state: np.ndarray) -> np.ndarray:
        return self.processor.normalize_state(state, to_numpy=True)

    def normalize_action(self, action: np.ndarray) -> np.ndarray:
        return self.processor.normalize_action(action, to_numpy=True)

    def unnormalize_action(self, action: np.ndarray) -> np.ndarray:
        return self.processor.unnormalize_action(action, to_numpy=True)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict:
        ep_idx, t = self.samples[idx]
        ep = self.episodes[ep_idx]
        T = ep["length"]

        # 1. State at current timestep t
        raw_state = ep["states"][t]
        norm_state = self.normalize_state(raw_state)

        # 2. Action chunk of length K: [t, t+1, ..., t+K-1]
        raw_actions = ep["actions"]
        if t + self.chunk_size <= T:
            action_chunk = raw_actions[t : t + self.chunk_size]
        else:
            # End-of-episode padding: repeat the last action
            available = raw_actions[t:]
            pad_len = self.chunk_size - len(available)
            padding = np.repeat(raw_actions[-1:], pad_len, axis=0)
            action_chunk = np.concatenate([available, padding], axis=0)

        norm_action_chunk = self.normalize_action(action_chunk)

        # 3. Camera images at current timestep t
        if self.cache_in_memory:
            overhead_img = self.processor.normalize_image(ep["cached_overhead"][t])
            wrist_img = self.processor.normalize_image(ep["cached_wrist"][t])
        else:
            # Fallback for on-the-fly read via processor
            reader_o = iio.get_reader(ep["overhead_path"])
            overhead_img = self.processor.process_image(reader_o.get_data(t))[0]
            reader_o.close()
            reader_w = iio.get_reader(ep["wrist_path"])
            wrist_img = self.processor.process_image(reader_w.get_data(t))[0]
            reader_w.close()

        return {
            "images": {
                "overhead": overhead_img,  # [3, H, W]
                "wrist": wrist_img,        # [3, H, W]
            },
            "state": torch.from_numpy(norm_state).float(),         # [6]
            "actions": torch.from_numpy(norm_action_chunk).float(), # [50, 6]
        }


if __name__ == "__main__":
    dataset_path = os.path.join(PROJECT_ROOT, "dataset", "so101_pick_place_sim", "lerobot_dataset")
    print(f"\n[Test] Initializing dataset on first 3 episodes for quick sanity check...")

    dataset = SO101LeRobotDataset(
        dataset_dir=dataset_path,
        chunk_size=50,
        img_size=(224, 224),
        cache_in_memory=True,
        episode_indices=[0, 1, 2],  # Test with 3 episodes
    )

    print(f"\nTotal sampled timesteps: {len(dataset)}")
    loader = DataLoader(dataset, batch_size=4, shuffle=True)
    batch = next(iter(loader))

    print("\n--- Batch Shapes Verification ---")
    print(f"Overhead Images: {list(batch['images']['overhead'].shape)} (Expected: [4, 3, 224, 224])")
    print(f"Wrist Images:    {list(batch['images']['wrist'].shape)}    (Expected: [4, 3, 224, 224])")
    print(f"State:           {list(batch['state'].shape)}            (Expected: [4, 6])")
    print(f"Action Chunk:    {list(batch['actions'].shape)}          (Expected: [4, 50, 6])")

    print("\n--- Normalization Stats ---")
    print(f"State Min:  {np.round(dataset.stats['state_min'], 3)}")
    print(f"State Max:  {np.round(dataset.stats['state_max'], 3)}")
    print(f"Action Min: {np.round(dataset.stats['action_min'], 3)}")
    print(f"Action Max: {np.round(dataset.stats['action_max'], 3)}")

    assert batch["images"]["overhead"].shape == (4, 3, 224, 224)
    assert batch["actions"].shape == (4, 50, 6)
    print("\nAll dataset checks passed successfully!")

    if "_sim_app" in locals() or "_sim_app" in globals():
        _sim_app.close()
