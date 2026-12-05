"""
Consolidates parallel worker outputs into a single unified Hugging Face LeRobot dataset.
Renurs episodes sequentially, ensures continuous global frame indexing,
merges metadata, and places files into standard LeRobot v2.0 structure.
"""

import os
import sys
import json
import shutil
import argparse
import glob
import datetime
from typing import List, Tuple, Optional
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(os.path.dirname(CURRENT_DIR))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)


def parse_dataset_spec(spec: str) -> Tuple[str, Optional[int]]:
    """
    Parses 'path/to/dataset:count' into (abs_path, count).
    e.g. 'dataset/stage_2_pos_stratified_180ep:50' -> ('.../dataset/stage_2_pos_stratified_180ep', 50)
    """
    if ":" in spec:
        parts = spec.rsplit(":", 1)
        path = parts[0]
        try:
            count = int(parts[1])
        except ValueError:
            path = spec
            count = None
    else:
        path = spec
        count = None

    if not os.path.isabs(path):
        proj_path = os.path.join(PROJECT_ROOT, path)
        if os.path.exists(proj_path):
            path = proj_path
        else:
            path = os.path.abspath(path)

    return path, count


def select_dataset_episodes(d_dir: str, max_count: Optional[int] = None) -> List[int]:
    """
    Returns list of original episode indices to include from d_dir.
    If max_count is specified and meta/episodes.jsonl contains cell_idx,
    performs stratified subsampling across the grid cells evenly.
    """
    parquet_files = sorted(glob.glob(os.path.join(d_dir, "data", "chunk-*", "*.parquet")))
    if not parquet_files:
        print(f"[Warning] No parquet files found in {d_dir}")
        return []

    ep_indices = []
    for p in parquet_files:
        stem = os.path.splitext(os.path.basename(p))[0]
        try:
            ep_indices.append(int(stem.split("_")[-1]))
        except ValueError:
            pass
    ep_indices = sorted(ep_indices)

    if max_count is None or max_count >= len(ep_indices):
        return ep_indices

    # Try stratified selection via meta/episodes.jsonl
    meta_path = os.path.join(d_dir, "meta", "episodes.jsonl")
    cell_to_eps = {}
    if os.path.exists(meta_path):
        try:
            with open(meta_path, "r") as f:
                for line in f:
                    line_str = line.strip()
                    if line_str:
                        rec = json.loads(line_str)
                        ep_idx = rec.get("episode_index")
                        if rec.get("rot_bin") is not None:
                            cell_idx = rec["rot_bin"]
                        elif rec.get("cell_idx") is not None:
                            cell_idx = rec["cell_idx"]
                        elif rec.get("yaw_bin") is not None:
                            cell_idx = rec["yaw_bin"]
                        elif rec.get("yrot_bin") is not None:
                            cell_idx = rec["yrot_bin"]
                        else:
                            cell_idx = rec.get("bin_cell_idx")
                        if ep_idx is not None and cell_idx is not None and ep_idx in ep_indices:
                            cell_to_eps.setdefault(cell_idx, []).append(ep_idx)
        except Exception as e:
            print(f"[{d_dir}] Warning reading metadata: {e}")

    if cell_to_eps:
        sorted_cells = sorted(cell_to_eps.keys())
        total_available = len(ep_indices)

        exact_quotas = {c: (max_count * len(cell_to_eps[c])) / total_available for c in sorted_cells}
        floor_quotas = {c: int(exact_quotas[c]) for c in sorted_cells}

        # Randomly assign any remaining slots across cells
        slots_left = max_count - sum(floor_quotas.values())
        if slots_left > 0:
            import random
            rng = random.Random(42)
            for c in rng.sample(sorted_cells, min(slots_left, len(sorted_cells))):
                floor_quotas[c] += 1

        selected = []
        for c in sorted_cells:
            c_eps = cell_to_eps[c]
            c_quota = min(len(c_eps), floor_quotas[c])
            if c_quota <= 0:
                continue
            # Sample evenly spaced across cell episodes to capture the full intracell jitter distribution
            indices_in_c = np.linspace(0, len(c_eps) - 1, c_quota, dtype=int)
            selected.extend([c_eps[i] for i in indices_in_c])

        # Fill any remainder if any cells had fewer episodes than quota
        selected_set = set(selected)
        if len(selected) < max_count:
            for ep in ep_indices:
                if ep not in selected_set:
                    selected.append(ep)
                    selected_set.add(ep)
                    if len(selected) >= max_count:
                        break

        print(f"[{os.path.basename(d_dir)}] Proportional subsampled {len(selected)}/{len(ep_indices)} episodes across {len(sorted_cells)} categories:")
        for c in sorted_cells:
            c_orig = len(cell_to_eps[c])
            c_count = sum(1 for ep in selected if ep in cell_to_eps[c])
            c_pct_orig = 100.0 * c_orig / total_available
            c_pct_sub = 100.0 * c_count / len(selected) if len(selected) > 0 else 0.0
            print(f"    - Cell {c:02d}: {c_count}/{c_orig} eps ({c_pct_sub:.1f}% vs orig {c_pct_orig:.1f}%)")

        return sorted(selected)
    else:
        # Uniform linspace subsampling across chronological episodes to represent the whole timeline
        step_indices = np.linspace(0, len(ep_indices) - 1, max_count, dtype=int)
        selected = [ep_indices[i] for i in step_indices]
        print(f"[{os.path.basename(d_dir)}] Uniformly subsampled {len(selected)}/{len(ep_indices)} episodes across entire dataset.")
        return sorted(selected)


def merge_datasets(dataset_specs: List[str], output_dir: str):
    """
    Merges multiple LeRobot datasets into a single unified dataset.
    Supports stratified subsampling via 'dataset_path:count'.
    Copies all files safely without modifying or deleting original datasets.
    """
    if not os.path.isabs(output_dir):
        output_dir = os.path.join(PROJECT_ROOT, output_dir)
    output_dir = os.path.abspath(output_dir)

    print(f"\n=======================================================")
    print(f"  Merging {len(dataset_specs)} LeRobot Datasets")
    print(f"  Target Unified Directory: {output_dir}")
    print(f"=======================================================\n")

    final_data_dir = os.path.join(output_dir, "data", "chunk-000")
    final_overhead_dir = os.path.join(output_dir, "videos", "observation.images.overhead")
    final_wrist_dir = os.path.join(output_dir, "videos", "observation.images.wrist")
    final_meta_dir = os.path.join(output_dir, "meta")

    os.makedirs(final_data_dir, exist_ok=True)
    os.makedirs(final_overhead_dir, exist_ok=True)
    os.makedirs(final_wrist_dir, exist_ok=True)
    os.makedirs(final_meta_dir, exist_ok=True)

    global_ep_idx = 0
    global_frame_idx = 0
    merged_episodes_meta = []
    mix_sources = []
    fps = 30

    for spec in dataset_specs:
        d_dir, max_count = parse_dataset_spec(spec)
        d_name = os.path.basename(d_dir)

        if not os.path.exists(d_dir):
            raise FileNotFoundError(f"Input dataset directory does not exist: {d_dir}")

        info_file = os.path.join(d_dir, "meta", "info.json")
        if os.path.exists(info_file):
            try:
                with open(info_file, "r") as f:
                    d_info = json.load(f)
                    fps = d_info.get("fps", fps)
            except Exception:
                pass

        meta_file = os.path.join(d_dir, "meta", "episodes.jsonl")
        d_meta_map = {}
        if os.path.exists(meta_file):
            try:
                with open(meta_file, "r") as f:
                    for line in f:
                        line_str = line.strip()
                        if line_str:
                            rec = json.loads(line_str)
                            if "episode_index" in rec:
                                d_meta_map[int(rec["episode_index"])] = rec
            except Exception as e:
                print(f"[{d_name}] Warning reading {meta_file}: {e}")

        selected_eps = select_dataset_episodes(d_dir, max_count=max_count)
        print(f"[{d_name}] Selected {len(selected_eps)} episodes to copy & merge into output.")
        mix_sources.append({
            "spec": spec,
            "source_dir": os.path.relpath(d_dir, PROJECT_ROOT) if d_dir.startswith(PROJECT_ROOT) else d_dir,
            "requested_count": max_count,
            "selected_count": len(selected_eps),
        })

        for orig_ep_idx in selected_eps:
            orig_p_file = os.path.join(d_dir, "data", "chunk-000", f"episode_{orig_ep_idx:06d}.parquet")
            if not os.path.exists(orig_p_file):
                print(f"[{d_name}] Warning: Missing {orig_p_file}, skipping.")
                continue

            orig_meta = d_meta_map.get(orig_ep_idx, {})

            table = pq.read_table(orig_p_file)
            pydict = table.to_pydict()
            ep_len = len(pydict["timestamp"])

            # Renumber episode_index and global index
            pydict["episode_index"] = [global_ep_idx] * ep_len
            pydict["index"] = list(range(global_frame_idx, global_frame_idx + ep_len))

            new_table = pa.Table.from_pydict(pydict, schema=table.schema)
            new_p_name = f"episode_{global_ep_idx:06d}.parquet"
            new_p_path = os.path.join(final_data_dir, new_p_name)
            pq.write_table(new_table, new_p_path)

            # Copy videos (DO NOT MOVE! Preserves originals safe and intact)
            for cam_key, target_dir in [
                ("observation.images.overhead", final_overhead_dir),
                ("observation.images.wrist", final_wrist_dir),
            ]:
                src_vid = os.path.join(d_dir, "videos", cam_key, f"episode_{orig_ep_idx:06d}.mp4")
                dst_vid = os.path.join(target_dir, f"episode_{global_ep_idx:06d}.mp4")
                if os.path.exists(src_vid):
                    shutil.copy2(src_vid, dst_vid)

            meta_dict = {
                "episode_index": global_ep_idx,
                "tasks": orig_meta.get("tasks", ["Pick up the red Lego brick and place it into the bin."]),
                "length": ep_len,
            }
            if "cell_idx" in orig_meta:
                meta_dict["cell_idx"] = orig_meta["cell_idx"]
            if "cell_label" in orig_meta:
                meta_dict["cell_label"] = orig_meta["cell_label"]
            if "yaw_bin" in orig_meta:
                meta_dict["yaw_bin"] = orig_meta["yaw_bin"]
            if "yaw_deg" in orig_meta:
                meta_dict["yaw_deg"] = orig_meta["yaw_deg"]
            if "yaw_label" in orig_meta:
                meta_dict["yaw_label"] = orig_meta["yaw_label"]
            if "rot_bin" in orig_meta:
                meta_dict["rot_bin"] = orig_meta["rot_bin"]
            if "rot_deg" in orig_meta:
                meta_dict["rot_deg"] = orig_meta["rot_deg"]
            if "rot_label" in orig_meta:
                meta_dict["rot_label"] = orig_meta["rot_label"]
            if "yrot_bin" in orig_meta:
                meta_dict["yrot_bin"] = orig_meta["yrot_bin"]
            if "yrot_label" in orig_meta:
                meta_dict["yrot_label"] = orig_meta["yrot_label"]
            if "bin_cell_idx" in orig_meta:
                meta_dict["bin_cell_idx"] = orig_meta["bin_cell_idx"]
            if "bin_cell_label" in orig_meta:
                meta_dict["bin_cell_label"] = orig_meta["bin_cell_label"]
            if "bin_yaw_deg" in orig_meta:
                meta_dict["bin_yaw_deg"] = orig_meta["bin_yaw_deg"]
            merged_episodes_meta.append(meta_dict)

            global_frame_idx += ep_len
            global_ep_idx += 1

    # Write merged metadata
    with open(os.path.join(final_meta_dir, "episodes.jsonl"), "w") as f:
        for meta in merged_episodes_meta:
            f.write(json.dumps(meta) + "\n")

    info = {
        "codebase_version": "v2.0",
        "robot_type": "so101",
        "total_episodes": global_ep_idx,
        "total_frames": global_frame_idx,
        "total_tasks": 1,
        "fps": fps,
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
                "shape": [720, 1280, 3],
                "names": ["height", "width", "channels"],
            },
            "observation.images.wrist": {
                "dtype": "video",
                "shape": [720, 1280, 3],
                "names": ["height", "width", "channels"],
            },
        },
    }
    with open(os.path.join(final_meta_dir, "info.json"), "w") as f:
        json.dump(info, f, indent=2)

    mix_manifest = {
        "created_at": datetime.datetime.now().isoformat(timespec="seconds"),
        "output_dir": os.path.relpath(output_dir, PROJECT_ROOT) if output_dir.startswith(PROJECT_ROOT) else output_dir,
        "total_episodes": global_ep_idx,
        "total_frames": global_frame_idx,
        "sources": mix_sources,
    }
    manifest_path = os.path.join(final_meta_dir, "mix_manifest.json")
    with open(manifest_path, "w") as f:
        json.dump(mix_manifest, f, indent=2)

    print(f"\n=======================================================")
    print(f"  [SUCCESS] Datasets Successfully Merged!")
    print(f"  Total Episodes Merged:       {global_ep_idx}")
    print(f"  Total Frames Indexed:        {global_frame_idx}")
    print(f"  Unified Dataset Directory:   {output_dir}")
    print(f"  Mix Manifest Saved:          {manifest_path}")

    # Print stratification summary
    strat_counts = {}
    for meta in merged_episodes_meta:
        if "cell_idx" in meta:
            c = meta["cell_idx"]
            strat_counts[c] = strat_counts.get(c, 0) + 1

    if strat_counts:
        print("\n  Merged Stratified Cell Distribution:")
        for c in sorted(strat_counts.keys()):
            lbl = next((m.get("cell_label", "") for m in merged_episodes_meta if m.get("cell_idx") == c), "")
            lbl_str = f" ({lbl})" if lbl else ""
            print(f"    - Cell {c:02d}{lbl_str}: {strat_counts[c]} episodes")

    bin_strat_counts = {}
    for meta in merged_episodes_meta:
        if "bin_cell_idx" in meta:
            bc = meta["bin_cell_idx"]
            bin_strat_counts[bc] = bin_strat_counts.get(bc, 0) + 1

    if bin_strat_counts:
        print("\n  Merged Stratified Bin Cell Distribution:")
        for bc in sorted(bin_strat_counts.keys()):
            lbl = next((m.get("bin_cell_label", "") for m in merged_episodes_meta if m.get("bin_cell_idx") == bc), "")
            lbl_str = f" ({lbl})" if lbl else ""
            print(f"    - BinCell {bc:02d}{lbl_str}: {bin_strat_counts[bc]} episodes")
    print(f"=======================================================\n")


def consolidate(output_base: str, keep_worker_dirs: bool = False):
    output_base = os.path.abspath(output_base)
    worker_dirs = sorted(glob.glob(os.path.join(output_base, "worker_*")))

    if not worker_dirs:
        print(f"[Consolidate] No worker directories found in {output_base}. Nothing to consolidate.")
        return

    print(f"\n=======================================================")
    print(f"  Consolidating {len(worker_dirs)} Parallel Workers")
    print(f"  Target Unified Directory: {output_base}")
    print(f"=======================================================\n")

    # Final unified directories
    final_data_dir = os.path.join(output_base, "data", "chunk-000")
    final_overhead_dir = os.path.join(output_base, "videos", "observation.images.overhead")
    final_wrist_dir = os.path.join(output_base, "videos", "observation.images.wrist")
    final_meta_dir = os.path.join(output_base, "meta")

    os.makedirs(final_data_dir, exist_ok=True)
    os.makedirs(final_overhead_dir, exist_ok=True)
    os.makedirs(final_wrist_dir, exist_ok=True)
    os.makedirs(final_meta_dir, exist_ok=True)

    global_ep_idx = 0
    global_frame_idx = 0
    merged_episodes_meta = []
    mix_sources = []
    fps = 30

    for w_dir in worker_dirs:
        w_name = os.path.basename(w_dir)
        w_data_dir = os.path.join(w_dir, "data", "chunk-000")
        w_meta_file = os.path.join(w_dir, "meta", "episodes.jsonl")
        w_info_file = os.path.join(w_dir, "meta", "info.json")

        # Load worker metadata to preserve cell stratification info
        worker_meta_map = {}
        if os.path.exists(w_meta_file):
            try:
                with open(w_meta_file, "r") as f:
                    for line in f:
                        line_str = line.strip()
                        if line_str:
                            rec = json.loads(line_str)
                            if "episode_index" in rec:
                                worker_meta_map[int(rec["episode_index"])] = rec
            except Exception as e:
                print(f"[{w_name}] Warning reading {w_meta_file}: {e}")

        if os.path.exists(w_info_file):
            try:
                with open(w_info_file, "r") as f:
                    w_info = json.load(f)
                    fps = w_info.get("fps", fps)
            except Exception:
                pass

        parquet_files = sorted(glob.glob(os.path.join(w_data_dir, "episode_*.parquet")))
        print(f"[{w_name}] Found {len(parquet_files)} episodes.")

        for p_file in parquet_files:
            orig_ep_name = os.path.basename(p_file) # e.g. episode_000000.parquet
            ep_stem = os.path.splitext(orig_ep_name)[0]
            try:
                orig_ep_idx = int(ep_stem.split("_")[-1])
            except ValueError:
                orig_ep_idx = None
            orig_meta = worker_meta_map.get(orig_ep_idx, {}) if orig_ep_idx is not None else {}

            # Read parquet table to update episode_index and global index
            table = pq.read_table(p_file)
            pydict = table.to_pydict()
            ep_len = len(pydict["timestamp"])

            # Renumber episode_index and global index
            pydict["episode_index"] = [global_ep_idx] * ep_len
            pydict["index"] = list(range(global_frame_idx, global_frame_idx + ep_len))

            new_table = pa.Table.from_pydict(pydict, schema=table.schema)
            new_p_name = f"episode_{global_ep_idx:06d}.parquet"
            new_p_path = os.path.join(final_data_dir, new_p_name)
            pq.write_table(new_table, new_p_path)

            # Move/Copy videos
            for cam_key, target_dir in [
                ("observation.images.overhead", final_overhead_dir),
                ("observation.images.wrist", final_wrist_dir),
            ]:
                src_vid = os.path.join(w_dir, "videos", cam_key, f"{ep_stem}.mp4")
                dst_vid = os.path.join(target_dir, f"episode_{global_ep_idx:06d}.mp4")
                if os.path.exists(src_vid):
                    shutil.move(src_vid, dst_vid)

            # Track metadata with preserved stratification properties
            meta_dict = {
                "episode_index": global_ep_idx,
                "tasks": orig_meta.get("tasks", ["Pick up the red Lego brick and place it into the bin."]),
                "length": ep_len,
            }
            if "cell_idx" in orig_meta:
                meta_dict["cell_idx"] = orig_meta["cell_idx"]
            if "cell_label" in orig_meta:
                meta_dict["cell_label"] = orig_meta["cell_label"]
            if "yaw_bin" in orig_meta:
                meta_dict["yaw_bin"] = orig_meta["yaw_bin"]
            if "yaw_deg" in orig_meta:
                meta_dict["yaw_deg"] = orig_meta["yaw_deg"]
            if "yaw_label" in orig_meta:
                meta_dict["yaw_label"] = orig_meta["yaw_label"]
            if "rot_bin" in orig_meta:
                meta_dict["rot_bin"] = orig_meta["rot_bin"]
            if "rot_deg" in orig_meta:
                meta_dict["rot_deg"] = orig_meta["rot_deg"]
            if "rot_label" in orig_meta:
                meta_dict["rot_label"] = orig_meta["rot_label"]
            if "yrot_bin" in orig_meta:
                meta_dict["yrot_bin"] = orig_meta["yrot_bin"]
            if "yrot_label" in orig_meta:
                meta_dict["yrot_label"] = orig_meta["yrot_label"]
            if "bin_cell_idx" in orig_meta:
                meta_dict["bin_cell_idx"] = orig_meta["bin_cell_idx"]
            if "bin_cell_label" in orig_meta:
                meta_dict["bin_cell_label"] = orig_meta["bin_cell_label"]
            if "bin_yaw_deg" in orig_meta:
                meta_dict["bin_yaw_deg"] = orig_meta["bin_yaw_deg"]
            merged_episodes_meta.append(meta_dict)

            global_frame_idx += ep_len
            global_ep_idx += 1

    # Write merged metadata
    with open(os.path.join(final_meta_dir, "episodes.jsonl"), "w") as f:
        for meta in merged_episodes_meta:
            f.write(json.dumps(meta) + "\n")

    info = {
        "codebase_version": "v2.0",
        "robot_type": "so101",
        "total_episodes": global_ep_idx,
        "total_frames": global_frame_idx,
        "total_tasks": 1,
        "fps": fps,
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
                "shape": [720, 1280, 3],
                "names": ["height", "width", "channels"],
            },
            "observation.images.wrist": {
                "dtype": "video",
                "shape": [720, 1280, 3],
                "names": ["height", "width", "channels"],
            },
        },
    }
    with open(os.path.join(final_meta_dir, "info.json"), "w") as f:
        json.dump(info, f, indent=2)

    # Clean up worker directories if requested
    if not keep_worker_dirs:
        for w_dir in worker_dirs:
            shutil.rmtree(w_dir, ignore_errors=True)

    print(f"\n=======================================================")
    print(f"  [SUCCESS] Dataset Consolidation Finished!")
    print(f"  Total Episodes Consolidated: {global_ep_idx}")
    print(f"  Total Frames Indexed:        {global_frame_idx}")
    print(f"  Unified Dataset Directory:   {output_base}")

    # Print stratification summary if metadata contains cell_idx
    strat_counts = {}
    for meta in merged_episodes_meta:
        if "cell_idx" in meta:
            c = meta["cell_idx"]
            strat_counts[c] = strat_counts.get(c, 0) + 1

    if strat_counts:
        print("\n  Consolidated Stratified Cell Distribution:")
        for c in sorted(strat_counts.keys()):
            lbl = next((m.get("cell_label", "") for m in merged_episodes_meta if m.get("cell_idx") == c), "")
            lbl_str = f" ({lbl})" if lbl else ""
            print(f"    - Cell {c:02d}{lbl_str}: {strat_counts[c]} episodes")

    bin_strat_counts = {}
    for meta in merged_episodes_meta:
        if "bin_cell_idx" in meta:
            bc = meta["bin_cell_idx"]
            bin_strat_counts[bc] = bin_strat_counts.get(bc, 0) + 1

    if bin_strat_counts:
        print("\n  Consolidated Stratified Bin Cell Distribution:")
        for bc in sorted(bin_strat_counts.keys()):
            lbl = next((m.get("bin_cell_label", "") for m in merged_episodes_meta if m.get("bin_cell_idx") == bc), "")
            lbl_str = f" ({lbl})" if lbl else ""
            print(f"    - BinCell {bc:02d}{lbl_str}: {bin_strat_counts[bc]} episodes")
    print(f"=======================================================\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Consolidate parallel worker datasets or merge multiple datasets into LeRobot format")
    parser.add_argument("--output-base", "--output-dir", dest="output_dir", type=str, default=None,
                        help="Unified dataset output directory")
    parser.add_argument("--mix-name", type=str, default=None,
                        help="Shorthand mix name when merging datasets (writes to dataset/mixes/<mix_name>)")
    parser.add_argument("--merge-datasets", nargs="+", default=None,
                        help="Merge multiple existing datasets into one (e.g. datasetA:50 datasetB:40 or datasetA datasetB)")
    parser.add_argument("--keep-workers", action="store_true", help="Keep temporary worker directories during worker consolidation")
    args = parser.parse_args()

    if args.merge_datasets:
        out_dir = args.output_dir
        if out_dir is None:
            out_dir = os.path.join("dataset", "mixes", args.mix_name) if args.mix_name else "./lerobot_dataset"
        merge_datasets(args.merge_datasets, output_dir=out_dir)
    else:
        consolidate(args.output_dir or "./lerobot_dataset", keep_worker_dirs=args.keep_workers)
