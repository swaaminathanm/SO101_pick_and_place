#!/usr/bin/env python3
"""
Real-time SO-101 Leader-Follower Teleoperation + Digital Twin OpenCV Overlays
+ Spacebar LeRobot v2.0 Parquet/MP4 Episode Recorder.

Run with the LeRobot conda environment:
  /home/swami/miniforge3/envs/lerobot/bin/python src/scripts/digital_twin/teleop_record.py \
    --leader-port /dev/ttyACM0 \
    --follower-port /dev/ttyACM1 \
    --device /dev/video0 \
    --wrist-device /dev/video2 \
    --stratify-pos --grid-cells-x 3 --grid-cells-y 3

Controls in the OpenCV window:
  SPACE : Start / Stop & Save episode (Parquet + clean MP4s)
  h     : Move both leader & follower to home pose (when idle)
  d     : Discard current in-progress recording
  q/ESC : Release follower torque and quit
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import imageio.v2 as imageio
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from lerobot.robots.so_follower import SO101Follower, SO101FollowerConfig
from lerobot.teleoperators.so_leader import SO101Leader, SO101LeaderConfig

CURRENT_DIR = Path(__file__).resolve().parent
SRC_DIR = CURRENT_DIR.parents[1]
PROJECT_ROOT = SRC_DIR.parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from cameras import (
    DEFAULT_CAMERA_FPS,
    DEFAULT_CAMERA_RESOLUTION,
    DEFAULT_OVERHEAD_CALIB_PATH,
    DEFAULT_WRIST_CALIB_PATH,
    OverheadImagePreprocessor,
    WristImagePreprocessor,
)
from constants import (
    LEGO_WORKSPACE_POS_MAX,
    LEGO_WORKSPACE_POS_MIN,
    OVERHEAD_CROP_BOX,
    REAL_BIN_ZONE_PX_FULL,
    ROBOT_HOME_Q_RAD,
    WORKSPACE_HEIGHT,
)
from scripts.other.apply_lerobot_joint_limits import (
    DEFAULT_CALIB_JSON,
    load_lerobot_joint_limits_deg,
)
from scripts.utils import (
    ALL_MOTORS,
    _project_world_rect,
    action_rad_to_cmd_deg,
    clamp_joints,
    compute_brick_box_poly,
    draw_bin_overlay,
    move_smoothly_to_pose,
    obs_deg_to_rad,
    open_camera,
)

DEFAULT_LEADER_CALIB_JSON = Path(
    "/home/swami/.cache/huggingface/lerobot/calibration/teleoperators/so_leader/my_so101_leader.json"
)
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "dataset" / "raw" / "real_teleop"
DEFAULT_TASK_DESC = "Pick up the red Lego brick and place it into the bin."

PARQUET_SCHEMA = pa.schema(
    [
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
    ]
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="SO-101 Leader-Follower Teleop with Digital Twin Overlays & Spacebar Parquet Recording."
    )
    parser.add_argument("--leader-port", default="/dev/ttyACM0", help="Leader arm serial port.")
    parser.add_argument("--follower-port", default="/dev/ttyACM1", help="Follower arm serial port.")
    parser.add_argument("--device", default="/dev/video0", help="Overhead camera device.")
    parser.add_argument("--wrist-device", default="/dev/video2", help="Wrist camera device.")
    parser.add_argument("--leader-calib-json", type=Path, default=DEFAULT_LEADER_CALIB_JSON)
    parser.add_argument("--follower-calib-json", type=Path, default=DEFAULT_CALIB_JSON)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR, help="LeRobot dataset root dir.")
    parser.add_argument("--task", default=DEFAULT_TASK_DESC, help="Task description stored in episodes.jsonl.")
    parser.add_argument("--fps", type=int, default=DEFAULT_CAMERA_FPS, help="Control & recording FPS (default: 30).")

    # Workspace stratification overlay options
    parser.add_argument("--stratify-pos", action="store_true", default=False, help="Show brick workspace grid cells.")
    parser.add_argument("--grid-cells-x", type=int, default=3, help="Grid cells along X axis (default: 3).")
    parser.add_argument("--grid-cells-y", type=int, default=3, help="Grid cells along Y axis (default: 3).")
    parser.add_argument(
        "--target-cells",
        "--cells",
        type=int,
        nargs="+",
        default=None,
        help="Specific cell indices to cycle/highlight (e.g. --target-cells 0 4 8).",
    )
    return parser.parse_args()


def build_stratify_cells(
    grid_cells_x: int,
    grid_cells_y: int,
    calib_path: Path = DEFAULT_OVERHEAD_CALIB_PATH,
    crop_box: Tuple[int, int, int, int] = OVERHEAD_CROP_BOX,
) -> List[Tuple[int, np.ndarray]]:
    """Projects each 3D brick-workspace grid cell into cropped overhead pixel polygons."""
    x_min, y_min, _ = [float(v) for v in LEGO_WORKSPACE_POS_MIN]
    x_max, y_max, _ = [float(v) for v in LEGO_WORKSPACE_POS_MAX]
    dx = (x_max - x_min) / float(grid_cells_x)
    dy = (y_max - y_min) / float(grid_cells_y)

    cells: List[Tuple[int, np.ndarray]] = []
    for row in range(grid_cells_y):
        for col in range(grid_cells_x):
            cell_idx = row * grid_cells_x + col
            cx0 = x_min + col * dx
            cx1 = cx0 + dx
            cy0 = y_min + row * dy
            cy1 = cy0 + dy
            poly = _project_world_rect(cx0, cy0, cx1, cy1, float(WORKSPACE_HEIGHT), calib_path, crop_box)
            cells.append((cell_idx, poly))
    return cells


def draw_stratify_grid_overlay(
    img: np.ndarray,
    cells: List[Tuple[int, np.ndarray]],
    active_cell: Optional[int],
    target_cells: Optional[List[int]],
    crop_box: Tuple[int, int, int, int] = OVERHEAD_CROP_BOX,
) -> np.ndarray:
    """Draws perspective-projected stratification cells and highlights the active target cell."""
    out = img.copy()
    sx = out.shape[1] / float(crop_box[2] - crop_box[0])
    sy = out.shape[0] / float(crop_box[3] - crop_box[1])
    target_set = set(target_cells) if target_cells is not None else None

    for cell_idx, poly in cells:
        pts = np.round(poly * np.array([sx, sy])).astype(int)
        is_active = active_cell is not None and cell_idx == active_cell
        is_target = target_set is None or cell_idx in target_set

        if is_active:
            overlay = out.copy()
            cv2.fillPoly(overlay, [pts], (0, 255, 255))
            cv2.addWeighted(overlay, 0.22, out, 0.78, 0.0, out)
            color = (0, 255, 255)
            thickness = 2
        elif is_target:
            color = (255, 200, 0)
            thickness = 1
        else:
            color = (120, 120, 120)
            thickness = 1

        cv2.polylines(out, [pts], True, color, thickness, cv2.LINE_AA)
        cx, cy = int(pts[:, 0].mean()), int(pts[:, 1].mean())
        cv2.putText(
            out,
            str(cell_idx),
            (cx - 8, cy + 6),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55 if is_active else 0.45,
            color,
            2 if is_active else 1,
            cv2.LINE_AA,
        )
    return out


def write_video(frames_rgb: List[np.ndarray], output_mp4_path: Path, fps: int) -> None:
    """Encodes a list of RGB frames into H.264 MP4 matching generate_lerobot_dataset.py."""
    output_mp4_path.parent.mkdir(parents=True, exist_ok=True)
    if not frames_rgb:
        return
    writer = imageio.get_writer(
        str(output_mp4_path),
        fps=fps,
        codec="libx264",
        pixelformat="yuv420p",
        ffmpeg_params=["-g", "15"],
    )
    try:
        for frame in frames_rgb:
            writer.append_data(frame.astype(np.uint8))
    finally:
        writer.close()


def load_existing_dataset_state(meta_dir: Path) -> Tuple[List[dict], int, int]:
    """Loads existing episodes.jsonl so new recordings append cleanly."""
    ep_path = meta_dir / "episodes.jsonl"
    if not ep_path.exists():
        return [], 0, 0
    episodes_meta: List[dict] = []
    total_frames = 0
    with open(ep_path, "r") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            episodes_meta.append(rec)
            total_frames += int(rec.get("length", 0))
    next_ep_idx = max((int(r["episode_index"]) for r in episodes_meta), default=-1) + 1
    return episodes_meta, next_ep_idx, total_frames


def write_dataset_meta(
    meta_dir: Path,
    episodes_meta: List[dict],
    total_frames: int,
    fps: int,
    overhead_shape: Tuple[int, int],
    wrist_shape: Optional[Tuple[int, int]],
) -> None:
    """Writes meta/episodes.jsonl and meta/info.json in LeRobot v2.0 format."""
    meta_dir.mkdir(parents=True, exist_ok=True)
    with open(meta_dir / "episodes.jsonl", "w") as f:
        for rec in episodes_meta:
            f.write(json.dumps(rec) + "\n")

    oh_h, oh_w = overhead_shape
    joint_names = list(ALL_MOTORS)
    features = {
        "observation.state": {"dtype": "float32", "shape": [6], "names": joint_names},
        "observation.velocity": {"dtype": "float32", "shape": [6], "names": joint_names},
        "action": {"dtype": "float32", "shape": [6], "names": joint_names},
        "observation.images.overhead": {
            "dtype": "video",
            "shape": [oh_h, oh_w, 3],
            "names": ["height", "width", "channels"],
        },
    }
    if wrist_shape is not None:
        wr_h, wr_w = wrist_shape
        features["observation.images.wrist"] = {
            "dtype": "video",
            "shape": [wr_h, wr_w, 3],
            "names": ["height", "width", "channels"],
        }

    info = {
        "codebase_version": "v2.0",
        "robot_type": "so101",
        "total_episodes": len(episodes_meta),
        "total_frames": total_frames,
        "total_tasks": 1,
        "fps": fps,
        "features": features,
    }
    with open(meta_dir / "info.json", "w") as f:
        json.dump(info, f, indent=2)


def save_episode(
    output_dir: Path,
    ep_idx: int,
    global_frame_index: int,
    fps: int,
    task: str,
    states: List[np.ndarray],
    vels: List[np.ndarray],
    actions: List[np.ndarray],
    overhead_rgb: List[np.ndarray],
    wrist_rgb: List[np.ndarray],
    active_cell: Optional[int],
    episodes_meta: List[dict],
) -> int:
    """Flushes one recorded episode to Parquet + MP4 and updates metadata."""
    ep_len = len(states)
    data_dir = output_dir / "data" / "chunk-000"
    data_dir.mkdir(parents=True, exist_ok=True)

    timestamps = (np.arange(ep_len, dtype=np.float32) / float(fps)).tolist()
    frame_indices = list(range(ep_len))
    episode_indices = [ep_idx] * ep_len
    global_indices = list(range(global_frame_index, global_frame_index + ep_len))
    rewards = [0.0] * max(0, ep_len - 1) + ([1.0] if ep_len > 0 else [])
    dones = [False] * max(0, ep_len - 1) + ([True] if ep_len > 0 else [])
    successes = [True] * ep_len

    table_dict = {
        "timestamp": timestamps,
        "frame_index": frame_indices,
        "episode_index": episode_indices,
        "index": global_indices,
        "observation.state": [s.tolist() for s in states],
        "observation.velocity": [v.tolist() for v in vels],
        "action": [a.tolist() for a in actions],
        "next.reward": rewards,
        "next.done": dones,
        "next.success": successes,
    }
    parquet_path = data_dir / f"episode_{ep_idx:06d}.parquet"
    pq.write_table(pa.Table.from_pydict(table_dict, schema=PARQUET_SCHEMA), str(parquet_path))

    oh_path = output_dir / "videos" / "observation.images.overhead" / f"episode_{ep_idx:06d}.mp4"
    write_video(overhead_rgb, oh_path, fps=fps)
    wrist_shape: Optional[Tuple[int, int]] = None
    if wrist_rgb:
        wr_path = output_dir / "videos" / "observation.images.wrist" / f"episode_{ep_idx:06d}.mp4"
        write_video(wrist_rgb, wr_path, fps=fps)
        wrist_shape = wrist_rgb[0].shape[:2]

    meta_record: Dict[str, object] = {
        "episode_index": ep_idx,
        "tasks": [task],
        "length": ep_len,
    }
    if active_cell is not None:
        meta_record["cell_idx"] = int(active_cell)
    episodes_meta.append(meta_record)

    new_total_frames = global_frame_index + ep_len
    write_dataset_meta(
        output_dir / "meta",
        episodes_meta,
        new_total_frames,
        fps,
        overhead_rgb[0].shape[:2],
        wrist_shape,
    )
    print(f"[Recorder] Saved episode_{ep_idx:06d} ({ep_len} frames) -> {parquet_path}")
    return new_total_frames


def connect_with_retries(dev, name: str) -> None:
    """Connects a LeRobot robot/teleoperator with brief retries on serial timeout."""
    for attempt in range(1, 4):
        try:
            dev.connect(calibrate=False)
            return
        except ConnectionError as exc:
            if attempt == 3:
                raise
            print(f"[{name}] Connect attempt {attempt} timed out ({exc}); retrying...", file=sys.stderr)
            try:
                dev.bus.disconnect()
            except Exception:
                pass
            time.sleep(0.3)


class _BusGoalAdapter:
    """Minimal send_action adapter so move_smoothly_to_pose can drive SO101Leader.bus."""

    def __init__(self, bus) -> None:
        self._bus = bus

    def send_action(self, action: Dict[str, float]) -> None:
        self._bus.sync_write("Goal_Position", {m: float(action[f"{m}.pos"]) for m in ALL_MOTORS})


def move_arms_to_home(
    leader: SO101Leader,
    follower: SO101Follower,
    leader_limits_deg: Dict[str, Tuple[float, float]],
    limits_deg: Dict[str, Tuple[float, float]],
    leader_home_cmd: Dict[str, float],
    follower_home_cmd: Dict[str, float],
    fps: int,
) -> None:
    """Move both leader and follower smoothly to ROBOT_HOME_Q_RAD, then release leader torque."""
    leader.bus.enable_torque()
    leader_start_cmd = clamp_joints({m: float(leader.get_action()[f"{m}.pos"]) for m in ALL_MOTORS}, leader_limits_deg)
    move_smoothly_to_pose(_BusGoalAdapter(leader.bus), leader_start_cmd, leader_home_cmd, duration_s=1.5, fps=fps)
    leader.bus.disable_torque()

    follower.bus.enable_torque()
    follower_start_cmd = clamp_joints(
        {m: float(follower.get_observation()[f"{m}.pos"]) for m in ALL_MOTORS}, limits_deg
    )
    move_smoothly_to_pose(follower, follower_start_cmd, follower_home_cmd, duration_s=1.5, fps=fps)


def main() -> None:
    args = parse_args()
    leader_calib = args.leader_calib_json.expanduser()
    follower_calib = args.follower_calib_json.expanduser()
    leader_limits_deg = load_lerobot_joint_limits_deg(leader_calib)
    limits_deg = load_lerobot_joint_limits_deg(follower_calib)

    leader = SO101Leader(
        SO101LeaderConfig(
            port=args.leader_port,
            id=leader_calib.stem,
            calibration_dir=leader_calib.parent,
            use_degrees=True,
        )
    )
    follower = SO101Follower(
        SO101FollowerConfig(
            port=args.follower_port,
            id=follower_calib.stem,
            calibration_dir=follower_calib.parent,
            use_degrees=True,
        )
    )

    connect_with_retries(leader, "Leader")
    connect_with_retries(follower, "Follower")

    # Move both leader and follower smoothly to ROBOT_HOME_Q_RAD, then release leader torque
    leader_home_cmd = clamp_joints(
        action_rad_to_cmd_deg(ROBOT_HOME_Q_RAD, leader_limits_deg, apply_sim_offset=False),
        leader_limits_deg,
    )
    follower_home_cmd = clamp_joints(
        action_rad_to_cmd_deg(ROBOT_HOME_Q_RAD, limits_deg, apply_sim_offset=False),
        limits_deg,
    )
    move_arms_to_home(leader, follower, leader_limits_deg, limits_deg, leader_home_cmd, follower_home_cmd, args.fps)

    preprocessor = OverheadImagePreprocessor(calib_path=DEFAULT_OVERHEAD_CALIB_PATH, crop_box=OVERHEAD_CROP_BOX)
    wrist_preprocessor = WristImagePreprocessor(calib_path=DEFAULT_WRIST_CALIB_PATH)
    brick_poly_ref = compute_brick_box_poly(DEFAULT_OVERHEAD_CALIB_PATH, crop_box=OVERHEAD_CROP_BOX)

    strat_cells: Optional[List[Tuple[int, np.ndarray]]] = None
    cell_schedule: Optional[List[int]] = None
    if args.stratify_pos or args.target_cells is not None:
        total_cells = max(1, args.grid_cells_x) * max(1, args.grid_cells_y)
        if args.target_cells is not None:
            for c in args.target_cells:
                if c < 0 or c >= total_cells:
                    raise ValueError(f"Target cell {c} out of range 0..{total_cells - 1}.")
            cell_schedule = list(args.target_cells)
        else:
            cell_schedule = list(range(total_cells))
        strat_cells = build_stratify_cells(args.grid_cells_x, args.grid_cells_y)

    w, h = DEFAULT_CAMERA_RESOLUTION
    cap_oh = open_camera(args.device, w, h, args.fps)
    try:
        cap_wr = open_camera(args.wrist_device, w, h, args.fps)
    except Exception as exc:
        print(f"[Teleop] Warning: wrist camera {args.wrist_device} unavailable ({exc})", file=sys.stderr)
        cap_wr = None

    output_dir = args.output_dir.expanduser().resolve()
    episodes_meta, next_ep_idx, global_frame_index = load_existing_dataset_state(output_dir / "meta")
    schedule_idx = next_ep_idx

    recording = False
    ep_states: List[np.ndarray] = []
    ep_vels: List[np.ndarray] = []
    ep_actions: List[np.ndarray] = []
    ep_oh_rgb: List[np.ndarray] = []
    ep_wr_rgb: List[np.ndarray] = []
    prev_state_rad: Optional[np.ndarray] = None
    status_msg: str = ""
    status_col: Tuple[int, int, int] = (255, 255, 255)
    status_until: float = 0.0
    last_vis_raw: Optional[np.ndarray] = None

    win = "SO-101 Teleop & Record (SPACE: Rec/Save | d: Discard | q: Quit)"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    dt = 1.0 / float(max(1, args.fps))

    print(f"\n[Teleop] Ready! Output dataset: {output_dir} (next episode: {next_ep_idx:06d})")
    print("  • SPACE : Start / Stop & Save episode")
    print("  • d     : Discard current recording")
    print("  • q/ESC : Release follower torque and quit\n")

    try:
        while True:
            t_start = time.perf_counter()

            raw_action = leader.get_action()
            cmd_deg = clamp_joints({m: float(raw_action[f"{m}.pos"]) for m in ALL_MOTORS}, limits_deg)
            follower.send_action({f"{m}.pos": cmd_deg[m] for m in ALL_MOTORS})

            raw_obs = follower.get_observation()
            obs_deg = {m: float(raw_obs[f"{m}.pos"]) for m in ALL_MOTORS}

            state_rad = obs_deg_to_rad(obs_deg, limits_deg, apply_sim_offset=True)
            action_rad = obs_deg_to_rad(cmd_deg, limits_deg, apply_sim_offset=True)
            if prev_state_rad is None:
                vel_rad = np.zeros_like(state_rad)
            else:
                vel_rad = (state_rad - prev_state_rad) * float(args.fps)
            prev_state_rad = state_rad

            ret_oh, frame_oh = cap_oh.read()
            ret_wr, frame_wr = cap_wr.read() if cap_wr is not None else (False, None)

            active_cell = cell_schedule[schedule_idx % len(cell_schedule)] if cell_schedule else None

            if ret_oh and frame_oh is not None:
                clean_oh_bgr = preprocessor.crop(preprocessor.undistort(frame_oh))
                clean_wr_bgr = (
                    wrist_preprocessor.undistort(frame_wr) if (ret_wr and frame_wr is not None) else None
                )

                if recording:
                    ep_states.append(state_rad)
                    ep_vels.append(vel_rad)
                    ep_actions.append(action_rad)
                    ep_oh_rgb.append(cv2.cvtColor(clean_oh_bgr, cv2.COLOR_BGR2RGB))
                    if clean_wr_bgr is not None:
                        ep_wr_rgb.append(cv2.cvtColor(clean_wr_bgr, cv2.COLOR_BGR2RGB))

                vis_oh = draw_bin_overlay(
                    clean_oh_bgr,
                    brick_poly_ref=brick_poly_ref,
                    crop_box=OVERHEAD_CROP_BOX,
                    bin_zone_full_px=REAL_BIN_ZONE_PX_FULL,
                )
                if strat_cells is not None:
                    vis_oh = draw_stratify_grid_overlay(vis_oh, strat_cells, active_cell, args.target_cells)

                out_h = vis_oh.shape[0]
                wrist_w = max(1, round(w * out_h / h))
                if clean_wr_bgr is not None:
                    vis_wr = cv2.resize(clean_wr_bgr, (wrist_w, out_h), interpolation=cv2.INTER_AREA)
                else:
                    vis_wr = np.zeros((out_h, wrist_w, 3), dtype=np.uint8)
                    cv2.putText(
                        vis_wr,
                        "WRIST CAMERA UNAVAILABLE",
                        (40, out_h // 2),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.9,
                        (0, 140, 255),
                        2,
                        cv2.LINE_AA,
                    )

                cv2.putText(vis_oh, "OVERHEAD", (15, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)
                cv2.putText(vis_wr, "WRIST", (15, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)
                last_vis_raw = np.hstack([vis_oh, vis_wr])

                cell_tag = f" | Cell #{active_cell}" if active_cell is not None else ""
                if recording:
                    hud = f"REC ep_{next_ep_idx:06d} ({len(ep_states)} frames){cell_tag} - SPACE: save | d: discard"
                    hud_col = (0, 0, 255)
                else:
                    hud = f"IDLE (next: ep_{next_ep_idx:06d}){cell_tag} - SPACE: record | h: home"
                    hud_col = (0, 220, 0)

                vis_display = last_vis_raw.copy()
                if recording:
                    cv2.rectangle(vis_display, (0, 0), (vis_display.shape[1] - 1, vis_display.shape[0] - 1), (0, 0, 255), 6)

                banner_h = 72
                banner = np.full((banner_h, vis_display.shape[1], 3), (30, 30, 30), dtype=np.uint8)
                cv2.circle(banner, (22, 22), 8, (0, 0, 255) if recording else (0, 220, 0), -1)
                cv2.putText(banner, hud, (40, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.65, hud_col, 2, cv2.LINE_AA)

                if status_msg and time.perf_counter() < status_until:
                    cv2.putText(
                        banner,
                        status_msg,
                        (16, 58),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.65,
                        status_col,
                        2,
                        cv2.LINE_AA,
                    )

                cv2.imshow(win, np.vstack([banner, vis_display]))

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                if recording:
                    print("[Recorder] Quit pressed during active recording; discarding incomplete episode.")
                break
            elif key == ord(" "):
                if not recording:
                    ep_states.clear()
                    ep_vels.clear()
                    ep_actions.clear()
                    ep_oh_rgb.clear()
                    ep_wr_rgb.clear()
                    recording = True
                    status_msg = f"RECORDING STARTED: ep_{next_ep_idx:06d}"
                    status_col = (0, 220, 255)
                    status_until = time.perf_counter() + 2.5
                    print(f"[Recorder] Recording started: episode_{next_ep_idx:06d} (cell={active_cell})")
                else:
                    recording = False
                    if ep_states:
                        if last_vis_raw is not None:
                            saving_banner = np.full((44, last_vis_raw.shape[1], 3), (30, 30, 30), dtype=np.uint8)
                            cv2.putText(
                                saving_banner,
                                f"SAVING ep_{next_ep_idx:06d} ({len(ep_states)} frames)...",
                                (16, 29),
                                cv2.FONT_HERSHEY_SIMPLEX,
                                0.65,
                                (0, 220, 255),
                                2,
                                cv2.LINE_AA,
                            )
                            cv2.imshow(win, np.vstack([saving_banner, last_vis_raw]))
                            cv2.waitKey(1)
                        saved_frames = len(ep_states)
                        saved_ep_idx = next_ep_idx
                        global_frame_index = save_episode(
                            output_dir=output_dir,
                            ep_idx=next_ep_idx,
                            global_frame_index=global_frame_index,
                            fps=args.fps,
                            task=args.task,
                            states=ep_states,
                            vels=ep_vels,
                            actions=ep_actions,
                            overhead_rgb=ep_oh_rgb,
                            wrist_rgb=ep_wr_rgb,
                            active_cell=active_cell,
                            episodes_meta=episodes_meta,
                        )
                        next_ep_idx += 1
                        schedule_idx += 1
                        status_msg = f"SAVED ep_{saved_ep_idx:06d} ({saved_frames} frames)"
                        status_col = (0, 255, 0)
                        status_until = time.perf_counter() + 4.0
                    else:
                        status_msg = "EMPTY EPISODE SKIPPED"
                        status_col = (0, 180, 255)
                        status_until = time.perf_counter() + 2.0
                        print("[Recorder] Empty episode skipped.")
            elif key == ord("h"):
                if recording:
                    status_msg = "STOP/DISCARD RECORDING BEFORE HOMING"
                    status_col = (0, 140, 255)
                    status_until = time.perf_counter() + 2.0
                    print("[Teleop] Cannot home while recording; stop or discard the episode first.")
                else:
                    if last_vis_raw is not None:
                        homing_banner = np.full((44, last_vis_raw.shape[1], 3), (30, 30, 30), dtype=np.uint8)
                        cv2.putText(
                            homing_banner,
                            "HOMING ARMS...",
                            (16, 29),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.65,
                            (0, 220, 255),
                            2,
                            cv2.LINE_AA,
                        )
                        cv2.imshow(win, np.vstack([homing_banner, last_vis_raw]))
                        cv2.waitKey(1)
                    print("[Teleop] Moving leader and follower to home pose...")
                    move_arms_to_home(
                        leader, follower, leader_limits_deg, limits_deg, leader_home_cmd, follower_home_cmd, args.fps
                    )
                    prev_state_rad = None
                    status_msg = "ARMS AT HOME POSE"
                    status_col = (0, 255, 0)
                    status_until = time.perf_counter() + 2.5
                    print("[Teleop] Arms at home pose.")
            elif key == ord("d"):
                if recording:
                    recording = False
                    ep_states.clear()
                    ep_vels.clear()
                    ep_actions.clear()
                    ep_oh_rgb.clear()
                    ep_wr_rgb.clear()
                    status_msg = f"DISCARDED ep_{next_ep_idx:06d}"
                    status_col = (0, 140, 255)
                    status_until = time.perf_counter() + 2.5
                    print(f"[Recorder] Discarded current recording for episode_{next_ep_idx:06d}.")

            elapsed = time.perf_counter() - t_start
            if elapsed < dt:
                time.sleep(dt - elapsed)
    finally:
        cap_oh.release()
        if cap_wr is not None:
            cap_wr.release()
        cv2.destroyAllWindows()
        try:
            leader.bus.disable_torque()
        except Exception:
            pass
        try:
            follower.bus.disable_torque()
        except Exception:
            pass
        follower.disconnect()
        leader.disconnect()


if __name__ == "__main__":
    main()
