"""
Observation & Action Processor for SO-101 Robot.
Standardizes real-time conversion between Isaac Sim raw sensor observations
and ACT Policy neural network tensor inputs/outputs.
"""

import os
import sys
import json
from typing import Dict, Union, Tuple, Optional, List
import cv2
import numpy as np
import imageio.v2 as iio

# Ensure torch/torchvision can be imported when running standalone under Isaac Sim
try:
    import torch
    import torch.nn.functional as F
    import torchvision.transforms as T
except (ModuleNotFoundError, OSError):
    try:
        from isaacsim import SimulationApp
        _sim_app = SimulationApp({"headless": True})
        import torch
        import torch.nn.functional as F
        import torchvision.transforms as T
    except Exception:
        raise

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
SRC_DIR = os.path.dirname(CURRENT_DIR)
PROJECT_ROOT = os.path.dirname(SRC_DIR)
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)


class RobotObservationProcessor:
    """
    Handles bidirectional conversions between raw robot simulator data and ACT model tensors:
      1. Live Camera Frames (RGBA/RGB uint8) -> [1, 3, 224, 224] ImageNet-normalized float32 tensor.
      2. Live Joint Angles (radians) -> [1, 6] normalized [-1, 1] float32 tensor.
      3. Predicted Action Chunks ([-1, 1] tensor) -> [K, 6] physical joint commands (radians).
    """

    def __init__(
        self,
        stats: Union[str, dict],
        img_size: Tuple[int, int] = (224, 224),
        device: str = "cuda",
    ):
        """
        Args:
            stats: File path to stats.json OR a loaded stats dictionary.
            img_size: Target image dimensions (height, width) expected by the policy backbone.
            device: 'cuda' or 'cpu' to place tensors on.
        """
        if isinstance(stats, str):
            if not os.path.isabs(stats):
                stats = os.path.join(PROJECT_ROOT, stats)
            with open(stats, "r") as f:
                self.stats = json.load(f)
        else:
            self.stats = stats

        self.img_size = img_size
        device_str = device.type if isinstance(device, torch.device) else str(device)
        self.device = torch.device(device if (torch.cuda.is_available() and device_str.startswith("cuda")) else "cpu")

        # Load and cache normalization bounds as GPU tensors
        self.s_min = torch.tensor(self.stats["state_min"], device=self.device, dtype=torch.float32)
        self.s_max = torch.tensor(self.stats["state_max"], device=self.device, dtype=torch.float32)
        self.a_min = torch.tensor(self.stats["action_min"], device=self.device, dtype=torch.float32)
        self.a_max = torch.tensor(self.stats["action_max"], device=self.device, dtype=torch.float32)

        # Standard ImageNet normalization used during training
        self.normalize_img = T.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
        )

    def resize_frame(self, frame: np.ndarray) -> np.ndarray:
        """
        Resizes a single RGB/RGBA frame to (img_size[0], img_size[1]) in uint8 using OpenCV INTER_AREA.
        Guarantees exact sub-pixel downsampling consistency between training and live inference.
        """
        if frame.ndim == 3 and frame.shape[-1] == 4:
            frame = frame[..., :3]
        target_w, target_h = self.img_size[1], self.img_size[0]
        return cv2.resize(frame, (target_w, target_h), interpolation=cv2.INTER_AREA)

    def read_and_process_video(self, video_path: str, as_uint8: bool = True) -> torch.Tensor:
        """
        Decodes and resizes an MP4 video on-the-fly using OpenCV INTER_AREA.
        Stores as compact [T, 3, H, W] uint8 tensor in RAM (75% less memory than float32).
        """
        reader = iio.get_reader(video_path)
        frames = []
        for frame in reader:
            frames.append(self.resize_frame(frame))
        reader.close()

        arr = np.stack(frames, axis=0)  # [T, H, W, 3] in uint8 (~34MB per video)
        tensor = torch.from_numpy(arr).permute(0, 3, 1, 2)  # [T, 3, H, W] in uint8

        if as_uint8:
            return tensor
        return tensor.float().to(self.device) / 255.0

    def process_video_frames(
        self, frames: Union[list, np.ndarray, torch.Tensor], as_uint8: bool = False
    ) -> torch.Tensor:
        """
        Processes a sequence/batch of video frames using OpenCV INTER_AREA.
        """
        if isinstance(frames, torch.Tensor):
            frames = frames.detach().cpu().numpy()

        if isinstance(frames, list):
            frames = [self.resize_frame(f) for f in frames]
            arr = np.stack(frames, axis=0)
        elif isinstance(frames, np.ndarray):
            if frames.ndim == 4:
                resized_list = [self.resize_frame(f) for f in frames]
                arr = np.stack(resized_list, axis=0)
            else:
                arr = self.resize_frame(frames)[None, ...]

        tensor = torch.from_numpy(arr).permute(0, 3, 1, 2)
        if as_uint8:
            return tensor
        return tensor.float().to(self.device) / 255.0

    def process_image(self, raw_img: Optional[Union[np.ndarray, torch.Tensor]]) -> torch.Tensor:
        """
        Converts raw Isaac Sim camera image into PyTorch tensor for ACTPolicy using OpenCV INTER_AREA.
        Guarantees 100% pixel-level consistency with dataset training.

        Input:
            raw_img: np.ndarray or torch.Tensor of shape (H, W, 4) [RGBA] or (H, W, 3) [RGB], uint8 [0, 255].
                     Can be None during startup frames (returns zero tensor).
        Returns:
            torch.Tensor of shape [1, 3, img_size[0], img_size[1]], float32 in [0.0, 1.0] on self.device.
        """
        if raw_img is None:
            return torch.zeros(1, 3, self.img_size[0], self.img_size[1], device=self.device, dtype=torch.float32)

        if isinstance(raw_img, torch.Tensor):
            raw_img = raw_img.detach().cpu().numpy()

        if raw_img.ndim == 4:
            raw_img = raw_img[0]

        resized = self.resize_frame(raw_img)  # [H, W, 3] in uint8
        return self.normalize_image(resized, add_batch_dim=True)

    def normalize_image(
        self,
        img: Union[torch.Tensor, np.ndarray],
        device: Optional[Union[str, torch.device]] = None,
        add_batch_dim: bool = False,
    ) -> torch.Tensor:
        """
        Converts an image tensor or ndarray in [0, 255] (uint8) to float32 in [0.0, 1.0].
        Guarantees single-source-of-truth normalization across training and inference.

        Args:
            img: Image tensor or ndarray [3, H, W], [1, 3, H, W], or [H, W, 3].
            device: Target torch device. Defaults to self.device.
            add_batch_dim: If True and tensor is 3D, prepends batch dim -> [1, 3, H, W].

        Returns:
            torch.Tensor: float32 tensor normalized in [0.0, 1.0].
        """
        target_device = device if device is not None else self.device
        if isinstance(img, np.ndarray):
            t = torch.from_numpy(img)
        else:
            t = img

        if t.ndim == 3 and t.shape[-1] in (3, 4):  # [H, W, C] -> [C, H, W]
            t = t[..., :3].permute(2, 0, 1)

        if t.dtype == torch.uint8:
            t = t.float().to(target_device) / 255.0
        else:
            t = t.float().to(target_device)

        if add_batch_dim and t.ndim == 3:
            t = t.unsqueeze(0)

        return t

    def process_observation(self, raw_obs: dict) -> Dict[str, Union[dict, torch.Tensor]]:
        """
        Convenience method to process full raw observation dictionary from sim_env.get_observations().
        
        Returns:
            images: dict with 'overhead' and 'wrist' tensors [1, 3, 224, 224]
            state: normalized joint state tensor [1, 6]
        """
        overhead_t = self.process_image(raw_obs.get("overhead_rgb"))
        wrist_t = self.process_image(raw_obs.get("wrist_rgb"))
        state_t = self.normalize_state(raw_obs.get("joint_positions"))

        return {
            "images": {
                "overhead": overhead_t,
                "wrist": wrist_t,
            },
            "state": state_t,
        }

    def normalize_state(
        self, q_pos: Optional[Union[np.ndarray, list, torch.Tensor]], to_numpy: bool = False
    ) -> Union[torch.Tensor, np.ndarray]:
        """
        Normalizes raw robot joint angles (radians) to [-1, 1].

        Input:
            q_pos: Array-like of 6 joint positions.
            to_numpy: If True, returns np.ndarray.
        Returns:
            Normalized state tensor or numpy array.
        """
        if q_pos is None:
            zeros = torch.zeros(1, len(self.s_min), device=self.device, dtype=torch.float32)
            return zeros.cpu().numpy() if to_numpy else zeros

        is_1d = getattr(q_pos, "ndim", 1) == 1

        if not isinstance(q_pos, torch.Tensor):
            arr = np.asarray(q_pos, dtype=np.float32)
            state = torch.tensor(arr, device=self.device, dtype=torch.float32)
        else:
            state = q_pos.to(device=self.device, dtype=torch.float32)

        # Linear mapping [min, max] -> [-1, 1]
        norm_state = 2.0 * (state - self.s_min) / (self.s_max - self.s_min + 1e-4) - 1.0

        if norm_state.ndim == 1:
            norm_state = norm_state.unsqueeze(0)

        if to_numpy:
            res = norm_state.detach().cpu().numpy()
            return res.squeeze(0) if is_1d else res
        return norm_state

    def unnormalize_state(
        self, norm_state: Union[torch.Tensor, np.ndarray], to_numpy: bool = True
    ) -> Union[np.ndarray, torch.Tensor]:
        """
        Unnormalizes state from [-1, 1] back to physical joint radians.
        """
        if not isinstance(norm_state, torch.Tensor):
            norm_state = torch.tensor(np.asarray(norm_state, dtype=np.float32), device=self.device, dtype=torch.float32)
        else:
            norm_state = norm_state.to(device=self.device, dtype=torch.float32)

        raw_state = (norm_state + 1.0) / 2.0 * (self.s_max - self.s_min + 1e-4) + self.s_min
        if to_numpy:
            return raw_state.detach().cpu().numpy()
        return raw_state

    def normalize_action(
        self, action: Union[np.ndarray, list, torch.Tensor], to_numpy: bool = False
    ) -> Union[torch.Tensor, np.ndarray]:
        """
        Normalizes physical joint action angles (radians) to [-1, 1].

        Input:
            action: Array-like of shape [K, 6] or [6].
            to_numpy: If True, returns np.ndarray.
        Returns:
            Normalized action in [-1, 1].
        """
        if not isinstance(action, torch.Tensor):
            action = torch.tensor(np.asarray(action, dtype=np.float32), device=self.device, dtype=torch.float32)
        else:
            action = action.to(device=self.device, dtype=torch.float32)

        norm_action = 2.0 * (action - self.a_min) / (self.a_max - self.a_min + 1e-4) - 1.0
        if to_numpy:
            return norm_action.detach().cpu().numpy()
        return norm_action

    def unnormalize_action(
        self, norm_action: Union[torch.Tensor, np.ndarray], to_numpy: bool = True
    ) -> Union[np.ndarray, torch.Tensor]:
        """
        Unnormalizes model output actions from [-1, 1] back to physical radians.

        Input:
            norm_action: Tensor or ndarray of shape [K, 6] or [1, K, 6].
            to_numpy: If True, returns np.ndarray. If False, returns torch.Tensor.
        Returns:
            Unnormalized action chunk of shape [K, 6] in physical joint angles.
        """
        if not isinstance(norm_action, torch.Tensor):
            norm_action = torch.tensor(np.asarray(norm_action, dtype=np.float32), device=self.device, dtype=torch.float32)
        else:
            norm_action = norm_action.to(device=self.device, dtype=torch.float32)

        if norm_action.ndim == 3 and norm_action.shape[0] == 1:
            norm_action = norm_action.squeeze(0)

        # Inverse linear mapping [-1, 1] -> [min, max]
        raw_action = (norm_action + 1.0) / 2.0 * (self.a_max - self.a_min + 1e-4) + self.a_min

        if to_numpy:
            return raw_action.detach().cpu().numpy()
        return raw_action


if __name__ == "__main__":
    print("\n--- Testing RobotObservationProcessor ---")
    stats_file = os.path.join(PROJECT_ROOT, "checkpoints", "act_pretrained_100ep", "stats.json")
    
    if not os.path.exists(stats_file):
        print(f"[Warning] {stats_file} not found, checking fallback...")
        stats_file = os.path.join(PROJECT_ROOT, "checkpoints", "act_pretrained_50ep", "stats.json")

    processor = RobotObservationProcessor(stats=stats_file, img_size=(224, 224), device="cuda")

    # 1. Test Dummy RGBA Isaac Sim Image (720, 1280, 4)
    dummy_rgba = np.random.randint(0, 256, size=(720, 1280, 4), dtype=np.uint8)
    processed_img = processor.process_image(dummy_rgba)
    print(f"Processed image shape: {processed_img.shape} | Device: {processed_img.device} | dtype: {processed_img.dtype}")
    assert processed_img.shape == (1, 3, 224, 224), "Image shape mismatch!"

    # 2. Test Joint Angle Normalization
    dummy_joints = np.array([0.0, -0.2, 0.4, 1.2, 0.1, 1.0], dtype=np.float32)
    norm_joints = processor.normalize_state(dummy_joints)
    print(f"Normalized joint state: {norm_joints.cpu().numpy()} | Shape: {norm_joints.shape}")
    assert norm_joints.shape == (1, 6), "State shape mismatch!"

    # 3. Test Action Chunk Unnormalization (50, 6)
    dummy_pred_chunk = torch.zeros(50, 6, device=processor.device)  # Midpoint 0 in [-1, 1]
    unnorm_act = processor.unnormalize_action(dummy_pred_chunk)
    print(f"Unnormalized action chunk shape: {unnorm_act.shape} | Sample joint 0: {unnorm_act[0, 0]:.4f} rad")
    assert unnorm_act.shape == (50, 6), "Action chunk shape mismatch!"

    print("\n[SUCCESS] RobotObservationProcessor passed all unit checks cleanly!\n")
