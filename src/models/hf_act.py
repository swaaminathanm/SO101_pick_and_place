"""
Adapter wrapping Hugging Face LeRobot's official ACTPolicy (`lerobot.policies.act`)
to match the SO-101 training (`train.py`) and evaluation (`eval_random.py`) interface.
"""

from __future__ import annotations

import argparse
import json
import os
import struct
import sys
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn

CURRENT_DIR = Path(__file__).resolve().parent
SRC_DIR = CURRENT_DIR.parent
PROJECT_ROOT = SRC_DIR.parent
LEROBOT_SRC = PROJECT_ROOT.parent / "lerobot" / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))
if LEROBOT_SRC.is_dir() and str(LEROBOT_SRC) not in sys.path:
    sys.path.insert(0, str(LEROBOT_SRC))


class HFACTPolicy(nn.Module):
    """
    Wraps `lerobot.policies.act.ACTPolicy` with the same `forward(images, state, actions)`
    and `predict(images, state)` API used by `scripts/training/train.py`.
    """

    def __init__(
        self,
        state_dim: int = 6,
        action_dim: int = 6,
        chunk_size: int = 100,
        hidden_dim: int = 512,
        dim_feedforward: int = 3200,
        n_heads: int = 8,
        n_encoder_layers: int = 4,
        n_decoder_layers: int = 1,
        n_vae_encoder_layers: int = 4,
        latent_dim: int = 32,
        camera_names: Tuple[str, ...] = ("overhead", "wrist"),
        pretrained_backbone: bool = True,
        kl_weight: float = 10.0,
        img_size: Tuple[int, int] = (224, 224),
    ):
        super().__init__()
        from lerobot.configs.types import FeatureType, PolicyFeature
        from lerobot.policies.act import ACTConfig, ACTPolicy as _HFACTPolicy

        self.camera_names = tuple(camera_names)
        self.chunk_size = int(chunk_size)

        input_features: Dict[str, PolicyFeature] = {
            "observation.state": PolicyFeature(type=FeatureType.STATE, shape=(state_dim,)),
        }
        for cam in self.camera_names:
            input_features[f"observation.images.{cam}"] = PolicyFeature(
                type=FeatureType.VISUAL,
                shape=(3, img_size[0], img_size[1]),
            )
        output_features: Dict[str, PolicyFeature] = {
            "action": PolicyFeature(type=FeatureType.ACTION, shape=(action_dim,)),
        }

        cfg = ACTConfig(
            n_obs_steps=1,
            chunk_size=self.chunk_size,
            n_action_steps=self.chunk_size,
            input_features=input_features,
            output_features=output_features,
            vision_backbone="resnet18",
            pretrained_backbone_weights="ResNet18_Weights.IMAGENET1K_V1" if pretrained_backbone else None,
            dim_model=hidden_dim,
            n_heads=n_heads,
            dim_feedforward=dim_feedforward,
            n_encoder_layers=n_encoder_layers,
            n_decoder_layers=n_decoder_layers,
            use_vae=True,
            latent_dim=latent_dim,
            n_vae_encoder_layers=n_vae_encoder_layers,
            kl_weight=kl_weight,
        )
        self.hf_policy = _HFACTPolicy(cfg)

        # Standard ImageNet normalization (expected by ResNet-18 backbone)
        self.register_buffer("img_mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("img_std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def _build_batch(
        self,
        images: Dict[str, torch.Tensor],
        state: torch.Tensor,
        actions: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        batch: Dict[str, torch.Tensor] = {
            "observation.state": state,
        }
        for cam in self.camera_names:
            img = images[cam]
            batch[f"observation.images.{cam}"] = (img - self.img_mean) / self.img_std

        if actions is not None:
            batch["action"] = actions
            batch["action_is_pad"] = torch.zeros(
                actions.shape[0],
                actions.shape[1],
                dtype=torch.bool,
                device=actions.device,
            )
        return batch

    def forward(
        self,
        images: Dict[str, torch.Tensor],
        state: torch.Tensor,
        actions: Optional[torch.Tensor] = None,
    ) -> Tuple[Optional[torch.Tensor], Dict[str, torch.Tensor]]:
        batch = self._build_batch(images, state, actions)
        if actions is None:
            pred = self.hf_policy.predict_action_chunk(batch)
            return pred, {}

        loss, loss_dict = self.hf_policy.forward(batch)
        return None, {
            "loss": loss,
            "l1_loss": torch.tensor(loss_dict["l1_loss"], device=loss.device, dtype=loss.dtype),
            "kl_loss": torch.tensor(loss_dict.get("kld_loss", 0.0), device=loss.device, dtype=loss.dtype),
        }

    @torch.no_grad()
    def predict(self, images: Dict[str, torch.Tensor], state: torch.Tensor) -> torch.Tensor:
        self.eval()
        batch = self._build_batch(images, state, actions=None)
        return self.hf_policy.predict_action_chunk(batch)


def _read_exact(stream, n: int) -> bytes:
    buf = bytearray()
    while len(buf) < n:
        chunk = stream.read(n - len(buf))
        if not chunk:
            raise EOFError("Inference pipe closed")
        buf.extend(chunk)
    return bytes(buf)


def serve_inference(checkpoint_path: str, device_str: str = "cuda") -> None:
    """
    Lightweight binary-pipe inference server for evaluating HFACTPolicy from
    environments (like Isaac Sim) that do not have `lerobot`/`draccus` installed.
    Protocol per request:
      in:  state float32 (6,), overhead float32 (1,3,224,224), wrist float32 (1,3,224,224)
      out: chunk_size int32, action_dim int32, actions float32 (chunk_size, action_dim)
    """
    device = torch.device(device_str if (torch.cuda.is_available() and device_str.startswith("cuda")) else "cpu")
    ckpt = torch.load(checkpoint_path, map_location=device)
    cfg = ckpt.get("config", {})

    policy = HFACTPolicy(
        state_dim=cfg.get("state_dim", 6),
        action_dim=cfg.get("action_dim", 6),
        chunk_size=cfg.get("chunk_size", 100),
        hidden_dim=cfg.get("hidden_dim", 512),
        camera_names=tuple(cfg.get("camera_names", ("overhead", "wrist"))),
        pretrained_backbone=False,
        kl_weight=cfg.get("kl_weight", 10.0),
    ).to(device)
    policy.load_state_dict(ckpt["model_state_dict"])
    policy.eval()

    stdin = sys.stdin.buffer
    stdout = sys.stdout.buffer
    # Signal ready
    stdout.write(struct.pack("<II", policy.chunk_size, cfg.get("action_dim", 6)))
    stdout.flush()

    state_bytes = 6 * 4
    img_bytes = 3 * 224 * 224 * 4

    while True:
        try:
            raw_state = _read_exact(stdin, state_bytes)
            raw_ov = _read_exact(stdin, img_bytes)
            raw_wr = _read_exact(stdin, img_bytes)
        except EOFError:
            break

        state_np = np.frombuffer(raw_state, dtype=np.float32).copy().reshape(1, 6)
        ov_np = np.frombuffer(raw_ov, dtype=np.float32).copy().reshape(1, 3, 224, 224)
        wr_np = np.frombuffer(raw_wr, dtype=np.float32).copy().reshape(1, 3, 224, 224)

        with torch.no_grad():
            pred = policy.predict(
                images={
                    "overhead": torch.from_numpy(ov_np).to(device),
                    "wrist": torch.from_numpy(wr_np).to(device),
                },
                state=torch.from_numpy(state_np).to(device),
            )
            arr = pred.squeeze(0).detach().cpu().numpy().astype(np.float32)

        stdout.write(arr.tobytes())
        stdout.flush()


class HFACTPipeClient:
    """Client used inside Isaac Sim (`eval_random.py`) to query `serve_inference`."""

    def __init__(self, checkpoint_path: str, python_bin: str = "/home/swami/miniforge3/envs/lerobot/bin/python"):
        import subprocess

        sub_env = os.environ.copy()
        for var in ("PYTHONPATH", "PYTHONHOME", "LD_LIBRARY_PATH"):
            val = sub_env.get(var, "")
            if val:
                cleaned = os.pathsep.join(p for p in val.split(os.pathsep) if "isaacsim" not in p)
                if cleaned:
                    sub_env[var] = cleaned
                else:
                    sub_env.pop(var, None)

        self.proc = subprocess.Popen(
            [python_bin, str(Path(__file__).resolve()), "--serve", "--checkpoint", checkpoint_path],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            bufsize=0,
            env=sub_env,
        )
        hdr = _read_exact(self.proc.stdout, 8)
        self.chunk_size, self.action_dim = struct.unpack("<II", hdr)

    def __call__(
        self,
        images: Dict[str, torch.Tensor],
        state: torch.Tensor,
        actions: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        del actions
        return self.predict(images, state)

    def predict(self, images: Dict[str, torch.Tensor], state: torch.Tensor) -> torch.Tensor:
        s_np = state.detach().cpu().numpy().astype(np.float32).reshape(6)
        ov_np = images["overhead"].detach().cpu().numpy().astype(np.float32).reshape(1, 3, 224, 224)
        wr_np = images["wrist"].detach().cpu().numpy().astype(np.float32).reshape(1, 3, 224, 224)

        self.proc.stdin.write(s_np.tobytes())
        self.proc.stdin.write(ov_np.tobytes())
        self.proc.stdin.write(wr_np.tobytes())
        self.proc.stdin.flush()

        nbytes = self.chunk_size * self.action_dim * 4
        raw = _read_exact(self.proc.stdout, nbytes)
        arr = np.frombuffer(raw, dtype=np.float32).copy().reshape(1, self.chunk_size, self.action_dim)
        return torch.from_numpy(arr)

    def close(self) -> None:
        if self.proc.poll() is None:
            self.proc.stdin.close()
            self.proc.terminate()
            self.proc.wait(timeout=5)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--serve", action="store_true")
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--device", type=str, default="cuda")
    args = parser.parse_args()
    if args.serve:
        serve_inference(args.checkpoint, args.device)
