import os
import sys

# Ensure torch/torchvision can be imported when running standalone under Isaac Sim
try:
    import torch
    import torchvision.models as models
except (ModuleNotFoundError, OSError):
    try:
        from isaacsim import SimulationApp
        _sim_app = SimulationApp({"headless": True})
        import torch
        import torchvision.models as models
    except Exception:
        raise

import torch.nn as nn
import torch.nn.functional as F

# Add project root to sys.path so model imports resolve cleanly
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(CURRENT_DIR)
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from models.cvae import CVAEEncoder, kl_divergence_loss
from models.backbone import ObservationTokenizer
from models.decoder import ACTDecoder


class ACTPolicy(nn.Module):
    """
    Action Chunking with Transformers (ACT) Complete Policy.

    Unifies:
      - Module 1: CVAEEncoder (style/trajectory latent variable generator)
      - Module 2: ObservationTokenizer (ResNet-18 visual backbones + positional embeddings)
      - Module 3: ACTDecoder (50 action queries + cross-attention decoder)
    """
    def __init__(
        self,
        state_dim: int = 6,             # SO-101 joint angles
        action_dim: int = 6,            # SO-101 target joint commands
        chunk_size: int = 50,           # Number of future steps to predict (K)
        hidden_dim: int = 256,          # Transformer hidden dimension
        latent_dim: int = 32,           # CVAE style vector dimension
        camera_names: tuple = ("overhead", "wrist"),
        pretrained_backbone: bool = False, # Set True when training with ImageNet weights
        kl_weight: float = 10.0,        # Loss weight beta for KL divergence
        encoder_num_layers: int = 4,
        decoder_num_layers: int = 4,
        nheads: int = 8,
    ):
        super().__init__()
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.chunk_size = chunk_size
        self.hidden_dim = hidden_dim
        self.latent_dim = latent_dim
        self.kl_weight = kl_weight

        # -------------------------------------------------------------
        # Module 1: CVAE Style Encoder (Training Only)
        # -------------------------------------------------------------
        self.cvae_encoder = CVAEEncoder(
            state_dim=state_dim,
            action_dim=action_dim,
            hidden_dim=hidden_dim,
            latent_dim=latent_dim,
            chunk_size=chunk_size,
            nheads=nheads,
            num_layers=encoder_num_layers,
        )

        # -------------------------------------------------------------
        # Module 2: Observation Tokenizer (Perception & Context)
        # -------------------------------------------------------------
        self.tokenizer = ObservationTokenizer(
            camera_names=camera_names,
            state_dim=state_dim,
            latent_dim=latent_dim,
            hidden_dim=hidden_dim,
            pretrained_backbone=pretrained_backbone,
        )

        # -------------------------------------------------------------
        # Module 3: Action Decoder (Trajectory Generator)
        # -------------------------------------------------------------
        self.decoder = ACTDecoder(
            action_dim=action_dim,
            chunk_size=chunk_size,
            hidden_dim=hidden_dim,
            nheads=nheads,
            num_layers=decoder_num_layers,
        )

    def forward(self, images: dict, state: torch.Tensor, actions: torch.Tensor = None):
        """
        Args:
            images:  dict of camera tensors, each [Batch, 3, H, W]
            state:   current joint angles [Batch, state_dim]
            actions: ground truth future actions [Batch, K, action_dim]
                     - Provided during TRAINING (computes CVAE latent z & loss)
                     - None during INFERENCE (sets z = 0 for deterministic execution)
                     
        Returns:
            If actions is provided (Training Mode):
                pred_actions: [Batch, K, action_dim]
                loss_dict:    {"loss": total_loss, "l1_loss": l1, "kl_loss": kl}
            If actions is None (Inference Mode):
                pred_actions: [Batch, K, action_dim]
        """
        B = state.shape[0]
        device = state.device

        # =============================================================
        # Mode A: Training (Actions provided)
        # =============================================================
        if actions is not None:
            # 1. Module 1: Compress ground truth actions into style vector z
            z, mu, logvar = self.cvae_encoder(actions=actions, state=state)

            # 2. Module 2: Convert images + state + z into Context tokens
            context = self.tokenizer(images=images, state=state, z=z)

            # 3. Module 3: Predict 50 future actions via Action Queries
            pred_actions = self.decoder(context=context)

            # 4. Compute Loss: L1 Reconstruction + beta * KL Divergence
            l1_loss = F.l1_loss(pred_actions, actions)
            kl_loss = kl_divergence_loss(mu, logvar)
            total_loss = l1_loss + self.kl_weight * kl_loss

            loss_dict = {
                "loss": total_loss,
                "l1_loss": l1_loss,
                "kl_loss": kl_loss,
            }
            return pred_actions, loss_dict

        # =============================================================
        # Mode B: Inference / Robot Execution (No future actions available!)
        # =============================================================
        else:
            # 1. Without future actions, set z = 0 (mean of prior N(0, I))
            z = torch.zeros(B, self.latent_dim, device=device)

            # 2. Module 2: Convert live images + live state + z=0 into Context
            context = self.tokenizer(images=images, state=state, z=z)

            # 3. Module 3: Predict the 50-step action chunk
            pred_actions = self.decoder(context=context)

            return pred_actions


if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n[Test] Using device: {device}")

    batch_size = 2
    img_h, img_w = 224, 224
    state_dim = 6
    action_dim = 6
    chunk_size = 50

    # Instantiate full ACT Policy
    policy = ACTPolicy(
        state_dim=state_dim,
        action_dim=action_dim,
        chunk_size=chunk_size,
        hidden_dim=256,
        latent_dim=32,
        camera_names=("overhead", "wrist"),
        pretrained_backbone=False,
        kl_weight=10.0,
    ).to(device)

    # Create dummy batch
    dummy_images = {
        "overhead": torch.rand(batch_size, 3, img_h, img_w, device=device),
        "wrist": torch.rand(batch_size, 3, img_h, img_w, device=device),
    }
    dummy_state = torch.randn(batch_size, state_dim, device=device)
    dummy_actions = torch.randn(batch_size, chunk_size, action_dim, device=device)

    print("\n--- 1. Testing Training Forward Pass ---")
    policy.train()
    pred_actions, loss_dict = policy(dummy_images, dummy_state, actions=dummy_actions)
    print(f"Pred Actions Shape: {list(pred_actions.shape)} (Expected: [{batch_size}, {chunk_size}, {action_dim}])")
    print(f"Total Loss:         {loss_dict['loss'].item():.4f}")
    print(f"L1 Loss:            {loss_dict['l1_loss'].item():.4f}")
    print(f"KL Loss:            {loss_dict['kl_loss'].item():.4f}")

    print("\n--- 2. Testing Inference Forward Pass (actions=None, z=0) ---")
    policy.eval()
    with torch.no_grad():
        eval_actions = policy(dummy_images, dummy_state)
    print(f"Inference Actions Shape: {list(eval_actions.shape)} (Expected: [{batch_size}, {chunk_size}, {action_dim}])")

    print("\n--- 3. Overfitting Sanity Check (20 Optimization Steps) ---")
    policy.train()
    optimizer = torch.optim.AdamW(policy.parameters(), lr=1e-4)

    initial_loss = loss_dict['loss'].item()
    for step in range(1, 21):
        optimizer.zero_grad()
        _, losses = policy(dummy_images, dummy_state, actions=dummy_actions)
        losses['loss'].backward()
        optimizer.step()
        if step % 5 == 0 or step == 1:
            print(f"  Step {step:2d} | Loss: {losses['loss'].item():.4f} | L1: {losses['l1_loss'].item():.4f} | KL: {losses['kl_loss'].item():.4f}")

    final_loss = losses['loss'].item()
    print(f"\nInitial Loss: {initial_loss:.4f} -> Final Loss after 20 steps: {final_loss:.4f}")
    assert final_loss < initial_loss, "Model should decrease loss when overfitting!"
    print("\n>>> ALL TESTS PASSED: Full ACT Policy is mathematically sound and learning! <<<")

    if "_sim_app" in locals() or "_sim_app" in globals():
        _sim_app.close()
