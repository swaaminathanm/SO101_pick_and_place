import math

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


class PositionEmbeddingSine2D(nn.Module):
    """
    2D Sinusoidal Positional Embedding (DETR / ACT style).

    Unlike 1D learned embeddings (used in Module 1 for a fixed chunk size K),
    2D sinusoidal embeddings are computed mathematically from (H, W).
    This means it works automatically for ANY camera resolution!
    """
    def __init__(self, hidden_dim: int = 256, temperature: int = 10000):
        super().__init__()
        if hidden_dim % 4 != 0:
            raise ValueError(f"hidden_dim ({hidden_dim}) must be divisible by 4 for 2D sin/cos.")
        self.num_pos_feats = hidden_dim // 2  # Half for Y-axis, half for X-axis
        self.temperature = temperature
        self.scale = 2 * math.pi

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Feature map [Batch, hidden_dim, h, w]
        Returns:
            pos: 2D positional embedding [1, hidden_dim, h, w]
        """
        _, _, h, w = x.shape
        device = x.device

        # Create 1-indexed coordinate grids for Y and X
        y_embed = torch.arange(1, h + 1, dtype=torch.float32, device=device).unsqueeze(1).repeat(1, w)
        x_embed = torch.arange(1, w + 1, dtype=torch.float32, device=device).unsqueeze(0).repeat(h, 1)

        # Normalize coordinates to [0, 2*pi]
        eps = 1e-6
        y_embed = y_embed / (h + eps) * self.scale
        x_embed = x_embed / (w + eps) * self.scale

        # Geometric frequency bands (same math as original Transformer paper)
        dim_t = torch.arange(self.num_pos_feats, dtype=torch.float32, device=device)
        dim_t = self.temperature ** (2 * (dim_t // 2) / self.num_pos_feats)

        # Divide coordinates by frequencies -> [h, w, num_pos_feats]
        pos_x = x_embed[:, :, None] / dim_t
        pos_y = y_embed[:, :, None] / dim_t

        # Alternate sin and cos on even/odd indices -> [h, w, num_pos_feats]
        pos_x = torch.stack((pos_x[:, :, 0::2].sin(), pos_x[:, :, 1::2].cos()), dim=3).flatten(2)
        pos_y = torch.stack((pos_y[:, :, 0::2].sin(), pos_y[:, :, 1::2].cos()), dim=3).flatten(2)

        # Concatenate Y features and X features -> [h, w, hidden_dim]
        # Permute to [hidden_dim, h, w] and add batch dim -> [1, hidden_dim, h, w]
        pos = torch.cat((pos_y, pos_x), dim=2).permute(2, 0, 1).unsqueeze(0)
        return pos


class VisualBackbone(nn.Module):
    """
    Extracts spatial feature maps from an RGB image using ResNet-18.
    Strips away the final global pooling & classification layers so we keep
    the spatial grid [h, w] (e.g., 7x7 for a 224x224 image).
    """
    def __init__(self, hidden_dim: int = 256, pretrained: bool = True):
        super().__init__()
        weights = models.ResNet18_Weights.DEFAULT if pretrained else None
        resnet = models.resnet18(weights=weights)

        # Remove avgpool and fc (the last 2 children of ResNet-18)
        # Output channels of ResNet-18 layer4 is 512, spatial stride is 32
        self.body = nn.Sequential(*list(resnet.children())[:-2])

        # 1x1 convolution to project ResNet's 512 channels -> hidden_dim (e.g. 256)
        self.input_proj = nn.Conv2d(512, hidden_dim, kernel_size=1)

        # Standard ImageNet normalization buffers (assumes input images are float in [0, 1])
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def forward(self, img: torch.Tensor) -> torch.Tensor:
        """
        Args:
            img: RGB tensor in [0, 1], shape [Batch, 3, H, W]
        Returns:
            features: Spatial feature grid [Batch, hidden_dim, H/32, W/32]
        """
        x = (img - self.mean) / self.std
        x = self.body(x)        # [B, 512, H/32, W/32]
        x = self.input_proj(x)  # [B, hidden_dim, H/32, W/32]
        return x


class ObservationTokenizer(nn.Module):
    """
    Module 2: Converts all current observations + latent style z into a single
    sequence of Context Tokens for the Transformer Decoder.

    Context = [Overhead Image Tokens | Wrist Image Tokens | State Token | Latent z Token]
    """
    def __init__(
        self,
        camera_names: tuple = ("overhead", "wrist"),
        state_dim: int = 6,
        latent_dim: int = 32,
        hidden_dim: int = 256,
        pretrained_backbone: bool = True,
    ):
        super().__init__()
        self.camera_names = camera_names
        self.hidden_dim = hidden_dim

        # Shared ResNet-18 visual backbone + 2D positional embedding
        self.backbone = VisualBackbone(hidden_dim=hidden_dim, pretrained=pretrained_backbone)
        self.pos_embed_2d = PositionEmbeddingSine2D(hidden_dim=hidden_dim)

        # Learned camera ID embedding so the Transformer knows which tokens came
        # from the overhead camera vs. the wrist camera
        self.cam_embed = nn.Embedding(len(camera_names), hidden_dim)

        # Projections for 1D vectors (robot joints and CVAE latent z)
        self.state_proj = nn.Linear(state_dim, hidden_dim)
        self.latent_proj = nn.Linear(latent_dim, hidden_dim)

        # Learned type embeddings for the 2 non-visual tokens: [State, Latent z]
        self.extra_pos_embed = nn.Parameter(torch.randn(1, 2, hidden_dim) * 0.02)

    def forward(self, images: dict, state: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        """
        Args:
            images: dict mapping camera name -> [Batch, 3, H, W]
            state:  current joint angles [Batch, state_dim]
            z:      latent style vector [Batch, latent_dim]
        Returns:
            context: [Batch, Total_Tokens, hidden_dim]
        """
        cam_tokens_list = []

        # -------------------------------------------------------------
        # Step 1: Process each camera view into spatial tokens
        # -------------------------------------------------------------
        for cam_idx, cam_name in enumerate(self.camera_names):
            img = images[cam_name]                 # [B, 3, H, W]
            feat = self.backbone(img)              # [B, hidden_dim, h, w]
            pos_2d = self.pos_embed_2d(feat)       # [1, hidden_dim, h, w]

            # Add 2D spatial coordinates to visual features
            feat = feat + pos_2d                   # [B, hidden_dim, h, w]

            # Flatten spatial grid (h, w) -> sequence of (h * w) tokens
            # [B, hidden_dim, h, w] -> [B, hidden_dim, h*w] -> [B, h*w, hidden_dim]
            tokens = feat.flatten(2).transpose(1, 2)

            # Add camera identity tag (Overhead vs. Wrist)
            cam_tag = self.cam_embed.weight[cam_idx].view(1, 1, -1)
            tokens = tokens + cam_tag

            cam_tokens_list.append(tokens)

        all_cam_tokens = torch.cat(cam_tokens_list, dim=1)  # [B, num_cams * h * w, hidden_dim]

        # -------------------------------------------------------------
        # Step 2: Project robot state & latent z into tokens
        # -------------------------------------------------------------
        state_token = self.state_proj(state).unsqueeze(1)   # [B, 1, hidden_dim]
        z_token = self.latent_proj(z).unsqueeze(1)          # [B, 1, hidden_dim]

        extra_tokens = torch.cat([state_token, z_token], dim=1)  # [B, 2, hidden_dim]
        extra_tokens = extra_tokens + self.extra_pos_embed

        # -------------------------------------------------------------
        # Step 3: Concatenate everything into the final Context sequence
        # -------------------------------------------------------------
        context = torch.cat([all_cam_tokens, extra_tokens], dim=1)
        return context


if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n[Test] Using device: {device}")

    batch_size = 4
    img_h, img_w = 224, 224  # Standard resized input (7x7 feature grid after /32 stride)
    state_dim = 6
    latent_dim = 32
    hidden_dim = 256

    # Note: pretrained_backbone=False here so unit test runs offline without downloading weights
    tokenizer = ObservationTokenizer(
        camera_names=("overhead", "wrist"),
        state_dim=state_dim,
        latent_dim=latent_dim,
        hidden_dim=hidden_dim,
        pretrained_backbone=False,
    ).to(device)

    # Dummy inputs simulating SO-101 observations
    dummy_images = {
        "overhead": torch.rand(batch_size, 3, img_h, img_w, device=device),
        "wrist": torch.rand(batch_size, 3, img_h, img_w, device=device),
    }
    dummy_state = torch.randn(batch_size, state_dim, device=device)
    dummy_z = torch.randn(batch_size, latent_dim, device=device)

    context = tokenizer(dummy_images, dummy_state, dummy_z)

    expected_cam_tokens = 2 * (img_h // 32) * (img_w // 32)  # 2 * 7 * 7 = 98
    expected_total = expected_cam_tokens + 2                 # 98 + 1 state + 1 z = 100

    print("\n--- Tensor Shapes Verification ---")
    print(f"Overhead Image:   {list(dummy_images['overhead'].shape)}")
    print(f"Wrist Image:      {list(dummy_images['wrist'].shape)}")
    print(f"Current State:    {list(dummy_state.shape)}")
    print(f"Latent z:         {list(dummy_z.shape)}")
    print(f"Output Context:   {list(context.shape)}  (Expected: [{batch_size}, {expected_total}, {hidden_dim}])")
    assert context.shape == (batch_size, expected_total, hidden_dim)
    print("\nAll checks passed successfully!")

    if "_sim_app" in locals() or "_sim_app" in globals():
        _sim_app.close()
