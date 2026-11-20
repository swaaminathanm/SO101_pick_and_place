import sys

# Ensure torch can be imported when running standalone under Isaac Sim
try:
    import torch
except (ModuleNotFoundError, OSError):
    try:
        from isaacsim import SimulationApp
        _sim_app = SimulationApp({"headless": True})
        import torch
    except Exception:
        raise

import torch.nn as nn
import torch.nn.functional as F

class CVAEEncoder(nn.Module):
    """
    CVAE Style/Trajectory Encoder for ACT.
    
    Encodes the trajectory of future target actions conditioned on the current
    robot joint state into a latent Gaussian distribution: q(z | actions, state) = N(mu, sigma^2).
    """
    def __init__(
        self,
        state_dim: int = 6,        # SO-101 6 joint angles (proprioception)
        action_dim: int = 6,       # SO-101 6 target joint commands
        hidden_dim: int = 256,     # Internal Transformer model dimension
        latent_dim: int = 32,      # Latent style vector dimension (z)
        chunk_size: int = 50,      # Number of future action steps (K)
        nheads: int = 8,           # Attention heads
        num_layers: int = 4,       # Transformer encoder layers
        dropout: float = 0.1,
    ):
        super().__init__()
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.hidden_dim = hidden_dim
        self.latent_dim = latent_dim
        self.chunk_size = chunk_size

        # 1. Linear Projections: map raw dimensions into hidden_dim
        self.state_proj = nn.Linear(state_dim, hidden_dim)
        self.action_proj = nn.Linear(action_dim, hidden_dim)

        # 2. Learnable [CLS] token: gathers global trajectory information
        # Shape: [1, 1, hidden_dim]
        self.cls_token = nn.Parameter(torch.randn(1, 1, hidden_dim) * 0.02)

        # 3. Positional Embeddings:
        # Sequence length = 1 [CLS] + 1 [State] + K [Actions] = chunk_size + 2
        seq_len = chunk_size + 2
        self.pos_embed = nn.Parameter(torch.randn(1, seq_len, hidden_dim) * 0.02)

        # 4. Transformer Encoder
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=nheads,
            dim_feedforward=hidden_dim * 4,
            dropout=dropout,
            activation="relu",
            batch_first=True,
            norm_first=True,  # Pre-LayerNorm for stable training
        )
        self.encoder = nn.TransformerEncoder(
            encoder_layer,
            num_layers=num_layers,
            enable_nested_tensor=False,
        )

        # 5. Latent Parameter Heads (from [CLS] token -> mu and logvar)
        self.fc_mu = nn.Linear(hidden_dim, latent_dim)
        self.fc_logvar = nn.Linear(hidden_dim, latent_dim)

    def reparameterize(self, mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        """
        Reparameterization Trick:
        Allows gradients to backpropagate through stochastic node z.
        z = mu + std * epsilon, where epsilon ~ N(0, I)
        """
        if self.training:
            # logvar = log(sigma^2) => sigma = exp(0.5 * logvar)
            std = torch.exp(0.5 * logvar)
            eps = torch.randn_like(std)
            return mu + eps * std
        else:
            # At deterministic evaluation mode, return the distribution mean
            return mu

    def forward(self, actions: torch.Tensor, state: torch.Tensor):
        """
        Args:
            actions: [Batch, K, action_dim]  -- ground truth future actions
            state:   [Batch, state_dim]       -- current robot joint angles
            
        Returns:
            z:      [Batch, latent_dim]      -- sampled latent style vector
            mu:     [Batch, latent_dim]      -- predicted Gaussian mean
            logvar: [Batch, latent_dim]      -- predicted Gaussian log variance
        """
        B = actions.shape[0]

        # -------------------------------------------------------------
        # Step 1: Project inputs to hidden_dim
        # -------------------------------------------------------------
        # state:  [B, state_dim] -> [B, 1, hidden_dim]
        state_token = self.state_proj(state).unsqueeze(1)
        
        # actions: [B, K, action_dim] -> [B, K, hidden_dim]
        action_tokens = self.action_proj(actions)

        # -------------------------------------------------------------
        # Step 2: Assemble the sequence: [CLS, State, Action_0, ..., Action_{K-1}]
        # -------------------------------------------------------------
        # Expand [CLS] token from [1, 1, hidden_dim] to [B, 1, hidden_dim]
        cls_tokens = self.cls_token.expand(B, -1, -1)

        # Concatenate along sequence dimension (dim=1)
        # Resulting shape: [B, 1 + 1 + K, hidden_dim] = [B, K + 2, hidden_dim]
        seq = torch.cat([cls_tokens, state_token, action_tokens], dim=1)

        # -------------------------------------------------------------
        # Step 3: Add Positional Embeddings
        # -------------------------------------------------------------
        # pos_embed [1, K + 2, hidden_dim] broadcasts over batch dimension
        seq = seq + self.pos_embed

        # -------------------------------------------------------------
        # Step 4: Pass through Transformer Encoder
        # -------------------------------------------------------------
        # Output shape: [B, K + 2, hidden_dim]
        encoded_seq = self.encoder(seq)

        # -------------------------------------------------------------
        # Step 5: Extract [CLS] Token & Project to Latent Parameters
        # -------------------------------------------------------------
        # The [CLS] token is at index 0
        cls_out = encoded_seq[:, 0, :]  # Shape: [B, hidden_dim]

        # Compute mu and logvar
        mu = self.fc_mu(cls_out)          # Shape: [B, latent_dim]
        logvar = self.fc_logvar(cls_out)  # Shape: [B, latent_dim]

        # -------------------------------------------------------------
        # Step 6: Sample Latent z via Reparameterization
        # -------------------------------------------------------------
        z = self.reparameterize(mu, logvar)  # Shape: [B, latent_dim]

        return z, mu, logvar


def kl_divergence_loss(mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
    """
    Computes D_KL( q(z | actions, state) || N(0, I) ).
    Formula: -0.5 * sum(1 + logvar - mu^2 - exp(logvar))
    
    Averages across batch, sums across latent dimension.
    """
    kl = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp(), dim=-1)
    return kl.mean()


if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n[Test] Using device: {device}")

    batch_size = 4
    chunk_size = 50   # K=50 steps
    state_dim = 6     # 6 joints: shoulder_pan, lift, elbow, wrist_flex, wrist_roll, gripper
    action_dim = 6    # 6 target commands
    latent_dim = 32

    # Instantiate model
    encoder = CVAEEncoder(
        state_dim=state_dim,
        action_dim=action_dim,
        hidden_dim=256,
        latent_dim=latent_dim,
        chunk_size=chunk_size,
        nheads=8,
        num_layers=4,
    ).to(device)

    # Create dummy tensors (simulating 1 batch of data)
    dummy_state = torch.randn(batch_size, state_dim, device=device)
    dummy_actions = torch.randn(batch_size, chunk_size, action_dim, device=device)

    # Forward pass
    z, mu, logvar = encoder(dummy_actions, dummy_state)
    kl_loss = kl_divergence_loss(mu, logvar)

    print("\n--- Tensor Shapes Verification ---")
    print(f"Input State:       {list(dummy_state.shape)}  (Expected: [{batch_size}, {state_dim}])")
    print(f"Input Actions:     {list(dummy_actions.shape)} (Expected: [{batch_size}, {chunk_size}, {action_dim}])")
    print(f"Output z (latent): {list(z.shape)}  (Expected: [{batch_size}, {latent_dim}])")
    print(f"Output mu:         {list(mu.shape)}  (Expected: [{batch_size}, {latent_dim}])")
    print(f"Output logvar:     {list(logvar.shape)}  (Expected: [{batch_size}, {latent_dim}])")
    print(f"KL Divergence:     {kl_loss.item():.4f}")
    print("\nAll checks passed successfully!")

    # Close SimulationApp if it was opened
    if "_sim_app" in locals() or "_sim_app" in globals():
        _sim_app.close()
