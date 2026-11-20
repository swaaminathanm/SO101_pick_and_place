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


class ACTDecoder(nn.Module):
    """
    Module 3: Transformer Decoder for Action Chunk Generation.

    Takes the 100 Context Tokens from Module 2 (Overhead, Wrist, State, Style z)
    and uses 50 learned Action Queries to predict 50 future robot joint actions
    simultaneously in a single forward pass.
    """
    def __init__(
        self,
        action_dim: int = 6,        # SO-101 6 target joint angles
        chunk_size: int = 50,       # Number of future actions to predict (K)
        hidden_dim: int = 256,      # Transformer embedding dimension
        nheads: int = 8,            # Attention heads
        num_layers: int = 4,        # Decoder layers
        dim_feedforward: int = 1024,# MLP hidden size inside transformer
        dropout: float = 0.1,
    ):
        super().__init__()
        self.action_dim = action_dim
        self.chunk_size = chunk_size
        self.hidden_dim = hidden_dim

        # -----------------------------------------------------------------
        # 1. The 50 Learned Action Queries
        # -----------------------------------------------------------------
        # A table of 50 x 256 trainable numbers.
        # Row 0 will specialize in step t=0, Row 49 in step t=49.
        self.query_embed = nn.Embedding(chunk_size, hidden_dim)

        # -----------------------------------------------------------------
        # 2. Transformer Decoder Layers
        # -----------------------------------------------------------------
        # In each layer:
        #  - Self-Attention: Queries attend to each other for trajectory smoothness
        #  - Cross-Attention: Queries attend to Module 2's Context Tokens
        decoder_layer = nn.TransformerDecoderLayer(
            d_model=hidden_dim,
            nhead=nheads,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            activation="relu",
            batch_first=True,
            norm_first=True,  # Pre-LayerNorm for stable gradient flow
        )
        self.decoder = nn.TransformerDecoder(decoder_layer, num_layers=num_layers)

        # -----------------------------------------------------------------
        # 3. Action Prediction Head
        # -----------------------------------------------------------------
        # Projects each 256-dim output query into the 6 SO-101 target joint commands
        self.action_head = nn.Linear(hidden_dim, action_dim)

    def forward(self, context: torch.Tensor) -> torch.Tensor:
        """
        Args:
            context: [Batch, Context_Len, hidden_dim]
                     (e.g., [B, 100, 256] from Module 2's ObservationTokenizer)
        Returns:
            pred_actions: [Batch, chunk_size, action_dim]
                          (e.g., [B, 50, 6] predicted future joint angles)
        """
        B = context.shape[0]

        # -----------------------------------------------------------------
        # Step 1: Expand the 50 queries across the batch dimension
        # -----------------------------------------------------------------
        # self.query_embed.weight shape: [50, 256]
        # queries shape:                 [B, 50, 256]
        queries = self.query_embed.weight.unsqueeze(0).expand(B, -1, -1)

        # -----------------------------------------------------------------
        # Step 2: Pass queries and context through Transformer Decoder
        # -----------------------------------------------------------------
        # tgt:    queries to be filled with answers [B, 50, 256]
        # memory: context to look up from           [B, 100, 256]
        # Output shape: [B, 50, 256]
        decoded_features = self.decoder(tgt=queries, memory=context)

        # -----------------------------------------------------------------
        # Step 3: Map feature vectors to target joint angles
        # -----------------------------------------------------------------
        # [B, 50, 256] -> [B, 50, 6]
        pred_actions = self.action_head(decoded_features)

        return pred_actions


if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n[Test] Using device: {device}")

    batch_size = 4
    context_len = 100   # 49 overhead + 49 wrist + 1 state + 1 z
    hidden_dim = 256
    chunk_size = 50     # K = 50 future steps
    action_dim = 6      # SO-101 joints

    # Instantiate Decoder
    decoder = ACTDecoder(
        action_dim=action_dim,
        chunk_size=chunk_size,
        hidden_dim=hidden_dim,
        nheads=8,
        num_layers=4,
    ).to(device)

    # Dummy context tensor simulating Module 2's output
    dummy_context = torch.randn(batch_size, context_len, hidden_dim, device=device)

    # Forward pass
    pred_actions = decoder(dummy_context)

    print("\n--- Tensor Shapes Verification ---")
    print(f"Input Context:      {list(dummy_context.shape)}  (Expected: [{batch_size}, {context_len}, {hidden_dim}])")
    print(f"Output Actions:     {list(pred_actions.shape)}  (Expected: [{batch_size}, {chunk_size}, {action_dim}])")
    assert pred_actions.shape == (batch_size, chunk_size, action_dim)
    print("\nAll checks passed successfully!")

    if "_sim_app" in locals() or "_sim_app" in globals():
        _sim_app.close()
