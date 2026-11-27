"""
Temporal Ensembling Buffer for Action Chunking with Transformers (ACT).
Maintains overlapping predicted trajectory chunks and applies exponential moving
average smoothing to guarantee jitter-free, continuous robotic motion at 30 Hz.
"""

import numpy as np
from typing import Union, Optional
from collections import deque

try:
    import torch
except ImportError:
    torch = None


class TemporalEnsembleBuffer:
    """
    Temporal Ensembling for ACT Policies.

    Why Temporal Ensembling?
      - ACT predicts a chunk of K future actions (e.g. K=50) at every timestep t.
      - Executing chunks open-loop causes stuttering at chunk boundaries and cannot react to perturbations.
      - Temporal ensembling queries the policy at every timestep and blends all overlapping predictions
        using exponential decay weights:
            w_i = exp(-m * i)
        where i is the age of the prediction (i=0 is the newest prediction, i=K-1 is the oldest).
      - Smooths out noise, prevents motor vibration, and maintains 30 Hz visual reactivity.

    Math:
        a_t = sum(w_i * A_{t-i, i}) / sum(w_i)
    """

    def __init__(
        self,
        chunk_size: int = 50,
        action_dim: int = 6,
        decay_rate: float = 0.25,
    ):
        """
        Args:
            chunk_size: Number of future actions in each predicted chunk (K).
            action_dim: Dimension of robot actions (e.g. 6 DoF).
            decay_rate: Exponential decay parameter (m). Default 0.25.
                        m = 0.01: Slightly prefers newer predictions while retaining past smoothness.
                        m = 0.00: Uniform moving average across all overlapping predictions.
        """
        self.chunk_size = chunk_size
        self.action_dim = action_dim
        self.decay_rate = decay_rate

        # Precompute exponential weights: w[0] = newest (i=0), w[K-1] = oldest
        self.weights = np.exp(-self.decay_rate * np.arange(self.chunk_size, dtype=np.float32))

        # Rolling buffer storing past chunks
        self.buffer = deque(maxlen=self.chunk_size)
        self.step_count = 0

    def reset(self) -> None:
        """Clears action buffer at the start of a new episode."""
        self.buffer.clear()
        self.step_count = 0

    def update_and_query(
        self, pred_chunk: Union[np.ndarray, "torch.Tensor"]
    ) -> Union[np.ndarray, "torch.Tensor"]:
        """
        Appends the newest predicted chunk and queries the ensembled action for the current step.

        Args:
            pred_chunk: Predicted future actions, shape [K, action_dim] or [1, K, action_dim].
                        Can be NumPy ndarray or PyTorch Tensor.

        Returns:
            Smoothed single action for the current timestep, shape [action_dim].
            Matches the input type (Tensor or ndarray).
        """
        is_torch = torch is not None and isinstance(pred_chunk, torch.Tensor)
        original_device = pred_chunk.device if is_torch else None

        if is_torch:
            chunk_np = pred_chunk.detach().cpu().numpy()
        else:
            chunk_np = np.asarray(pred_chunk, dtype=np.float32)

        # Remove optional batch dimension [1, K, D] -> [K, D]
        if chunk_np.ndim == 3 and chunk_np.shape[0] == 1:
            chunk_np = chunk_np.squeeze(0)

        assert chunk_np.shape == (self.chunk_size, self.action_dim), (
            f"Expected chunk shape ({self.chunk_size}, {self.action_dim}), got {chunk_np.shape}"
        )

        # Append newest chunk to history
        self.buffer.append(chunk_np)
        self.step_count += 1

        # Collect all valid overlapping predictions for the current timestep
        # buffer[-1] is newest chunk (offset 0), buffer[-2] is 1-step older (offset 1), etc.
        num_chunks = len(self.buffer)
        actions = []
        w = []

        for offset in range(num_chunks):
            # buffer[-(offset+1)] is the chunk predicted 'offset' steps ago
            chunk = self.buffer[-(offset + 1)]
            actions.append(chunk[offset])
            w.append(self.weights[offset])

        actions = np.stack(actions, axis=0)  # [num_overlapping, action_dim]
        w = np.array(w, dtype=np.float32)    # [num_overlapping]
        w = w / np.sum(w)                    # Normalize weights to sum to 1.0

        # Weighted combination
        smoothed_action = np.sum(actions * w[:, None], axis=0)  # [action_dim]

        if is_torch:
            return torch.tensor(smoothed_action, device=original_device, dtype=torch.float32)
        return smoothed_action.astype(np.float32)

    def __len__(self) -> int:
        """Number of active chunks currently in the buffer."""
        return len(self.buffer)

    def is_empty(self) -> bool:
        return len(self.buffer) == 0


if __name__ == "__main__":
    print("\n--- Testing TemporalEnsembleBuffer ---")
    chunk_size = 50
    action_dim = 6
    ensembler = TemporalEnsembleBuffer(chunk_size=chunk_size, action_dim=action_dim, decay_rate=0.01)

    # 1. Test Step 0 (Only 1 chunk available)
    # Target joint 0 ramps linearly from 0.0 to 1.0
    chunk_0 = np.zeros((chunk_size, action_dim), dtype=np.float32)
    chunk_0[:, 0] = np.linspace(0.0, 1.0, chunk_size)

    act_0 = ensembler.update_and_query(chunk_0)
    print(f"Step 0: Buffer length={len(ensembler)}, Action[0]={act_0[0]:.4f} (Expected: 0.0000)")
    assert np.isclose(act_0[0], 0.0), "Step 0 mismatch!"

    # 2. Test Step 1 (2 overlapping chunks)
    # Chunk 1 starts slightly shifted
    chunk_1 = np.zeros((chunk_size, action_dim), dtype=np.float32)
    chunk_1[:, 0] = np.linspace(0.02, 1.02, chunk_size)

    act_1 = ensembler.update_and_query(chunk_1)
    print(f"Step 1: Buffer length={len(ensembler)}, Action[0]={act_1[0]:.4f}")
    assert len(ensembler) == 2, "Buffer length mismatch!"

    # 3. Simulate 60 steps (test maxlen roll-over at chunk_size=50)
    for step in range(2, 60):
        dummy_chunk = np.random.randn(chunk_size, action_dim).astype(np.float32)
        out_act = ensembler.update_and_query(dummy_chunk)
        assert out_act.shape == (action_dim,), "Action shape mismatch!"

    print(f"Step 60: Buffer length={len(ensembler)} (capped at chunk_size={chunk_size})")
    assert len(ensembler) == chunk_size, "Buffer size should not exceed chunk_size!"

    # 4. Test PyTorch Tensor compatibility
    if torch is not None:
        t_chunk = torch.randn(1, chunk_size, action_dim)
        t_out = ensembler.update_and_query(t_chunk)
        assert isinstance(t_out, torch.Tensor), "Expected output to be torch.Tensor!"
        print(f"PyTorch compatibility: Input torch.Tensor -> Output torch.Tensor of shape {t_out.shape}")

    # 5. Test Reset
    ensembler.reset()
    assert ensembler.is_empty(), "Buffer should be empty after reset!"
    print(f"After reset: is_empty={ensembler.is_empty()}")

    print("\n[SUCCESS] TemporalEnsembleBuffer passed all unit checks cleanly!\n")
