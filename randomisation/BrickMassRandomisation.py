"""
Brick Mass Domain Randomizer for SO-101 Pick and Place.

Randomizes the Lego brick's mass per episode using Isaac Sim's RigidPrim.set_masses API.
"""

from typing import Optional, Tuple
import numpy as np


class BrickMassRandomisation:
    """
    Randomizes the Lego brick mass (in kg) on each episode reset.
    """

    def __init__(
        self,
        rigid_prim=None,
        mass_range: Tuple[float, float] = (0.0025, 0.0040),
        seed: Optional[int] = None,
    ):
        if mass_range[0] <= 0.0 or mass_range[0] > mass_range[1]:
            raise ValueError(f"Invalid mass_range: {mass_range}")

        self.mass_range = (float(mass_range[0]), float(mass_range[1]))
        self._rng = np.random.default_rng(seed)

        self._rigid_prim = None
        self._base_masses: Optional[np.ndarray] = None
        if rigid_prim is not None:
            self.set_rigid_prim(rigid_prim)

    def set_rigid_prim(self, rigid_prim) -> None:
        """Binds the Isaac Sim RigidPrim and caches its baseline mass."""
        if rigid_prim is not self._rigid_prim:
            self._rigid_prim = rigid_prim
            if rigid_prim is not None:
                masses = rigid_prim.get_masses()
                self._base_masses = (
                    np.asarray(masses.numpy(), dtype=np.float32).copy()
                    if hasattr(masses, "numpy")
                    else np.asarray(masses, dtype=np.float32).copy()
                )
            else:
                self._base_masses = None

    def step(self, rigid_prim=None) -> float:
        """Samples and applies a new brick mass (kg) for the current episode."""
        if rigid_prim is not None:
            self.set_rigid_prim(rigid_prim)
        if self._rigid_prim is None:
            raise RuntimeError("BrickMassRandomisation requires a RigidPrim before calling step().")

        mass = float(self._rng.uniform(self.mass_range[0], self.mass_range[1]))
        self._rigid_prim.set_masses([mass])
        return mass

    def restore_defaults(self) -> None:
        """Restores the cached nominal brick mass."""
        if self._rigid_prim is not None and self._base_masses is not None:
            self._rigid_prim.set_masses(self._base_masses)
