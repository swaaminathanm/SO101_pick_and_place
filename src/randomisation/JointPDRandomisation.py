"""
Joint PD Stiffness (Kp) and Damping (Kd) Domain Randomizer for SO-101.

Scales each joint's nominal stiffness and damping around its baseline USD values
on every episode reset using Isaac Sim's Articulation.set_dof_gains API.
"""

from typing import Optional, Tuple
import numpy as np


def _to_numpy(val) -> np.ndarray:
    """Converts a Warp/Torch/NumPy array to a float32 NumPy array."""
    if hasattr(val, "numpy"):
        return np.asarray(val.numpy(), dtype=np.float32)
    if hasattr(val, "cpu"):
        return np.asarray(val.cpu().numpy(), dtype=np.float32)
    return np.asarray(val, dtype=np.float32)


class JointPDRandomisation:
    """
    Randomizes joint PD controller stiffness (Kp) and damping (Kd) per episode.

    Nominal gains are captured once from the articulation on the first step()
    (after simulation play has initialized the physics view) and scaled by
    uniformly sampled factors on every reset.
    """

    def __init__(
        self,
        articulation=None,
        stiffness_scale_range: Tuple[float, float] = (0.75, 1.25),
        damping_scale_range: Tuple[float, float] = (0.75, 1.25),
        gripper_max_force_range: Optional[Tuple[float, float]] = (0.35, 0.75),
        per_joint: bool = True,
        seed: Optional[int] = None,
    ):
        if stiffness_scale_range[0] <= 0.0 or stiffness_scale_range[0] > stiffness_scale_range[1]:
            raise ValueError(f"Invalid stiffness_scale_range: {stiffness_scale_range}")
        if damping_scale_range[0] <= 0.0 or damping_scale_range[0] > damping_scale_range[1]:
            raise ValueError(f"Invalid damping_scale_range: {damping_scale_range}")
        if gripper_max_force_range is not None and (
            gripper_max_force_range[0] <= 0.0 or gripper_max_force_range[0] > gripper_max_force_range[1]
        ):
            raise ValueError(f"Invalid gripper_max_force_range: {gripper_max_force_range}")

        self.stiffness_scale_range = (float(stiffness_scale_range[0]), float(stiffness_scale_range[1]))
        self.damping_scale_range = (float(damping_scale_range[0]), float(damping_scale_range[1]))
        self.gripper_max_force_range = (
            (float(gripper_max_force_range[0]), float(gripper_max_force_range[1]))
            if gripper_max_force_range is not None
            else None
        )
        self.per_joint = bool(per_joint)
        self._rng = np.random.default_rng(seed)

        self._articulation = None
        self._base_stiffnesses: Optional[np.ndarray] = None
        self._base_dampings: Optional[np.ndarray] = None
        self._base_max_efforts: Optional[np.ndarray] = None
        self._gripper_dof_idx: int = -1
        if articulation is not None:
            self.set_articulation(articulation)

    def set_articulation(self, articulation) -> None:
        """Binds the Isaac Sim Articulation prim and caches its baseline PD gains and max efforts."""
        if articulation is not self._articulation:
            self._articulation = articulation
            if articulation is not None:
                stiffnesses, dampings = articulation.get_dof_gains()
                self._base_stiffnesses = _to_numpy(stiffnesses).copy()
                self._base_dampings = _to_numpy(dampings).copy()
                self._base_max_efforts = _to_numpy(articulation.get_dof_max_efforts()).copy()
                dof_names = getattr(articulation, "dof_names", None)
                if dof_names and "gripper" in dof_names:
                    self._gripper_dof_idx = list(dof_names).index("gripper")
                else:
                    self._gripper_dof_idx = -1
            else:
                self._base_stiffnesses = None
                self._base_dampings = None
                self._base_max_efforts = None
                self._gripper_dof_idx = -1

    def step(self, articulation=None) -> Tuple[np.ndarray, np.ndarray]:
        """Samples and applies new PD gains for the current episode."""
        if articulation is not None:
            self.set_articulation(articulation)
        if self._articulation is None or self._base_stiffnesses is None or self._base_dampings is None:
            raise RuntimeError("JointPDRandomisation requires an articulation before calling step().")

        shape = self._base_stiffnesses.shape if self.per_joint else (self._base_stiffnesses.shape[0], 1)
        kp_scale = self._rng.uniform(
            self.stiffness_scale_range[0], self.stiffness_scale_range[1], size=shape
        ).astype(np.float32)
        kd_scale = self._rng.uniform(
            self.damping_scale_range[0], self.damping_scale_range[1], size=shape
        ).astype(np.float32)

        new_stiffnesses = self._base_stiffnesses * kp_scale
        new_dampings = self._base_dampings * kd_scale

        self._articulation.set_dof_gains(
            stiffnesses=new_stiffnesses,
            dampings=new_dampings,
            update_default_gains=False,
        )

        if self._base_max_efforts is not None and self.gripper_max_force_range is not None:
            new_efforts = self._base_max_efforts.copy()
            gripper_effort = np.float32(
                self._rng.uniform(self.gripper_max_force_range[0], self.gripper_max_force_range[1])
            )
            new_efforts[..., self._gripper_dof_idx] = gripper_effort
            self._articulation.set_dof_max_efforts(new_efforts)

        return new_stiffnesses, new_dampings

    def restore_defaults(self) -> None:
        """Restores the cached nominal stiffness, damping, and max effort values."""
        if self._articulation is not None and self._base_stiffnesses is not None and self._base_dampings is not None:
            self._articulation.set_dof_gains(
                stiffnesses=self._base_stiffnesses,
                dampings=self._base_dampings,
                update_default_gains=False,
            )
            if self._base_max_efforts is not None:
                self._articulation.set_dof_max_efforts(self._base_max_efforts)
