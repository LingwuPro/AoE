"""LIBERO orientation conversion for the aligned Cartesian pose contract."""

from __future__ import annotations

import numpy as np
from scipy.spatial.transform import Rotation


# Input is an axis-angle array [...,3]; output is an equivalent Euler array [...,3].
def rotvec_to_euler(rotvec: np.ndarray, order: str = "xyz") -> np.ndarray:
    """Convert LIBERO's absolute rotation vectors to the aligned Euler representation."""
    return Rotation.from_rotvec(np.asarray(rotvec)).as_euler(order)
