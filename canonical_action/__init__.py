"""NumPy geometry, dataset converters and simulator replay for AoE.

Keep these imports lightweight so simulator environments can read or write
episodes without installing PyTorch or the model stack.
"""

from .core import calibrate, geometry, normalize, pipeline

__all__ = ["geometry", "normalize", "calibrate", "pipeline"]
__version__ = "2.0"
