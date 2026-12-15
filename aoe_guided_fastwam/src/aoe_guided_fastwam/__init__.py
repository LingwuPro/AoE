"""FastWAM adapter. Import heavy vendor modules only when requested."""

__all__ = ["AoEGuidedFastWAM", "AoEGuidedRobotVideoDataset"]


def __getattr__(name: str):
    if name == "AoEGuidedFastWAM":
        from .model import AoEGuidedFastWAM

        return AoEGuidedFastWAM
    if name == "AoEGuidedRobotVideoDataset":
        from .dataset import AoEGuidedRobotVideoDataset

        return AoEGuidedRobotVideoDataset
    raise AttributeError(name)
