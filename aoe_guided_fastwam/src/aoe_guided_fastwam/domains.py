"""Dataset-domain recovery for released benchmark mixtures."""


# Input is a FastWAM merged RoboTwin episode index; output is its original collection domain.
def fastwam_robotwin_domain(episode_index: int) -> str:
    """Recover the released dataset's per-task 50-clean then 500-randomized layout."""
    task_offset = episode_index % 550
    return "robotwin_clean" if task_offset < 50 else "robotwin_random"
