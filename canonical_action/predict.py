"""Bridge the NumPy episode readers to the public dual-arm AoE checkpoints."""

from pathlib import Path

import numpy as np
import torch


def load_model(ckpt_path, device):
    """Load one published checkpoint with the same precision policy as tools.predict."""
    from aoe_idm.teacher import FrozenAoETeacher

    device = torch.device(device)
    teacher = FrozenAoETeacher.from_files(Path(ckpt_path), device=device)
    return teacher, dict(unit_px=80., z_scale_coef=1., action_space="camera_pixel_absuv_dz_dual",
                         action_dim=12, step="checkpoint", img_size=teacher.model.vision.image_size)


@torch.inference_mode()
def predict_pairs(teacher, frames, pairs, state, arm_slot=0, chunk=8, seed=0, steps=4):
    """Predict [N, 12] for one arm from indexed HWC uint8 frames and [N, 9] start poses.

    The other arm is unobserved and gets zero state. A full [N, 18] state is
    also accepted when both arms are available. The two towers see only the
    external camera. Fix the chunk size when comparing two frame sources.
    """
    from aoe_idm.inference import sample_canonical_action

    state = np.asarray(state)
    n = len(pairs)
    if state.shape not in ((n, 9), (n, 18)) or not np.isfinite(state).all():
        raise ValueError("Expected finite [N,9] or [N,18] start states")
    if arm_slot not in (0, 1) or chunk <= 0 or not n:
        raise ValueError("Expected a nonempty set of pairs, positive chunk and arm_slot 0 or 1")
    parameter = next(teacher.model.parameters())

    def rgb(indices):
        data = np.stack([frames[i] for i in indices])
        if data.dtype != np.uint8 or data.ndim != 4 or data.shape[-1] != 3:
            raise ValueError("Expected HWC uint8 RGB frames")
        return torch.from_numpy(data).permute(0, 3, 1, 2).float().div_(255).to(parameter)

    result = []
    for offset in range(0, n, chunk):
        batch = pairs[offset:offset + chunk]
        start, future = zip(*batch)
        pose = torch.as_tensor(state[offset:offset + chunk]).to(parameter)
        if pose.shape[1] == 9:
            both = pose.new_zeros(len(batch), 18)
            both[:, 9 * arm_slot:9 * (arm_slot + 1)] = pose
            pose = both
        prediction = sample_canonical_action(teacher, rgb(start), rgb(future), pose,
                                             seed=seed + offset, steps=steps)
        result.append(prediction[:, arm_slot].float().cpu().numpy())
    return np.concatenate(result)
