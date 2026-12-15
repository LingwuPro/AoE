"""Runtime-frozen AoE teacher loader."""

from __future__ import annotations

from pathlib import Path
from zipfile import is_zipfile

import torch
from torch import nn

from .teacher_architecture import AoETeacherModel


def load_teacher_weights(model: AoETeacherModel, checkpoint_path: Path) -> None:
    """Read the published tensor-only checkpoints or an unwrapped state dictionary."""
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True, mmap=is_zipfile(checkpoint_path))
    if checkpoint.get("action_space", "camera_pixel_absuv_dz_dual") != "camera_pixel_absuv_dz_dual":
        raise ValueError("expected a dual-arm AoE camera_pixel_absuv_dz_dual checkpoint")
    if checkpoint.get("flow_path", "linear_action_tau") != "linear_action_tau":
        raise ValueError("expected the linear_action_tau flow convention")
    model.load_state_dict(checkpoint.get("model", checkpoint), strict=True)


def inference_dtype(device: torch.device) -> torch.dtype:
    """Select BF16 on supported CUDA devices and FP32 for CPU inference."""
    if device.type == "cuda":
        with torch.cuda.device(device):
            if torch.cuda.is_bf16_supported():
                return torch.bfloat16
    return torch.float32


class FrozenAoETeacher(nn.Module):
    def __init__(self, model: AoETeacherModel):
        super().__init__()
        self.model = model.eval()
        self.model.requires_grad_(False)
        self.eval()

    def train(self, mode: bool = True) -> FrozenAoETeacher:
        """Keep dropout and image augmentation disabled even inside a trainable parent."""
        return super().train(False)

    # Inputs are a checkpoint and optional manifest; output is a frozen teacher.
    @classmethod
    def from_files(
        cls,
        checkpoint_path: Path,
        manifest_path: Path | None = None,
        device: str | torch.device = "cpu",
        dtype: torch.dtype | None = None,
    ) -> FrozenAoETeacher:
        """Load the frozen inverse dynamics model."""
        if manifest_path is not None and not manifest_path.is_file():
            raise FileNotFoundError(manifest_path)
        if not Path(checkpoint_path).is_file():
            raise FileNotFoundError(checkpoint_path)
        dtype = dtype or inference_dtype(torch.device(device))
        model = AoETeacherModel()
        load_teacher_weights(model, checkpoint_path)
        return cls(model.to(device=device, dtype=dtype))

    # Inputs are images/state/noisy action/tau; output is velocity [B,2,12].
    def predict_action_velocity(
        self,
        start_image: torch.Tensor,
        end_image: torch.Tensor,
        state: torch.Tensor,
        noisy_action: torch.Tensor,
        action_tau: torch.Tensor,
    ) -> torch.Tensor:
        """Keep gradients to generated end images while teacher parameters stay frozen."""
        parameter = next(self.model.parameters())
        device = parameter.device
        dtype = parameter.dtype
        return self.model.predict_action_velocity(
            start_image.to(device=device, dtype=dtype),
            end_image.to(device=device, dtype=dtype),
            state.to(device=device, dtype=dtype),
            noisy_action.to(device=device, dtype=dtype),
            action_tau.to(device=device),
        )

    # Input is none; output is None or a runtime freeze violation.
    def assert_frozen(self) -> None:
        """Assert eval mode, disabled parameter gradients, and absent accumulated gradients."""
        if self.model.training:
            raise RuntimeError("AoE teacher left eval mode")
        if any(parameter.requires_grad for parameter in self.model.parameters()):
            raise RuntimeError("AoE teacher parameter became trainable")
        if any(parameter.grad is not None for parameter in self.model.parameters()):
            raise RuntimeError("AoE teacher received a gradient")

    # Input is a candidate optimizer parameter iterable; output is None or a leakage error.
    def assert_not_in_optimizer(self, parameters: list[nn.Parameter]) -> None:
        """Reject optimizer construction that includes a teacher parameter."""
        teacher_ids = {id(parameter) for parameter in self.model.parameters()}
        if any(id(parameter) in teacher_ids for parameter in parameters):
            raise RuntimeError("optimizer contains frozen AoE parameters")
