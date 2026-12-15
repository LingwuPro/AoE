"""Use the shared AoE loader and checkpoint activations in LingBot's vision path."""

from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import checkpoint_wrapper

from aoe_idm.teacher import FrozenAoETeacher as _FrozenAoETeacher
from aoe_idm.teacher_architecture import AoETeacherModel


class FrozenAoETeacher(_FrozenAoETeacher):
    def __init__(self, model: AoETeacherModel):
        super().__init__(model)
        for dino in self.model.vision.dinos:
            for index, layer in enumerate(dino.layer):
                dino.layer[index] = checkpoint_wrapper(layer, preserve_rng_state=False)
        self.model.eval()
