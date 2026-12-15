from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import default_collate


def collate_aligned(samples):
    variable = {"aoe_future_image_gt", "aoe_action", "aoe_state", "aoe_arm_mask"}
    result = {}
    for key in samples[0]:
        values = [sample[key] for sample in samples]
        result[key] = pad_sequence(values, batch_first=True) if key in variable else default_collate(values)
    return result
