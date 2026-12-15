# Camera-space geometry and replay

[Back to AoE](../README.md) · [Episode conversion](eval_sim/README_sim2aligned.md) · [Simulator workflows](eval_sim/README.md) · [Video labelling](dreamgen/README.md)

An AoE prediction describes a pair of RGB frames from a single external camera. Each arm has one 12D token. The first four entries locate the gripper in the two images. To turn the second location into a position in metres, use the initial pose to establish depth, undo the learned depth normalization, then back-project the pixel through the calibrated camera.

## From one token to an endpoint

Run this example from the repository root. It exercises both directions without a checkpoint or a simulator.

```python
import numpy as np
from canonical_action.core.geometry import abs_pair_to_absuv_dz, absuv_dz_to_abs, make_se3

K = np.array([[400., 0., 320.], [0., 400., 240.], [0., 0., 1.]])
E = np.eye(4)  # world to camera
start = make_se3(np.eye(3), [-0.10, 0., 1.0])
end = make_se3(np.eye(3), [0.12, 0., 1.1])

token = abs_pair_to_absuv_dz(start, end, 0.04, K, E, H=480, W=640)
reconstructed, grip = absuv_dz_to_abs(token, start, K, E, H=480, W=640)
np.testing.assert_allclose(reconstructed, end, atol=1e-10)
print(reconstructed[:3, 3], grip)
```

To decode an actual prediction, substitute the selected row from `tools.predict` and the corresponding measured start pose. Use the height, width and intrinsics of the same calibrated image. If the video was cropped, adjust its principal point and focal lengths to match the crop and resize.

| Slice | Meaning |
|---|---|
| `0:2` | Start UV in normalized image coordinates |
| `2:4` | End UV, mapped back by `(uv + 1) * [W, H] / 2` |
| `4` | Relative optical depth scaled by the effective focal length and the mean of both depths |
| `5:11` | First two columns of the relative rotation, in column order |
| `11` | Raw gripper value in the source convention |

The reference label builder uses `R_end @ R_start.T` in the controller frame. It defaults to `unit_px=80` and `z_scale_coef=1`. For a token with depth coordinate `d`, set `r = d * unit_px / (sqrt(abs(fx * fy)) * z_scale_coef)`. The exact endpoint depth is `z_start * (2 + r) / (2 - r)`. The inverse rejects nonphysical depth ratios and degenerate rotation columns.

## Batch prediction

[The NumPy reader](predict.py) delegates loading and flow sampling to [aoe_idm](../aoe_idm). For a sequence of RGB frames, pass a uint8 array of shape `[T, H, W, 3]` and a list of frame index pairs. One 9D state holds the first two rotation columns followed by the position. A complete dual-arm state contains 18 entries.

```python
from canonical_action.predict import load_model, predict_pairs

teacher, _ = load_model("checkpoints/AoE-Base/aoe_base.pt", "cpu")
# frames is your RGB array. Each row in states describes the start of a pair.
pairs = [(0, 1), (0, 2)]
actions = predict_pairs(teacher, frames, pairs, states, arm_slot=0)
```

For training, use [the root teacher CLI](../tools/train_teacher.py) and its pair manifest. The dataset converters have their own dependencies. Install `pandas pyarrow scipy h5py av opencv-python-headless` for the common LeRobot conversion paths. Each simulator retains its own environment and assets. The older scale and calibration utilities also support 10D deltas for offline diagnostics. Published checkpoints emit two 12D tokens.

## Export calibrated episodes for training

Start with two directories of [episode dumps](eval_sim/dump_io.py), each containing distinct episode identifiers. The writer uses one file per arm, with exterior images, end-effector poses, gripper states and a fixed calibration. Run this command from the repository root.

```bash
python -m canonical_action.data.export_pairs \
  --train-root data/train_dumps --val-root data/val_dumps \
  --stride 5 --output runs/pairs
```

Each pair connects frame `t` with frame `t+5` in this example. The exporter creates relative PNG paths and 12D actions in `runs/pairs/pairs.jsonl`. Pass this file to `tools.train_teacher --manifest`. The exporter rejects overlapping episodes, duplicate arm records, missing fixed calibration, and existing output directories. Check gripper units in the source data before training.

## Local checks

```bash
python -m pytest -q canonical_action/tests
python -m canonical_action.tests.tests
```

The checks cover encoding and reconstruction, the NumPy and PyTorch label conventions, action sampling with a small test model, and synthetic calibration.
