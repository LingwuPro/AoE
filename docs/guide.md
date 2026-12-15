# Working with the AoE teacher

[Quick start](../README.md#quick-start) · [Geometry](../canonical_action/README.md) · [VITA](align_once_evaluate_everywhere_contract.md) · [中文指南](../README.zh-CN.md)

## Python inference

Run the quick start first to create the images and download AoE-Base. Pass RGB tensors in `[0, 1]` with shape `[B, 3, H, W]`. The encoders resize them to 224 × 224. Keep a fixed anchor and stack different future images to recover several targets relative to the same starting pose.

```python
from pathlib import Path
import json
import torch
from aoe_idm.inference import sample_canonical_action
from aoe_idm.teacher import FrozenAoETeacher, inference_dtype
from tools.predict import read_rgb

root = Path("data/example")
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
dtype = inference_dtype(device)
teacher = FrozenAoETeacher.from_files(Path("checkpoints/AoE-Base/aoe_base.pt"), device=device)
first = read_rgb(root / "train_start_image.png", device, dtype)
last = read_rgb(root / "train_future_image.png", device, dtype)
state = torch.tensor([json.loads((root / "train_state.json").read_text())], device=device, dtype=dtype)
action = sample_canonical_action(teacher, first, last, state, steps=4, seed=0)
assert action.shape == (1, 2, 12) and torch.isfinite(action).all()
print(action[0, 0])
```

The two-frame sampler reuses visual features across flow steps. Keep the seed, batch layout, number of steps, first frame and state identical for comparisons. For direct NumPy inputs, see [predict_pairs](../canonical_action/predict.py).

## Use a real recording

This example uses the included pouring video and the 16 fps release. Run the commands at the repository root with FFmpeg on your PATH. The video has no synchronized pose log, so we omit the state. This exercises the interface on real images. It does not evaluate pose accuracy.

```bash
python -m tools.download AoE-16fps
mkdir -p runs/pour
ffmpeg -loglevel error -y -ss 8 -i docs/media/pour.mp4 -frames:v 1 -q:v 2 runs/pour/start.jpg
ffmpeg -loglevel error -y -ss 22 -i docs/media/pour.mp4 -frames:v 1 -q:v 2 runs/pour/future.jpg
python -m tools.predict --checkpoint checkpoints/AoE-16fps/aoe_teacher_final.pt \
  --start runs/pour/start.jpg --future runs/pour/future.jpg \
  --device cpu --steps 4 --seed 0 --output runs/pour/prediction.json
```

To compare the NumPy and command-line interfaces, run this with the same frames.

```python
import json
from pathlib import Path

import numpy as np
from PIL import Image
from canonical_action.predict import load_model, predict_pairs

root = Path("runs/pour")
frames = np.stack([np.asarray(Image.open(root / f"{name}.jpg").convert("RGB")) for name in ("start", "future")])
teacher, _ = load_model("checkpoints/AoE-16fps/aoe_teacher_final.pt", "cpu")
pred = predict_pairs(teacher, frames, [(0, 1)], np.zeros((1, 9)), arm_slot=0, seed=0, steps=4)
reference = json.loads((root / "prediction.json").read_text())["action"][0]
np.testing.assert_allclose(pred[0], reference, atol=1e-5)
```

## Build a pair manifest

Use a JSON object per line. Run `python -m tools.example` to see valid records in `data/example/pairs.jsonl`. Keep all pairs from an episode in one split. For cross-task transfer, separate tasks first.

| Fields | Contents |
|---|---|
| `domain`, `task`, `episode_id`, `split` | Data provenance and split (`train` or `val`) |
| `start_image`, `future_image` | Paths relative to the JSONL file or absolute paths |
| `state` | 18 floats, two groups of rotation 6D and position 3D |
| `canonical_action` | Two 12D arm targets for the selected pair |
| `arm_mask` | Two binary values, e.g. `[1, 0]` for the first arm only |

Missing numeric fields can also come from `sidecar_path`, a NumPy NPZ containing the same array names. Set `sidecar_index` to the zero-based row. Use [canonicalize_pose_pair](../aoe_idm/canonical.py) to construct labels from calibrated absolute poses.

If you have fixed-camera NPZ episodes written by [dump_io](../canonical_action/eval_sim/dump_io.py), put the two splits in separate folders and run the following once with a fresh output directory.

```bash
python -m canonical_action.data.export_pairs \
  --train-root data/train_dumps --val-root data/val_dumps \
  --stride 5 --output runs/pairs
```

## Continue training

The example below uses a single node with eight BF16-capable CUDA devices. Two pairs per GPU and four accumulation steps give an effective batch of 64 pairs. The 1,000 updates are a fine-tuning example. Adjust the budget for your data. The bootstrap loads model parameters and starts a new optimizer.

```bash
torchrun --standalone --nproc_per_node=8 -m tools.train_teacher \
  --bootstrap checkpoints/AoE-Base/aoe_base.pt \
  --manifest runs/pairs/pairs.jsonl --output runs/finetune \
  --steps 1000 --batch-size 2 --global-batch-size 64 --workers 4 \
  --warmup-steps 100 --learning-rate 2e-5 --state-dropout 0.5 \
  --eval-interval 250 --save-interval 250
```

The linear path is `a(t) = (1-t) noise + t action`. The target velocity is `action - noise`. Projection and grip groups use weight 1, depth and rotation use 0.5. Set `--grip-threshold 0.5` for binary 0/1 grip labels when computing accuracy and F1. The default threshold is 0.

Inspect `runs/finetune/validation.jsonl` for metrics by domain, including the five flow-time bins. Endpoint error pools absolute horizontal and vertical errors in pixels on a 224 × 224 grid. Rotation errors are in degrees, with invalid rotations counted separately. Intermediate checkpoints use `aoe_teacher_step_<step>.pt`.

## Calibrate confidence

Recompute the table from recorded validation transitions after fine-tuning. Keep the table, model and domain identifiers together.

```bash
python -m tools.calibrate_confidence \
  --checkpoint runs/finetune/aoe_teacher_final.pt \
  --manifest runs/pairs/pairs.jsonl \
  --output runs/finetune/aoe_teacher_confidence.json \
  --batch-size 8 --workers 4
```

CPU calibration accepts `--device cpu --batch-size 1 --workers 0`. A domain and a flow-time bin select one confidence matrix of shape `[2, 12]`. AoE-16fps has `libero_spatial`, `libero_object`, `libero_goal`, `libero_10`, `robotwin_clean` and `robotwin_random`. AoE-Native uses `libero`, `robotwin_clean` and `robotwin_random`. Unknown cells fall back to the global matrix with a warning.
