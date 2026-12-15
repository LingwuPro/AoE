# AoE · Align Once, Evaluate Everywhere

**[What Limits Cross-Task Generalization in World Action Models?](https://arxiv.org/abs/2610.16641)**  
Chen Zhao<sup>*</sup>, Zipeng Ye<sup>*</sup>, Yihan Lin, Yuchen Xie, Jing Zhang · Renmin University of China & Meituan  
<sup>*</sup> Equal contribution

[Project page](https://lingwupro.github.io/AoE/) · [Paper](https://arxiv.org/pdf/2610.16641) · [Real robot videos](https://lingwupro.github.io/AoE/#demos) · [Checkpoints](#checkpoints) · [中文指南](README.zh-CN.md)

A generated video can look convincing while placing the fingertips just outside the object. How much does that small error matter for execution?

**AoE** recovers a camera-space action from two RGB frames. We freeze the model and change the source of future frames to compare demonstrations with imagined motion. **VITA** uses the same model during training to give a world model feedback about the actions implied by its video. For policies with native action heads, the additional teacher is only needed during training.

![Five examples of AoE attention around the gripper and objects on unseen LIBERO tasks](docs/media/libero.jpg)

*AoE attention on held-out LIBERO tasks, from Figure 5. [Compare four datasets](https://lingwupro.github.io/AoE/#method).*

## Quick start

The two-frame example runs on CPU or CUDA without a simulator, a separate DINO download or a world model. Use Python 3.10 or newer. We tested the following package versions on Python 3.12. On CUDA, install the matching PyTorch and torchvision builds for your device first.

```bash
git clone https://github.com/LingwuPro/AoE.git
cd AoE
python -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[test]' torch==2.8.0 torchvision==0.23.0 diffusers==0.38.0
python -m pytest -q
python -m tools.example
```

The example writes a pair of synthetic episodes to `data/example/`. The active point moves from x = 92 to x = 132 in a 224-pixel image. Its **label** has displacement `40/112`. This checks projection and data loading. A model trained on robot scenes is not expected to reproduce a synthetic dot's label.

Download one checkpoint and run four integration steps.

```bash
python -m tools.download AoE-Base
export CKPT=checkpoints/AoE-Base/aoe_base.pt
python -m tools.predict --checkpoint "$CKPT" \
  --start data/example/train_start_image.png \
  --future data/example/train_future_image.png \
  --state data/example/train_state.json \
  --steps 4 --seed 0 --output runs/example.json
```

The JSON contains `action` with shape **[2, 12]**, `steps` and `seed`. To try your own images, keep the same external camera, crop and orientation across the pair. Omit `--state` for a zero state. Use `--device cpu` to force FP32. Supported CUDA devices use BF16. You can also [try two frames from the pouring video](docs/guide.md#use-a-real-recording).

## Checkpoints

Each link opens the corresponding ModelScope release. The three archives are independent AoE inverse dynamics models, about 2.29 GB each. World-model weights, policy backbones, simulator assets and datasets are separate downloads.

| Model | Choose it for | Files under `checkpoints/<model>/` |
|---|---|---|
| [AoE-Base](https://www.modelscope.cn/models/LingwuPro/AoE-Base) | General recovery or fine-tuning, exported at step 112,000 | `aoe_base.pt` |
| [AoE-16fps](https://www.modelscope.cn/models/LingwuPro/AoE-16fps) | Frame pairs at 16 fps, 100,000 further updates | `aoe_teacher_final.pt`, `aoe_teacher_confidence.json` |
| [AoE-Native](https://www.modelscope.cn/models/LingwuPro/AoE-Native) | Pairs on the original timeline, 100,000 further updates | `aoe_teacher_final.pt`, `aoe_teacher_confidence.json` |

```bash
python -m tools.download AoE-16fps
python -m tools.download AoE-Native
python -m tools.download all --verify-only
```

The [downloader](tools/download.py) checks file size and SHA-256, resumes partial downloads where supported, and leaves existing files intact on a checksum mismatch. Use `--root /path/to/models` to change the parent directory. The confidence tables belong with their respective checkpoints. Pair inference needs only the tensor archive.

## From RGB to an action

Two independent DINOv3 ViT-L/16 encoders process the frames. A 16-block flow-matching transformer uses 32 future queries and one action query per arm. The optional start state contains two 9D slots, each with the first two rotation columns followed by the 3D position. Zero the unused slot for a single arm and select the active row of the output.

| Slice per arm | Quantity |
|---|---|
| `0:2`, `2:4` | Start and endpoint UV. Convert back with `x=(u+1)W/2`, `y=(v+1)H/2`. |
| `4` | Change in optical depth, scaled by focal length and mean depth |
| `5:11` | First two columns of the relative rotation, in column order |
| `11` | Target grip value in the source convention |

The output describes an endpoint. To reconstruct a 3D pose you need a measured start pose, intrinsics, extrinsics and the source gripper convention. See [geometry and NumPy batch inference](canonical_action/README.md) for a round trip and [the Python interface](docs/guide.md#python-inference) for batched RGB tensors.

## Train and evaluate

For your own demonstrations, [export calibrated episodes](canonical_action/README.md#export-calibrated-episodes-for-training) or write image pairs directly. The [training guide](docs/guide.md) covers the manifest, continued training, per-domain validation and confidence calibration. [VITA implementation notes](docs/align_once_evaluate_everywhere_contract.md) explain the shared noise, action loss and gradient path.

Use a separate environment for each backbone. The linked recipes list the required model and data paths. Run their install commands from the relevant subdirectory so pip resolves the local AoE package.

| Recipe | Teacher | What to run |
|---|---|---|
| [Cosmos-Predict2](aoe_guided_cosmos/) | 16fps | Train on 93-frame windows, generate clips and score recovered actions |
| [WAN2.2](aoe_guided_wan22/) | 16fps | Train and sample the 81-frame TI2V model, export replay targets |
| [Cosmos3-Nano-Policy-DROID](aoe_guided_cosmos3_droid/) | 16fps | Additional image-conditioned video recipe with AoE replay |
| [LingBot-VA](aoe_guided_lingbot/) | Native | Apply VITA to the video branch and evaluate the native policy |
| [FastWAM](aoe_guided_fastwam/) | Native | Train with VITA while keeping action-only parameters outside the auxiliary gradient path |

For a held-out-task experiment, choose task identities before forming episode splits. Use the [two RoboTwin folds](splits/) in both directions and exclude evaluation tasks from the LIBERO-90 sources. Keep a record of the teacher's training and calibration data for each split. The public model cards identify the sampling schedule but do not specify a checkpoint for each fold.

[Simulator replay](canonical_action/eval_sim/) measures task success. [Evaluation utilities](evaluation/) aggregate pass@k over a fixed cohort, compare paired videos and measure training cost. Use the same reset and sampling budget for each comparison.

## Selected paper results

**Recovered-action success in simulation (%)** from [Tables 1–4](https://arxiv.org/pdf/2610.16641#page=7). Every row uses frozen AoE. Generated videos use one candidate per reset. LIBERO and RoboTwin evaluate held-out tasks. LIBERO-Plus evaluates environment changes.

| Future frames | LIBERO avg. | LIBERO-Plus overall | RoboTwin Easy | RoboTwin Hard |
|---|---:|---:|---:|---:|
| Recorded | 57.0 | 47.0 | 65.3 | 60.7 |
| WAN2.2 | 0.3 | 0.5 | 1.9 | 1.3 |
| WAN2.2 + VITA | **47.0** | **29.9** | **59.6** | **40.4** |
| Cosmos | 0.4 | 0.4 | 1.6 | 1.1 |
| Cosmos + VITA | **51.7** | **30.3** | **57.7** | **36.4** |

**Native policy success in simulation (%)** from [Table 6](https://arxiv.org/pdf/2610.16641#page=8). Entries show baseline → VITA. RoboTwin uses clean training and averages Easy and Hard at evaluation.

| Policy | LIBERO-Plus | RoboTwin mean |
|---|---:|---:|
| FastWAM | 51.5 → **55.9** | 39.4 → **45.7** |
| LingBot-VA | 35.1 → **47.2** | 46.8 → **57.1** |

The [five real robot clips](https://lingwupro.github.io/AoE/#demos) illustrate individual attempts at tabletop tidying, sorting bottles, pouring water and pulling a tissue. They are separate from the simulated benchmarks above.

## Citation

```bibtex
@article{zhao2026aoe,
  title   = {What Limits Cross-Task Generalization in World Action Models?},
  author  = {Zhao, Chen and Ye, Zipeng and Lin, Yihan and Xie, Yuchen and Zhang, Jing},
  journal = {arXiv preprint arXiv:2610.16641},
  year    = {2026}
}
```

## Acknowledgments and terms

The AoE checkpoint cards specify Apache 2.0 for the weights. Included third-party source retains its own notices for [Cosmos](aoe_guided_cosmos/vendor/cosmos-predict2/LICENSE), [LingBot-VA](aoe_guided_lingbot/vendor/lingbot-va/LICENSE.txt), [FastWAM](aoe_guided_fastwam/vendor/LICENSE) and [RoboTwin](aoe_guided_fastwam/vendor/third_party/RoboTwin/LICENSE). Follow the terms of each external dataset and backbone, including [EgoDex](https://github.com/apple-aiml-research/ml-egodex#license).
