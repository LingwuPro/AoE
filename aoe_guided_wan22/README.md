# AoE-guided WAN2.2

Run from this directory in a separate Linux CUDA environment. The 81-frame video model takes one conditioning image. The VITA objective uses the shared [AoE-16fps](https://www.modelscope.cn/models/LingwuPro/AoE-16fps) teacher and confidence table.

```bash
python -m pip install -e .. -e .
export TRAJECTORY_INDEX=/data/robotwin/robotwin_index.jsonl
export ROBOTWIN_FOLD=1
bash scripts/run_job.sh prepare robotwin

export WAN_INITIAL_CHECKPOINT=/models/Wan2.2-TI2V-5B-Diffusers
export AOE_TEACHER_CHECKPOINT="$PWD/../checkpoints/AoE-16fps/aoe_teacher_final.pt"
export AOE_TEACHER_CONFIDENCE="$PWD/../checkpoints/AoE-16fps/aoe_teacher_confidence.json"
WM_OBJECTIVE=native bash scripts/run_job.sh train robotwin
WM_OBJECTIVE=vita bash scripts/run_job.sh train robotwin

export WAN_CHECKPOINT="$PWD/work_dirs/robotwin/fold1/vita/step-0010000"
bash scripts/run_job.sh generate robotwin
bash scripts/run_job.sh evaluate robotwin
```

The LIBERO commands use `libero` in place of `robotwin`. The trajectory index must contain LIBERO-90 and the evaluation suites. RoboTwin preparation takes the full 50-task trajectory index. Set `ROBOTWIN_FOLD=2` to exchange the source and held-out groups. Supply the corresponding frozen teacher and source-validation confidence table for each fold. `WAN_MANIFEST` can point to a precomputed split.

The launcher uses the active Accelerate configuration. Optimizer batch size is local batch times data-parallel process count times accumulation. Set `WAN_BATCH_SIZE`, `WAN_ACCUMULATION`, `TRAIN_STEPS` or `WAN_CONFIG` to select a recipe. Each run saves its effective configuration in `launch.json`. To extend a native run, pass `--resume /path/to/step-0010000` to the train command with a larger `TRAIN_STEPS`.

Generation uses one candidate per initial image by default. Set `CANDIDATE` for additional independent samples and `EVAL_EXPOSURE=seen` for held-back episodes from the source tasks. `evaluate` writes offline action-recovery metrics. Task success is scored by simulator replay.

To generate directly from a simulator reset run tools/generate_wan.py with --checkpoint, --reset-bundle, --prompt, --output and --candidate. For simulator replay use tools/replay_targets.py with --reset-bundle, --video, --output, --teacher-checkpoint, --stride, --fps and --control-hz. Use the same pair stride, calibration and control frequency across both video sources. LIBERO additionally requires the checkpoint's --grip-threshold and, where appropriate, --close-below. Name the output for the original simulator reset. LIBERO accepts these control-rate targets with --mode closedloop --gripper-policy target --sub 1. RoboTwin accepts the corresponding dual-arm NPZ with --mode closedloop. For episode-level execution start generation from the initial reset image. Ground-truth starts of later windows are only for clip-level diagnostics.

## Inputs and evaluation

The preparation command reads one JSONL record per trajectory. Each record identifies the `domain`, `episode_id`, `task_id`, `instruction`, `video_path`, `length`, `fps` and `pose_sidecar_path`. The NPZ sidecar stores `position[T,2,3]`, `rotation[T,2,3,3]`, `grip[T,2]` and `arm_mask[T,2]` in frame order, plus a static `intrinsic[3,3]`, `world_to_camera[4,4]`, `image_height` and `image_width`. Input videos and poses share the same timestamps.

The public checkpoint can be loaded directly. Set `AOE_TEACHER_MANIFEST` only if you have a separate provenance file. The shared [video evaluator](../aoe_idm/video_evaluation.py) uses each generated clip's first frame as its anchor. It reports counts of unique episodes, windows, short windows and evaluated pairs, followed by per-task and pooled action errors. The [replay converter](../aoe_idm/replay.py) instead writes control-rate targets for simulator execution.
