# AoE-guided Cosmos3-Nano-Policy-DROID

Initialize from `nvidia/Cosmos3-Nano-Policy-DROID`. The world-model path conditions on the external-camera observation and task instruction. Native training uses video flow matching. VITA additionally supervises decoded futures with frozen AoE. Both conditions use the generated video for action recovery.

Run from this directory in a separate Linux CUDA environment with the Cosmos3 pipeline available.

Download [AoE-16fps](https://www.modelscope.cn/models/LingwuPro/AoE-16fps) with its confidence table into `../checkpoints/AoE-16fps/`.

```bash
python -m pip install -e .. -e .
export TRAJECTORY_INDEX=/data/libero/trajectory_index.jsonl
bash scripts/run_job.sh prepare libero
WM_OBJECTIVE=native bash scripts/run_job.sh train libero

export AOE_TEACHER_CHECKPOINT="$PWD/../checkpoints/AoE-16fps/aoe_teacher_final.pt"
export AOE_TEACHER_CONFIDENCE="$PWD/../checkpoints/AoE-16fps/aoe_teacher_confidence.json"
WM_OBJECTIVE=vita bash scripts/run_job.sh train libero
export COSMOS3_CHECKPOINT="$PWD/work_dirs/libero/fold1/vita/step-0010000"
bash scripts/run_job.sh generate libero
bash scripts/run_job.sh evaluate libero
```

Set `COSMOS3_MANIFEST` to use an existing compatible 16 FPS alignment manifest. Input JSONL and pose sidecar fields follow the aligned WM data preparation in this package. For RoboTwin, supply the 50-task trajectory index and set `ROBOTWIN_FOLD=1` or `ROBOTWIN_FOLD=2` with domain `robotwin`. For real-world adaptation, use domain `real_world` and set `SOURCE_TASKS` to a text file containing the tabletop-tidying task ID. All episodes of the listed task enter the adaptation set. Supply evaluation observations separately. Real-world batch generation accepts a JSON list of `input_video` (an initial RGB image), `prompt` and `output_video` fields.

The launch uses one video per device. Set `COSMOS3_ACCUMULATION` and the Accelerate process count for the desired effective batch. `COSMOS3_INITIAL_CHECKPOINT` accepts a local copy of the initialization. `COSMOS3_CONFIG` selects the training recipe. Each checkpoint stores the fine-tuned transformer and its launch configuration. For additional training pass `--resume /path/to/step-N` to the train command.

For a paired simulator rollout, use tools/generate_cosmos3.py with --checkpoint, --reset-bundle, --prompt and --output. Use --candidate to sample further futures from the same reset. tools/replay_targets.py reads the generated clip, initial robot pose and camera calibration, and writes AoE pose targets for the existing LIBERO/RoboTwin simulator runners. Specify the same --fps, --stride and --control-hz for recorded and generated clips. This path uses no predicted DROID action channels. The evaluate command reports offline AoE action metrics.

## Inputs and evaluation

The preparation command reads one JSONL record per trajectory. Each record identifies the `domain`, `episode_id`, `task_id`, `instruction`, `video_path`, `length`, `fps` and `pose_sidecar_path`. The NPZ sidecar stores `position[T,2,3]`, `rotation[T,2,3,3]`, `grip[T,2]` and `arm_mask[T,2]` in frame order, plus a static `intrinsic[3,3]`, `world_to_camera[4,4]`, `image_height` and `image_width`. Input videos and poses share the same timestamps.

The public checkpoint can be loaded directly. Set `AOE_TEACHER_MANIFEST` only if you have a separate provenance file. The shared [video evaluator](../aoe_idm/video_evaluation.py) uses each generated clip's first frame as its anchor. It reports counts of unique episodes, windows, short windows and evaluated pairs, followed by per-task and pooled action errors. The [replay converter](../aoe_idm/replay.py) instead writes control-rate targets for simulator execution.
