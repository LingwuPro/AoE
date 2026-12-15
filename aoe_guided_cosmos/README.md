# AoE-guided Cosmos

The Cosmos-Predict2 14B GR00T recipe uses 93 frames at 16 fps, one conditioning frame and a stride of 92. VITA adds the shared AoE action losses and a gripper-region image loss to the native video objective.

## Environment

Run these commands from this directory on Linux with CUDA. Set up the [Cosmos-Predict2 runtime](vendor/cosmos-predict2/README.md) including its CUDA extensions. Install the root AoE package and this adapter in the active environment. The launcher takes Cosmos source from `vendor/cosmos-predict2` and can use a separate Python environment for the CUDA stack. That environment also needs the shared teacher dependencies, including DINOv3 support in Transformers.

Download [AoE-16fps](https://www.modelscope.cn/models/LingwuPro/AoE-16fps) with its confidence table into `../checkpoints/AoE-16fps/`.

```bash
python -m pip install -e .. -e .
export COSMOS_VENV="$(python -c 'import sys; print(sys.prefix)')"
export COSMOS_CHECKPOINTS=/models/cosmos
export LIBERO_ROOT=/datasets/simulators/LIBERO
export LIBERO_SOURCE_ROOT=/datasets/libero
export ROBOTWIN_ROOT=/datasets/simulators/RoboTwin
export ROBOTWIN_SOURCE_ROOT=/datasets/robotwin
export AOE_TEACHER_CHECKPOINT="$PWD/../checkpoints/AoE-16fps/aoe_teacher_final.pt"
export AOE_TEACHER_CONFIDENCE="$PWD/../checkpoints/AoE-16fps/aoe_teacher_confidence.json"
```

The checkpoint root contains `google-t5/` and `nvidia/Cosmos-Predict2-14B-Sample-GR00T-Dreams-GR1/`. Override `COSMOS_INITIAL_CHECKPOINT` and `COSMOS_TOKENIZER_CHECKPOINT` for a different layout. `AOE_TEACHER_MANIFEST` is optional.

## Prepare, train and evaluate

```bash
bash scripts/run_job.sh prepare_libero
WM_OBJECTIVE=native COSMOS_LOADER_BATCH=4 bash scripts/run_job.sh train_libero
WM_OBJECTIVE=vita COSMOS_LOADER_BATCH=4 bash scripts/run_job.sh train_libero
WM_OBJECTIVE=vita bash scripts/run_job.sh eval_libero
```

Cross-task LIBERO preparation uses LIBERO-90 and the four evaluation suites. For RoboTwin, supply the Clean and Randomized repositories for all 50 tasks and use `prepare_robotwin`, `train_robotwin` and `eval_robotwin`. Set `ROBOTWIN_FOLD` to 1 or 2 for every stage of a run. The split is applied after geometry extraction. To train a teacher for a fold, prepare both benchmarks for that fold, run `bash scripts/run_job.sh train_teacher` and select the resulting checkpoint and confidence table from `work_dirs/stage1_teacher_16fps/fold1/` or `fold2/`.

Set `COSMOS_EVAL_CHECKPOINT` to evaluate a checkpoint outside the default training directory.

Training uses a learning rate of 2⁻¹⁵, 1,000 warmup steps and 10,000 updates. The default loader batch is one. Context-parallel ranks share data, so the effective global batch is the loader batch times independent data-parallel replicas times accumulation. The default context parallel size is eight. The evaluation script generates videos and reports offline recovered-action metrics. Simulator execution is a separate step.
