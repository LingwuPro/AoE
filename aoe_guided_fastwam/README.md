# AoE-guided FastWAM

FastWAM predicts video and actions jointly. During training, the video branch gets additional gradients from a frozen [AoE-Native](https://www.modelscope.cn/models/LingwuPro/AoE-Native) teacher. The native action loss and inference path are preserved. Use the complete trained FastWAM weights for evaluation.

## Environment and inputs

Run the commands below in this directory on a Linux CUDA machine with the CUDA toolkit, FFmpeg and a compatible PyTorch installation. The launcher adds the included [FastWAM source](vendor/) to the import path. This adapter uses the root package's DINOv3-compatible Transformers version.

```bash
python -m pip install -e .. -e .
export LIBERO_RUNTIME_ROOT=/datasets/simulators/LIBERO
export FASTWAM_LIBERO_ROOT=/datasets/libero
export FASTWAM_TEXT_MODEL=/models/Wan2.2-TI2V-5B-Diffusers/text_encoder
export FASTWAM_TEXT_TOKENIZER=/models/Wan2.2-TI2V-5B-Diffusers/tokenizer
export AOE_TEACHER_CHECKPOINT="$PWD/../checkpoints/AoE-Native/aoe_teacher_final.pt"
export AOE_TEACHER_CONFIDENCE="$PWD/../checkpoints/AoE-Native/aoe_teacher_confidence.json"
```

Prepare the four LIBERO LeRobot repositories named `libero_{spatial,object,goal,10}_no_noops_1.0.0_lerobot` under the data root. The text paths point to a UMT5 encoder and tokenizer. The ActionDiT initialization uses the vendor model registry and stores its result in `checkpoints/`. Set `FASTWAM_ACTION_DIT` to reuse an existing initialization.

## Prepare and train

```bash
bash scripts/run_job.sh prepare_action_dit
bash scripts/run_job.sh prepare_libero
bash scripts/run_job.sh train_libero_baseline
bash scripts/run_job.sh train_libero
```

For RoboTwin set `ROBOTWIN_ROOT` to the simulator checkout and use `prepare_robotwin`, `train_robotwin_baseline` and `train_robotwin`. The preparation step downloads the FastWAM dataset and statistics if they are missing. To reuse local data set both `FASTWAM_ROBOTWIN_DATASET` and `FASTWAM_ROBOTWIN_STATS`.

The task configs use 8 samples per GPU and two accumulation steps. The schedules run for 5,000 optimizer updates on LIBERO or 50,000 on RoboTwin. To change the effective batch set `FASTWAM_BATCH_SIZE`, `FASTWAM_GRADIENT_ACCUMULATION_STEPS` and `GPUS`. For multiple hosts provide `NNODES`, `NODE_RANK`, `MASTER_ADDR` and `MASTER_PORT` on each host.

## Evaluate the native action path

Install the LIBERO and LIBERO-Plus runtimes and provide separate checkouts. The combined runner selects the latest complete `step_*.pt` file in `work_dirs/train_libero_aoe/checkpoints/weights/`. Set `FASTWAM_CHECKPOINT` to select a specific file.

```bash
export ORIGINAL_LIBERO_ROOT="$LIBERO_RUNTIME_ROOT"
export PLUS_LIBERO_ROOT=/datasets/simulators/LIBERO-Plus
GPUS=8 bash scripts/eval_libero_and_plus.sh
```

The eight workers run two disjoint shards per suite. Results for original LIBERO cover 10 tasks × 50 trials per suite. LIBERO-Plus uses one trial per variant, with 2,402 spatial, 2,518 object, 2,591 goal and 2,519 long-horizon variants. The two protocols have separate denominators and summaries.
