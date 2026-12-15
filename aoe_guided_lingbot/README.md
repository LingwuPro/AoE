# AoE-guided LingBot-VA

LingBot-VA retains its native action head. [AoE-Native](https://www.modelscope.cn/models/LingwuPro/AoE-Native) supervises the external-camera video during training. Each window uses its first frame as the anchor for all real futures. LIBERO takes four actions per latent frame and a frame stride of one. RoboTwin takes sixteen actions per latent frame and a frame stride of four.

## Environment and inputs

Run from this directory in a Linux CUDA environment. The launcher loads the [LingBot-VA source](vendor/lingbot-va/) and the local attention compatibility module. Install PyTorch 2.7 and torchvision 0.22 for compatibility with LeRobot 0.3.3. Install FFmpeg, the appropriate simulator and its assets. Set absolute paths for the base model, the source repositories and the simulator.

```bash
python -m pip install -e .. -e .
python tools/check_runtime.py
export LINGBOT_PRETRAINED_MODEL=/models/lingbot-va-base
export LIBERO_ROOT=/datasets/simulators/LIBERO
export LIBERO_SOURCE_ROOT=/datasets/libero
export ROBOTWIN_ROOT=/datasets/simulators/RoboTwin
export ROBOTWIN_SOURCE_ROOT=/datasets/lingbot-robotwin
export AOE_TEACHER_CHECKPOINT="$PWD/../checkpoints/AoE-Native/aoe_teacher_final.pt"
export AOE_TEACHER_CONFIDENCE="$PWD/../checkpoints/AoE-Native/aoe_teacher_confidence.json"
```

## Prepare and train

Choose the benchmark you need. LIBERO preparation reads the LeRobot repositories and produces a latent dataset in `work_dirs/data/libero/`. RoboTwin preparation expects the native 16D end-effector state and action, the official multi-camera latents and the [50 task IDs](configs/robotwin_train_tasks.txt). The 27,500 episodes cover clean and randomized scenes. Preparation can regenerate missing camera latents when a reference view exists.

```bash
bash scripts/run_job.sh prepare_libero
bash scripts/run_job.sh train_libero
bash scripts/run_job.sh prepare_robotwin
bash scripts/run_job.sh train_robotwin
```

For the 32-GPU recipe, launch the training command on each of four eight-GPU hosts with a shared dataset and output directory. Set the same `MASTER_ADDR` and `MASTER_PORT` and a distinct `NODE_RANK` from 0 through 3. Set `NNODES=4`, `GPUS=8`, `LINGBOT_MICROBATCH=4`, `WORLD_MODEL_GLOBAL_BATCH_SIZE=256` and `AOE_AUX_INTERVAL=2`. This gives two accumulation steps. Multi-example batches group equal-length sequences and use LingBot's native attention mask. The single-device batch default is one and the default global batch is 64.

To continue training the teacher from [AoE-Base](https://www.modelscope.cn/models/LingwuPro/AoE-Base), first prepare both datasets and run `bash scripts/run_job.sh train_teacher`. Set `BOOTSTRAP_CKPT` to change the initialization. This path writes a checkpoint, its calibration table and a provenance manifest under `work_dirs/stage1_teacher_bs256_100k/`. Set `AOE_TEACHER_CHECKPOINT` and `AOE_TEACHER_CONFIDENCE` to those artifacts when training LingBot with the resulting teacher.

## Evaluate

The launchers assemble the model from the base directory and the selected transformer. The default training steps are 5,000 for LIBERO and 50,000 for RoboTwin. Set `LINGBOT_EVAL_CHECKPOINT` to choose a different training checkpoint. A separate simulator interpreter can be selected with `LIBERO_PYTHON`, `LIBERO_PLUS_PYTHON` or `ROBOTWIN_PYTHON`.

```bash
bash scripts/run_job.sh eval_libero
bash scripts/run_job.sh eval_robotwin
```

To evaluate LIBERO and LIBERO-Plus together, use separate checkouts for each protocol.

```bash
export ORIGINAL_LIBERO_ROOT="$LIBERO_ROOT"
export PLUS_LIBERO_ROOT=/datasets/simulators/LIBERO-Plus
GPUS=8 bash scripts/eval_libero_and_plus.sh
```

Original LIBERO runs 10 tasks × 50 trials per suite. LIBERO-Plus uses one trial per variant, with 2,402 spatial, 2,518 object, 2,591 goal and 2,519 long-horizon variants. Each suite has two disjoint shards and each protocol gets a separate summary under `work_dirs/eval_libero_and_plus_step_5000/`.
