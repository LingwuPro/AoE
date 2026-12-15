# Labelling generated LIBERO clips

[The simulator workflow](../eval_sim/README.md) maps video frames to a specified control frequency. This directory also exposes the original stride-based workflow for labelling a directory of generated clips. Each output waypoint stores an absolute position, rotation matrix and gripper command.

First, render a reset and save its calibration in a LIBERO environment.

```bash
python -m canonical_action.eval_sim.dump_libero_init \
  --suite libero_10 --datasets "$LIBERO_DATASETS" --num-inits 1 --max-tasks 1 \
  --resolution 480 --out runs/init
```

Condition the video model on the PNG under `runs/init/libero_10/init_frames`. Store generated clips in `runs/generated` using the associated reset tag, for example `libero_10_task0_demo0__s0.mp4`. Keep the field of view and orientation fixed across the clip.

In the AoE environment, install SciPy and OpenCV and choose a checkpoint compatible with the video time grid.

```bash
python -m canonical_action.dreamgen.gen_dream_targets \
  --ckpt checkpoints/AoE-16fps/aoe_teacher_final.pt \
  --mp4-dir runs/generated --init-dir runs/init/libero_10/init \
  --stride 5 --arm left --out runs/targets
```

The labeller averages the predicted UV coordinates at shared frame boundaries and integrates the depth and rotation increments from the reset. The gripper width threshold defaults to 0.02 and can be changed with `--grip-thresh`. The output NPZ files are consumed by `canonical_action.eval_sim.rollout_libero --mode closedloop --targets runs/targets --all-targets`. Choose the number of simulator steps per waypoint for the video frame rate, stride and simulator control rate.
