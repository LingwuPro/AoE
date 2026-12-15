# Simulator workflows

[Camera-space geometry](../README.md) · [Dataset conversion](README_sim2aligned.md) · [Metrics](../../evaluation/README.md)

Run the simulator commands from the repository root with LIBERO, robosuite, HDF5, OpenCV and ImageIO installed in the simulator environment. Set `LIBERO_DATASETS` to the directory containing suite folders with demonstration HDF5 files. Switch back to the AoE environment to run model inference.

## A single LIBERO reset

Create an episode bundle containing rendered exterior frames, the initial state and pose, and camera calibration.

```bash
python -m canonical_action.eval_sim.rollout_libero --mode dump --dump-only \
  --datasets "$LIBERO_DATASETS" --suite libero_10 --task-ids 0 --num-demos 1 \
  --bundle-out runs/bundles --video-out runs/dump
```

For a generated clip, use the same initial state, viewpoint and crop. This example maps a 16 fps video onto a 20 Hz control grid. Its width threshold assumes an open gripper has the larger width.

```bash
python -m aoe_idm.replay \
  --reset-bundle runs/bundles/libero_10_task0_demo0.npz \
  --video runs/generated/libero_10_task0_demo0__s0.mp4 \
  --teacher-checkpoint checkpoints/AoE-16fps/aoe_teacher_final.pt \
  --fps 16 --control-hz 20 --stride 5 --grip-threshold 0.02 --close-below \
  --output runs/targets/libero_10_task0_demo0__s0.npz
```

The replay command uses SciPy and Decord. Return to the simulator environment to execute the targets. Here `--sub 1` advances the controller once per target.

```bash
python -m canonical_action.eval_sim.rollout_libero --mode closedloop \
  --datasets "$LIBERO_DATASETS" --suite libero_10 --task-ids 0 --num-demos 1 \
  --targets runs/targets --all-targets --gripper-policy target --sub 1 \
  --video-out runs/replay --no-video
```

The output file is `runs/replay/summary_closedloop.json`. For multiple candidates, keep the same reset tag and number each video and target with a zero-based `__sN` suffix. [Aggregate the resulting summaries](../../evaluation/README.md) only after all requested candidates have run.

## Offline episode diagnostics

The [dumpers](dumpers) use a separate per-episode schema defined in [dump_io.py](dump_io.py). For that schema, the scorer runs AoE on the exterior image pairs and converts the predicted UV endpoints into pixel deltas. It reports the error of an inverse Jacobian fitted to each dataset. This measures the fit on recorded pairs. Use closed-loop replay to measure task success.

```bash
python -m canonical_action.eval_sim.score_sim --dump-root runs/dumps \
  --ckpt checkpoints/AoE-Base/aoe_base.pt --stride 5 --out runs/diagnostics.json
```

The RoboTwin entry points use the external RoboTwin simulator and assets. Set `ROBOTWIN_PATH` to its checkout and run in the simulator environment. The optional RoboCasa GR1 integration needs the project-specific IK implementation for its IK modes. That dependency is outside this release.
