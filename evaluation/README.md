# Evaluation utilities

[Simulator replay](../canonical_action/eval_sim/README.md) · [RoboTwin folds](../splits) · [Project overview](../README.md)

## Success among the first k candidates

Define the cohort before replay. Write each reset identifier once in a plain text file, omitting the candidate suffix. For a reset named `libero_10_task0_demo0`, candidates are `libero_10_task0_demo0__s0`, `libero_10_task0_demo0__s1` and so on.

```bash
printf '%s\n' libero_10_task0_demo0 > runs/resets.txt
python -m evaluation.pass_at_k runs/replay/summary_closedloop.json \
  --cohort runs/resets.txt --k 1
```

Supply more summary files as positional arguments for a sharded run. With `--k 1 5 10`, every reset needs candidates 0 through 9. Each candidate starts from the same initial state. The output gives each reset one vote at each budget and counts success if any of its first k candidates succeeded. Duplicate trials, missing reset coverage and gaps in the requested candidate prefix raise errors.

## Paired video quality

Use the evaluation JSONL from the world-model generation step. Each row needs `episode_id`, `source_video_path`, `generated_video_path`, `clip_start` and `valid_frames`. The last two values are integers in the source timeline and include the conditioning frame.

```bash
python -m pip install decord scikit-image
python -m evaluation.video_quality --manifest runs/evaluation.jsonl \
  --i3d "$I3D_PATH" --dino "$DINO_PATH" --fps 16 --frames 16 \
  --output runs/video_quality.json
```

Use the [StyleGAN-V I3D extractor](https://github.com/universome/stylegan-v/blob/master/src/metrics/frechet_video_distance.py) and a DINO checkpoint supported by Transformers. The evaluator starts at the first future frame and skips clips with too few valid frames. At least two complete clips are required. Keep the cohort, frame rate, window length and feature extractors fixed across runs. FVD compares clip features. PSNR, SSIM and DINO cosine similarity are averaged over future frames and then clips.

## Training cost

For training loops that call `evaluation.training_cost.finish_update()` once per optimizer update, set `AOE_PROFILE_OUTPUT` to a distinct JSON file for each run. The default window starts after 20 updates and covers the next 20 updates. Override it with `AOE_PROFILE_START` and an even `AOE_PROFILE_UPDATES`. The profiler records the maximum seconds per update and peak allocated GiB across CUDA ranks. Match the hardware, precision and effective batch size before comparing runs.
