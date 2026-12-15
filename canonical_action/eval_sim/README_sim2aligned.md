# From simulation dumps to aligned LeRobot episodes

The [episode writer](dump_io.py) records synchronized RGB observations, end-effector poses and optional camera matrices. Use an external camera with OpenCV intrinsics and world-to-camera extrinsics expressed in the same frame as the pose. Keep each source task and episode separate from any held-out evaluation data.

In the LIBERO environment, render a subset of recorded demonstrations.

```bash
python -m canonical_action.eval_sim.dumpers.dump_libero \
  --suite libero_90 --demo-root "$LIBERO_DATASETS" --max-tasks 1 \
  --num-demos 5 --with-calib --state-replay --dump-root runs/dumps
```

The resulting `ep_*.npz` files can be moved to an environment with NumPy, SciPy, pandas, PyArrow and PyAV. Run the converter, camera-scale estimate and per-task normalization from the repository root.

```bash
DUMP=runs/dumps OUT=runs/aligned CAMERA_SCALE_JSON=runs/camera_scale.json \
  NORM_DIR=runs/norm bash canonical_action/eval_sim/shells/build_sim_aligned.sh
```

The converter creates a task directory with `meta/info.json`, Parquet episodes and MP4 views. The default scale estimate needs at least 10 valid projected pairs per task. If it reports `insufficient_projected_pairs`, check the calibration and include more motion or use a smaller `STRIDE`.

For the dataset conversion stage alone, run `python -m canonical_action.data.sim2aligned --dump-root runs/dumps --out-root runs/aligned`. For a new robot dataset, use [the 12D geometry functions](../README.md) to build the action and start-state records required by the root training manifest.
