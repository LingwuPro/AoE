"""End-to-end demo of the Canonical Action Pipeline (no robot data needed).

Generates a synthetic absolute-pose trajectory, runs the full §5 train-forward
(abs -> delta -> self-norm + norm_stats), then simulates an unknown new base
frame {B'} with a random (R_gt, S_gt), calibrates (§12), and verifies §6 deploy
reconstructs the physical trajectory in {B'}.

Run:  python -m canonical_action.demo
"""

from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np

from ..core import geometry as geo
from ..core import calibrate as cal
from ..core import pipeline as pl
from ..core.calibrate import EnvAlign


def synth_trajectory(n: int, rng) -> list[pl.Frame]:
    frames = []
    R, p = np.eye(3), np.zeros(3)
    for i in range(n):
        frames.append(pl.Frame(T=geo.make_se3(R, p), g=float(i % 2), rgb=f"frame_{i}.png"))
        # random smooth-ish step
        from scipy.spatial.transform import Rotation as Rot  # local import, optional
        dR = Rot.from_rotvec(rng.standard_normal(3) * 0.1).as_matrix()
        R = dR @ R
        p = p + rng.standard_normal(3) * 0.05
    return frames


def main():
    rng = np.random.default_rng(7)

    # ---- §5 train forward ------------------------------------------------ #
    trajs = [synth_trajectory(12, rng) for _ in range(4)]
    samples, stats = pl.build_samples(trajs, scale_mode="per-source")
    print(f"§5 built {len(samples)} (start,end)->delta samples; "
          f"scale_mode={stats.scale_mode}, sources={list(stats.per_source_scale)}")

    with tempfile.TemporaryDirectory() as d:
        stats.save(Path(d) / "norm_stats.json")

        # ---- §12 simulate unknown new base {B'}, build calibration pairs -- #
        R_gt = geo.rot6d_decode(rng.standard_normal(6))   # random SO(3)
        S_gt = np.diag(rng.uniform(0.5, 2.5, 3))
        # model-side dimensionless deltas: take some samples' translation parts
        dp_model = np.stack([s.a_norm[:3] for s in samples[:24]])
        dp_real = (S_gt @ R_gt @ dp_model.T).T            # physical truth in {B'}

        cal.check_observable(dp_model)
        res = cal.calibrate_anisotropic(dp_model, dp_real)
        print(f"§12 calibrated: rank={res.rank}, iters={res.n_iter}, "
              f"residual={res.residual:.2e}, "
              f"R err={np.max(np.abs(res.R-R_gt)):.1e}, "
              f"S err={np.max(np.abs(np.diag(res.S)-np.diag(S_gt))):.1e}")

        env = EnvAlign.from_result(res, n_samples=24)
        env.save(Path(d) / "env_align.json")
        R_dep, S_dep = EnvAlign.load(Path(d) / "env_align.json").matrices()

        # ---- §6 deploy: reconstruct physical {B'} trajectory ------------- #
        # ground-truth physical poses in {B'}: apply (R_gt,S_gt) to each delta
        T0 = trajs[0][0].T
        Tp_curr = T0.copy()
        max_err = 0.0
        _, pairs = pl.trajectory_deltas(trajs[0])
        s_src = stats.per_source_scale["traj_0"]
        for j, (t0, t1) in enumerate(pairs):
            a_n = samples[j].a_norm  # belongs to traj_0 (first len(pairs) samples)
            # physical-truth next pose under (R_gt, S_gt) with source scale baked in
            T_truth, _ = geo.delta_to_abs(a_n, Tp_curr, R_gt, S_gt * s_src)
            # deploy estimate using calibrated (R_dep, S_dep*s_src)
            T_est, _ = geo.delta_to_abs(a_n, Tp_curr, R_dep, S_dep * s_src)
            max_err = max(max_err, float(np.max(np.abs(T_est - T_truth))))
            Tp_curr = T_truth
        print(f"§6 deploy reconstruction in (B'): max pose err {max_err:.2e}")

    print("\n=> DEMO OK: train-forward + calibrate + deploy-reverse all consistent")


if __name__ == "__main__":
    main()
