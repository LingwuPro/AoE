"""Gold-standard self-tests for the Canonical Action Pipeline.

Mirrors the spec's own acceptance criteria:
    * §6  invertibility: abs -> delta -> self-norm -> (R=S=I) -> abs == original (<1e-6)
    * §12.6 numerical calibration: solve (R,S) from synthetic pairs, err ~1e-16
    * §12.3 observability: full-rank PASS, collinear -> rank 1 degeneracy
    * §12.2 3-orthogonal sufficiency
    * §3 rot6d round-trip

Run:  python -m canonical_action.tests
"""

from __future__ import annotations

import numpy as np
from scipy.spatial.transform import Rotation

from ..core import calibrate as cal
from ..core import geometry as geo
from ..core import normalize as nz
from ..core import pipeline as pl
from ..data import build_norm as bn
from ..data.libero_rotation import rotvec_to_euler

rng = np.random.default_rng(0)


def random_rotation() -> np.ndarray:
    A = rng.standard_normal((3, 3))
    Q, R = np.linalg.qr(A)
    Q = Q @ np.diag(np.sign(np.diag(R)))
    if np.linalg.det(Q) < 0:
        Q[:, 0] = -Q[:, 0]
    return Q


def random_pose() -> np.ndarray:
    return geo.make_se3(random_rotation(), rng.standard_normal(3))


# --------------------------------------------------------------------------- #
def test_rot6d_roundtrip():
    for _ in range(200):
        R = random_rotation()
        Rr = geo.rot6d_decode(geo.rot6d_encode(R))
        assert np.allclose(R, Rr, atol=1e-12), "rot6d round-trip failed"
        assert geo.is_rotation(Rr)
    print("[PASS] §3 rot6d decode(encode(R)) == R")


def test_libero_rotvec_to_aligned_euler():
    """LIBERO rotvec -> aligned Euler -> SO(3) preserves every absolute frame."""
    rotvec = np.array(
        [[3.05, 0.05, -0.02], [2.7, -0.3, 0.2], [1.8, 0.7, -0.4], [0.6, -0.8, 1.1]],
        dtype=np.float64,
    )
    euler = rotvec_to_euler(rotvec)
    expected = Rotation.from_rotvec(rotvec).as_matrix()
    decoded = Rotation.from_euler("xyz", euler).as_matrix()
    assert np.allclose(decoded, expected, atol=1e-12)
    print("[PASS] LIBERO axis-angle converts exactly into the aligned Euler contract")


def test_invertibility_identity():
    """§6 gold standard: full forward then reverse with R=S=I rebuilds T_end."""
    max_err = 0.0
    for _ in range(500):
        T0, T1 = random_pose(), random_pose()
        g = float(rng.integers(0, 2))
        a = geo.abs_pair_to_delta(T0, T1, g)
        # self-norm with scale_s; deploy cancels it (test uses scale_s=1, per §10 note)
        a_n = nz.self_normalize(a, scale_s=1.0)
        T_rebuild, g_rb = geo.delta_to_abs(a_n, T0, np.eye(3), np.eye(3))
        max_err = max(max_err, float(np.max(np.abs(T_rebuild - T1))))
        assert abs(g_rb - g) < 1e-12
    assert max_err < 1e-6, f"invertibility err {max_err:.2e} >= 1e-6"
    print(f"[PASS] §6 invertibility (R=S=I): max err {max_err:.2e} < 1e-6")


def test_scale_cancels_in_norm_then_calib():
    """self_normalize by any scale, then S absorbs it back during calibration."""
    T0, T1 = random_pose(), random_pose()
    a = geo.abs_pair_to_delta(T0, T1, 1.0)
    a_n = nz.self_normalize(a, scale_s=7.3)
    # model-side dp is scaled by 1/7.3; an isotropic S=7.3*I rebuilds physical dp
    dp_phys, _ = geo.delta_to_abs(a_n, T0, np.eye(3), 7.3 * np.eye(3))
    assert np.allclose(dp_phys[:3, 3], T1[:3, 3], atol=1e-9)
    print("[PASS] §4/§12 scale washes out in norm, restored by S")


def test_fixed_metric_scale_preserves_equal_lengths():
    """Fixed-metric norm makes equal metric move lengths equal across sources."""
    unit_m = nz.fixed_metric_scale(0.10)
    a1 = np.zeros(10)
    a2 = np.zeros(10)
    a1[:3] = np.array([0.03, 0.04, 0.00])
    a2[:3] = np.array([0.00, 0.00, -0.05])
    n1 = nz.self_normalize(a1, unit_m)
    n2 = nz.self_normalize(a2, unit_m)
    assert np.isclose(np.linalg.norm(n1[:3]), 0.5)
    assert np.isclose(np.linalg.norm(n2[:3]), 0.5)

    scale_s, unit_px = nz.geometric_metric_scale(px_per_m=800.0, unit_m=0.10)
    assert np.isclose(scale_s, unit_m)
    assert np.isclose(unit_px, 80.0)
    print("[PASS] §4.4 fixed/geometric unit: equal metric lengths -> equal norm lengths")


def test_geometric_px_preserves_equal_image_lengths():
    """geometric-px makes equal image lengths equal even when metric length differs."""
    unit_px = 80.0
    px_per_m_a = 800.0
    px_per_m_b = 1600.0
    scale_a, implied_m_a = nz.geometric_pixel_scale(px_per_m_a, unit_px)
    scale_b, implied_m_b = nz.geometric_pixel_scale(px_per_m_b, unit_px)
    assert np.isclose(implied_m_a, 0.10)
    assert np.isclose(implied_m_b, 0.05)

    # Both moves are 40 px in their own image, but camera B needs half the meters.
    a = np.zeros(10)
    b = np.zeros(10)
    a[:3] = np.array([40.0 / px_per_m_a, 0.0, 0.0])
    b[:3] = np.array([40.0 / px_per_m_b, 0.0, 0.0])
    a_norm = nz.self_normalize(a, scale_a)
    b_norm = nz.self_normalize(b, scale_b)
    assert np.isclose(np.linalg.norm(a_norm[:3]), 0.5)
    assert np.isclose(np.linalg.norm(b_norm[:3]), 0.5)
    print("[PASS] geometric-px: equal image lengths -> equal norm lengths")


def test_camera_scale_manifest_lookup():
    task = bn.lr.TaskRef("emb", "task", None)
    manifest = {
        "default": {"px_per_m": 100.0},
        "tasks": {"emb__task": {"box_px": 96.0, "ref_m": 0.08}},
    }
    px_per_m, meta, key = bn._lookup_camera_scale(manifest, task)
    assert key == "emb__task"
    assert np.isclose(px_per_m, 1200.0)
    assert np.isclose(meta["px_per_m"], 1200.0)
    print("[PASS] geometric-px camera-scale manifest lookup")


def test_anisotropic_calibration():
    """§12.6: recover random (R, S=diag) from synthetic dimensionless/physical pairs."""
    R_gt = random_rotation()
    S_gt = np.diag(rng.uniform(0.3, 3.0, size=3))
    N = 24
    dp_model = rng.standard_normal((N, 3))            # dimensionless
    dp_real = (S_gt @ R_gt @ dp_model.T).T            # physical = S·R·dp_m
    res = cal.calibrate_anisotropic(dp_model, dp_real)
    err_R = float(np.max(np.abs(res.R - R_gt)))
    err_S = float(np.max(np.abs(np.diag(res.S) - np.diag(S_gt))))
    assert err_R < 1e-9 and err_S < 1e-9, f"R err {err_R:.1e}, S err {err_S:.1e}"
    # zero-shot cross-scale reconstruction
    recon = (res.S @ res.R @ dp_model.T).T
    rec_err = float(np.max(np.abs(recon - dp_real)))
    assert rec_err < 1e-9
    print(f"[PASS] §12.6 aniso calib: R err {err_R:.1e}, S err {err_S:.1e}, recon {rec_err:.1e}")


def test_three_orthogonal_sufficiency():
    """§12.2: 3 orthogonal samples fully determine (R, S)."""
    R_gt, S_gt = random_rotation(), np.diag([0.5, 1.7, 2.3])
    dp_model = np.eye(3)                                # 3 orthogonal directions
    dp_real = (S_gt @ R_gt @ dp_model.T).T
    res = cal.calibrate_anisotropic(dp_model, dp_real)
    assert np.max(np.abs(res.R - R_gt)) < 1e-9
    assert np.max(np.abs(np.diag(res.S) - np.diag(S_gt))) < 1e-9
    assert res.rank == 3
    print("[PASS] §12.2 three orthogonal samples sufficient (R,S solvable)")


def test_observability():
    """§12.3: full-rank ok; collinear -> rank 1 -> raises."""
    full = rng.standard_normal((10, 3))
    assert cal.observability_rank(full) == 3
    collinear = np.outer(rng.standard_normal(10), np.array([1.0, 2.0, -1.0]))
    assert cal.observability_rank(collinear) == 1
    try:
        cal.calibrate_anisotropic(collinear, collinear, check_rank=True)
    except ValueError:
        print("[PASS] §12.3 observability: full-rank=3, collinear rank=1 rejected")
        return
    raise AssertionError("collinear set should have been rejected")


def _valid_camera():
    """A camera (K, world->cam E) that keeps small workspace poses in front of it."""
    K = np.array([[600.0, 0.0, 320.0],
                  [0.0, 600.0, 240.0],
                  [0.0, 0.0, 1.0]])
    E = geo.make_se3(random_rotation(), np.array([0.0, 0.0, 3.0]))  # t_z=3 -> z>0
    return K, E


def test_camera_rot_frame_roundtrip():
    """Point 1 (CE): rot_frame='camera' label inverts exactly back to base SO(3).

    Forward expresses the increment in the camera frame (dR_cam = R_wc dR R_wc^T);
    delta_to_abs with R_cam=E must undo it (R_cam^T dR_cam R_cam) and rebuild R_end.
    Also checks the legacy rot_frame='base' path is unchanged, and that translation
    round-trips through camera_delta_to_base_exact.
    """
    max_rot_err = 0.0
    max_trans_err = 0.0
    for _ in range(300):
        T0, T1 = random_pose(), random_pose()
        # shrink translation so both endpoints stay well in front of the camera
        T0[:3, 3] *= 0.2
        T1[:3, 3] *= 0.2
        g = float(rng.integers(0, 2))
        K, E = _valid_camera()
        R_wc = E[:3, :3]

        # --- camera-frame rotation label is exactly R_wc dR R_wc^T -------------
        a_cam = geo.abs_pair_to_camera_delta(T0, T1, g, K, E, rot_frame="camera")
        dR_label = geo.rot6d_decode(a_cam[3:9])
        dR_base = T1[:3, :3] @ T0[:3, :3].T
        assert np.allclose(dR_label, R_wc @ dR_base @ R_wc.T, atol=1e-9)

        # --- deploy inverts camera-frame rotation back to base, rebuilds R_end --
        # J_inv is unused for the rotation check; pass identity (translation block
        # is validated separately via the exact back-projection below).
        T_rb, g_rb = geo.delta_to_abs(
            a_cam, T0, J_inv=np.eye(3), action_space="camera_pixel_dz",
            R_cam=E, rot_frame="camera")
        max_rot_err = max(max_rot_err, float(np.max(np.abs(T_rb[:3, :3] - T1[:3, :3]))))
        assert abs(g_rb - g) < 1e-12

        # --- legacy base-frame rotation label stays base-frame ------------------
        a_base = geo.abs_pair_to_camera_delta(T0, T1, g, K, E, rot_frame="base")
        assert np.allclose(geo.rot6d_decode(a_base[3:9]), dR_base, atol=1e-9)

        # --- translation round-trips exactly through the calibrated inverse -----
        dp = geo.camera_delta_to_base_exact(
            a_cam[0], a_cam[1], a_cam[2], T0[:3, 3], K, E)
        max_trans_err = max(max_trans_err, float(np.max(np.abs(dp - (T1[:3, 3] - T0[:3, 3])))))

    assert max_rot_err < 1e-9, f"camera-frame rot round-trip err {max_rot_err:.2e}"
    assert max_trans_err < 1e-9, f"camera trans round-trip err {max_trans_err:.2e}"
    print(f"[PASS] Point1 CE rot_frame='camera' round-trip: rot {max_rot_err:.1e}, "
          f"trans {max_trans_err:.1e}; legacy 'base' frame preserved")


def test_camera_rot_frame_requires_R_cam():
    """delta_to_abs with rot_frame='camera' must reject a missing R_cam."""
    K, E = _valid_camera()
    T0, T1 = random_pose(), random_pose()
    T0[:3, 3] *= 0.2
    T1[:3, 3] *= 0.2
    a = geo.abs_pair_to_camera_delta(T0, T1, 0.0, K, E, rot_frame="camera")
    try:
        geo.delta_to_abs(a, T0, J_inv=np.eye(3), action_space="camera_pixel_dz",
                         rot_frame="camera")  # no R_cam
    except ValueError:
        print("[PASS] Point1 CE deploy rejects rot_frame='camera' without R_cam")
        return
    raise AssertionError("missing R_cam should have raised ValueError")


def test_pipeline_build_and_deploy():
    """End-to-end §5 build_samples then §6 deploy reconstructs the trajectory."""
    frames = [pl.Frame(T=random_pose(), g=float(i % 2), rgb=f"f{i}") for i in range(6)]
    samples, stats = pl.build_samples([frames], scale_mode="per-source")
    assert len(samples) == 5 and samples[0].a_norm.shape == (10,)
    assert stats.scale_mode == "per-source-self-norm"
    # deploy: with scale_s baked into S, rebuild each next pose from its start
    s = stats.per_source_scale["traj_0"]
    for j, (t0, t1) in enumerate([(i, i + 1) for i in range(5)]):
        T_next, _ = pl.deploy_step(samples[j].a_norm, frames[t0].T, S=s * np.eye(3))
        assert np.allclose(T_next[:3, 3], frames[t1].T[:3, 3], atol=1e-9)
    print("[PASS] §5/§6 pipeline build_samples + deploy_step round-trip")


def main():
    tests = [
        test_rot6d_roundtrip,
        test_libero_rotvec_to_aligned_euler,
        test_invertibility_identity,
        test_scale_cancels_in_norm_then_calib,
        test_fixed_metric_scale_preserves_equal_lengths,
        test_geometric_px_preserves_equal_image_lengths,
        test_camera_scale_manifest_lookup,
        test_anisotropic_calibration,
        test_three_orthogonal_sufficiency,
        test_observability,
        test_camera_rot_frame_roundtrip,
        test_camera_rot_frame_requires_R_cam,
        test_pipeline_build_and_deploy,
    ]
    for t in tests:
        t()
    print("\n=> ALL CANONICAL-ACTION TESTS PASSED")


if __name__ == "__main__":
    main()
