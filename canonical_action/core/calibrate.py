"""Downstream anisotropic calibration (spec §12).

Solves for the env-alignment (R, S) that maps dimensionless canonical-frame model
deltas to physical deltas in an unknown new base frame {B'} (spec §12.1):

    write-form B:   Δp_r = S · R · Δp_m        (S = diag(sx, sy, sz))
                    ΔR_r = R · ΔR_m · R^T

Unknowns = R(3 DoF) + S(3 DoF) = 6 DoF.  Translation origin is differenced away
(delta dividend), so it is *not* calibrated (spec §12.1).

Solver = alternating minimization (spec §12.4): each sub-problem has a closed form
(Kabsch for R, per-axis 1-D least squares for S); the isotropic case is the
Umeyama single-scalar special case.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, asdict
from pathlib import Path

import numpy as np

from .geometry import rot6d_decode


# --------------------------------------------------------------------------- #
# §12.3 observability / rank check
# --------------------------------------------------------------------------- #
def observability_rank(dp_model: np.ndarray, tol: float = 1e-8) -> int:
    """rank of M = [Δp_m_1 ... Δp_m_N] (3xN). Must be 3 to fully solve R,S (§12.3)."""
    M = np.asarray(dp_model, dtype=np.float64).T  # (3, N)
    s = np.linalg.svd(M, compute_uv=False)
    return int(np.sum(s > tol * s[0])) if s[0] > 0 else 0


def check_observable(dp_model: np.ndarray) -> None:
    """Raise if the calibration set is rank-deficient (collinear/coplanar)."""
    r = observability_rank(dp_model)
    if r < 3:
        raise ValueError(
            f"Calibration ill-posed: rank(M)={r} < 3. Action directions must span "
            f"full 3D (front/back + left/right + up/down). See spec §12.3."
        )


# --------------------------------------------------------------------------- #
# §12.4 anisotropic Procrustes (alternating minimization)
# --------------------------------------------------------------------------- #
def _solve_R_kabsch(dp_model: np.ndarray, target: np.ndarray, weights: np.ndarray | None) -> np.ndarray:
    """Kabsch with reflection guard. Returns R minimizing ||target - R·dp_model||."""
    Pm = np.asarray(dp_model, dtype=np.float64)  # (N,3)
    Tg = np.asarray(target, dtype=np.float64)     # (N,3)
    if weights is not None:
        w = np.asarray(weights, dtype=np.float64).reshape(-1, 1)
        H = (Pm * w).T @ Tg
    else:
        H = Pm.T @ Tg  # (3,3) = Σ_i dp_m_i · target_i^T
    U, _, Vt = np.linalg.svd(H)
    V = Vt.T
    d = np.sign(np.linalg.det(V @ U.T))
    return V @ np.diag([1.0, 1.0, d]) @ U.T


def _solve_S_axiswise(dp_model: np.ndarray, dp_real: np.ndarray, R: np.ndarray,
                      weights: np.ndarray | None) -> np.ndarray:
    """Per-axis 1-D least squares for S=diag given fixed R (spec §12.4 step b)."""
    RM = (R @ dp_model.T)            # (3, N), rows = axes
    real = dp_real.T                  # (3, N)
    if weights is not None:
        w = np.asarray(weights, dtype=np.float64).reshape(1, -1)
    else:
        w = np.ones((1, RM.shape[1]))
    num = np.sum(w * real * RM, axis=1)
    den = np.sum(w * RM * RM, axis=1)
    den = np.where(den > 1e-12, den, 1e-12)
    return num / den  # (sx, sy, sz)


@dataclass
class CalibResult:
    R: np.ndarray
    S: np.ndarray            # diagonal 3x3
    n_iter: int
    residual: float          # mean ||Δp_r - S·R·Δp_m|| over calibration set
    rank: int

    @property
    def s_diag(self) -> np.ndarray:
        return np.diag(self.S)


def calibrate_anisotropic(
    dp_model: np.ndarray,
    dp_real: np.ndarray,
    weights: np.ndarray | None = None,
    max_iter: int = 100,
    tol: float = 1e-14,
    check_rank: bool = True,
) -> CalibResult:
    """Solve (R, S) for  Δp_r = S·R·Δp_m  by alternating minimization (spec §12.4).

    Args:
        dp_model: (N,3) dimensionless model-side translation deltas.
        dp_real:  (N,3) physical translation deltas in {B'} (meters, expert truth).
    """
    Pm = np.asarray(dp_model, dtype=np.float64)
    Pr = np.asarray(dp_real, dtype=np.float64)
    assert Pm.shape == Pr.shape and Pm.shape[1] == 3, "expect (N,3) arrays"

    rank = observability_rank(Pm)
    if check_rank and rank < 3:
        check_observable(Pm)

    S = np.eye(3)
    R = np.eye(3)
    prev = np.inf
    n_iter = 0
    for n_iter in range(1, max_iter + 1):
        # (a) fix S, solve R via Kabsch on scale-removed targets  target = S^-1 · Δp_r
        s_inv = 1.0 / np.diag(S)
        target = Pr * s_inv  # (N,3), per-axis divide
        R = _solve_R_kabsch(Pm, target, weights)
        # (b) fix R, per-axis 1-D LSQ for S
        s = _solve_S_axiswise(Pm, Pr, R, weights)
        S = np.diag(s)

        resid = float(np.mean(np.linalg.norm(Pr - (S @ R @ Pm.T).T, axis=1)))
        if abs(prev - resid) < tol:
            break
        prev = resid

    residual = float(np.mean(np.linalg.norm(Pr - (S @ R @ Pm.T).T, axis=1)))
    return CalibResult(R=R, S=S, n_iter=n_iter, residual=residual, rank=rank)


# --------------------------------------------------------------------------- #
# camera_pixel_dz inverse Jacobian (deploy: (du,dv,dz_norm) -> physical base Δp)
# --------------------------------------------------------------------------- #
def calibrate_jacobian(
    m_model: np.ndarray,
    dp_real: np.ndarray,
    ridge: float = 1e-6,
    check_rank: bool = True,
) -> tuple[np.ndarray, float, float]:
    """Fit the constant 3x3 inverse Jacobian J_inv:  dp_real ≈ J_inv @ m_model.

    m_model: (N,3) camera-observation deltas (du, dv, dz_norm) from the model.
    dp_real: (N,3) physical base-frame deltas (meters, expert truth).

    Closed-form ridge least squares:
        J_inv = (dp_real^T @ M) @ inv(M^T @ M + ridge*I)
    Unlike the base-delta S·R (SO3 x diag, 6 DoF), J_inv is a general 3x3 (9 DoF):
    the pixel/depth->base map is non-orthogonal (perspective + camera tilt).

    Returns (J_inv(3,3), residual_mean_m, cond). The Δz column is only observable
    if the calibration moves excite optical-axis motion -- check rank/cond.
    """
    M = np.asarray(m_model, dtype=np.float64)
    P = np.asarray(dp_real, dtype=np.float64)
    assert M.shape == P.shape and M.shape[1] == 3, "expect (N,3) arrays"
    if check_rank:
        check_observable(M)
    G = M.T @ M + ridge * np.eye(3)
    J_inv = (P.T @ M) @ np.linalg.inv(G)
    resid = float(np.mean(np.linalg.norm(P - (J_inv @ M.T).T, axis=1)))
    cond = float(np.linalg.cond(J_inv))
    return J_inv, resid, cond


# --------------------------------------------------------------------------- #
# §12.4 rotation-delta cross-check (outlier detection)
# --------------------------------------------------------------------------- #
def rotation_residuals(r6_model: np.ndarray, R: np.ndarray, dR_real: np.ndarray) -> np.ndarray:
    """Per-sample || ΔR_r - R·ΔR_m·R^T ||_F  (spec §12.4). Large => outlier."""
    R = np.asarray(R, dtype=np.float64)
    out = []
    for r6, dR_r in zip(np.asarray(r6_model), np.asarray(dR_real)):
        dR_m = rot6d_decode(r6)
        pred = R @ dR_m @ R.T
        out.append(float(np.linalg.norm(dR_r - pred)))
    return np.asarray(out)


# --------------------------------------------------------------------------- #
# env_align.json contract (spec §13)
# --------------------------------------------------------------------------- #
@dataclass
class EnvAlign:
    R: list
    S: list                                   # [sx, sy, sz]
    convention: str = "writeB_S_dot_R"        # Δp_r = S · R · Δp_m
    solver: str = "anisotropic-procrustes-alt"
    n_calib_samples: int = 0
    rank_check: int = 3
    version: str = "2.0"
    # camera_pixel_dz space: store the constant inverse Jacobian instead of S·R.
    action_space: str = "base_delta_m"        # or "camera_pixel_dz"
    J_inv: list | None = None                 # 3x3, dp_real = J_inv @ (du,dv,dz_norm)
    jacobian_cond: float | None = None

    @classmethod
    def from_result(cls, res: CalibResult, n_samples: int) -> "EnvAlign":
        return cls(
            R=np.asarray(res.R).tolist(),
            S=list(np.diag(res.S)),
            n_calib_samples=int(n_samples),
            rank_check=int(res.rank),
        )

    @classmethod
    def from_jacobian(cls, J_inv: np.ndarray, n_samples: int, cond: float,
                      rank: int = 3) -> "EnvAlign":
        """Build a camera_pixel_dz EnvAlign from a fitted inverse Jacobian."""
        return cls(
            R=np.eye(3).tolist(),
            S=[1.0, 1.0, 1.0],
            convention="jacobian_cam2base",
            solver="ridge-least-squares",
            n_calib_samples=int(n_samples),
            rank_check=int(rank),
            action_space="camera_pixel_dz",
            J_inv=np.asarray(J_inv, dtype=np.float64).tolist(),
            jacobian_cond=float(cond),
        )

    def matrices(self) -> tuple[np.ndarray, np.ndarray]:
        return np.asarray(self.R, dtype=np.float64), np.diag(np.asarray(self.S, dtype=np.float64))

    def jacobian(self) -> np.ndarray:
        if self.J_inv is None:
            raise ValueError("this EnvAlign has no J_inv (not a camera_pixel_dz calibration)")
        return np.asarray(self.J_inv, dtype=np.float64).reshape(3, 3)

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(asdict(self), indent=2, ensure_ascii=False))

    @classmethod
    def load(cls, path: str | Path) -> "EnvAlign":
        return cls(**json.loads(Path(path).read_text()))
