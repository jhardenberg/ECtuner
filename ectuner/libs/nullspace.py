"""
Deterministic solver for the 1D (global) tuning cost.

The 1D cost is a weighted sum of squared biases, linear in the parameter changes, plus a
quadratic penalty, inside box bounds. Its minimum can therefore be computed directly, as a
bounded linear least-squares problem, with no random search and no seed.

When the minimum is not a single point (few targets, many parameters, no penalty) the
solution returned is the one that leaves the parameters closest to their reference values.

Pure NumPy / SciPy: no logger and no configuration object, so that the functions can be
reused outside the tuner classes.
"""
from typing import Any, Dict, Optional, Sequence, Tuple

import numpy as np
from scipy.optimize import lsq_linear

RTOL = 1e-6     # singular values below RTOL * (largest one) are treated as zero
HOLD = 1e5      # weight, relative to the cost rows, of the rows that keep an earlier stage
_BTOL = 1e-12   # relative tolerance of "inside the bounds"

Held = Tuple[np.ndarray, np.ndarray, np.ndarray]


def _rank(sigma: np.ndarray, rtol: float) -> int:
    """Numerical rank from the singular values (sorted, largest first)."""
    if sigma.size == 0 or sigma[0] <= 0:
        return 0
    return int(np.sum(sigma > rtol * sigma[0]))


def null_space(G: np.ndarray, rtol: float = RTOL) -> Tuple[np.ndarray, np.ndarray, int]:
    """
    Basis of the parameter changes that leave a set of targets unchanged.

    Args:
        G: Sensitivity matrix, one row per target and one column per parameter.
        rtol: Singular values below ``rtol`` times the largest are treated as zero.

    Returns:
        ``Z`` (orthonormal columns, ``G @ Z = 0``), the singular values of ``G`` and its
        numerical rank. ``Z`` has ``n_parameters - rank`` columns.
    """
    G = np.atleast_2d(np.asarray(G, dtype=float))
    _, sigma, Vt = np.linalg.svd(G)
    rank = _rank(sigma, rtol)
    return Vt[rank:].T, sigma, rank


def _hold(A: np.ndarray, value: np.ndarray, rtol: float) -> Held:
    """
    Rewrites the condition ``A @ z = value`` with orthonormal rows.

    Redundant rows (for instance net_toa = rsnt + rlnt) are merged.

    Returns:
        ``V``, ``r`` and ``N``: ``V @ z = r`` is the same condition, and the columns of ``N``
        span the directions it leaves free.
    """
    U, sigma, Vt = np.linalg.svd(A, full_matrices=True)
    k = _rank(sigma, rtol)
    return Vt[:k], (U[:, :k].T @ value) / sigma[:k], Vt[k:].T


def _in_box(z: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> bool:
    tol = _BTOL * (1.0 + np.maximum(np.abs(lo), np.abs(hi)))
    return bool(np.all(z >= lo - tol) and np.all(z <= hi + tol))


def _polish(z: np.ndarray, A: np.ndarray, b: np.ndarray, held: Held,
            lo: np.ndarray, hi: np.ndarray, rtol: float) -> np.ndarray:
    """
    Makes a weighted bounded solution satisfy the held condition exactly.

    The variables the bounded solver left at a bound stay there; the others are solved again
    with the held rows as equalities. The result is kept only if it is inside the bounds and
    not worse than the input.
    """
    V, r, _ = held
    tol = 1e-9 * (1.0 + np.maximum(np.abs(lo), np.abs(hi)))
    at_lo, at_hi = z - lo <= tol, hi - z <= tol
    free = ~(at_lo | at_hi)
    if not free.any():
        return z
    cand = np.where(at_lo, lo, hi)
    Af, bf = A[:, free], b - A[:, ~free] @ cand[~free]
    rhs = r - V[:, ~free] @ cand[~free]
    Vf, rf, Nf = _hold(V[:, free], rhs, rtol)
    zf = Vf.T @ rf
    if Nf.shape[1]:
        zf = zf + Nf @ np.linalg.lstsq(Af @ Nf, bf - Af @ zf, rcond=rtol)[0]
    cand[free] = zf
    exact = np.linalg.norm(V @ cand - r) <= 1e-9 * (1.0 + np.linalg.norm(r))
    cost_old, cost_new = np.sum((A @ z - b) ** 2), np.sum((A @ cand - b) ** 2)
    if exact and _in_box(cand, lo, hi) and cost_new <= cost_old * (1.0 + 1e-6) + 1e-12:
        return np.clip(cand, lo, hi)
    return z


def _solve_stage(A: np.ndarray, b: np.ndarray, lo: np.ndarray, hi: np.ndarray,
                 held: Optional[Held] = None, rtol: float = RTOL) -> Tuple[np.ndarray, bool]:
    """
    Minimises ``|A @ z - b|**2`` inside the bounds, keeping an earlier stage.

    Args:
        A, b: The least-squares problem.
        lo, hi: Bounds on ``z``, with ``lo < hi`` for every component.
        held: Condition from ``_hold`` that the solution has to satisfy, or None.
        rtol: Relative tolerance on the singular values.

    Returns:
        The solution and a flag that is True if the bounds were needed.

    Raises:
        RuntimeError: If the bounded solver does not converge.
    """
    n = A.shape[1]
    z0, N = (np.zeros(n), np.eye(n)) if held is None else (held[0].T @ held[1], held[2])

    # Without the bounds the answer is exact: null-space method
    z = z0
    if N.shape[1]:
        z = z0 + N @ np.linalg.lstsq(A @ N, b - A @ z0, rcond=rtol)[0]
    if _in_box(z, lo, hi):
        return np.clip(z, lo, hi), False

    # With the bounds: bounded-variable least squares; the earlier stage enters as heavy rows
    rows, rhs = A, b
    if held is not None:
        mu = HOLD * max(float(np.linalg.norm(A, 2)), 1.0)
        rows, rhs = np.vstack([A, mu * held[0]]), np.concatenate([b, mu * held[1]])
    sol = lsq_linear(rows, rhs, bounds=(lo, hi), method='bvls', tol=1e-14, max_iter=max(1000, 20 * n))
    if not sol.success:
        raise RuntimeError(f"Bounded least squares did not converge: {sol.message}")
    z = sol.x
    if held is not None:
        z = _polish(z, A, b, held, lo, hi, rtol)
    return z, True


def solve_bvls(
    S: np.ndarray,
    diff: np.ndarray,
    w: np.ndarray,
    cur: np.ndarray,
    ref: np.ndarray,
    bounds: Sequence[Tuple[float, float]],
    penalty: float = 0.0,
    rtol: float = RTOL,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """
    Exact minimum of the 1D tuning cost inside the bounds.

    The cost is ``sum_t w_t * (diff_t + S_t . c)**2 + penalty * sum_j ((cur_j + c_j - ref_j) / ref_j)**2``
    over the absolute parameter changes ``c``. If several ``c`` give the same minimum, the one
    with the smallest relative distance from the reference values is returned.

    Parameters whose reference value is zero have no relative distance from it: they are
    scaled by their current value, are left out of the penalty (as in the cost above) and, in
    the tie-break, are kept close to their current value.

    Args:
        S: Slopes of the targets, shape (n_targets, n_parameters), per unit absolute change.
        diff: Model minus target for each target, before the change.
        w: Weight of each target, not negative.
        cur: Current parameter values.
        ref: Reference parameter values.
        bounds: (lowest, highest) allowed absolute change of each parameter.
        penalty: Weight of the penalty on the relative distance from the reference.
        rtol: Singular values below ``rtol`` times the largest are treated as zero.

    Returns:
        The absolute changes and a dictionary with ``stage`` ('unique': the minimum is a
        single point; 'closed-form': tie-break with no bound active; 'bounded': tie-break
        with bounds active), ``targets_residual`` (weighted residual norm after the change),
        ``targets_singular_values``, ``targets_rank`` and ``nullspace_dim``.

    Raises:
        ValueError: If the shapes do not match, a weight is negative, a bound is inverted, or
            a parameter has both reference and current value equal to zero.
        RuntimeError: If the bounded solver does not converge.
    """
    S = np.atleast_2d(np.asarray(S, dtype=float))
    diff, w = np.asarray(diff, dtype=float).ravel(), np.asarray(w, dtype=float).ravel()
    cur, ref = np.asarray(cur, dtype=float).ravel(), np.asarray(ref, dtype=float).ravel()
    n = S.shape[1]
    if not (len(diff) == len(w) == S.shape[0]) or not (len(cur) == len(ref) == len(bounds) == n):
        raise ValueError(f"Inconsistent shapes: S {S.shape}, diff {len(diff)}, w {len(w)}, "
                         f"cur {len(cur)}, ref {len(ref)}, bounds {len(bounds)}")
    if np.any(w < 0):
        raise ValueError("Target weights cannot be negative.")
    lo_c = np.array([bd[0] for bd in bounds], dtype=float)
    hi_c = np.array([bd[1] for bd in bounds], dtype=float)
    if np.any(lo_c > hi_c):
        raise ValueError("Each lower bound must not exceed the upper bound.")
    zero_ref = ref == 0
    if np.any(zero_ref & (cur == 0)):
        raise ValueError("A parameter with reference value 0 and current value 0 has no scale: freeze it.")

    # z: relative distance from the reference after the change (from the current value if ref = 0)
    scale = np.where(zero_ref, cur, ref)
    d = np.where(zero_ref, 0.0, (cur - ref) / scale)
    z_a, z_b = d + lo_c / scale, d + hi_c / scale
    z_lo, z_hi = np.minimum(z_a, z_b), np.maximum(z_a, z_b)

    sw = np.sqrt(w)
    G = sw[:, None] * S * scale                   # weighted residual after the change = G @ z + h
    h = sw * (diff - S @ (scale * d))
    A, b = G, -h
    if penalty > 0:
        A = np.vstack([G, np.sqrt(penalty) * np.eye(n)[~zero_ref]])
        b = np.concatenate([-h, np.zeros(int(np.sum(~zero_ref)))])

    # Parameters whose bounds leave no room are set aside
    fixed = z_hi - z_lo <= 0
    z = z_lo.copy()
    stage = 'unique'
    if not fixed.all():
        Av, bv = A[:, ~fixed], b - A[:, fixed] @ z_lo[fixed]
        lo_v, hi_v = z_lo[~fixed], z_hi[~fixed]
        zv, bounded = _solve_stage(Av, bv, lo_v, hi_v, rtol=rtol)
        if _rank(np.linalg.svd(Av, compute_uv=False), rtol) < Av.shape[1]:
            # The minimum is not a single point: among its points, the closest to the reference
            held = _hold(Av, Av @ zv, rtol)
            zv, bounded_tie = _solve_stage(np.eye(Av.shape[1]), np.zeros(Av.shape[1]), lo_v, hi_v, held, rtol)
            stage = 'bounded' if (bounded or bounded_tie) else 'closed-form'
        z[~fixed] = zv

    changes = np.clip(scale * (z - d), lo_c, hi_c)
    sigma = np.linalg.svd(G, compute_uv=False)
    rank = _rank(sigma, rtol)
    info = {
        'stage': stage,
        'targets_residual': float(np.linalg.norm(G @ z + h)),
        'targets_singular_values': [float(s) for s in sigma],
        'targets_rank': rank,
        'nullspace_dim': n - rank,
    }
    return changes, info
