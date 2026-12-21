"""
Deterministic solver for the 1D (global) tuning cost.

The 1D cost is a weighted sum of squared biases, linear in the parameter changes, plus a
quadratic penalty, inside box bounds. Its minimum can therefore be computed directly, as a
bounded linear least-squares problem, with no random search and no seed.

When the minimum is not a single point (few targets, many parameters, no penalty) the
solution returned is the one that leaves the parameters closest to their reference values.

Some targets can be held exactly: they are solved first, on their own (level 1), and the
remaining cost is then minimised only along the parameter changes that leave them
unchanged (level 2), i.e. in their null space.

Pure NumPy / SciPy: no logger and no configuration object, so that the functions can be
reused outside the tuner classes.
"""
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.optimize import lsq_linear

RTOL = 1e-4     # singular values below RTOL * (largest one) are treated as zero (args.bvls_rtol)
_ZERO = 1e-12   # below _ZERO * (largest one) a singular value is exact redundancy, not reported
HOLD = 1e5      # weight, relative to the cost rows, of the rows that keep an earlier stage
_BTOL = 1e-12   # relative tolerance of "inside the bounds"

Held = Tuple[np.ndarray, np.ndarray, np.ndarray]
Dropped = List[Tuple[float, np.ndarray]]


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


def _hold(A: np.ndarray, value: np.ndarray, rtol: float, prior: Optional[Held] = None,
          dropped: Optional[Dropped] = None) -> Held:
    """
    Rewrites the condition ``A @ z = value`` with orthonormal rows.

    Redundant rows (for instance net_toa = rsnt + rlnt) are merged. With ``prior``, a
    condition already held, the new one is added in the directions the prior one leaves
    free, so that the prior one is kept whatever the relative size of the two.

    Rows that are only nearly redundant (a singular value below ``rtol`` times the largest,
    but not zero) are merged too. Each such case is appended to ``dropped``, if given, as
    the ratio of the singular value to the largest one and the combination of the rows of
    ``A`` that is given up.

    Returns:
        ``V``, ``r`` and ``N``: ``V @ z = r`` is the same condition, and the columns of ``N``
        span the directions it leaves free.
    """
    if prior is not None:
        V0, r0, N0 = prior
        Vy, ry, Ny = _hold(A @ N0, value - A @ (V0.T @ r0), rtol, dropped=dropped)
        return np.vstack([V0, Vy @ N0.T]), np.concatenate([r0, ry]), N0 @ Ny
    U, sigma, Vt = np.linalg.svd(A, full_matrices=True)
    k = _rank(sigma, rtol)
    if dropped is not None and k > 0:
        dropped.extend((float(sigma[i] / sigma[0]), U[:, i].copy())
                       for i in range(k, len(sigma)) if sigma[i] > _ZERO * sigma[0])
    return Vt[:k], (U[:, :k].T @ value) / sigma[:k], Vt[k:].T


def _dropped_targets(found: Sequence[Tuple[int, float, np.ndarray]], rows: Sequence[np.ndarray],
                     sw: np.ndarray) -> List[Dict[str, Any]]:
    """
    Describes the nearly redundant directions given up by the solver in terms of the targets.

    Args:
        found: For each case the level (1 or 2), the ratio of the singular value to the
            largest one of that level, and the combination of the rows of the level.
        rows: For each level, the index of the target behind each of its first rows (rows
            after those, the penalty, are not targets).
        sw: Square root of the weight of every target.

    Returns:
        One dictionary per case with ``level``, ``relative_leverage``, ``targets`` (indices)
        and ``coefficients``: the combination of the biases of those targets that is not
        controlled separately, scaled so that the largest coefficient is 1 in size and the
        first one is positive. Targets with a coefficient below 0.05 are left out.
    """
    out = []
    for level, ratio, u in found:
        idx = np.asarray(rows[level - 1], dtype=int)
        coef = u[:len(idx)] * sw[idx]
        top = np.max(np.abs(coef)) if len(coef) else 0.0
        if top <= 0:
            continue
        coef = coef / top
        keep = np.abs(coef) >= 0.05
        coef = coef * np.sign(coef[keep][0])              # first target listed with a plus sign
        out.append({'level': int(level), 'relative_leverage': float(ratio),
                    'targets': [int(i) for i in idx[keep]], 'coefficients': [float(c) for c in coef[keep]]})
    return out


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
    exact: Optional[Sequence[bool]] = None,
    rtol: float = RTOL,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """
    Exact minimum of the 1D tuning cost inside the bounds.

    The cost is ``sum_t w_t * (diff_t + S_t . c)**2 + penalty * sum_j ((cur_j + c_j - ref_j) / ref_j)**2``
    over the absolute parameter changes ``c``. If several ``c`` give the same minimum, the one
    with the smallest relative distance from the reference values is returned.

    Targets flagged in ``exact`` are taken out of that cost and solved first (level 1): they
    are brought to zero, or as close to it as the bounds allow, in which case their weights
    decide how the remaining error is shared. The cost of the other targets and the penalty
    are then minimised with the level-1 result held (level 2).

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
        exact: One flag per target, True for the targets to hold exactly. None: no such target.
        rtol: Singular values below ``rtol`` times the largest are treated as zero: a
            combination of targets with so little leverage is not controlled separately.

    Returns:
        The absolute changes and a dictionary with ``stage`` ('unique': the minimum is a
        single point; 'closed-form': tie-break with no bound active; 'bounded': tie-break
        with bounds active), ``targets_residual`` (weighted residual norm after the change),
        ``targets_singular_values``, ``targets_rank`` and ``nullspace_dim``. With exact
        targets also ``exact_residual`` (their weighted residual norm, 0 when they are met),
        ``exact_rank`` and ``exact_nullspace_dim`` (the directions left to level 2).
        ``rtol`` is recorded, and ``dropped`` lists the nearly redundant combinations of
        targets that were given up because of it (see ``_dropped_targets``); it is absent
        when there is none.

    Raises:
        ValueError: If the shapes do not match, a weight is negative, a bound is inverted,
            ``rtol`` is not between 0 and 1, or a parameter has both reference and current
            value equal to zero.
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
        raise ValueError("Target weights cannot be negative: flag the targets to hold exactly with 'exact'.")
    exact = np.zeros(len(w), dtype=bool) if exact is None else np.asarray(exact, dtype=bool).ravel()
    if len(exact) != len(w):
        raise ValueError(f"'exact' needs one flag per target: got {len(exact)} for {len(w)} targets.")
    if not 0 < rtol < 1:
        raise ValueError(f"rtol must be between 0 and 1 (got {rtol}).")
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
    # Level 1: the exact targets. Level 2: the other targets and the penalty.
    A, b = G[~exact], -h[~exact]
    if penalty > 0:
        A = np.vstack([A, np.sqrt(penalty) * np.eye(n)[~zero_ref]])
        b = np.concatenate([b, np.zeros(int(np.sum(~zero_ref)))])
    levels = [(G[exact], -h[exact]), (A, b)]

    # Parameters whose bounds leave no room are set aside
    fixed = z_hi - z_lo <= 0
    z = z_lo.copy()
    stage = 'unique'
    exact_rank = 0
    found: List[Tuple[int, float, np.ndarray]] = []    # nearly redundant directions given up
    if not fixed.all():
        lo_v, hi_v = z_lo[~fixed], z_hi[~fixed]
        nv = len(lo_v)
        zv, held, bounded = np.clip(np.zeros(nv), lo_v, hi_v), None, False
        for i, (Ak, bk) in enumerate(levels):
            if Ak.shape[0] == 0:
                continue
            Av, bv = Ak[:, ~fixed], bk - Ak[:, fixed] @ z_lo[fixed]
            zv, used_bounds = _solve_stage(Av, bv, lo_v, hi_v, held, rtol)
            given_up: Dropped = []
            held = _hold(Av, Av @ zv, rtol, prior=held, dropped=given_up)   # what this level reached is kept
            found += [(i + 1, ratio, u) for ratio, u in given_up]
            bounded = bounded or used_bounds
            if i == 0:
                exact_rank = held[0].shape[0]
        if held is None or held[2].shape[1] > 0:
            # The minimum is not a single point: among its points, the closest to the reference
            zv, used_bounds = _solve_stage(np.eye(nv), np.zeros(nv), lo_v, hi_v, held, rtol)
            stage = 'bounded' if (bounded or used_bounds) else 'closed-form'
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
        'rtol': float(rtol),
    }
    dropped = _dropped_targets(found, [np.flatnonzero(exact), np.flatnonzero(~exact)], sw)
    if dropped:
        info['dropped'] = dropped
    if exact.any():
        info['exact_residual'] = float(np.linalg.norm(G[exact] @ z + h[exact]))
        info['exact_rank'] = exact_rank
        info['exact_nullspace_dim'] = n - exact_rank
    return changes, info
