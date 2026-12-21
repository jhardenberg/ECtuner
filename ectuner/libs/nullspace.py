"""
Deterministic solvers for the tuning costs.

The 1D cost is a weighted sum of squared biases, linear in the parameter changes, plus a
quadratic penalty, inside box bounds. The 2D cost with the squared-error metric ('l2') has
the same form, with one term per grid cell. The minimum can therefore be computed directly,
as a bounded linear least-squares problem, with no random search and no seed.

When the minimum is not a single point (few targets, many parameters, no penalty) the
solution returned is the one that leaves the parameters closest to their reference values.

Some targets can be held exactly: they are solved first, on their own (level 1), and the
remaining cost is then minimised only along the parameter changes that leave them
unchanged (level 2), i.e. in their null space. In 2D the targets held are the area means of
the variables, and level 2 is the spatial cost: the mean first, then the pattern.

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


def _solve_levels(levels: Sequence[Tuple[np.ndarray, np.ndarray]], z_lo: np.ndarray, z_hi: np.ndarray,
                  rtol: float = RTOL) -> Tuple[np.ndarray, str, List[int], List[Tuple[int, float, np.ndarray]]]:
    """
    Minimises a sequence of least-squares problems in strict priority order, inside bounds.

    Level ``k`` is ``min |A_k @ z - b_k|**2``. Each level only chooses among the points that
    are equally good for the earlier ones. If the last level still leaves a choice, the point
    with the smallest ``|z|`` is taken.

    Args:
        levels: ``(A_k, b_k)`` for each level, first priority first. A level with no rows
            is skipped.
        z_lo, z_hi: Bounds on ``z``.
        rtol: Relative tolerance on the singular values.

    Returns:
        The solution, the stage ('unique': the levels determine a single point;
        'closed-form': smallest ``|z|`` with no bound active; 'bounded': smallest ``|z|``
        with bounds active), for each level the number of independent conditions held once it
        is solved (cumulative), and the nearly redundant directions given up: for each one the
        level (from 1), the ratio of its singular value to the largest of that level and the
        combination of the rows of the level (see ``_hold``).

    Raises:
        RuntimeError: If the bounded solver does not converge.
    """
    # Parameters whose bounds leave no room are set aside
    fixed = z_hi - z_lo <= 0
    z = z_lo.copy()
    stage = 'unique'
    ranks = [0] * len(levels)
    found: List[Tuple[int, float, np.ndarray]] = []
    if not fixed.all():
        lo_v, hi_v = z_lo[~fixed], z_hi[~fixed]
        nv = len(lo_v)
        zv, held, bounded = np.clip(np.zeros(nv), lo_v, hi_v), None, False
        for i, (Ak, bk) in enumerate(levels):
            if Ak.shape[0] == 0:
                ranks[i] = ranks[i - 1] if i else 0
                continue
            Av, bv = Ak[:, ~fixed], bk - Ak[:, fixed] @ z_lo[fixed]
            zv, used_bounds = _solve_stage(Av, bv, lo_v, hi_v, held, rtol)
            given_up: Dropped = []
            held = _hold(Av, Av @ zv, rtol, prior=held, dropped=given_up)   # what this level reached is kept
            found += [(i + 1, ratio, u) for ratio, u in given_up]
            bounded = bounded or used_bounds
            ranks[i] = held[0].shape[0]
        if held is None or held[2].shape[1] > 0:
            # The minimum is not a single point: among its points, the closest to the reference
            zv, used_bounds = _solve_stage(np.eye(nv), np.zeros(nv), lo_v, hi_v, held, rtol)
            stage = 'bounded' if (bounded or used_bounds) else 'closed-form'
        z[~fixed] = zv
    return z, stage, ranks, found


def _relative(cur: np.ndarray, ref: np.ndarray, bounds: Sequence[Tuple[float, float]]
              ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Change of variable from absolute changes ``c`` to ``z``, the relative distance from the
    reference after the change (from the current value where the reference is zero):
    ``c = scale * (z - d)``.

    Returns:
        ``scale``, ``d``, the bounds on ``z`` (low, high), the bounds on ``c`` (low, high)
        and the flags of the parameters whose reference is zero.

    Raises:
        ValueError: If a bound is inverted, or a parameter has both reference and current
            value equal to zero.
    """
    lo_c = np.array([bd[0] for bd in bounds], dtype=float)
    hi_c = np.array([bd[1] for bd in bounds], dtype=float)
    if np.any(lo_c > hi_c):
        raise ValueError("Each lower bound must not exceed the upper bound.")
    zero_ref = ref == 0
    if np.any(zero_ref & (cur == 0)):
        raise ValueError("A parameter with reference value 0 and current value 0 has no scale: freeze it.")
    scale = np.where(zero_ref, cur, ref)
    d = np.where(zero_ref, 0.0, (cur - ref) / scale)
    z_a, z_b = d + lo_c / scale, d + hi_c / scale
    return scale, d, np.minimum(z_a, z_b), np.maximum(z_a, z_b), lo_c, hi_c, zero_ref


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
    # z: relative distance from the reference after the change (from the current value if ref = 0)
    scale, d, z_lo, z_hi, lo_c, hi_c, zero_ref = _relative(cur, ref, bounds)

    sw = np.sqrt(w)
    G = sw[:, None] * S * scale                   # weighted residual after the change = G @ z + h
    h = sw * (diff - S @ (scale * d))
    # Level 1: the exact targets. Level 2: the other targets and the penalty.
    A, b = G[~exact], -h[~exact]
    if penalty > 0:
        A = np.vstack([A, np.sqrt(penalty) * np.eye(n)[~zero_ref]])
        b = np.concatenate([b, np.zeros(int(np.sum(~zero_ref)))])
    levels = [(G[exact], -h[exact]), (A, b)]

    z, stage, ranks, found = _solve_levels(levels, z_lo, z_hi, rtol)
    exact_rank = ranks[0]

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


def region_mean_rows(sens: np.ndarray, lat: np.ndarray,
                     regions: Sequence[Tuple[float, float]]) -> np.ndarray:
    """
    Area mean of each column of a pixel-level array over latitude bands.

    Args:
        sens: One row per pixel and one column per parameter (or a vector, one value per
            pixel): slopes, or biases.
        lat: Latitude of each pixel, in degrees.
        regions: (south, north) limits of each band, in degrees, both included.

    Returns:
        Array of shape (n_regions, n_columns): the cos(latitude)-weighted mean over the
        pixels of each band.

    Raises:
        ValueError: If the shapes do not match or a band holds no pixel.
    """
    sens = np.asarray(sens, dtype=float)
    sens = sens[:, None] if sens.ndim == 1 else sens
    lat = np.asarray(lat, dtype=float).ravel()
    if len(lat) != sens.shape[0]:
        raise ValueError(f"One latitude per pixel is needed: got {len(lat)} for {sens.shape[0]} pixels.")
    coslat = np.cos(np.deg2rad(lat))
    rows = []
    for low, high in regions:
        weight = np.where((lat >= low) & (lat <= high), coslat, 0.0)
        if weight.sum() <= 0:
            raise ValueError(f"No pixel between latitudes {low} and {high}.")
        rows.append(weight @ sens / weight.sum())
    return np.array(rows)


def compress_rows(A: np.ndarray, r: np.ndarray) -> Tuple[np.ndarray, np.ndarray, float]:
    """
    Replaces a tall least-squares problem by a small one with the same cost.

    Args:
        A: Matrix with one row per residual (for instance per pixel) and one column per
            parameter.
        r: Residual for zero change, one value per row.

    Returns:
        ``R``, ``q`` and ``rest`` such that ``|A @ c + r|**2 == |R @ c + q|**2 + rest**2``
        for every ``c``. ``R`` has at most as many rows as columns.
    """
    A = np.atleast_2d(np.asarray(A, dtype=float))
    r = np.asarray(r, dtype=float).ravel()
    n = A.shape[1]
    if A.shape[0] <= n:
        return A, r, 0.0
    T = np.linalg.qr(np.column_stack([A, r]), mode='r')
    return T[:n, :n], T[:n, n], float(abs(T[n, n]))


def _spatial_levels(n: int, sens: Sequence[np.ndarray], bias: Sequence[np.ndarray], area: Sequence[np.ndarray],
                    w: np.ndarray, alpha: float, exact: np.ndarray,
                    mean_area: Optional[Sequence[np.ndarray]] = None
                    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
    """
    Rows of the 2D cost: the means to hold (level 1) and the cost itself (level 2).

    Returns:
        ``A1``, ``r1``, ``A2``, ``r2`` and ``rest``: the weighted residuals after a change
        ``c`` are ``A1 @ c + r1`` and ``A2 @ c + r2``, and the cost is
        ``|A2 @ c + r2|**2 + rest**2``.
    """
    A1, r1, A2, r2, rest2 = [np.zeros((0, n))], [np.zeros(0)], [np.zeros((0, n))], [np.zeros(0)], 0.0
    for i, (S, b, a, wv, held) in enumerate(zip(sens, bias, area, w, exact)):
        if wv == 0:
            continue
        a_hat = a / a.sum()
        if held:
            m_hat = a_hat if mean_area is None else mean_area[i] / mean_area[i].sum()
            A1.append(np.sqrt(wv) * (m_hat @ S)[None, :])
            r1.append(np.array([np.sqrt(wv) * float(m_hat @ b)]))
        if alpha > 0:
            A2.append(np.sqrt(wv * alpha) * (a_hat @ S)[None, :])
            r2.append(np.array([np.sqrt(wv * alpha) * float(a_hat @ b)]))
        if alpha < 1:
            pix = np.sqrt(wv * (1.0 - alpha) * a_hat)
            R, q, rest = compress_rows(pix[:, None] * S, pix * b)
            A2.append(R)
            r2.append(q)
            rest2 += rest ** 2
    return np.vstack(A1), np.concatenate(r1), np.vstack(A2), np.concatenate(r2), float(np.sqrt(rest2))


def spatial_cost_rows(sens: Sequence[np.ndarray], bias: Sequence[np.ndarray], area: Sequence[np.ndarray],
                      w: Sequence[float], alpha: float = 0.0) -> Tuple[np.ndarray, np.ndarray, float]:
    """
    The 2D cost with the squared-error metric, as a small least-squares problem.

    The cost of a change ``c`` is, summed over the variables ``v``,
    ``w_v * [(1 - alpha) * mean((bias_v + S_v @ c)**2) + alpha * mean(bias_v + S_v @ c)**2]``,
    with area-weighted means over the pixels. The penalty is not included.

    Args:
        sens: For each variable, slopes of shape (n_pixels, n_parameters), per unit absolute
            change. The pixels can differ from one variable to the next.
        bias: For each variable, the bias of each pixel before the change.
        area: For each variable, the weight of each pixel (any normalisation).
        w: Weight of each variable, not negative.
        alpha: Blend between the spatial term (0) and the term on the area mean (1).

    Returns:
        ``A``, ``r`` and ``rest`` such that the cost is ``|A @ c + r|**2 + rest**2``.
    """
    w = np.asarray(w, dtype=float).ravel()
    sens = [np.atleast_2d(np.asarray(S, dtype=float)) for S in sens]
    if not sens:
        raise ValueError("At least one variable is needed.")
    _, _, A, r, rest = _spatial_levels(sens[0].shape[1], sens, bias, area, w, float(alpha),
                                       np.zeros(len(w), dtype=bool))
    return A, r, rest


def solve_spatial(
    sens: Sequence[np.ndarray],
    bias: Sequence[np.ndarray],
    area: Sequence[np.ndarray],
    w: Sequence[float],
    cur: np.ndarray,
    ref: np.ndarray,
    bounds: Sequence[Tuple[float, float]],
    penalty: float = 0.0,
    alpha: float = 0.0,
    exact: Optional[Sequence[bool]] = None,
    mean_area: Optional[Sequence[np.ndarray]] = None,
    rtol: float = RTOL,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """
    Exact minimum of the 2D tuning cost with the squared-error metric, inside the bounds.

    The cost is the one of ``spatial_cost_rows`` plus
    ``penalty * sum_j ((cur_j + c_j - ref_j) / ref_j)**2``, over the absolute parameter
    changes ``c``. If several ``c`` give the same minimum, the one with the smallest relative
    distance from the reference values is returned.

    For the variables flagged in ``exact`` the mean of the bias is solved first (level 1): it
    is brought to zero, or as close to it as the bounds allow, in which case the weights
    decide how the remaining error is shared. The cost, unchanged, is then minimised with the
    level-1 result held (level 2): the mean first, then the pattern.

    Args:
        sens: For each variable, slopes of shape (n_pixels, n_parameters), per unit absolute
            change. The pixels can differ from one variable to the next.
        bias: For each variable, the bias of each pixel before the change.
        area: For each variable, the weight of each pixel in the cost (any normalisation).
        w: Weight of each variable, not negative. Variables with weight 0 are ignored.
        cur: Current parameter values.
        ref: Reference parameter values.
        bounds: (lowest, highest) allowed absolute change of each parameter.
        penalty: Weight of the penalty on the relative distance from the reference.
        alpha: Blend between the spatial term (0) and the term on the area mean (1).
        exact: One flag per variable, True where the mean is held exactly. None: nowhere.
        mean_area: For each variable, the weight of each pixel in the mean that is held, for
            instance cos(latitude) over the globe when ``area`` covers only a region.
            None: the same weights as the cost.
        rtol: Singular values below ``rtol`` times the largest are treated as zero: means that
            are nearly redundant are not held separately, and parameter directions with so
            little leverage on the cost are left to the tie-break.

    Returns:
        The absolute changes and a dictionary with ``stage`` (as in ``solve_bvls``),
        ``targets_singular_values``, ``targets_rank`` and ``nullspace_dim`` (of all the rows
        of the cost, the penalty excluded, per unit relative change). With held means also
        ``exact_residual`` (their weighted residual norm, 0 when they are met),
        ``exact_rank``, ``exact_nullspace_dim`` (the directions left to level 2),
        ``exact_singular_values`` (of the rows of the means) and
        ``spatial_nullspace_singular_values`` (of the level-2 rows along those directions:
        the leverage that is left on the maps). ``rtol`` is recorded. ``dropped`` lists the
        nearly redundant combinations of means given up because of it, as in ``solve_bvls``
        with the variables in place of the targets (level 1: the means held; level 2: the
        means of the cost, only when ``alpha`` is 1). ``dropped_cost_directions`` lists the
        relative leverage of the parameter directions given up in a cost with pixels. Both
        are absent when empty.

    Raises:
        ValueError: If the shapes do not match, a weight is negative, alpha is outside
            [0, 1], a bound is inverted, ``rtol`` is not between 0 and 1, or a parameter has
            both reference and current value equal to zero.
        RuntimeError: If the bounded solver does not converge.
    """
    w = np.asarray(w, dtype=float).ravel()
    cur, ref = np.asarray(cur, dtype=float).ravel(), np.asarray(ref, dtype=float).ravel()
    n = len(cur)
    sens = [np.atleast_2d(np.asarray(S, dtype=float)) for S in sens]
    bias = [np.asarray(b, dtype=float).ravel() for b in bias]
    area = [np.asarray(a, dtype=float).ravel() for a in area]
    if not (len(sens) == len(bias) == len(area) == len(w)) or not (len(ref) == len(bounds) == n):
        raise ValueError(f"Inconsistent sizes: {len(sens)} sens, {len(bias)} bias, {len(area)} area, "
                         f"{len(w)} weights; cur {n}, ref {len(ref)}, bounds {len(bounds)}")
    if mean_area is not None:
        mean_area = [np.asarray(a, dtype=float).ravel() for a in mean_area]
        if len(mean_area) != len(w):
            raise ValueError(f"'mean_area' needs one array per variable: got {len(mean_area)} for {len(w)}.")
    for i, (S, b, a) in enumerate(zip(sens, bias, area)):
        if S.shape != (len(b), n) or len(a) != len(b) or (mean_area is not None and len(mean_area[i]) != len(b)):
            raise ValueError(f"Inconsistent shapes for a variable: sens {S.shape}, bias {len(b)}, "
                             f"area {len(a)}, parameters {n}")
    if np.any(w < 0):
        raise ValueError("Variable weights cannot be negative: flag the means to hold exactly with 'exact'.")
    if not 0.0 <= alpha <= 1.0:
        raise ValueError(f"alpha must lie between 0 and 1: got {alpha}.")
    exact = np.zeros(len(w), dtype=bool) if exact is None else np.asarray(exact, dtype=bool).ravel()
    if len(exact) != len(w):
        raise ValueError(f"'exact' needs one flag per variable: got {len(exact)} for {len(w)} variables.")
    if not 0 < rtol < 1:
        raise ValueError(f"rtol must be between 0 and 1 (got {rtol}).")

    # z: relative distance from the reference after the change (from the current value if ref = 0)
    scale, d, z_lo, z_hi, lo_c, hi_c, zero_ref = _relative(cur, ref, bounds)

    # In terms of z the residual of a pixel is (S * scale) @ z + (bias - (S * scale) @ d)
    sens_z = [S * scale for S in sens]
    bias_z = [b - Sz @ d for b, Sz in zip(bias, sens_z)]
    G1, h1, G2, h2, _ = _spatial_levels(n, sens_z, bias_z, area, w, float(alpha), exact, mean_area)
    A, b = G2, -h2
    if penalty > 0:
        A = np.vstack([A, np.sqrt(penalty) * np.eye(n)[~zero_ref]])
        b = np.concatenate([b, np.zeros(int(np.sum(~zero_ref)))])

    z, stage, ranks, found = _solve_levels([(G1, -h1), (A, b)], z_lo, z_hi, rtol)

    changes = np.clip(scale * (z - d), lo_c, hi_c)
    sigma = np.linalg.svd(np.vstack([G1, G2]), compute_uv=False)
    rank = _rank(sigma, rtol)
    info = {
        'stage': stage,
        'targets_singular_values': [float(s) for s in sigma],
        'targets_rank': rank,
        'nullspace_dim': n - rank,
        'rtol': float(rtol),
    }
    # Level 1 has one row per held mean. Level 2 has one row per variable only when the cost
    # is made of means alone (alpha = 1); with pixels its rows are not targets.
    used = np.flatnonzero(w != 0)
    means_only = [used[exact[used]], used if alpha >= 1 else np.zeros(0, dtype=int)]
    dropped = _dropped_targets(found, means_only, np.sqrt(w))
    if dropped:
        info['dropped'] = dropped
    if alpha < 1:
        weak = [float(ratio) for level, ratio, _ in found if level == 2]
        if weak:
            info['dropped_cost_directions'] = weak
    if exact.any():
        Z, sigma1, _ = null_space(G1, rtol)
        info['exact_residual'] = float(np.linalg.norm(G1 @ z + h1))
        info['exact_rank'] = ranks[0]
        info['exact_nullspace_dim'] = n - ranks[0]
        info['exact_singular_values'] = [float(s) for s in sigma1]
        info['spatial_nullspace_singular_values'] = (
            [float(s) for s in np.linalg.svd(G2 @ Z, compute_uv=False)] if Z.shape[1] and G2.shape[0] else [])
    return changes, info
