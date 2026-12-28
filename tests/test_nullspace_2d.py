import os

import numpy as np
import pytest
from scipy.optimize import LinearConstraint, lsq_linear, minimize

from ectuner.libs.nullspace import (compress_rows, null_space, region_mean_rows, solve_bvls,
                                    solve_spatial, spatial_cost_rows)
from ectuner.libs.tuner import Tuner2D

SENS_TL63 = os.path.join(os.path.dirname(__file__), '..', 'data', 'sensitivities', '2D',
                         'sensitivity_TL63_415_1991-2000_2D.nc')
TEMPLATE = os.path.join(os.path.dirname(__file__), '..', 'ectuner', 'templates', 'ectuner_master_config.yml')


def problem(seed=0, n_pix=(60, 55), n=5, inc=10.0):
    """Random 2D problem: pixel-level slopes, biases and areas for two variables."""
    rng = np.random.default_rng(seed)
    ref = rng.uniform(0.5, 2.0, n) * 10.0 ** rng.integers(-4, 3, n)
    cur = ref * (1.0 + rng.uniform(-0.2, 0.2, n))
    sens = [(rng.normal(size=(m, n)) * 4.0 + rng.normal(size=n) * 3.0) / ref for m in n_pix]
    bias = [rng.normal(size=m) * 3.0 + shift for m, shift in zip(n_pix, (1.5, -1.0))]
    area = [rng.uniform(0.2, 1.0, m) for m in n_pix]
    bounds = [(-inc * abs(r), inc * abs(r)) for r in ref]
    return dict(sens=sens, bias=bias, area=area, w=np.array([2.0, 1.0]), cur=cur, ref=ref, bounds=bounds)


def cost(p, c, alpha=0.0, penalty=0.0):
    """The 2D l2 cost, written out as in Tuner2D._objective_function."""
    total = 0.0
    for S, b, a, wv in zip(p['sens'], p['bias'], p['area'], p['w']):
        res = b + S @ c
        total += wv * ((1 - alpha) * np.average(res ** 2, weights=a) + alpha * np.average(res, weights=a) ** 2)
    return total + penalty * np.sum(((p['cur'] + c - p['ref']) / p['ref']) ** 2)


def means(p, c):
    return np.array([np.average(b + S @ c, weights=a) for S, b, a in zip(p['sens'], p['bias'], p['area'])])


def oracle(p, alpha=0.0, penalty=0.0, hold=()):
    """Independent solution of the same convex problem with a general-purpose optimiser, in relative units."""
    s = np.abs(p['ref'])
    cons = []
    for v in hold:
        row = np.average(p['sens'][v], axis=0, weights=p['area'][v]) * s
        g0 = np.average(p['bias'][v], weights=p['area'][v])
        cons.append(LinearConstraint(row[None, :], -g0, -g0))
    lo = np.array([b[0] for b in p['bounds']]) / s
    hi = np.array([b[1] for b in p['bounds']]) / s
    best = None
    for start in (np.zeros(len(s)), 0.5 * (lo + hi)):
        res = minimize(lambda x: cost(p, s * x, alpha, penalty), np.clip(start, lo, hi), method='SLSQP',
                       bounds=list(zip(lo, hi)), constraints=cons, options={'ftol': 1e-14, 'maxiter': 2000})
        if best is None or res.fun < best.fun:
            best = res
    return s * best.x


def test_region_mean_rows():
    rng = np.random.default_rng(1)
    lat = np.repeat([-60.0, -20.0, 20.0, 60.0], 3)
    sens = rng.normal(size=(12, 2))
    rows = region_mean_rows(sens, lat, [(-90.0, 90.0), (-30.0, 30.0), (20.0, 90.0)])
    cos = np.cos(np.deg2rad(lat))
    assert np.allclose(rows[0], np.average(sens, axis=0, weights=cos))
    assert np.allclose(rows[1], sens[3:9].mean(axis=0))                     # same latitude weight
    assert np.allclose(rows[2], np.average(sens[6:], axis=0, weights=cos[6:]))   # limits included
    assert np.allclose(region_mean_rows(sens[:, 0], lat, [(-90.0, 90.0)]), rows[0, 0])
    with pytest.raises(ValueError, match="No pixel"):
        region_mean_rows(sens, lat, [(80.0, 90.0)])
    with pytest.raises(ValueError, match="One latitude per pixel"):
        region_mean_rows(sens, lat[:5], [(-90.0, 90.0)])


def test_compress_rows_keeps_the_cost():
    rng = np.random.default_rng(2)
    for shape in ((50, 4), (3, 4), (4, 4), (5, 4)):
        A, r = rng.normal(size=shape), rng.normal(size=shape[0])
        R, q, rest = compress_rows(A, r)
        assert R.shape[0] <= 4
        for _ in range(5):
            c = rng.normal(size=4)
            assert np.isclose(np.sum((A @ c + r) ** 2), np.sum((R @ c + q) ** 2) + rest ** 2)


@pytest.mark.parametrize("alpha", [0.0, 0.4, 1.0])
@pytest.mark.parametrize("penalty", [0.0, 3.0])
def test_cost_rows_reproduce_the_tuner2d_cost(dummy_logger, mock_2d_grid, alpha, penalty):
    """The small least-squares problem is the cost that Tuner2D minimises today (metric l2)."""
    data = mock_2d_grid
    tuner = Tuner2D(inc=0.5, penalty=penalty, alpha=alpha, metric='l2', logger=dummy_logger)
    tuner.setup_parameters(data['current_values'], data['ref_params'], {})
    tuner.prepare_data(data['bias_maps'], data['ref_maps'], data['ds_sens'], data['mask_2d'],
                       data['weights_flux'], data['weights_region'])
    variables = tuner.target_vars
    assert len(tuner.bias_flat['rlnt']) == len(tuner.bias_flat['rsnt']) - 1          # one missing pixel
    A, r, rest = spatial_cost_rows([tuner.sens_matrices_spatial[v] for v in variables],
                                   [tuner.bias_flat[v] for v in variables],
                                   [tuner.weights_vector_var[v] for v in variables],
                                   [tuner.weights_flux[v] for v in variables], alpha)
    cur = np.array([tuner.current_values[p] for p in tuner.opt_params])
    ref = np.array([tuner.ref_params[p] for p in tuner.opt_params])
    rng = np.random.default_rng(3)
    for _ in range(10):
        c = rng.normal(size=len(ref)) * 0.2 * ref
        mine = np.sum((A @ c + r) ** 2) + rest ** 2 + penalty * np.sum(((cur + c - ref) / ref) ** 2)
        assert np.isclose(mine, tuner._objective_function(c), rtol=1e-10)


def test_reference_singular_values_of_the_real_sensitivities():
    """Regression on a real 2D sensitivity file (numbers of nullspace/first_look.py)."""
    xr = pytest.importorskip("xarray")
    yaml = pytest.importorskip("ruamel.yaml")
    try:
        ds = xr.open_dataset(SENS_TL63)
    except Exception:
        pytest.skip("2D sensitivity file not available or not readable here")
    with open(TEMPLATE) as f:
        ref_cfg = yaml.YAML().load(f)['reference_parameters']
    params = [str(p) for p in ds.parameter.values]
    ref = np.array([float(ref_cfg[p]) for p in params])
    lat = np.repeat(ds.lat.values, ds.lon.size)
    sens = {v: np.nan_to_num(ds.slope.sel(variable=v).transpose('lat', 'lon', 'parameter').values
                             .reshape(-1, len(params))) for v in ('rsnt', 'rlnt')}

    bands = [(-30.0, 30.0), (30.0, 90.0), (-90.0, -30.0)]
    G = np.vstack([region_mean_rows(sens[v], lat, [(-90.0, 90.0)]) for v in sens]) * ref
    Z, sigma, rank = null_space(G)
    assert np.allclose(sigma, [17.96, 7.20], atol=1e-2)
    assert (rank, Z.shape[1]) == (2, 14)
    G_bands = np.vstack([region_mean_rows(sens[v], lat, bands) for v in sens]) * ref
    assert np.allclose(null_space(G_bands)[1], [29.35, 12.06, 4.10, 2.51, 0.94, 0.55], atol=1e-2)

    area = np.cos(np.deg2rad(lat))
    A, _, _ = spatial_cost_rows([sens[v] * ref for v in sens], [np.zeros(len(lat))] * 2, [area] * 2, [1.0, 1.0])
    assert np.allclose(np.linalg.svd(A, compute_uv=False)[[0, 1, -1]], [22.12, 14.21, 2.03], atol=1e-2)
    assert np.allclose(np.linalg.svd(A @ Z, compute_uv=False)[[0, 1, -1]], [7.51, 4.76, 2.04], atol=1e-2)


def test_held_means_closed_form():
    """Wide bounds: the means are met and the result solves the KKT system of the constrained problem."""
    p = problem(seed=3)
    c, info = solve_spatial(**p, exact=[True, True])
    assert np.allclose(means(p, c), 0.0, atol=1e-8)
    assert info['stage'] == 'unique' and info['exact_rank'] == 2 and info['exact_nullspace_dim'] == 3
    assert info['exact_residual'] < 1e-8 and len(info['spatial_nullspace_singular_values']) == 3

    n = len(p['ref'])
    A, r, _ = spatial_cost_rows(p['sens'], p['bias'], p['area'], p['w'])
    G = np.array([np.average(S, axis=0, weights=a) for S, a in zip(p['sens'], p['area'])])
    g0 = means(p, np.zeros(n))
    s = p['ref']                                             # solve in relative units, as the code does
    kkt = np.block([[2 * (A * s).T @ (A * s), (G * s).T], [G * s, np.zeros((2, 2))]])
    x = np.linalg.solve(kkt, np.concatenate([-2 * (A * s).T @ r, -g0]))[:n]
    assert np.allclose(c, s * x, rtol=1e-7, atol=0)

    # not worse than any other member of the family that meets the means
    Z, _, _ = null_space(G * s)
    rng = np.random.default_rng(0)
    assert all(cost(p, c) <= cost(p, c + s * (Z @ rng.normal(size=3) * 0.1)) for _ in range(200))


@pytest.mark.parametrize("seed", [1, 2, 3])
@pytest.mark.parametrize("penalty", [0.0, 5.0])
def test_held_means_with_active_bounds(seed, penalty):
    """Bounds that exclude the closed form but leave the means reachable."""
    wide = problem(seed=seed)
    c_wide, _ = solve_spatial(**wide, penalty=penalty, exact=[True, True])
    p = problem(seed=seed, inc=0.8 * np.max(np.abs(c_wide / wide['ref'])))     # cuts the largest change
    c, info = solve_spatial(**p, penalty=penalty, exact=[True, True])
    lo, hi = np.array(p['bounds']).T
    assert np.all(c >= lo) and np.all(c <= hi) and np.any(np.isclose(c, lo, rtol=1e-9) | np.isclose(c, hi, rtol=1e-9))
    assert np.allclose(means(p, c), 0.0, atol=1e-8) and info['exact_residual'] < 1e-8
    c_ref = oracle(p, penalty=penalty, hold=(0, 1))
    assert np.allclose(means(p, c_ref), 0.0, atol=1e-6)
    assert cost(p, c, penalty=penalty) <= cost(p, c_ref, penalty=penalty) * (1 + 1e-6)
    assert cost(p, c, penalty=penalty) >= cost(p, c_wide, penalty=penalty) * (1 - 1e-9)   # bounds cannot help


def test_one_held_mean_and_one_weighted():
    p = problem(seed=4)
    alpha = 0.5
    c, info = solve_spatial(**p, alpha=alpha, penalty=1.0, exact=[True, False])
    assert abs(means(p, c)[0]) < 1e-8 and abs(means(p, c)[1]) > 1e-3
    assert info['exact_rank'] == 1 and info['exact_nullspace_dim'] == 4
    c_ref = oracle(p, alpha=alpha, penalty=1.0, hold=(0,))
    assert np.isclose(cost(p, c, alpha, 1.0), cost(p, c_ref, alpha, 1.0), rtol=1e-6)


def test_held_means_out_of_reach():
    """Level 1 gets as close as the bounds allow, with the weights; level 2 keeps that."""
    p = problem(seed=5, inc=0.02)
    c, info = solve_spatial(**p, exact=[True, True])
    s = np.abs(p['ref'])
    G = np.array([np.average(S, axis=0, weights=a) for S, a in zip(p['sens'], p['area'])])
    g0 = means(p, np.zeros(len(s)))
    sw = np.sqrt(p['w'])
    lo, hi = np.array(p['bounds']).T
    first = lsq_linear(sw[:, None] * G * s, -sw * g0, bounds=(lo / s, hi / s), method='bvls', tol=1e-14)
    reached = np.linalg.norm(sw * (g0 + G @ (s * first.x)))
    assert reached > 1e-3
    assert np.isclose(info['exact_residual'], reached, rtol=1e-7)
    assert np.allclose(means(p, c), means(p, s * first.x), atol=1e-7)
    assert cost(p, c) <= cost(p, s * first.x) * (1 + 1e-9)
    assert np.all(c >= lo) and np.all(c <= hi)


@pytest.mark.parametrize("alpha", [0.0, 0.4])
@pytest.mark.parametrize("inc", [10.0, 0.05])
def test_hybrid_cost_without_held_means(alpha, inc):
    """With no mean held it is the exact minimum of the existing hybrid cost."""
    p = problem(seed=6, inc=inc)
    c, info = solve_spatial(**p, alpha=alpha, penalty=2.0)
    assert info['stage'] == 'unique' and 'exact_residual' not in info
    c_ref = oracle(p, alpha=alpha, penalty=2.0)
    assert cost(p, c, alpha, 2.0) <= cost(p, c_ref, alpha, 2.0) * (1 + 1e-9)
    assert np.isclose(cost(p, c, alpha, 2.0), cost(p, c_ref, alpha, 2.0), rtol=1e-5)


def test_alpha_one_is_the_1d_problem():
    """Only the means count: same answer as the 1D solver, closest to the reference."""
    p = problem(seed=7)
    G = np.array([np.average(S, axis=0, weights=a) for S, a in zip(p['sens'], p['area'])])
    g0 = means(p, np.zeros(len(p['ref'])))
    for exact in (None, [True, False]):
        c2, info2 = solve_spatial(**p, alpha=1.0, exact=exact)
        c1, info1 = solve_bvls(G, g0, p['w'], p['cur'], p['ref'], p['bounds'], exact=exact)
        assert np.allclose(c2, c1, rtol=1e-8, atol=0)
        assert info2['stage'] == info1['stage'] == 'closed-form'
        assert info2['nullspace_dim'] == info1['nullspace_dim'] == 3


def test_parameter_units_do_not_matter():
    p = problem(seed=8, inc=0.3)
    c, _ = solve_spatial(**p, penalty=1.0, exact=[True, True])
    k = np.array([1.0, 1e3, 1.0, 1e-4, 7.0])
    q = dict(p, sens=[S / k for S in p['sens']], cur=p['cur'] * k, ref=p['ref'] * k,
             bounds=[(lo * f, hi * f) for (lo, hi), f in zip(p['bounds'], k)])
    c_scaled, _ = solve_spatial(**q, penalty=1.0, exact=[True, True])
    assert np.allclose(c_scaled, c * k, rtol=1e-8, atol=0)


def test_variable_with_zero_weight_is_ignored():
    p = problem(seed=9)
    c, _ = solve_spatial(**dict(p, w=np.array([2.0, 0.0])), penalty=1.0)
    one = {k: (v[:1] if k in ('sens', 'bias', 'area', 'w') else v) for k, v in p.items()}
    c_one, _ = solve_spatial(**one, penalty=1.0)
    assert np.allclose(c, c_one, rtol=1e-10, atol=0)


def test_invalid_input_2d():
    p = problem(seed=10)
    with pytest.raises(ValueError, match="cannot be negative"):
        solve_spatial(**dict(p, w=np.array([1.0, -1.0])))
    with pytest.raises(ValueError, match="alpha"):
        solve_spatial(**p, alpha=1.5)
    with pytest.raises(ValueError, match="one flag per variable"):
        solve_spatial(**p, exact=[True])
    with pytest.raises(ValueError, match="Inconsistent shapes"):
        solve_spatial(**dict(p, bias=[p['bias'][0][:-1], p['bias'][1]]))
    with pytest.raises(ValueError, match="Inconsistent sizes"):
        solve_spatial(**dict(p, area=p['area'][:1]))


def with_net(p, mismatch=2e-5, seed=11):
    """
    Adds a third variable on the pixels of the first two (cut to a common number): their sum,
    as net_toa is of rsnt and rlnt, up to a small relative mismatch in the slopes.
    """
    m = min(len(b) for b in p['bias'])
    rng = np.random.default_rng(seed)
    q = dict(p)
    q['sens'] = [S[:m] for S in p['sens']]
    q['bias'] = [b[:m] for b in p['bias']]
    q['area'] = [p['area'][0][:m]] * 2
    q['sens'] = q['sens'] + [(q['sens'][0] + q['sens'][1]) * (1 + mismatch * rng.uniform(-1, 1, len(p['ref'])))]
    q['bias'] = q['bias'] + [q['bias'][0] + q['bias'][1]]
    q['area'] = q['area'] + [q['area'][0]]
    q['w'] = np.array([2.0, 1.0, 3.0])
    return q


def test_nearly_redundant_held_means_are_merged_and_reported():
    """Three means held, the third the sum of the other two: they count as two, and it is reported."""
    p = with_net(problem(seed=4))
    c3, info = solve_spatial(**p, exact=[True, True, True])
    c2, two = solve_spatial(**p, exact=[True, True, False])
    assert info['rtol'] == 1e-4 and info['exact_rank'] == 2
    assert np.allclose(c3 / p['ref'], c2 / p['ref'], atol=1e-4)
    assert np.all(np.abs(means(p, c3)) < 1e-3)

    d, = info['dropped']
    assert d['level'] == 1 and d['targets'] == [0, 1, 2] and 1e-12 < d['relative_leverage'] < 1e-4
    assert np.allclose(np.abs(d['coefficients']), 1.0, atol=0.02)
    assert np.sign(d['coefficients']).tolist() == [1.0, 1.0, -1.0]            # first + second - third
    assert 'dropped' not in two and 'dropped_cost_directions' not in two

    low = solve_spatial(**p, exact=[True, True, True], rtol=1e-8)[1]
    assert low['exact_rank'] == 3 and 'dropped' not in low


def test_nearly_redundant_means_in_a_cost_of_means_only():
    """alpha = 1: the cost is made of the means, and the combination given up is named as in 1D."""
    p = with_net(problem(seed=4))
    c, info = solve_spatial(**p, alpha=1.0)
    d, = info['dropped']
    assert d['level'] == 2 and d['targets'] == [0, 1, 2]
    assert 'dropped_cost_directions' not in info
    assert np.all(np.abs(means(p, c)) < 1e-3)


def test_parameter_without_leverage_on_the_maps_is_reported():
    """A parameter that barely changes the maps is not used for the cost: it goes to its reference."""
    p = problem(seed=2)
    p['sens'] = [S * np.array([1.0, 1.0, 1e-7, 1.0, 1.0]) for S in p['sens']]
    c, info = solve_spatial(**p)
    assert len(info['dropped_cost_directions']) == 1 and info['dropped_cost_directions'][0] < 1e-4
    assert 'dropped' not in info
    assert np.isclose(p['cur'][2] + c[2], p['ref'][2], rtol=1e-6)
    low = solve_spatial(**p, rtol=1e-9)[1]
    assert 'dropped_cost_directions' not in low


def test_invalid_rtol_2d():
    for rtol in (0.0, 1.0):
        with pytest.raises(ValueError, match="rtol"):
            solve_spatial(**problem(), rtol=rtol)
