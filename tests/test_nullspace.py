import numpy as np
import pytest
from scipy.optimize import dual_annealing

from ectuner.libs.nullspace import null_space, solve_bvls

# The 1D mock of conftest: one target with bias +5, slopes (2, -1), ref = cur = (1, 2)
S_MOCK, DIFF_MOCK, W_MOCK = np.array([[2.0, -1.0]]), np.array([5.0]), np.array([1.0])
CUR_MOCK = REF_MOCK = np.array([1.0, 2.0])


def cost(c, S, diff, w, cur, ref, penalty):
    """The 1D cost of Tuner1D, written independently of the solver."""
    rel = np.where(ref != 0, (cur + c - ref) / np.where(ref != 0, ref, 1.0), 0.0)
    return float(np.sum(w * (diff + S @ c) ** 2) + penalty * np.sum(rel ** 2))


def random_problem(n_targets, inc, seed=0, n=16, cap=0.5):
    """Realistic scales: parameters from 1e-5 to 300, up to 30 % away from their reference."""
    rng = np.random.default_rng(seed)
    ref = 10.0 ** rng.uniform(-5, 2.5, n)
    cur = ref * (1 + rng.uniform(-0.3, 0.3, n))
    S = rng.normal(size=(n_targets, n)) / ref * rng.uniform(0.2, 8, n)
    diff = rng.normal(scale=3, size=n_targets)
    w = rng.uniform(0.5, 2, n_targets)
    lo = np.maximum(-inc * cur, np.minimum(ref * (1 - cap), cur) - cur)
    hi = np.minimum(inc * cur, np.maximum(ref * (1 + cap), cur) - cur)
    return S, diff, w, cur, ref, list(zip(lo, hi))


def test_closest_to_reference_when_targets_are_reachable():
    """Many changes cancel the bias: the one with the smallest relative distance from the reference is returned."""
    c, info = solve_bvls(S_MOCK, DIFF_MOCK, W_MOCK, CUR_MOCK, REF_MOCK, [(-3, 3), (-6, 6)])
    assert np.allclose(c, [-1.25, 2.5], atol=1e-10)
    assert info['stage'] == 'closed-form'
    assert info['targets_residual'] < 1e-10
    assert info['targets_rank'] == 1 and info['nullspace_dim'] == 1


def test_bounds_active():
    """With inc = 0.2 the target is out of reach: both parameters end on their bounds."""
    bounds = [(-0.2, 0.2), (-0.4, 0.4)]
    c, info = solve_bvls(S_MOCK, DIFF_MOCK, W_MOCK, CUR_MOCK, REF_MOCK, bounds)
    assert np.allclose(c, [-0.2, 0.4], atol=1e-10)
    assert np.isclose(cost(c, S_MOCK, DIFF_MOCK, W_MOCK, CUR_MOCK, REF_MOCK, 0.0), 17.64)
    assert info['stage'] == 'bounded'


def test_single_parameter_is_unique():
    c, info = solve_bvls(S_MOCK[:, :1], DIFF_MOCK, W_MOCK, CUR_MOCK[:1], REF_MOCK[:1], [(-3, 3)])
    assert np.allclose(c, [-2.5], atol=1e-10)
    assert info['stage'] == 'unique'


def test_penalty_gives_the_unique_minimum():
    """(5 + 2 zA - 2 zB)**2 + zA**2 + zB**2 is minimal at zA = -10/9, zB = 10/9."""
    c, info = solve_bvls(S_MOCK, DIFF_MOCK, W_MOCK, CUR_MOCK, REF_MOCK, [(-3, 3), (-6, 6)], penalty=1.0)
    assert np.allclose(c, [-10 / 9, 20 / 9], atol=1e-10)
    assert info['stage'] == 'unique'


def test_limit_of_small_penalty():
    """The tie-break is the limit of the penalised cost as the penalty goes to zero."""
    for n_targets, inc in [(2, 0.5), (2, 0.1), (6, 0.1)]:
        S, diff, w, cur, ref, bounds = random_problem(n_targets, inc)
        c0, _ = solve_bvls(S, diff, w, cur, ref, bounds)
        c1, _ = solve_bvls(S, diff, w, cur, ref, bounds, penalty=1e-9)
        assert np.linalg.norm((c0 - c1) / ref) < 1e-4 * max(np.linalg.norm(c0 / ref), 1e-12)


@pytest.mark.parametrize("n_targets, inc", [(2, 0.5), (2, 0.1), (6, 0.1), (2, 0.02)])
def test_never_worse_than_annealing(n_targets, inc):
    """Cost not larger than dual_annealing; when the costs are equal, not farther from the reference."""
    S, diff, w, cur, ref, bounds = random_problem(n_targets, inc)
    c, _ = solve_bvls(S, diff, w, cur, ref, bounds)
    lo, hi = np.array(bounds).T
    assert np.all(c >= lo) and np.all(c <= hi)

    da = dual_annealing(lambda x: cost(x, S, diff, w, cur, ref, 0.0), bounds=bounds, seed=1, maxiter=200,
                        minimizer_kwargs=dict(method='L-BFGS-B', options=dict(ftol=1e-12, gtol=1e-12)))
    f = cost(c, S, diff, w, cur, ref, 0.0)
    assert f <= da.fun + 1e-8
    if da.fun - f < 1e-6:
        assert np.linalg.norm((cur + c - ref) / ref) <= np.linalg.norm((cur + da.x - ref) / ref) + 1e-6


def test_scale_invariance():
    """Changing the units of one parameter does not change the relative solution."""
    S, diff, w, cur, ref, bounds = random_problem(2, 0.1)
    c, _ = solve_bvls(S, diff, w, cur, ref, bounds)
    S2, cur2, ref2, bounds2 = S.copy(), cur.copy(), ref.copy(), list(bounds)
    S2[:, 3] /= 1000.0
    cur2[3] *= 1000.0
    ref2[3] *= 1000.0
    bounds2[3] = (bounds[3][0] * 1000.0, bounds[3][1] * 1000.0)
    c2, _ = solve_bvls(S2, diff, w, cur2, ref2, bounds2)
    assert np.allclose(c2 / ref2, c / ref, rtol=1e-8, atol=1e-12)


def test_redundant_targets():
    """A duplicated target changes neither the solution nor the rank."""
    S, diff, w, cur, ref, bounds = random_problem(2, 0.5)
    c, info = solve_bvls(S, diff, w, cur, ref, bounds)
    S2, diff2, w2 = np.vstack([S, S[:1]]), np.append(diff, diff[0]), np.append(w, w[0])
    c2, info2 = solve_bvls(S2, diff2, w2, cur, ref, bounds)
    assert info['targets_rank'] == info2['targets_rank'] == 2
    assert info2['nullspace_dim'] == 14
    assert np.allclose(c2 / ref, c / ref, atol=1e-8)
    assert 'dropped' not in info2                    # exact redundancy is not reported


def nearly_redundant_problem(mismatch=2e-5):
    """
    Three targets as net_toa, rsnt and rlnt in the sensitivity files: the slopes of the first
    are the sum of the other two up to a small relative mismatch, and so are the biases.
    """
    S2, _, _, cur, ref, bounds = random_problem(2, 0.5)
    cur = ref.copy()
    bounds = [(-0.5 * r, 0.5 * r) for r in ref]
    rng = np.random.default_rng(5)
    S_net = (S2[0] + S2[1]) * (1 + mismatch * rng.uniform(-1, 1, len(ref)))
    S = np.vstack([S_net, S2])
    diff = np.array([1.0, 3.0, -2.0])
    return S, diff, cur, ref, bounds


def test_nearly_redundant_targets_are_merged_and_reported():
    """
    net_toa is almost rsnt + rlnt: with the default rtol the three count as two, the result
    is that of rsnt and rlnt alone, and the combination given up is reported.
    """
    S, diff, cur, ref, bounds = nearly_redundant_problem()
    w = np.array([50.0, 10.0, 10.0])
    c, info = solve_bvls(S, diff, w, cur, ref, bounds)
    c2, _ = solve_bvls(S[1:], diff[1:], w[1:], cur, ref, bounds)
    assert info['rtol'] == 1e-4 and info['targets_rank'] == 2
    assert np.allclose(c / ref, c2 / ref, atol=1e-4)
    assert np.all(np.abs(diff + S @ c) < 1e-3)

    assert len(info['dropped']) == 1
    d = info['dropped'][0]
    assert d['level'] == 2 and d['targets'] == [0, 1, 2] and 1e-12 < d['relative_leverage'] < 1e-4
    assert np.allclose(d['coefficients'], [1.0, -1.0, -1.0], atol=0.02)      # net_toa - rsnt - rlnt

    # a lower rtol keeps the third direction: nothing is reported, the parameters move to close
    # the mismatch and end further from the reference
    c_low, low = solve_bvls(S, diff, w, cur, ref, bounds, rtol=1e-7)
    assert low['targets_rank'] == 3 and 'dropped' not in low
    assert np.max(np.abs(c_low - c) / ref) > 1e-3
    assert np.linalg.norm(c_low / ref) > np.linalg.norm(c / ref)


def test_holding_the_sum_or_its_two_parts_gives_the_same_parameters():
    """net_toa held with rsnt and rlnt weighted, or rsnt and rlnt held: the same tuning (no penalty)."""
    S, diff, cur, ref, bounds = nearly_redundant_problem()
    c_net, info = solve_bvls(S, diff, np.array([50.0, 10.0, 10.0]), cur, ref, bounds,
                             exact=[True, False, False])
    c_parts, _ = solve_bvls(S[1:], diff[1:], np.array([10.0, 10.0]), cur, ref, bounds, exact=[True, True])
    assert np.allclose(c_net / ref, c_parts / ref, atol=1e-4)
    # with net_toa held, what is given up at level 2 is rsnt + rlnt
    d = info['dropped'][0]
    assert d['level'] == 2 and d['targets'] == [1, 2]
    assert np.allclose(d['coefficients'], [1.0, 1.0], atol=0.02)


def test_target_with_a_negligible_weight_is_reported():
    """rtol is relative to the strongest target: one with a far smaller weight falls below it."""
    S, diff, _, cur, ref, bounds = random_problem(2, 0.5)
    c, info = solve_bvls(S, diff, np.array([1e10, 1.0]), cur, ref, bounds)
    assert info['targets_rank'] == 1
    # what is given up is the second target, net of the part that moves with the first
    d, = info['dropped']
    assert d['targets'][-1] == 1 and abs(d['coefficients'][-1]) == 1.0
    c_low, low = solve_bvls(S, diff, np.array([1e10, 1.0]), cur, ref, bounds, rtol=1e-9)
    assert low['targets_rank'] == 2 and 'dropped' not in low


def test_reference_equal_to_zero():
    """Scaled by the current value: no division by zero, and no change where the targets do not need one."""
    ref = np.array([1.0, 0.0])
    cur = np.array([1.0, 70000.0])
    S = np.array([[2.0, -1.0 / 70000.0]])          # the same problem as the mock, in relative terms
    c, info = solve_bvls(S, DIFF_MOCK, W_MOCK, cur, ref, [(-3, 3), (-210000, 210000)])
    assert np.all(np.isfinite(c))
    assert np.isclose(DIFF_MOCK[0] + S[0] @ c, 0.0, atol=1e-9)
    assert np.allclose(c / np.array([1.0, 70000.0]), [-2.0, 1.0], atol=1e-9)

    S0 = np.array([[2.0, 0.0]])                    # the zero-reference parameter does not act on the target
    c, _ = solve_bvls(S0, DIFF_MOCK, W_MOCK, cur, ref, [(-3, 3), (-210000, 210000)])
    assert np.allclose(c, [-2.5, 0.0], atol=1e-9)

    with pytest.raises(ValueError):
        solve_bvls(S, DIFF_MOCK, W_MOCK, np.array([1.0, 0.0]), ref, [(-3, 3), (-1, 1)])


def test_parameter_without_room():
    """Equal lower and upper bound: the parameter takes that change and the others adapt."""
    c, _ = solve_bvls(S_MOCK, DIFF_MOCK, W_MOCK, CUR_MOCK, REF_MOCK, [(-3, 3), (0.5, 0.5)])
    assert np.allclose(c, [-2.25, 0.5], atol=1e-10)


def test_invalid_input():
    with pytest.raises(ValueError):
        solve_bvls(S_MOCK, DIFF_MOCK, np.array([-1.0]), CUR_MOCK, REF_MOCK, [(-3, 3), (-6, 6)])
    for rtol in (0.0, 1.0, -1e-4):
        with pytest.raises(ValueError, match="rtol"):
            solve_bvls(S_MOCK, DIFF_MOCK, W_MOCK, CUR_MOCK, REF_MOCK, [(-3, 3), (-6, 6)], rtol=rtol)
    with pytest.raises(ValueError):
        solve_bvls(S_MOCK, DIFF_MOCK, W_MOCK, CUR_MOCK, REF_MOCK, [(-3, 3)])
    with pytest.raises(ValueError):
        solve_bvls(S_MOCK, DIFF_MOCK, W_MOCK, CUR_MOCK, REF_MOCK, [(3, -3), (-6, 6)])


def test_null_space():
    G = np.array([[1.0, 1.0, 0.0], [2.0, 2.0, 0.0]])
    Z, sigma, rank = null_space(G)
    assert rank == 1 and Z.shape == (3, 2)
    assert np.allclose(G @ Z, 0.0, atol=1e-12)
    assert np.allclose(Z.T @ Z, np.eye(2), atol=1e-12)


# ---------------------------------------------------------------------------------------------
# Targets held exactly (level 1), the rest of the cost in their null space (level 2)
# ---------------------------------------------------------------------------------------------

def test_exact_target_is_met_and_the_rest_is_minimised():
    """The exact target ends at zero; the result is the limit of a very large weight on it."""
    S, diff, w, cur, ref, bounds = random_problem(4, 0.5)
    exact = np.array([True, False, False, False])
    c, info = solve_bvls(S, diff, w, cur, ref, bounds, penalty=5.0, exact=exact)

    assert abs(diff[0] + S[0] @ c) < 1e-10
    assert info['exact_residual'] < 1e-10
    assert info['exact_rank'] == 1 and info['exact_nullspace_dim'] == 15

    # With such a weight the other targets and the penalty are far below the default rtol,
    # which is relative to the strongest target: the comparison run needs a lower one
    w_big = w.copy()
    w_big[0] = 1e9
    c_big, _ = solve_bvls(S, diff, w_big, cur, ref, bounds, penalty=5.0, rtol=1e-9)
    assert np.allclose(c / ref, c_big / ref, atol=1e-5)


def test_exact_targets_do_not_degrade_when_the_bounds_are_active():
    """Tight bounds, targets out of reach in level 2: the exact ones stay at zero."""
    S, diff, w, cur, ref, bounds = random_problem(6, 0.1)
    exact = np.array([True, True, False, False, False, False])
    c, info = solve_bvls(S, diff, w, cur, ref, bounds, exact=exact)
    lo, hi = np.array(bounds).T

    assert np.all(c >= lo) and np.all(c <= hi)
    assert np.any(np.isclose(c, lo) | np.isclose(c, hi)), "the case is meant to have active bounds"
    assert np.all(np.abs(diff[:2] + S[:2] @ c) < 1e-9)
    assert info['stage'] == 'bounded'

    # holding two targets is a restriction: the plain weighted cost cannot be lower than without it
    c_all, _ = solve_bvls(S, diff, w, cur, ref, bounds)
    total = lambda x: float(np.sum(w * (diff + S @ x) ** 2))
    assert total(c_all) <= total(c) + 1e-9


def test_only_exact_targets_gives_the_closest_to_reference_solution():
    """Without other targets and penalty: z = -pinv(G) h, the minimum-distance solution of the note."""
    S, diff, w, cur, ref, bounds = random_problem(2, 0.5)
    c, info = solve_bvls(S, diff, w, cur, ref, bounds, exact=[True, True])
    G = S * ref
    z = -np.linalg.pinv(G) @ (diff - G @ ((cur - ref) / ref))
    assert np.allclose((cur + c - ref) / ref, z, atol=1e-10)
    assert info['stage'] == 'closed-form'

    # the size of the weights does not matter when the exact targets are reached
    c2, _ = solve_bvls(S, diff, w * np.array([100.0, 0.01]), cur, ref, bounds, exact=[True, True])
    assert np.allclose(c2 / ref, c / ref, atol=1e-9)


def test_exact_target_out_of_reach_is_held_at_the_closest_value():
    """inc = 0.2 on the mock: the exact target cannot reach zero; it gets as close as the bounds allow."""
    c, info = solve_bvls(S_MOCK, DIFF_MOCK, W_MOCK, CUR_MOCK, REF_MOCK, [(-0.2, 0.2), (-0.4, 0.4)], exact=[True])
    assert np.allclose(c, [-0.2, 0.4], atol=1e-10)
    assert np.isclose(info['exact_residual'], 4.2)


def test_redundant_exact_targets():
    """net = sw + lw: holding all three is the same as holding sw and lw."""
    S, diff, w, cur, ref, bounds = random_problem(3, 0.5)
    S3, diff3, w3 = np.vstack([S[:2], S[0] + S[1], S[2:]]), np.insert(diff, 2, diff[0] + diff[1]), np.insert(w, 2, 50.0)
    c_two, _ = solve_bvls(S, diff, w, cur, ref, bounds, penalty=1.0, exact=[True, True, False])
    c_three, info = solve_bvls(S3, diff3, w3, cur, ref, bounds, penalty=1.0, exact=[True, True, True, False])
    assert info['exact_rank'] == 2
    assert np.allclose(c_three / ref, c_two / ref, atol=1e-9)
    assert np.all(np.abs(diff3[:3] + S3[:3] @ c_three) < 1e-10)


def test_exact_flags_must_match_the_targets():
    with pytest.raises(ValueError):
        solve_bvls(S_MOCK, DIFF_MOCK, W_MOCK, CUR_MOCK, REF_MOCK, [(-3, 3), (-6, 6)], exact=[True, False])
