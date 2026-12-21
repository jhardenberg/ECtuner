import numpy as np
from ectuner.libs.tuner import Tuner1D

def test_objective_function_math(dummy_logger, mock_1d_data):
    """
    Test the mathematical correctness of the objective function in Tuner1D.
    Scenario where the model has a bias of +5 W/m2 on the global flux,
    and the sensitivity of paramA is 2.0 and paramB is -1.0. 
    """

    tuner = Tuner1D(inc=0.2, penalty=0.0, logger=dummy_logger)
    
    # tuner initialization and data preparation
    tuner.setup_parameters(
        mock_1d_data['current_values'], 
        mock_1d_data['ref_params'], 
        frozen_config={}
    )
    
    tuner.prepare_data(
        mock_1d_data['sensitivity'],
        mock_1d_data['difference'],
        mock_1d_data['reference'],
        mock_1d_data['weights_flux'],
        mock_1d_data['weights_season'],
        mock_1d_data['weights_region']
    )
    
    # no changes, the cost should reflect the initial bias
    changes_zero = np.array([0.0, 0.0])
    cost_at_zero = tuner._objective_function(changes_zero)
    
    # Changes that perfectly correct the bias: paramA should decrease by 2.5 (to reduce flux by 5), paramB remains unchanged.
    changes_perfect = np.array([-2.5, 0.0])
    cost_perfect = tuner._objective_function(changes_perfect)
    
    # initial bias is 5, and the weights are all 1, so the cost should be 5^2 = 25
    assert cost_at_zero == 25.0, f"I expected 25.0, got {cost_at_zero}"
    
    # The perfect cost should cancel out the error
    assert cost_perfect == 0.0, f"I expected 0.0, got {cost_perfect}"


def test_frozen_parameters_shift(dummy_logger, mock_1d_data):
    """
    Verify that when a parameter is frozen, the objective function correctly accounts for its contribution to the bias.
    In this test, paramA is frozen at 1.5 (instead of its default 1.0), and we check that the cost reflects the shift 
    in bias due to this frozen parameter. The expected cost is calculated based on the sensitivity of paramA and 
    the frozen value.
    The sensitivity of paramA is 2.0, so the shift in bias due to freezing paramA at 1.5 (a change of +0.5) 
    should be 0.5 * 2.0 = +1.0, leading to a new bias of 5.0 + 1.0 = 6.0. 
    Since paramB is not changed, the cost should be 6.0^2 = 36.0.
    """
    tuner = Tuner1D(inc=0.2, penalty=0.0, logger=dummy_logger)
    
    frozen_config = {'paramA': 1.5}
    
    tuner.setup_parameters(mock_1d_data['current_values'], mock_1d_data['ref_params'], frozen_config)
    tuner.prepare_data(
        mock_1d_data['sensitivity'], mock_1d_data['difference'],
        mock_1d_data['reference'], mock_1d_data['weights_flux'],
        mock_1d_data['weights_season'], mock_1d_data['weights_region']
    )
    
    changes = np.array([0.0]) 
    cost = tuner._objective_function(changes)
    
    # paramA starts at 1.0 and is forced to 1.5 (delta = +0.5).
    # The shift in bias is: delta * sensitivity = 0.5 * 2.0 = +1.0.
    # The new "starting" bias for paramB is 5.0 + 1.0 = 6.0.
    # Since paramB does not move (changes=0.0), the error is 6.0^2 = 36.0
    assert cost == 36.0, f"Expected 36.0, got {cost}"

def test_optimization_convergence(dummy_logger, mock_1d_data):
    """
    SciPy solver should converge to the correct solution for this simple 1D problem.
    The optimizer should find that paramA should decrease by 2.5 to correct the bias of +5 W/m2, 
    while paramB should remain unchanged at 0.0.
    The final cost should be 0.0, indicating that the bias has been fully corrected.
    """
    # ARRANGE: increase the increment to 3.0
    tuner = Tuner1D(inc=3.0, penalty=0.0, logger=dummy_logger)
    frozen_config = {'paramB': "default"}
    tuner.setup_parameters(mock_1d_data['current_values'], mock_1d_data['ref_params'], frozen_config)
    tuner.prepare_data(
        mock_1d_data['sensitivity'], mock_1d_data['difference'],
        mock_1d_data['reference'], mock_1d_data['weights_flux'],
        mock_1d_data['weights_season'], mock_1d_data['weights_region']
    )
    
    result = tuner.optimize(method='L-BFGS-B')
    
    # the optimizer should have found that paramA should decrease by 2.5 to correct the bias of +5 W/m2, 
    # while paramB should remain unchanged at 0.0.
    assert np.isclose(result.optimal_changes['paramA'], -2.5, atol=1e-4)
    
    # The optimizer should have found that paramB should remain unchanged at 0.0
    assert np.isclose(result.optimal_changes['paramB'], 0.0, atol=1e-4)
    
    # The final cost found by the algorithm should be 0.0 (bias cancelled)
    assert np.isclose(result.metrics['score_final'], 0.0, atol=1e-4)

def _tuner(dummy_logger, data, inc, penalty=0.0, frozen=None, seed=None):
    tuner = Tuner1D(inc=inc, penalty=penalty, logger=dummy_logger)
    tuner.seed = seed
    tuner.setup_parameters(data['current_values'], data['ref_params'], frozen or {})
    tuner.prepare_data(
        data['sensitivity'], data['difference'], data['reference'],
        data['weights_flux'], data['weights_season'], data['weights_region']
    )
    return tuner


def test_bvls_closest_to_reference(dummy_logger, mock_1d_data):
    """
    With two free parameters and one target, many changes cancel the bias of +5.
    'bvls' returns the one with the smallest relative distance from the reference:
    relative changes (-1.25, +1.25), i.e. paramA -1.25 and paramB +2.5.
    """
    result = _tuner(dummy_logger, mock_1d_data, inc=3.0).optimize(method='bvls')

    assert np.isclose(result.optimal_changes['paramA'], -1.25, atol=1e-8)
    assert np.isclose(result.optimal_changes['paramB'], 2.5, atol=1e-8)
    assert np.isclose(result.metrics['score_final'], 0.0, atol=1e-12)
    assert result.metrics['solver'] == 'bvls'
    assert result.metrics['bvls_stage'] == 'closed-form'
    assert result.metrics['targets_rank'] == 1
    assert result.metrics['nullspace_dim'] == 1
    assert isinstance(result.metrics['targets_singular_values'], list)
    assert isinstance(result.metrics['targets_residual'], float)


def test_bvls_bounds_active(dummy_logger, mock_1d_data):
    """With inc = 0.2 the target cannot be reached: both parameters end on their bounds, cost 4.2**2."""
    result = _tuner(dummy_logger, mock_1d_data, inc=0.2).optimize(method='bvls')

    assert np.isclose(result.optimal_changes['paramA'], -0.2, atol=1e-10)
    assert np.isclose(result.optimal_changes['paramB'], 0.4, atol=1e-10)
    assert np.isclose(result.metrics['score_final'], 17.64)
    assert result.metrics['n_at_bound'] == 2


def test_bvls_frozen_parameter(dummy_logger, mock_1d_data):
    """The same case as test_optimization_convergence, with 'bvls'."""
    result = _tuner(dummy_logger, mock_1d_data, inc=3.0, frozen={'paramB': "default"}).optimize(method='bvls')

    assert np.isclose(result.optimal_changes['paramA'], -2.5, atol=1e-10)
    assert result.optimal_changes['paramB'] == 0.0
    assert np.isclose(result.metrics['score_final'], 0.0, atol=1e-12)


def test_bvls_agrees_with_lbfgsb_when_the_minimum_is_unique(dummy_logger, mock_1d_data):
    """With a penalty the cost has a single minimum: both methods must find it."""
    direct = _tuner(dummy_logger, mock_1d_data, inc=3.0, penalty=1.0).optimize(method='bvls')
    lbfgsb = _tuner(dummy_logger, mock_1d_data, inc=3.0, penalty=1.0).optimize(method='L-BFGS-B')

    for p in ('paramA', 'paramB'):
        assert np.isclose(direct.optimal_changes[p], lbfgsb.optimal_changes[p], rtol=1e-5, atol=1e-6)
    assert np.isclose(direct.metrics['score_final'], lbfgsb.metrics['score_final'], rtol=1e-9)
    assert direct.metrics['score_final'] <= lbfgsb.metrics['score_final'] + 1e-12
    assert direct.metrics['bvls_stage'] == 'unique'


def test_bvls_does_not_depend_on_the_seed(dummy_logger, mock_1d_data):
    first = _tuner(dummy_logger, mock_1d_data, inc=3.0, seed=1).optimize(method='bvls')
    second = _tuner(dummy_logger, mock_1d_data, inc=3.0, seed=2).optimize(method='bvls')

    assert first.optimal_changes == second.optimal_changes


def test_other_methods_do_not_record_solver_metrics(dummy_logger, mock_1d_data):
    """The metrics of the existing methods are unchanged by the new one."""
    result = _tuner(dummy_logger, mock_1d_data, inc=3.0, frozen={'paramB': "default"}).optimize(method='L-BFGS-B')

    for key in ('solver', 'bvls_stage', 'targets_residual', 'targets_singular_values', 'targets_rank', 'nullspace_dim'):
        assert key not in result.metrics


def test_negative_weight_holds_the_target_exactly(dummy_logger, mock_1d_data):
    """
    A negative weight asks for the target to be met exactly ('bvls' only).
    Here it is the only target, so the result is the closest-to-reference solution,
    and the score counts the target with the size of its weight.
    """
    data = dict(mock_1d_data, weights_flux={'net_toa': -3.0})
    tuner = _tuner(dummy_logger, data, inc=3.0)
    result = tuner.optimize(method='bvls')

    assert np.isclose(result.optimal_changes['paramA'], -1.25, atol=1e-8)
    assert np.isclose(result.optimal_changes['paramB'], 2.5, atol=1e-8)
    assert np.isclose(result.metrics['score_init'], 3.0 * 25.0)
    assert np.isclose(result.metrics['score_final'], 0.0, atol=1e-12)
    assert result.metrics['exact_targets'] == ['net_toa | ALL | Global']
    assert result.metrics['exact_residual'] < 1e-10
    assert result.metrics['exact_nullspace_dim'] == 1

    # reported among the targets, with its (negative) weight, not among the diagnostics
    targets = result.bias_evaluation['targets']
    assert [t['variable'] for t in targets] == ['net_toa']
    assert targets[0]['weight'] == -3.0
    assert abs(targets[0]['bias_final']) < 1e-9
    assert result.bias_evaluation['diagnostics'] == []


def test_negative_weight_with_a_second_target(dummy_logger):
    """net_toa is held at zero while rsnt, which cannot reach zero at the same time, is reduced."""
    data = {
        'current_values': {'paramA': 1.0, 'paramB': 2.0},
        'ref_params': {'paramA': 1.0, 'paramB': 2.0},
        'difference': {'net_toa': {'ALL': {'Global': 5.0}}, 'rsnt': {'ALL': {'Global': 1.0}}},
        'sensitivity': {
            'paramA': {'net_toa': {'ALL': {'Global': [2.0, 0.0]}}, 'rsnt': {'ALL': {'Global': [1.0, 0.0]}}},
            'paramB': {'net_toa': {'ALL': {'Global': [-1.0, 0.0]}}, 'rsnt': {'ALL': {'Global': [1.0, 0.0]}}},
        },
        'reference': {'net_toa': {'ALL': {'Global': 100.0}}, 'rsnt': {'ALL': {'Global': 240.0}}},
        'weights_flux': {'net_toa': -1.0, 'rsnt': 1.0},
        'weights_season': {'ALL': 1.0},
        'weights_region': {'Global': 1.0},
    }
    # net_toa = 0 needs paramB = 5 + 2 paramA; rsnt = 1 + paramA + paramB = 6 + 3 paramA is zero at paramA = -2
    free = _tuner(dummy_logger, data, inc=3.0).optimize(method='bvls')
    assert np.isclose(free.optimal_changes['paramA'], -2.0, atol=1e-8)
    assert np.isclose(free.optimal_changes['paramB'], 1.0, atol=1e-8)

    # with a penalty rsnt gives way, net_toa does not
    held = _tuner(dummy_logger, data, inc=3.0, penalty=10.0).optimize(method='bvls')
    biases = {t['variable']: t['bias_final'] for t in held.bias_evaluation['targets']}
    assert abs(biases['net_toa']) < 1e-9
    assert abs(biases['rsnt']) > 0.1


def _toa_data(weights_flux, mismatch=1e-5):
    """net_toa, rsnt and rlnt with net_toa = rsnt + rlnt up to a small mismatch in the slopes."""
    sw, lw = {'paramA': 2.0, 'paramB': -1.0, 'paramC': 0.5}, {'paramA': 0.5, 'paramB': 1.5, 'paramC': -1.0}
    net = {p: (sw[p] + lw[p]) * (1 + mismatch * k) for p, k in zip(sw, (1.0, -1.0, 0.5))}
    slopes = {'net_toa': net, 'rsnt': sw, 'rlnt': lw}
    return {
        'current_values': {'paramA': 1.0, 'paramB': 2.0, 'paramC': 4.0},
        'ref_params': {'paramA': 1.0, 'paramB': 2.0, 'paramC': 4.0},
        'difference': {v: {'ALL': {'Global': b}} for v, b in (('net_toa', 1.0), ('rsnt', 3.0), ('rlnt', -2.0))},
        'sensitivity': {p: {v: {'ALL': {'Global': [slopes[v][p], 0.0]}} for v in slopes} for p in sw},
        'reference': {v: {'ALL': {'Global': r}} for v, r in (('net_toa', 1.0), ('rsnt', 240.0), ('rlnt', -239.0))},
        'weights_flux': weights_flux,
        'weights_season': {'ALL': 1.0},
        'weights_region': {'Global': 1.0},
    }


def test_nearly_redundant_targets_are_logged_and_recorded(caplog):
    """net_toa, rsnt and rlnt all weighted: a warning names the combination that is not controlled."""
    import logging
    logger = logging.getLogger('test_bvls_rtol')
    logger.setLevel(logging.WARNING)
    with caplog.at_level(logging.WARNING, logger='test_bvls_rtol'):
        result = _tuner(logger, _toa_data({'net_toa': 50.0, 'rsnt': 10.0, 'rlnt': 10.0}), inc=3.0).optimize(method='bvls')
    assert result.metrics['bvls_rtol'] == 1e-4 and result.metrics['targets_rank'] == 2
    dropped = result.metrics['dropped_targets']
    assert len(dropped) == 1 and isinstance(dropped[0]['relative_leverage'], float)
    for name in ('net_toa | ALL | Global', 'rsnt | ALL | Global', 'rlnt | ALL | Global'):
        assert name in dropped[0]['combination']
    warnings = [r.getMessage() for r in caplog.records if 'nearly redundant' in r.getMessage()]
    assert len(warnings) == 1 and 'net_toa' in warnings[0] and 'bvls_rtol' in warnings[0]

    # the same tuning as with rsnt and rlnt alone, which gives no warning
    caplog.clear()
    with caplog.at_level(logging.WARNING, logger='test_bvls_rtol'):
        parts = _tuner(logger, _toa_data({'net_toa': 0.0, 'rsnt': 10.0, 'rlnt': 10.0}), inc=3.0).optimize(method='bvls')
    assert not [r for r in caplog.records if 'nearly redundant' in r.getMessage()]
    assert 'dropped_targets' not in parts.metrics
    for p in ('paramA', 'paramB', 'paramC'):
        assert np.isclose(result.optimal_changes[p], parts.optimal_changes[p], atol=1e-4)


def test_bvls_rtol_can_be_set(dummy_logger):
    """With a lower bvls_rtol the third direction is kept: three independent targets, nothing reported."""
    tuner = _tuner(dummy_logger, _toa_data({'net_toa': 50.0, 'rsnt': 10.0, 'rlnt': 10.0}), inc=3.0)
    tuner.bvls_rtol = 1e-8
    result = tuner.optimize(method='bvls')
    assert result.metrics['bvls_rtol'] == 1e-8 and result.metrics['targets_rank'] == 3
    assert 'dropped_targets' not in result.metrics


def test_negative_weight_needs_bvls(dummy_logger, mock_1d_data):
    """The other methods cannot hold a target exactly: they must refuse, not ignore the target."""
    import pytest

    data = dict(mock_1d_data, weights_flux={'net_toa': -1.0})
    for method in ('L-BFGS-B', 'dual_annealing', 'differential_evolution', 'shgo'):
        with pytest.raises(ValueError, match="bvls"):
            _tuner(dummy_logger, data, inc=3.0).optimize(method=method)
