import logging

import numpy as np
import pytest

from ectuner.libs.tuner import Tuner2D

def test_objective_function_2d_math(dummy_logger, mock_2d_data):
    """
    Test the mathematical correctness of the objective function in Tuner2D.
    This test checks that the cost is computed correctly when using a hybrid cost function
    """
    # alpha=0.5 (50% spatial cost, 50% global cost). 
    # Metric L2 (quadratic error)
    tuner = Tuner2D(inc=0.2, penalty=0.0, alpha=0.5, metric='l2', logger=dummy_logger)
    
    tuner.setup_parameters(mock_2d_data['current_values'], mock_2d_data['ref_params'], {})
    tuner.prepare_data(
        mock_2d_data['bias_maps'], mock_2d_data['ref_maps'],
        mock_2d_data['ds_sens'], mock_2d_data['mask_2d'],
        mock_2d_data['weights_flux'], mock_2d_data['weights_region']
    )

    # each pixel has a bias of 5.0, and the weights are all 1.0, 
    # so the spatial cost is:
    # Spatial cost L2 (MSE) = (5.0^2 + 5.0^2 + 5.0^2 + 5.0^2) / 4 pesi = 25.0
    # Global cost L2 (Bias medio)^2 = (5.0)^2 = 25.0
    # Total cost (alpha 0.5) = (0.5 * 25.0) + (0.5 * 25.0) = 25.0
    changes_zero = np.array([0.0, 0.0])
    cost_zero = tuner._objective_function(changes_zero)

    # try to solve the bias (paramA go down by 2.5)
    changes_perfect = np.array([-2.5, 0.0])
    cost_perfect = tuner._objective_function(changes_perfect)

    assert np.isclose(cost_zero, 25.0), f"expected 25.0, got {cost_zero}"
    assert np.isclose(cost_perfect, 0.0), f"expected 0.0, got {cost_perfect}"


def test_optimization_convergence_2d(dummy_logger, mock_2d_data):
    """
    Verify that the vectorized SciPy solver in 2D converges to the exact solution 
    and correctly computes diagnostic costs (RMSE and MAE).
    """
    
    tuner = Tuner2D(inc=3.0, penalty=0.0, alpha=0.0, metric='l1', logger=dummy_logger)
    
    # ParamB frozen to default, so the optimizer should only adjust paramA to fix the bias.
    frozen_config = {'paramB': "default"}
    
    tuner.setup_parameters(mock_2d_data['current_values'], mock_2d_data['ref_params'], frozen_config)
    tuner.prepare_data(
        mock_2d_data['bias_maps'], mock_2d_data['ref_maps'],
        mock_2d_data['ds_sens'], mock_2d_data['mask_2d'],
        mock_2d_data['weights_flux'], mock_2d_data['weights_region']
    )

    result = tuner.optimize(method='differential_evolution')

    assert np.isclose(result.optimal_changes['paramA'], -2.5, atol=1e-4)
    assert np.isclose(result.optimal_changes['paramB'], 0.0, atol=1e-4)
    
    assert np.isclose(result.metrics['total_spatial_cost'], 0.0, atol=1e-4)

import logging

def test_frozen_parameter_warning_and_shift(caplog, mock_2d_data):
    """
    Verify that freezing a parameter beyond the linear threshold (inc) generates 
    a warning and correctly applies the shift on the 2D map.
    """
    # local logger for the test
    logger = logging.getLogger("test_frozen")
    logger.setLevel(logging.WARNING)
    
    tuner = Tuner2D(inc=0.2, penalty=0.0, alpha=0.5, metric='l2', logger=logger)
    
    # paramA is frozen to 1.5, which is a shift of +0.5 from the reference (1.0).
    frozen_config = {'paramA': 1.5}
    tuner.setup_parameters(mock_2d_data['current_values'], mock_2d_data['ref_params'], frozen_config)
    
    with caplog.at_level(logging.WARNING):
        tuner.prepare_data(
            mock_2d_data['bias_maps'], mock_2d_data['ref_maps'],
            mock_2d_data['ds_sens'], mock_2d_data['mask_2d'],
            mock_2d_data['weights_flux'], mock_2d_data['weights_region']
        )
    
    assert "CRITICAL: Frozen parameter 'paramA' is shifted" in caplog.text, "Warning not printed"
    
    # Check that the bias map has been shifted by +1.0 (Δp × slope = 0.5 × 2.0)
    shifted_bias = tuner.bias_maps_2d['net_toa'].values
    assert np.allclose(shifted_bias, 6.0), f"Expected bias 6.0, but found: {shifted_bias}"

def test_nan_pixel_masking_2d(dummy_logger, mock_2d_data):
    """
    Verify that NaN pixels (e.g., ocean or land in masked maps) 
    are discarded without crashing the flattening or optimizer.
    """
    
    mock_2d_data['bias_maps']['net_toa'].values[0, 0] = np.nan
    
    tuner = Tuner2D(inc=0.2, penalty=0.0, alpha=0.5, metric='l2', logger=dummy_logger)
    tuner.setup_parameters(mock_2d_data['current_values'], mock_2d_data['ref_params'], {})
    
    tuner.prepare_data(
        mock_2d_data['bias_maps'], mock_2d_data['ref_maps'],
        mock_2d_data['ds_sens'], mock_2d_data['mask_2d'],
        mock_2d_data['weights_flux'], mock_2d_data['weights_region']
    )
    
    assert len(tuner.bias_flat['net_toa']) == 3, "Flattened bias should have 3 valid pixels after masking NaN"
    assert len(tuner.weights_vector_var['net_toa']) == 3
    assert tuner.sens_matrices_spatial['net_toa'].shape[0] == 3
    
    cost = tuner._objective_function(np.array([0.0, 0.0]))
    assert not np.isnan(cost), "The cost function returned NaN due to unhandled masks"

def _tuner_2d(data, logger, weights_flux=None, alpha=0.0, penalty=0.0, metric='l2', inc=0.5,
              weights_region=None):
    """Tuner2D prepared on a mock dataset."""
    from ectuner.libs.utils import get_region_mask

    weights_region = weights_region or data['weights_region']
    tuner = Tuner2D(inc=inc, penalty=penalty, alpha=alpha, metric=metric, logger=logger)
    tuner.seed = 3
    tuner.setup_parameters(data['current_values'], data['ref_params'], {})
    tuner.prepare_data(
        {k: v.copy() for k, v in data['bias_maps'].items()}, data['ref_maps'], data['ds_sens'],
        get_region_mask(data['ds_sens'], weights_region),
        weights_flux or data['weights_flux'], weights_region
    )
    return tuner


def _global_row(result, var):
    """The 'Global' row of a variable in the table of the targets."""
    return next(r for r in result.bias_evaluation['targets'] if r['variable'] == var and r['region'] == 'Global')


@pytest.mark.parametrize("alpha", [0.0, 0.4])
@pytest.mark.parametrize("penalty", [0.0, 2.0])
def test_bvls_2d_is_the_minimum_of_the_same_cost(dummy_logger, mock_2d_grid, alpha, penalty):
    """With metric l2, 'bvls' minimises the cost of the other methods: never worse, and repeatable."""
    tuner = _tuner_2d(mock_2d_grid, dummy_logger, alpha=alpha, penalty=penalty)
    result = tuner.optimize(method='bvls')
    changes = np.array([result.optimal_changes[p] for p in tuner.opt_params])
    annealed = tuner.run_optimizer('dual_annealing')
    assert tuner._objective_function(changes) <= tuner._objective_function(annealed) * (1 + 1e-9)
    assert np.isclose(tuner._objective_function(changes), tuner._objective_function(annealed), rtol=1e-4)
    assert result.metrics['solver'] == 'bvls' and result.metrics['bvls_stage'] == 'unique'
    assert np.isclose(result.metrics['score_final'], tuner._objective_function(changes))
    assert 'exact_targets' not in result.metrics

    again = _tuner_2d(mock_2d_grid, dummy_logger, alpha=alpha, penalty=penalty).optimize(method='bvls')
    assert all(again.optimal_changes[p] == result.optimal_changes[p] for p in tuner.opt_params)


def test_negative_weight_holds_the_global_mean_2d(dummy_logger, mock_2d_grid):
    """The mean first, then the pattern: the global mean is zero and the spatial cost is still reduced."""
    weights = {'rsnt': -2.0, 'rlnt': 1.0}
    tuner = _tuner_2d(mock_2d_grid, dummy_logger, weights_flux=weights, penalty=1.0)
    result = tuner.optimize(method='bvls')

    row = _global_row(result, 'rsnt')
    assert abs(row['bias_init']) > 0.5 and abs(row['bias_final']) < 1e-8
    assert row['weight'] == -2.0
    assert abs(result.get_predicted_global_bias('rsnt')) < 1e-8
    assert abs(_global_row(result, 'rlnt')['bias_final']) > 1e-3 and _global_row(result, 'rlnt')['weight'] == 1.0
    assert result.metrics['exact_targets'] == ['rsnt | ALL | Global']
    assert result.metrics['exact_residual'] < 1e-8
    assert result.metrics['exact_rank'] == 1 and result.metrics['exact_nullspace_dim'] == 3
    assert len(result.metrics['spatial_nullspace_singular_values']) == 3

    # holding the mean costs something, but the cost is still below the starting point
    free = _tuner_2d(mock_2d_grid, dummy_logger, weights_flux={'rsnt': 2.0, 'rlnt': 1.0}, penalty=1.0)
    free_result = free.optimize(method='bvls')
    assert free_result.metrics['score_final'] <= result.metrics['score_final'] < result.metrics['score_init']
    assert abs(_global_row(free_result, 'rsnt')['bias_final']) > 1e-3


def test_held_mean_is_the_global_one_with_regional_weights(dummy_logger, mock_2d_grid):
    """With the spatial cost restricted to a region, the mean that is held is still the global one."""
    regions = {'Tropical': 1.0}
    tuner = _tuner_2d(mock_2d_grid, dummy_logger, weights_flux={'rsnt': 2.0, 'rlnt': -1.0},
                      weights_region=regions)
    result = tuner.optimize(method='bvls')
    row = _global_row(result, 'rlnt')                                   # the variable with a missing pixel
    assert abs(row['bias_init']) > 0.5 and abs(row['bias_final']) < 1e-8 and row['weight'] == -1.0
    tropics = next(r for r in result.bias_evaluation['targets']
                   if r['variable'] == 'rlnt' and r['region'] == 'Tropical')
    assert abs(tropics['bias_final']) > 1e-3 and tropics['weight'] == 1.0
    assert abs(result.get_predicted_global_bias('rlnt')) > 1e-3        # mean over the tuned region


def test_bvls_2d_with_no_weighted_variable(dummy_logger, mock_2d_grid):
    """Nothing to tune: with a penalty the parameters go back to the reference, inside the bounds."""
    tuner = _tuner_2d(mock_2d_grid, dummy_logger, weights_flux={'rsnt': 0.0, 'rlnt': 0.0}, penalty=1.0)
    result = tuner.optimize(method='bvls')
    new = result.get_new_parameters()
    assert all(np.isclose(new[p], mock_2d_grid['ref_params'][p]) for p in tuner.opt_params)


def test_held_mean_out_of_reach_2d(caplog, mock_2d_grid):
    """Bounds too tight for the mean: it is held at the closest value, with a warning."""
    logger = logging.getLogger("test_out_of_reach")
    logger.setLevel(logging.WARNING)
    tuner = _tuner_2d(mock_2d_grid, logger, weights_flux={'rsnt': -2.0, 'rlnt': 1.0}, inc=0.01)
    with caplog.at_level(logging.WARNING):
        result = tuner.optimize(method='bvls')
    assert "do not allow these global means to reach zero" in caplog.text
    assert result.metrics['exact_residual'] > 1e-3
    assert abs(_global_row(result, 'rsnt')['bias_final']) < abs(_global_row(result, 'rsnt')['bias_init'])


def test_negative_weight_needs_bvls_2d(dummy_logger, mock_2d_grid):
    tuner = _tuner_2d(mock_2d_grid, dummy_logger, weights_flux={'rsnt': -2.0, 'rlnt': 1.0})
    with pytest.raises(ValueError, match="need method 'bvls'"):
        tuner.optimize(method='dual_annealing')


def test_bvls_2d_needs_the_l2_metric(dummy_logger, mock_2d_grid):
    tuner = _tuner_2d(mock_2d_grid, dummy_logger, metric='l1')
    with pytest.raises(NotImplementedError, match="l2"):
        tuner.optimize(method='bvls')


def test_negative_weight_needs_a_map_2d(dummy_logger, mock_2d_grid):
    with pytest.raises(ValueError, match="no 2D map"):
        _tuner_2d(mock_2d_grid, dummy_logger, weights_flux={'rsnt': 1.0, 'swcf': -1.0})


def test_negative_region_weight_is_refused_2d(dummy_logger, mock_2d_grid):
    """The sign of a region weight has no meaning: it is refused, with any method."""
    tuner = Tuner2D(inc=0.5, penalty=0.0, alpha=0.0, metric='l2', logger=dummy_logger)
    tuner.setup_parameters(mock_2d_grid['current_values'], mock_2d_grid['ref_params'], {})
    with pytest.raises(ValueError, match="weights_region cannot be negative"):
        tuner.prepare_data(mock_2d_grid['bias_maps'], mock_2d_grid['ref_maps'], mock_2d_grid['ds_sens'],
                           mock_2d_grid['mask_2d'], mock_2d_grid['weights_flux'],
                           {'Global': 1.0, 'Tropical': -1.0})


def test_bvls_2d_outputs_can_be_written(dummy_logger, mock_2d_grid, tmp_path):
    """The diagnostics of a 'bvls' run hold plain numbers only, and the parameter file names the solver."""
    from ruamel.yaml import YAML
    from ectuner.libs import exporter

    weights = {'rsnt': -2.0, 'rlnt': 1.0}
    result = _tuner_2d(mock_2d_grid, dummy_logger, weights_flux=weights, penalty=1.0).optimize(method='bvls')
    exporter.print_summary(result, dummy_logger)
    exporter.save_diagnostics_yaml(result, str(tmp_path / 'diagnostics.yaml'))
    with open(tmp_path / 'diagnostics.yaml') as f:
        back = YAML(typ='safe').load(f)
    assert back['metrics']['solver'] == 'bvls'
    assert back['metrics']['exact_targets'] == ['rsnt | ALL | Global']
    assert len(back['metrics']['spatial_nullspace_singular_values']) == 3

    exporter.save_model_yaml(result, str(tmp_path / 'tuned.yml'), {'GROUP': list(mock_2d_grid['ref_params'])},
                             weights, mock_2d_grid['weights_region'])
    text = (tmp_path / 'tuned.yml').read_text()
    assert "# solver: bvls" in text and "# targets held exactly: rsnt | ALL | Global" in text


def _with_net_toa(data, mismatch=2e-5):
    """Adds net_toa = rsnt + rlnt to the mock, on the pixels where both are defined, with a small mismatch in the slopes."""
    import xarray as xr
    ds = data['ds_sens']
    net = ds.sel(variable='rsnt', drop=True) + ds.sel(variable='rlnt', drop=True)
    factor = xr.DataArray(1 + mismatch * np.array([1.0, -1.0, 0.5, -0.5]), coords=[ds.parameter], dims=['parameter'])
    net['slope'] = net['slope'] * factor
    out = dict(data)
    out['ds_sens'] = xr.concat([ds, net.expand_dims(variable=['net_toa'])], dim='variable')
    valid = data['bias_maps']['rlnt'].notnull()
    out['bias_maps'] = {'rsnt': data['bias_maps']['rsnt'].where(valid), 'rlnt': data['bias_maps']['rlnt']}
    out['bias_maps']['net_toa'] = out['bias_maps']['rsnt'] + out['bias_maps']['rlnt']
    out['ref_maps'] = dict(data['ref_maps'], net_toa=data['ref_maps']['rsnt'] * 0.0)
    return out


def test_nearly_redundant_held_means_are_logged_2d(caplog, mock_2d_grid):
    """net_toa, rsnt and rlnt all held: a warning names them, and the result is that of rsnt and rlnt held."""
    import logging
    data = _with_net_toa(mock_2d_grid)
    logger = logging.getLogger('test_bvls_rtol_2d')
    logger.setLevel(logging.WARNING)
    with caplog.at_level(logging.WARNING, logger='test_bvls_rtol_2d'):
        three = _tuner_2d(data, logger, weights_flux={'rsnt': -2.0, 'rlnt': -1.0, 'net_toa': -1.0}, penalty=1.0)
        result = three.optimize(method='bvls')
    assert result.metrics['bvls_rtol'] == 1e-4 and result.metrics['exact_rank'] == 2
    d, = result.metrics['dropped_targets']
    for var in ('rsnt', 'rlnt', 'net_toa'):
        assert f'{var} | ALL | Global' in d['combination']
        assert abs(_global_row(result, var)['bias_final']) < 1e-3
    warnings = [r.getMessage() for r in caplog.records if 'nearly redundant' in r.getMessage()]
    assert len(warnings) == 1 and 'net_toa' in warnings[0]

    two = _tuner_2d(data, logger, weights_flux={'rsnt': -2.0, 'rlnt': -1.0, 'net_toa': 1.0},
                    penalty=1.0).optimize(method='bvls')
    assert 'dropped_targets' not in two.metrics
    for p in data['ref_params']:
        assert np.isclose(result.optimal_changes[p], two.optimal_changes[p], rtol=0, atol=1e-4 * abs(data['ref_params'][p]))


def test_bvls_rtol_can_be_set_2d(dummy_logger, mock_2d_grid):
    tuner = _tuner_2d(_with_net_toa(mock_2d_grid), dummy_logger,
                      weights_flux={'rsnt': -2.0, 'rlnt': -1.0, 'net_toa': -1.0}, penalty=1.0)
    tuner.bvls_rtol = 1e-8
    result = tuner.optimize(method='bvls')
    assert result.metrics['bvls_rtol'] == 1e-8 and result.metrics['exact_rank'] == 3
    assert 'dropped_targets' not in result.metrics
