"""
Tests of the configuration split between 1D tuning ('targets') and 2D tuning
('spatial_tuning.weights' and 'spatial_tuning.weights_region'), with the old top-level
weights still accepted, with a warning.
"""
from types import SimpleNamespace

import pytest

from ectuner.libs.config import Config
from ectuner.libs.utils import get_1d_targets, get_2d_weights, check_2d_files
from ectuner.libs.exporter import save_model_yaml


class ListLogger:
    """Minimal logger that keeps the messages, to check the warnings."""

    def __init__(self):
        self.warnings, self.infos = [], []

    def warning(self, msg):
        self.warnings.append(str(msg))

    def info(self, msg):
        self.infos.append(str(msg))


def make_config(d):
    """Config built from a dictionary instead of a file."""
    cfg = Config()
    cfg.config.update(d)
    return cfg


# ----------------------------------------------------------------------------- 1D

def test_1d_targets_list(mock_1d_data):
    logger = ListLogger()
    cfg = make_config({'targets': [{'variable': 'net_toa', 'region': 'Global', 'weight': 2.0}]})
    targets = get_1d_targets(cfg, mock_1d_data['sensitivity'], logger)
    assert targets == {('net_toa', 'ALL', 'Global'): 2.0}
    assert not logger.warnings


def test_1d_negative_weight_in_targets(mock_1d_data):
    cfg = make_config({'targets': [{'variable': 'net_toa', 'region': 'Global', 'weight': -50}]})
    targets = get_1d_targets(cfg, mock_1d_data['sensitivity'], ListLogger())
    assert targets == {('net_toa', 'ALL', 'Global'): -50.0}


def test_1d_old_weights_still_work_with_warning(mock_1d_data):
    logger = ListLogger()
    cfg = make_config({'weights': {'net_toa': 1.0}, 'weights_season': {'ALL': 1.0},
                       'weights_region': {'Global': 1.0}})
    targets = get_1d_targets(cfg, mock_1d_data['sensitivity'], logger)
    assert targets == {('net_toa', 'ALL', 'Global'): 1.0}
    assert any('deprecated' in w for w in logger.warnings)


def test_1d_ignores_spatial_weights(mock_1d_data):
    # 2D weights only: no 1D target, and the error says where 2D weights belong
    cfg = make_config({'spatial_tuning': {'weights': {'net_toa': 1.0}}})
    with pytest.raises(ValueError, match="No 1D target"):
        get_1d_targets(cfg, mock_1d_data['sensitivity'], ListLogger())


def test_1d_no_target_raises(mock_1d_data):
    with pytest.raises(ValueError, match="No 1D target"):
        get_1d_targets(make_config({}), mock_1d_data['sensitivity'], ListLogger())


# ----------------------------------------------------------------------------- 2D

def test_2d_weights_new_keys():
    logger = ListLogger()
    cfg = make_config({'spatial_tuning': {'alpha': 0.4, 'weights': {'rsnt': 10, 'rlnt': -10},
                                          'weights_region': {'Global': 1}}})
    w_flux, w_region = get_2d_weights(cfg, logger)
    assert w_flux == {'rsnt': 10.0, 'rlnt': -10.0}
    assert w_region == {'Global': 1.0}
    assert not logger.warnings


def test_2d_weights_old_keys_with_warning():
    logger = ListLogger()
    cfg = make_config({'weights': {'rsnt': 5}, 'weights_region': {'Tropical': 1},
                       'spatial_tuning': {'alpha': 0}})
    w_flux, w_region = get_2d_weights(cfg, logger)
    assert w_flux == {'rsnt': 5.0}
    assert w_region == {'Tropical': 1.0}
    assert len(logger.warnings) == 1 and 'deprecated' in logger.warnings[0]


def test_2d_new_keys_take_precedence():
    logger = ListLogger()
    cfg = make_config({'weights': {'net_toa': 1}, 'weights_region': {'NH': 1},
                       'spatial_tuning': {'weights': {'rsnt': 2}, 'weights_region': {'Global': 1}}})
    assert get_2d_weights(cfg, logger) == ({'rsnt': 2.0}, {'Global': 1.0})
    assert not logger.warnings


def test_2d_region_weights_optional():
    # no region weights: empty dictionary, which get_region_mask reads as the whole globe
    cfg = make_config({'spatial_tuning': {'weights': {'rsnt': 1}}})
    assert get_2d_weights(cfg, ListLogger()) == ({'rsnt': 1.0}, {})


def test_2d_no_weights_raises():
    # a 1D-only configuration: targets but no 2D weights
    cfg = make_config({'targets': [{'variable': 'rsnt', 'region': 'Global'}],
                       'weights': {'rsnt': 0.0}})
    with pytest.raises(ValueError, match="No 2D target"):
        get_2d_weights(cfg, ListLogger())


def test_check_2d_files():
    with pytest.raises(ValueError, match="ref_2d_dir, base_2d_dir"):
        check_2d_files(make_config({'files': {'sensitivity_nc': 'sens.nc'}}))
    check_2d_files(make_config({'files': {'sensitivity_nc': 's.nc', 'ref_2d_dir': 'r/', 'base_2d_dir': 'b/'}}))


# ----------------------------------------------------------------------------- exporter

def _result(metric, **extra):
    """Smallest result object that save_model_yaml can write."""
    metrics = {'metric_name': metric, 'score_init': 1.0}
    if metric != '1D_scalars':
        metrics.update(total_global_cost_init=1.0, total_spatial_cost_init=1.0,
                       total_spatial_cost=0.5, total_global_cost=0.5)
    return SimpleNamespace(get_new_parameters=lambda: {'paramA': 1.1}, metrics=metrics, var_metrics={},
                           bias_evaluation={'targets': [], 'diagnostics': []}, **extra)


def test_exporter_2d_weights_from_result(tmp_path):
    path = tmp_path / 'tuned.yml'
    res = _result('l2', weights_flux={'rsnt': 10.0}, weights_region={'Global': 1.0})
    save_model_yaml(res, str(path), {'g': ['paramA']})
    text = path.read_text()
    assert text.count('# weights (flux):') == 1
    assert '#   rsnt: 10.0' in text and '#   Global: 1.0' in text


def test_exporter_old_call_with_empty_weights(tmp_path):
    # the loop scripts call it with config.get('weights', {}), which is {} in a new configuration
    path = tmp_path / 'tuned.yml'
    res = _result('l2', weights_flux={'rsnt': 10.0}, weights_region={})
    save_model_yaml(res, str(path), {'g': ['paramA']}, {}, {})
    assert '#   rsnt: 10.0' in path.read_text()


def test_exporter_1d_writes_targets_only(tmp_path):
    path = tmp_path / 'tuned.yml'
    res = _result('1D_scalars', targets={('net_toa', 'ALL', 'Global'): -50.0})
    save_model_yaml(res, str(path), {'g': ['paramA']}, {'net_toa': 0.0}, {'Global': 1.0})
    text = path.read_text()
    assert '# weights (flux):' not in text
    assert '#   net_toa | ALL | Global: -50 (held exactly)' in text