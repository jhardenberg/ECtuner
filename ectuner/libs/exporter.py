"""
Export and Presentation Module for ECtuner.

Handles logging summaries and writing model-compatible configurations to disk.
"""
import os
import numpy as np
from tabulate import tabulate
from ruamel.yaml import YAML
from typing import Dict, List, Any, Optional

# Import only for type hinting
from typing import TYPE_CHECKING
if TYPE_CHECKING:
    from .result import TuningResult

def _fmt(x, spec=".4f"):
    return "n/a" if x is None else format(x, spec)

def get_yaml_parser() -> YAML:
    """Configures the YAML parser to natively support NumPy types."""
    yaml_ru = YAML(typ="rt")
    yaml_ru.indent(mapping=2, sequence=2, offset=0)
    yaml_ru.preserve_quotes = True

    def represent_numpy_float(representer, data):
        return representer.represent_float(float(data))

    def represent_numpy_int(representer, data):
        return representer.represent_int(int(data))

    def represent_numpy_array(representer, data):
        return representer.represent_list(data.tolist())

    yaml_ru.representer.add_representer(np.floating, represent_numpy_float)
    yaml_ru.representer.add_representer(np.float64, represent_numpy_float)
    yaml_ru.representer.add_representer(np.float32, represent_numpy_float)
    yaml_ru.representer.add_representer(np.integer, represent_numpy_int)
    yaml_ru.representer.add_representer(np.int64, represent_numpy_int)
    yaml_ru.representer.add_representer(np.int32, represent_numpy_int)
    yaml_ru.representer.add_representer(np.ndarray, represent_numpy_array)

    return yaml_ru

def print_summary(result: 'TuningResult', logger: Any) -> None:
    """
    Prints the parameter summary table and bias evaluation in the log.

    Args:
        result: The TuningResult object containing optimization data.
        logger: The configured logger instance.
    """
    outtable = []
    new_params = result.get_new_parameters()
    
    for p in result.param_names:
        old_val = result.initial_values[p]
        new_val = new_params[p]
        change = result.optimal_changes[p]
        
        # Safe relative calculations
        rel_change = change / old_val if old_val != 0 else 0.0
        dist_ref = (new_val - result.ref_values[p]) / result.ref_values[p] if result.ref_values[p] != 0 else 0.0
        
        min_c, max_c = result.bounds.get(p, (None, None))
        outtable.append([p, new_val, old_val, change, rel_change, min_c, max_c, dist_ref])

    head = ['Parameter', 'New value', 'Old value', 'Change', 'Rel. change', 'Min change', 'Max change', 'Dist. from ref.']
    
    logger.info("\nParameters Optimization Result:")
    logger.info("-" * 80)
    table_str = tabulate(outtable, headers=head, floatfmt=".4e", stralign='center', tablefmt='orgtbl')
    for line in table_str.split('\n'):
        logger.info(line)
    logger.info("-" * 80 + "\n")

    if result.bias_evaluation:
        _print_biases(result, logger)


def _print_biases(result: 'TuningResult', logger: Any) -> None:
    """Internal helper to print the colorized bias tables."""
    logger.info("\n" + " OPTIMIZATION SUMMARY (Biases: Model - Target) ".center(90, "="))
    logger.info("Goal: Bring Biases to 0.0\n")

    targets = result.bias_evaluation.get('targets', [])
    diagnostics = result.bias_evaluation.get('diagnostics', [])

    if targets:
        logger.info(" PRIMARY TUNING TARGETS ".center(90, "-"))
        _print_bias_table(logger, targets)

    if diagnostics:
        logger.info("\n" + " DIAGNOSTIC SIDE-EFFECTS ".center(90, "-"))
        _print_bias_table(logger, diagnostics)

    logger.info("=" * 90 + "\n")

    
def _print_bias_table(logger: Any, data: List[Dict[str, Any]]) -> None:
    """Internal helper to format a single bias table."""
    header = f"{'Variable':<12} | {'Season':<6} | {'Region':<12} | {'Weight':<6} | {'Bias Init':>10} -> {'Bias Final':>10} | {'Status'}"
    logger.info(header)
    logger.info("-" * len(header))
    for r in data:
        color = "\033[92m" if r['status'] == "IMPROVED" else "\033[91m"
        reset = "\033[0m"
        logger.info(
            f"{r['variable']:<12} | {r['season']:<6} | {r['region']:<12} | "
            f"{r['weight']:<6.2f} | {r['bias_init']:>10.3f} -> {color}{r['bias_final']:>10.3f}{reset} | {r['status']}"
        )
    if any(r['weight'] < 0 for r in data):
        logger.info("Negative weight: target held exactly.")


def save_model_yaml(result: 'TuningResult', filepath: str, parameter_group_config: Dict[str, List[str]],
                    weights_flux: Optional[Dict[str, float]] = None,
                    weights_region: Optional[Dict[str, float]] = None) -> None:
    """
    Writes the YAML file in the format required by the OIFS Script Engine.

    Args:
        result: The TuningResult object containing optimization data.
        filepath: Destination path for the output YAML file.
        parameter_group_config: Mapping of group names (e.g., 'NAMCUMF') to parameter lists.
        weights_flux, weights_region: Weights to report for a 2D run. Optional: the weights
            stored in the result by ``run_2d_tuning`` are used first. A 1D run reports its
            targets instead.
    """
    os.makedirs(os.path.dirname(os.path.abspath(filepath)), exist_ok=True)
    
    yaml_ru = get_yaml_parser()

    new_params = result.get_new_parameters()
    tuning_block = {}
    
    for pg_name, param_list in parameter_group_config.items():
        current_group = {}
        for p in param_list:
            if p in new_params:
                current_group[p] = float(f"{new_params[p]:.4e}")
        
        if current_group:
            tuning_block[pg_name] = current_group

    full_structure = [{"base.context": {"model_config": {"oifs": {"tuning": tuning_block}}}}]

    with open(filepath, "w") as f:
        yaml_ru.dump(full_structure, f)
        
        # Metadata as comments
        f.write("\n# --- ECtuner Meta-Diagnostics ---\n")
        f.write(f"# metric_used: {result.metrics.get('metric_name')}\n")
        f.write(f"# score_init: {result.metrics.get('score_init'):.8f}\n")
        if result.metrics.get('metric_name') != '1D_scalars':
            f.write(f"# total_global_cost_init: {result.metrics.get('total_global_cost_init'):.8f}\n")
            f.write(f"# total_spatial_cost_init: {result.metrics.get('total_spatial_cost_init'):.8f}\n")
            f.write(f"# total_spatial_cost: {result.metrics.get('total_spatial_cost'):.8f}\n")
            f.write(f"# total_global_cost: {result.metrics.get('total_global_cost'):.8f}\n")
            
        f.write(f"# alpha: {result.metrics.get('alpha')} | penalty: {result.metrics.get('penalty')} | inc: {result.metrics.get('inc')} | bounds_around: {result.metrics.get('bounds_around')}\n")

        f.write(f"# seed: {result.metrics.get('seed')} | drift_cap: {result.metrics.get('drift_cap')} | "
           f"drift_rms: {_fmt(result.metrics.get('drift_rms'), '.1%')} | "
           f"drift_max: {_fmt(result.metrics.get('drift_max'), '.1%')} | "
           f"n_at_bound: {result.metrics.get('n_at_bound')}\n")
        
        if result.metrics.get('solver'):
            f.write(f"# solver: {result.metrics.get('solver')} | stage: {result.metrics.get('bvls_stage')} | "
                    f"targets_rank: {result.metrics.get('targets_rank')} | "
                    f"nullspace_dim: {result.metrics.get('nullspace_dim')}\n")
            if result.metrics.get('exact_targets'):
                f.write(f"# targets held exactly: {'; '.join(result.metrics['exact_targets'])} | "
                        f"exact_residual: {result.metrics.get('exact_residual'):.2e} | "
                        f"directions left for the other targets: {result.metrics.get('exact_nullspace_dim')}\n")
            for d in result.metrics.get('dropped_targets') or []:
                f.write(f"# nearly redundant targets, not controlled separately (relative leverage "
                        f"{d['relative_leverage']:.1e} < bvls_rtol {result.metrics.get('bvls_rtol'):g}): "
                        f"{d['combination']}\n")

        targets = getattr(result, 'targets', None)           # 1D: one weight per target
        if targets:
            f.write("# targets (variable | season | region: weight):\n")
            for (v, s, r), w in targets.items():
                f.write(f"#   {v} | {s} | {r}: {w:g}{' (held exactly)' if w < 0 else ''}\n")
        else:                                                 # 2D: one weight per variable and region
            w_flux = getattr(result, 'weights_flux', None) or weights_flux or {}
            w_region = getattr(result, 'weights_region', None) or weights_region or {}
            f.write("# weights (flux):\n")
            for k, v in w_flux.items():
                f.write(f"#   {k}: {v}\n")
            if w_region:
                f.write("# weights (region):\n")
                for k, v in w_region.items():
                    f.write(f"#   {k}: {v}\n")
                
        for var_name, stats in result.var_metrics.items():
            f.write(f"# {var_name}_predicted_global_bias: {stats.get('predicted_global_bias'):.6f}\n")
            f.write(f"# {var_name}_spatial_cost: {stats.get('spatial_cost'):.6f}\n")
            f.write(f"# {var_name}_initial_global_bias: {stats.get('initial_global_bias'):.6f}\n")
            f.write(f"# {var_name}_initial_spatial_cost: {stats.get('initial_spatial_cost'):.6f}\n")

        targets = result.bias_evaluation.get('targets', [])
        side_effects = [r for r in result.bias_evaluation.get('diagnostics', [])
                        if r['region'] == 'Global' and r['season'] == 'ALL']
        for label, rows in (("targets", targets),
                            ("side effects, Global only, not in cost", side_effects)):
            if rows:
                f.write(f"# biases seen by the tuner, {label} (model - target), init -> final:\n")
                for r in rows:
                    ref = r.get('ref_val')
                    ref_s = f"{ref:.4f}" if ref is not None else "n/a"
                    f.write(f"#   {r['variable']} | {r['season']} | {r['region']}: target {ref_s} | "
                            f"bias {r['bias_init']:+.4f} -> {r['bias_final']:+.4f}\n")

    print(f"Structured tuning YAML written to: {filepath}")


def save_diagnostics_yaml(result: 'TuningResult', filepath: str) -> None:
    """
    Exports the detailed optimization results to a YAML file for data analysis.

    Args:
        result: The TuningResult object containing optimization data.
        filepath: Destination path for the diagnostic YAML file.
    """
    os.makedirs(os.path.dirname(os.path.abspath(filepath)), exist_ok=True)
    
    new_params = result.get_new_parameters()
    params_list = []
    for p in result.param_names:
        old_val = result.initial_values[p]
        new_val = new_params[p]
        change_abs = new_val - old_val
        change_rel = change_abs / old_val if old_val != 0 else 0.
        params_list.append({
            'name': p,
            'old_value': float(old_val),
            'new_value': float(new_val),
            'change_abs': float(change_abs),
            'change_rel': float(change_rel),
            'ref_value': float(result.ref_values[p])
        })

    diagnostic_data = {
        'metrics': result.metrics,
        'var_metrics': result.var_metrics,
        'parameters': params_list,
        'biases': result.bias_evaluation
    }

    yaml_ru = get_yaml_parser()
    yaml_ru.default_flow_style = False  # Use block style for better readability
    
    with open(filepath, 'w') as f:
        yaml_ru.dump(diagnostic_data, f)
        
    print(f"Diagnostic YAML written to: {filepath}")