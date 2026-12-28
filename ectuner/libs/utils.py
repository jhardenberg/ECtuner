"""
Mathematical, physical, and geospatial utilities for ECtuner.

This module provides a centralized toolset for data processing. It handles:
- 1D Corrections: Temperature drifts and intrinsic model imbalances.
- Physical Derivations: Computing complex atmospheric fluxes from raw OIFS variables.
- Spatial Operations: Safely regridding multidimensional NetCDF data using CDO/smmregrid.
"""
import copy
import math
import os
import glob
import re
import logging
from typing import Dict, Any, List, Tuple, Optional, TYPE_CHECKING

FluxDict = Dict[str, Dict[str, Dict[str, float]]]

if TYPE_CHECKING:
    import xarray as xr
    from ectuner.libs.config import Config

REGION_BOUNDS = {
    'Global': (-90.0, 90.0),
    'Tropical': (-30.0, 30.0),
    'North Midlat': (30.0, 90.0),
    'South Midlat': (-90.0, -30.0),
    'North Pole': (60.0, 90.0),
    'South Pole': (-90.0, -60.0),
    'Equatorial': (-20.0, 20.0),
    'NH': (20.0, 90.0),
    'SH': (-90.0, -20.0),
}

def compute_difference(base: FluxDict, reference: FluxDict) -> FluxDict:
    """
    Computes the difference (bias) between model fluxes and reference fluxes.

    Navigates the nested dictionaries comparing available data at the 
    Variable -> Season -> Region level.

    Args:
        base (FluxDict): Nested dictionary containing the model fluxes.
            Expected format: ``{'var': {'season': {'region': value}}}``.
        reference (FluxDict): Nested dictionary containing the target observation fluxes.
            Expected format matching the ``base`` dictionary.

    Returns:
        FluxDict: A new nested dictionary containing the calculated biases 
        (model - reference). Only populates keys where both base and 
        reference data exist.
    """
    difference: FluxDict = {}
    for var, season_data in base.items():
        difference[var] = {}
        for season, region_data in season_data.items():
            difference[var][season] = {}
            for region, value in region_data.items():
                
                # Check existence in reference to avoid KeyError
                if var in reference and season in reference[var] and region in reference[var][season]:
                    difference[var][season][region] = value - reference[var][season][region]
                    
    return difference


def apply_imbalance_correction(
    reference: FluxDict, 
    imbalance: float = 0.0, 
    adjust_individual_fluxes: bool = True, 
    sw_fraction: float = 0.5
) -> FluxDict:
    """
    Corrects target fluxes for intrinsic model energy imbalances.

    If the model creates or destroys energy artificially, the ``net_toa`` reference 
    is shifted to equilibrate the tuning target.

    Args:
        reference (FluxDict): The original observation reference dictionary.
        imbalance (float, default 0.0): The intrinsic imbalance (W/m2) to be subtracted.
        adjust_individual_fluxes (bool, default True): If True, propagates the 
            correction to Shortwave (rsnt) and Longwave (rlnt) fluxes.
        sw_fraction (float, default 0.5): The fraction of the imbalance attributed 
            to the Shortwave flux. The remainder (1 - sw_fraction) is attributed 
            to the Longwave flux.

    Returns:
        FluxDict: A deep copy of the reference dictionary with the applied 
        imbalance shifts.
    """
    corrected = copy.deepcopy(reference)

    if 'net_toa' in corrected:
        corrected['net_toa']['ALL']['Global'] -= imbalance
    
    if adjust_individual_fluxes:
        if 'rsnt' in corrected:
            corrected['rsnt']['ALL']['Global'] -= sw_fraction * imbalance
        
        if 'rlnt' in corrected:
            corrected['rlnt']['ALL']['Global'] -= (1.0 - sw_fraction) * imbalance

    return corrected


def apply_temperature_correction(
    reference: FluxDict, 
    slopes: Dict[str, Any], 
    delta_t: float, 
    weights_flux: Dict[str, float], 
    weights_season: Dict[str, float], 
    weights_region: Dict[str, float], 
    target_weights: Optional[Dict[Tuple[str, str, str], float]] = None
) -> Tuple[FluxDict, List[str]]:
    """
    Modifies reference fluxes by subtracting the temperature drift.

    The correction applied is ``-(delta_t * slope)``. The function implements 
    a Fail-Fast mechanism: it raises an error if a slope is missing for a 
    specific region/variable that has an active tuning weight.

    Args:
        reference: The original observation reference dictionary.
        slopes: Nested dictionary containing the temperature regression slopes.
        delta_t: The temperature adjustment step (K).
        weights_flux: Weights assigned to each variable.
        weights_season: Weights assigned to each season.
        weights_region: Weights assigned to each spatial region.

    Returns:
        A 2-element tuple containing:
            - The corrected reference dictionary.
            - A list of warning messages for missing slopes on unweighted regions.

    Raises:
        ValueError: If a slope is missing or NaN for a variable/season/region 
            combination that possesses a combined weight different from 0.
    """
    warnings_list = []
    corrected = copy.deepcopy(reference)

    for var in corrected:
        var_weight = weights_flux.get(var, 0.0)

        for season in corrected[var]:
            season_weight = weights_season.get(season, 0.0)

            for region in corrected[var][season]:
                if target_weights is not None:
                    combined_weight = target_weights.get((var, season, region), 0.0)
                else:
                    region_weight = weights_region.get(region, 0.0)
                    combined_weight = var_weight * season_weight * region_weight
        
                # Safe extraction of the slope value
                slope = slopes.get(var, {}).get(season, {}).get(region)

                if slope is None or (isinstance(slope, float) and math.isnan(slope)):
                    if combined_weight != 0.0:
                        raise ValueError(
                            f"Slope missing or NaN for '{var}', season '{season}', "
                            f"region '{region}', but its combined weight is "
                            f"{combined_weight} (not 0)."
                        )
                    else:
                        slope = 0.0  # Safe fallback for ignored regions
                        warnings_list.append(f"Missing slope for diagnostic '{var}' ({season}, {region}). Not temperature-corrected.")

                corrected[var][season][region] -= (delta_t * slope)
            
    return corrected, warnings_list

def compute_derived_flux(ds: 'xr.Dataset', var_name: str) -> 'xr.DataArray':
    """
    Computes derived atmospheric fluxes from raw OIFS variables.
    
    Acts as the Single Source of Truth for physical definitions in ECtuner.
    If the requested variable already exists in the dataset, it is returned directly.

    Args:
        ds: The raw multidimensional dataset containing base OIFS variables.
        var_name: The name of the target flux to compute or extract.

    Returns:
        The computed data array for the requested flux.

    Raises:
        ValueError: If the requested variable is neither present in the dataset 
            nor defined in the internal physical formulas.
    """
    if var_name in ds:
        return ds[var_name]
        
    formulas = {
        'net_toa': lambda d: d['rsdt'] - d['rsut'] - d['rlut'],
        'rsnt':    lambda d: d['rsdt'] - d['rsut'],
        'rlnt':    lambda d: -1.0 * d['rlut'],  # OIFS rlut is UP (positive). We want DOWN (negative).
        'swcf':    lambda d: d['rsnt'] - d['rsntcs'] if 'rsntcs' in d else d['rsutcs'] - d['rsut'],
        'lwcf':    lambda d: d['rlnt'] - d['rlntcs'] if 'rlntcs' in d else d['rlutcs'] - d['rlut'],
        'net_sfc': lambda d: d['rsns'] + d['rlns'] - d['hfls'] - d['hfss'] - d.get('prsn', 0)*334000,
        'toamsfc': lambda d: (d['rsdt'] - d['rsut'] - d['rlut']) - (d['rsns'] + d['rlns'] - d['hfls'] - d['hfss'] - d.get('prsn', 0)*334000)
    }
    
    if var_name in formulas:
        return formulas[var_name](ds)
    else:
        raise ValueError(f"Variable '{var_name}' not found and no physical formula defined.")

def standardize_reference_signs(ref_maps: Dict[str, 'xr.DataArray']) -> Dict[str, 'xr.DataArray']:
    """
    Standardizes the signs of observational references to match model conventions.
    
    For example, CERES RLNT is positive UP, but the model convention is positive DOWN.

    Args:
        ref_maps: Dictionary mapping variable names to their observational data arrays.

    Returns:
        A new dictionary with corrected signs where applicable.
    """
    corrected = {k: v.copy() for k, v in ref_maps.items()}
    
    if 'rlnt' in corrected:
        if float(corrected['rlnt'].mean()) > 0:
            corrected['rlnt'] = -1.0 * corrected['rlnt']
            
    return corrected


def regrid_to_regular_smm_safe(
    ds_averaged: 'xr.Dataset', 
    target_grid: str, 
    method: str, 
    raw_file_path: str, 
    varname: str = None
) -> 'xr.Dataset':
    """
    Safely regrids unstructured/model grids to a regular lat/lon grid.
    
    Implements a fallback mechanism: if the specified CDO method fails 
    (e.g., 'ycon' fails on certain mask topologies), it automatically 
    falls back to bilinear interpolation ('bil').

    Args:
        ds_averaged: The input dataset to regrid.
        target_grid: The target grid resolution string (e.g., 'r180x90').
        method: The CDO interpolation method (e.g., 'ycon', 'bil').
        raw_file_path: Path to a raw model output file to extract source grid info.
        varname (optional): Forces a variable name on the dataset before regridding.

    Returns:
        The safely regridded dataset.

    Raises:
        ImportError: If the 'smmregrid' package is not installed.
    """
    import logging
    import xarray as xr
    try:
        from smmregrid import cdo_generate_weights, Regridder
    except ImportError:
        raise ImportError("smmregrid is required for 2D spatial tuning. Please install it.")

    if varname and ds_averaged.name is None:
        ds_averaged.name = varname

    # Se è già su una griglia regolare (lat, lon) e non ha coordinate 'cell', salta.
    if 'lat' in ds_averaged.coords and 'lon' in ds_averaged.coords and 'cell' not in ds_averaged.dims:
        return ds_averaged

    ds_raw = xr.open_dataset(raw_file_path)
    t_dim = 'time_counter' if 'time_counter' in ds_raw.dims else 'time'
    source_grid = ds_raw.isel({t_dim: 0}) 

    if 'lat' in source_grid.coords: source_grid.lat.attrs['units'] = 'degrees_north'
    if 'lon' in source_grid.coords: source_grid.lon.attrs['units'] = 'degrees_east'

    try:
        weights = cdo_generate_weights(source_grid, target_grid=target_grid, method=method)
    except Exception as e:
        logging.warning(f"Regridding method '{method}' failed ({e}). Falling back to 'bil'...")
        weights = cdo_generate_weights(source_grid, target_grid=target_grid, method='bil')
    
    regridder = Regridder(weights=weights)
    return regridder.regrid(ds_averaged)


def save_diagnostic_maps(
    output_path: str, 
    target_vars: list, 
    bias_maps: dict, 
    ds_sens: 'xr.Dataset', 
    params: list, 
    optimal_changes: dict, 
) -> None:
    """
    Generates and saves a NetCDF file containing initial and predicted 2D biases.

    Args:
        output_path: Destination file path for the NetCDF diagnostic map.
        target_vars: List of atmospheric variables targeted during tuning.
        bias_maps: Dictionary mapping variables to their initial spatial bias arrays.
        ds_sens: The full sensitivity dataset containing slope and R2 values.
        params: List of active tuning parameters.
        optimal_changes: Dictionary containing the calculated optimal shifts per parameter.
    """
    import xarray as xr
    import logging
    
    diagnostics = []
    for var in target_vars:
        bias_init = bias_maps[var]
        delta_pred = xr.zeros_like(bias_init)
        
        for p in params:
            slope = ds_sens.sel(variable=var, parameter=p).slope.drop_vars(['variable', 'parameter'], errors='ignore')
            delta_pred += slope.fillna(0) * optimal_changes[p]
            
        bias_final = bias_init + delta_pred
        
        var_ds = xr.Dataset({
            f'{var}_bias_init': bias_init.drop_vars(['variable'], errors='ignore'),
            f'{var}_bias_final': bias_final.drop_vars(['variable'], errors='ignore'),
            f'{var}_improvement': (abs(bias_init) - abs(bias_final)).drop_vars(['variable'], errors='ignore')
        })
        diagnostics.append(var_ds)

    ds_diag = xr.merge(diagnostics, compat='override')
    ds_diag.to_netcdf(output_path)
    logging.getLogger('ectuner').info(f"Diagnostic maps saved to: {output_path}")

def get_region_mask(ds_sens: 'xr.Dataset', weights_region: Dict[str, float]) -> 'xr.DataArray':
        """
        Creates a 2D mask based on spatial regions defined in the config.
        
        The final weight of each grid cell is calculated as:
        Area_Weight (cosine of latitude) * Region_Weight.

        Args:
            ds_sens (xr.Dataset): Reference dataset to extract lat/lon coordinates.
            weights_region (Dict[str, float]): Weights mapped to region names.

        Returns:
            xr.DataArray: The computed 2D mask.
        """
        import numpy as np
        import xarray as xr
        
        lat = ds_sens.lat
        lon = ds_sens.lon
        
        mask = np.cos(np.deg2rad(lat))

        regional_weight_map = xr.DataArray(np.zeros_like(lat), coords={'lat': lat}, dims='lat')

        for region, weight in weights_region.items():
            if weight <= 0: 
                continue
            if region in REGION_BOUNDS:
                low, high = REGION_BOUNDS[region]
                regional_weight_map = regional_weight_map.where(
                    (lat < low) | (lat > high), 
                    regional_weight_map + weight
                )
        
        if regional_weight_map.max() == 0:
            regional_weight_map += 1.0

        mask_2d = (mask * regional_weight_map).expand_dims(lon=len(lon)).assign_coords(lon=lon)
        return mask_2d


def autodetect_experiment_years(config: 'Config', exp: str) -> tuple[int, int]:
    """
    Scans the raw scratch directory to find the last 20 simulated years. It is valid only if years are not specified.
    """
    y1 = config.get('args.year1')
    y2 = config.get('args.year2')
    
    if y1 is not None and y2 is not None:
        return int(y1), int(y2)
        
    print(f"[Auto-Detect] Years not fully specified. Scanning raw files for experiment '{exp}'...")
    
    raw_dir = config.get('files.raw_dir')
    if not raw_dir or not os.path.isdir(raw_dir):
            raise FileNotFoundError(f"You have to specify the raw_dir")
    pattern = os.path.join(raw_dir, exp, "output/oifs", f"{exp}_atm_cmip6_1m_*.nc")
    
    files = glob.glob(pattern)
    if not files:
        raise ValueError(f"Cannot auto-detect years: no OIFS files found matching {pattern}")
        
    years = []
    for f in files:
        match = re.search(r'_1m_(\d{4})', os.path.basename(f))
        if match:
            years.append(int(match.group(1)))
            
    if not years:
        raise ValueError("Files found, but could not parse years from filenames.")
        
    max_year = max(years)
    min_year = min(years)
    
    y2_auto = max_year
    y1_auto = max(min_year, y2_auto - 20 + 1)
    
    print(f"[Auto-Detect] Found data from {min_year} to {max_year}. Using window: {y1_auto}-{y2_auto}.")
    return y1_auto, y2_auto


def normalize_metric(metric: str) -> str:
    m = str(metric).strip().lower()
    if m in ('l1', 'mae'): return 'l1'
    if m in ('l2', 'rmse'): return 'l2'
    raise ValueError(f"Unknown metric '{metric}' (use l1/mae or l2/rmse)")


def find_reference_files(ref_dir: str, var: str, target_grid: str, period: Optional[str] = None) -> List[str]:
    """
    Lists the reference climatology files of a variable, preferring a given period.

    Files are named ``climate_average_<var>_<dataset>_<grid>_<period>.nc``. If ``period``
    is given (e.g. ``"2000-2024"``), only the files containing it are returned; if none
    matches, all the files for that variable and grid are returned so that the caller can
    decide whether to warn.

    Args:
        ref_dir: Directory containing the reference climatologies.
        var: Variable name (e.g. ``"rsnt"``).
        target_grid: Grid tag contained in the file name (e.g. ``"r180x90"``).
        period: Optional period string to look for in the file name.

    Returns:
        Sorted list of matching file paths (possibly empty).
    """
    base = os.path.join(ref_dir, f"climate_average_{var}_*{target_grid}*")
    files = sorted(glob.glob(f"{base}{period}*.nc")) if period else []
    return files or sorted(glob.glob(f"{base}.nc"))


# ==============================================================================
# 1D TARGETS
# ==============================================================================
Target = Tuple[str, str, str]          # (variable, season, region)

def build_targets_1d(
    sensitivity: Dict[str, Any],
    targets: Optional[List[Dict[str, Any]]] = None,
    weights_flux: Optional[Dict[str, float]] = None,
    weights_season: Optional[Dict[str, float]] = None,
    weights_region: Optional[Dict[str, float]] = None,
) -> Tuple[Dict[Target, float], List[str]]:
    """
    Builds the list of 1D targets {(variable, season, region): weight}.

    Each target is a separate term of the 1D cost, weight * (bias + predicted change)**2.
    A negative weight marks a target to hold exactly (method 'bvls' only): it is solved
    first and kept, and the size of the weight is used only among such targets.

    With ``targets`` (list of dicts with keys 'variable', 'region', optional 'season'
    (default 'ALL') and 'weight' (default 1)) every target has its own weight. Otherwise the
    targets are built from the product weights_flux * weights_season * weights_region over the
    variables, seasons and regions of the sensitivity file (previous behaviour).

    Args:
        sensitivity: 1D sensitivities, sensitivity[param][variable][season][region] = [slope, ...].
        targets: Explicit list of targets (config key ``targets``).
        weights_flux, weights_season, weights_region: Weights of the product form.

    Returns:
        The targets with a weight different from 0 (negative: held exactly), and a list of
        warning messages.

    Raises:
        ValueError: If an explicit target is malformed, duplicated or not in the sensitivity
            file, or if a season or region weight is negative.
    """
    available = sensitivity[next(iter(sensitivity))]       # variable -> season -> region -> slope
    out: Dict[Target, float] = {}
    notes: List[str] = []

    if targets:
        if targets:
            ignored = [k for d in (weights_flux or {}, weights_season or {}, weights_region or {})
                       for k, w in d.items() if float(w) != 0]
        if ignored:
            notes.append(f"'targets' is set: weights / weights_season / weights_region are ignored "
                         f"(non-zero entries: {ignored})")
        for i, t in enumerate(targets):
            if 'variable' not in t or 'region' not in t:
                raise ValueError(f"targets[{i}] needs 'variable' and 'region': {dict(t)}")
            key = (str(t['variable']), str(t.get('season', 'ALL')), str(t['region']))
            w = float(t.get('weight', 1.0))
            if w == 0:
                continue
            v, s, r = key
            if r not in available.get(v, {}).get(s, {}):
                regions = sorted(available.get(v, {}).get(s, {}))
                raise ValueError(f"targets[{i}] ({v}, {s}, {r}) is not in the sensitivity file. "
                                 f"Regions available for ({v}, {s}): {regions}")
            if key in out:
                raise ValueError(f"targets[{i}]: duplicated target {key}")
            out[key] = w
        return out, notes

    weights_flux = weights_flux or {}
    weights_season = weights_season or {}
    weights_region = weights_region or {}
    # Only a variable weight can be negative (target held exactly): with the product form a
    # negative season or region weight would change the meaning of the sign.
    for kind, weights in (('weights_season', weights_season), ('weights_region', weights_region)):
        negative = [k for k, w in weights.items() if float(w) < 0]
        if negative:
            raise ValueError(f"{kind} cannot be negative ({negative}): to hold a target exactly, "
                             f"give the negative weight to the variable in 'weights'.")
    for v, seasons in available.items():
        wf = float(weights_flux.get(v, 0.0))
        if wf == 0:
            continue
        for s, regions in seasons.items():
            ws = float(weights_season.get(s, 0.0))
            if ws <= 0:
                continue
            for r in regions:
                w = wf * ws * float(weights_region.get(r, 0.0))
                if w != 0:
                    out[(v, s, r)] = w
    # Weighted names that match nothing in the sensitivity file would be silently ignored
    seasons_all = {s for seas in available.values() for s in seas}
    regions_all = {r for seas in available.values() for regs in seas.values() for r in regs}
    for kind, weights, names in (('variables', weights_flux, set(available)),
                                 ('seasons', weights_season, seasons_all),
                                 ('regions', weights_region, regions_all)):
        missing = [k for k, w in weights.items() if float(w) != 0 and k not in names]
        if missing:
            notes.append(f"Weighted {kind} not in the sensitivity file (ignored): {missing}. "
                         f"Available: {sorted(names)}")
    return out, notes


def log_targets_1d(targets: Dict[Target, float], logger) -> None:
    """Logs the 1D targets and flags overlapping regions of the same variable and season."""
    logger.info(f"1D targets ({len(targets)}): variable | season | region | weight")
    for (v, s, r), w in targets.items():
        logger.info(f"   {v:<10} | {s:<6} | {r:<15} | {w:g}{' (held exactly)' if w < 0 else ''}")
    groups: Dict[Tuple[str, str], List[str]] = {}
    for v, s, r in targets:
        groups.setdefault((v, s), []).append(r)
    for (v, s), regs in groups.items():
        overlaps = [f"{a}/{b}" for i, a in enumerate(regs) for b in regs[i + 1:]
                    if a in REGION_BOUNDS and b in REGION_BOUNDS
                    and min(REGION_BOUNDS[a][1], REGION_BOUNDS[b][1]) > max(REGION_BOUNDS[a][0], REGION_BOUNDS[b][0])]
        if overlaps:
            logger.info(f"   [{v}, {s}] overlapping regions count their shared area more than once: {overlaps}")

# ==============================================================================
# CONFIGURATION: 1D TARGETS AND 2D WEIGHTS
# ==============================================================================
REQUIRED_2D_FILES = ('sensitivity_nc', 'ref_2d_dir', 'base_2d_dir')


def get_1d_targets(config: 'Config', sensitivity: Dict[str, Any], logger) -> Dict[Target, float]:
    """
    Returns the 1D targets of the configuration, {(variable, season, region): weight}.

    The 1D targets are the ``targets`` list. Without it they are built, as before, from the
    product of the top-level ``weights``, ``weights_season`` and ``weights_region``: this form
    is kept for existing configurations, with a warning. ``spatial_tuning.weights`` belongs to
    2D tuning and is never read here.

    Args:
        config: The ECtuner configuration.
        sensitivity: 1D sensitivities, used to check that every target exists.
        logger: Logger for the warnings.

    Returns:
        The targets with a weight different from 0 (negative: held exactly).

    Raises:
        ValueError: If the configuration defines no 1D target, or a target is malformed (see
            ``build_targets_1d``).
    """
    targets_cfg = config.get('targets')
    weights_flux = config.get('weights') or {}
    weights_season = config.get('weights_season') or {}
    weights_region = config.get('weights_region') or {}
    if not targets_cfg and any(float(w) != 0 for w in weights_flux.values()):
        logger.warning("1D: no 'targets' list, so the targets are built from weights x weights_season x "
                       "weights_region. This form is deprecated for 1D tuning: use the 'targets' list.")
    targets, notes = build_targets_1d(sensitivity, targets_cfg, weights_flux, weights_season, weights_region)
    for n in notes:
        logger.warning(n)
    if not targets:
        raise ValueError("No 1D target: add a 'targets' list to the configuration, for example "
                         "targets: [{variable: rsnt, region: Global, season: ALL, weight: 1}]. "
                         "(spatial_tuning.weights is used by 2D tuning only.)")
    return targets


def get_2d_weights(config: 'Config', logger) -> Tuple[Dict[str, float], Dict[str, float]]:
    """
    Returns the weights of the 2D cost: one per variable and one per region.

    They are read from ``spatial_tuning.weights`` and ``spatial_tuning.weights_region``. Where a
    key is missing there, the old top-level ``weights`` or ``weights_region`` is used, with a
    warning, so that existing configurations keep working. Region weights that are missing or
    all zero mean the whole globe (see ``get_region_mask``).

    Args:
        config: The ECtuner configuration.
        logger: Logger for the warnings.

    Returns:
        The variable weights (negative: global mean held, 'bvls' only) and the region weights.

    Raises:
        ValueError: If no variable has a weight different from 0.
    """
    spatial = config.get('spatial_tuning') or {}
    found: Dict[str, Dict[str, float]] = {}
    old = []
    for key in ('weights', 'weights_region'):
        value = spatial.get(key)
        if value is None and config.get(key) is not None:
            value = config.get(key)
            old.append(key)
        found[key] = {k: float(v) for k, v in (value or {}).items()}
    if old:
        logger.warning(f"2D: {' and '.join(old)} read from the top level of the configuration. "
                       f"This form is deprecated: move it into the spatial_tuning section.")
    if not any(w != 0 for w in found['weights'].values()):
        raise ValueError("No 2D target: give a weight to at least one variable in spatial_tuning.weights, "
                         "for example spatial_tuning: {weights: {rsnt: 1.0, rlnt: 1.0}}.")
    return found['weights'], found['weights_region']


def check_2d_files(config: 'Config') -> None:
    """
    Checks that the paths needed by 2D tuning are in the configuration.

    Raises:
        ValueError: If any of them is missing, with the list of the missing keys.
    """
    missing = [k for k in REQUIRED_2D_FILES if not config.get(f'files.{k}')]
    if missing:
        raise ValueError(f"2D tuning needs these keys in the 'files' section: {', '.join(missing)}. "
                         f"They are not needed by 1D tuning.")