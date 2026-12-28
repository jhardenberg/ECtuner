## Configuration & Data Catalog

ECtuner is driven by master YAML configuration files. You can find ready-to-use templates inside the `ectuner/templates/` directory of the repository. 

## 1. The Master Configuration File

A standard configuration file (e.g., `ectuner_master_config.yaml`) is divided into some logical blocks. Any value can be overridden from the command line (see the [Usage Guide](usage.md)) or programmatically.

* **Common** to both modes: `files` (common and 1D paths), `args`, `frozen_parameters`, `reference_parameters`, `parameter_group`.
* **1D tuning** (`ectuner 1d`): the `targets` list.
* **2D tuning** (`ectuner 2d`): the 2D paths in `files` and the `spatial_tuning` section, which also holds the 2D weights.

A configuration used only for 1D tuning can leave out the 2D paths and the `spatial_tuning` section. 2D tuning stops at the start, with the list of what is missing, if a 2D path or the 2D weights are absent.

### Files & Paths (`files`)
Defines where ECtuner should look for inputs and save outputs. It handles both 1D and 2D specific paths. 
**1D mode**
* `reference`: path to the 1D observational reference YAML (e.g., CERES-based global means).
* `sensitivity`: path to the 1D sensitivity regression coefficients YAML.
* `ecmean`: directory containing the ECmean global-mean files of the experiment being tuned. `base` is the file name template, formatted with `exp`, `year1` and `year2`.
* `ecmean_config`: ECmean configuration, used only when the base file is missing and must be computed on the fly. (The sensitivity script reads the same information from the `ecmean.* ecmean_config` key of its own configuration file.)
* `slope_file`: path to the YAML file containing the climate feedback parameters (λ), derived from the slopes of a Gregory plot. Required for temperature drift corrections in coupled simulations.
**2D mode**
* `sensitivity_nc`: path to the 2D NetCDF sensitivity map (for spatial mode).
* `ref_2d_dir`: directory of the 2D reference climatologies, named `climate_average_<var>_<dataset>_<grid>_<period>.nc`.
* `ref_2d_period` *(optional)*: period string, e.g. `"2000-2024"`, used to select the reference file when several periods are available. If no file matches, ECtuner warns and uses any available period. Without this key the first file in alphabetical order is used, and a warning lists the alternatives.
* `base_2d_dir`: cache of the regridded model maps, base_2d_<exp>_<year1>_<year2>_<grid>.nc. Maps missing from the cache are computed from raw_dir and added to it.
**Common**
* `raw_dir`: raw model output, read as `<raw_dir>/<exp>/output/oifs/<exp>_atm_cmip6_1m_*.nc`(2D maps, automatic detection of the years, checks of the iterative loop).
* `params`: file name template of the tuning (parameter) files, formatted with `exp` (e.g., `tuning_{exp}.yml`).
* `exps`: directory containing those parameter files.
* `output_dir`: directory where outputs are written.

### Tuning Arguments (`args`)
Controls the runtime parameters:
* `year1` & `year2`: the time window used for averaging model climatology.
* `inc`: the maximum fractional change allowed in **one tuning step**. The allowed range of a parameter is `center × (1 ± inc)`, where `center` is set by `bounds_around`.
* `bounds_around`: centre of the `inc` range.
  * `current` (default): the parameter value at the start of the step, i.e. the value in the tuning file of the experiment being tuned. Each iteration moves a parameter by at most ±`inc` from where it is.
  * `ref`: the `reference_parameters`. The total departure from the defaults never exceeds ±`inc`, however many iterations are run.

  At the first iteration from the default configuration the two options coincide.

* `drift_cap` *(optional)*: maximum **cumulative** departure of a parameter from its `reference_parameters` value, as a fraction (e.g., `0.3` for ±30%), applied on top of `inc`. A parameter already outside the cap can only move back towards it. Choose a value not larger than the range spanned by the sensitivity simulations, so that the linear emulator is not applied outside the range where the sensitivities were estimated. Empty means no cap.
* `custom_inc`: overrides `inc` for specific parameters (e.g., a narrower range for highly sensitive ones).
* `penalty`: weight of the penalty on the distance of the new parameters from the `reference_parameters`, always measured from the defaults, whatever `bounds_around` is. It prevents mathematically correct but physically unrealistic solutions. `0` switches it off.
* `seed`: random seed of the stochastic optimizers (`dual_annealing`, `differential_evolution`). It is recorded in the outputs, so a run can be reproduced exactly. `L-BFGS-B`, `shgo` and `bvls` are deterministic and ignore it.
* `method`: the optimization algorithm: dual_annealing (robust default), differential_evolution, L-BFGS-B, shgo, bvls. In 1D the cost function is quadratic, so L-BFGS-B reaches the same minimum much faster.
  * `bvls` (1D, and 2D with `metric: "l2"`): the cost is a quadratic function of the parameter changes inside box bounds, so its minimum is computed directly as a bounded linear least-squares problem (`scipy.optimize.lsq_linear`). In 2D this is the same hybrid cost as for the other methods, pixels and `alpha` included; with `metric: "l1"` the cost is not quadratic and `bvls` is refused. The result is exact and deterministic: no random search, no seed. When several parameter sets give the same cost (few targets, many parameters, `penalty: 0`), the one closest to the `reference_parameters`, in relative terms, is returned. In that case drift from the defaults that does not affect the targets is undone as far as the bounds allow, including changes introduced by a previous 2D tuning. A free parameter whose reference value is 0 is scaled by its current value and kept close to it (a warning is logged). The outputs record `solver`, `bvls_stage` (`unique`: the minimum is a single point; `closed-form` or `bounded`: the closest-to-reference rule was applied, without or with bounds active), the singular values and rank of the weighted target sensitivities, and `nullspace_dim`, the number of parameter directions that leave the targets unchanged (in 2D these refer to all the rows of the cost, and `nullspace_dim` is normally 0). `bvls` is also the only method that can hold targets exactly: see the negative weights below.
* `bvls_rtol` *(optional, `bvls` only; default `1.0e-4`)*: how weak a combination of targets may be before it is treated as redundant. Each independent combination of targets has a leverage: the change of the (weighted) biases per unit relative change of the parameters. A combination whose leverage is below `bvls_rtol` times that of the strongest one is not controlled separately: reaching it would take parameter changes more than `1 / bvls_rtol` times larger, for no visible gain. This is what happens when a target follows from the others, see *Redundant targets* below. Every such case is reported with a warning that names the targets involved, and is listed in the outputs as `dropped_targets`. Lower the value (for example `1.0e-6`) only if a combination reported there has to be controlled. The comparison is with the strongest target after the weights are applied, so a target with a weight many orders of magnitude smaller than the largest one (about 10^8 times, for similar sensitivities) also falls below the threshold and is reported. In 2D the same threshold applies to the global means held exactly, and to the parameter directions used to reduce the cost: a direction whose leverage on the maps is below it is not used, and stays as close as possible to the reference values (reported as `dropped_cost_directions`).
* `output_tag` *(optional)*: tag in the name of the 2D diagnostic map, diagnostics_2d_<exp>_<output_tag>.nc (default: active regions and alpha, e.g. Global_a00).

#### 1D Specific Physics Arguments:
* `deltaT`: the temperature adjustment step (K) applied to compute flux corrections. It represents the difference between the target and the simulated surface temperature (ΔT). ECtuner uses this along with the `slope_file` to adjust the reference fluxes prior to tuning (ΔF=ΔT⋅λ).
* `model_imbalance`: the intrinsic model energy imbalance to be subtracted from the net_toa target. Useful to equilibrate tuning targets for low-resolution configurations that inherently create or destroy energy.

### Spatial Tuning Options (`spatial_tuning`, 2D only)
Ignored in 1D mode, these parameters dictate how the 2D spatial engine behaves:
* `weights`: weight of each variable's map in the 2D cost. `> 0`: in the cost; `0`: not in the cost, reported as a side effect; `< 0`: global mean held exactly (`method: bvls` only, see *Targets held exactly* below). At least one variable needs a weight different from 0.
* `weights_region`: where the maps count in the cost. Region weights are **additive**: if you overlap regions (e.g., `Global` and `NH`), their weights stack. Missing, or all zero, means the whole globe. They cannot be negative.
* `alpha`: the blending weight between spatial error ($\alpha = 0$) and global error ($\alpha = 1$).
* `metric`: the cost error metric, typically `"l2"` (area weighted MSE) or `"l1"` (area-weighted MAE). With l2 the global term is the squared global-mean bias.
* `target_grid`: regular grid on which model and reference maps are compared (default `r180x90`, 2°×2°).
* `methods_map`: optional mapping from variable name to the CDO regridding method (default `ycon`, with a fallback to `bil` if the method fails).

### Parameters Setup (`frozen_parameters`, `reference_parameters`, `parameter_group`)
* `frozen_parameters`: allows locking specific parameters to their default values or forcing them to a custom value (e.g., `RPRCON: default`). A custom value shifts the initial bias linearly through the sensitivities; ECtuner warns if the shift is larger than `inc`.
* `reference_parameters`: the baseline (default) values, used by the penalty, by `bounds_around: ref` and by `drift_cap`.
* `parameter_group`: grouping of the parameters in the namelist blocks of the output file (e.g., `namcumf`, `namcldp`, `naerad`).


### Weights & Targets (`weights`, `weights_region`, `weights_season`)
### 1D Targets (`targets`)
The 1D cost is a sum of separate terms, one per target. Each entry of `targets` names a variable, a region and a season (default `ALL`) and gives it its own weight (default `1`):

```yaml
targets:
  - {variable: rsnt,    region: Global,   season: ALL, weight: 10}
  - {variable: rlnt,    region: Global,   season: ALL, weight: 10}
  - {variable: net_toa, region: Global,   season: ALL, weight: -50}   # held exactly
  - {variable: rsnt,    region: Tropical, season: DJF, weight: 0.5}
```

Every variable, region and season of the 1D sensitivity file that is not a target is reported as a side effect. A target missing from the sensitivity file, or listed twice, is an error. Overlapping regions of the same variable and season count their shared area more than once, and the log says so.

**Old form (deprecated).** Configurations written before the `targets` list used top-level `weights`, `weights_region` and `weights_season`, shared by 1D and 2D tuning. They are still accepted, with a warning: in 1D, without `targets`, the targets are the product `weights x weights_season x weights_region`; in 2D, the top-level `weights` and `weights_region` are used where `spatial_tuning` has none. Note that the same `weights_region` meant different things in the two modes: separate targets in 1D, an additive mask in 2D.

**Targets held exactly (`method: bvls` only).** In 1D, a **negative** variable weight (in `weights`, or as the `weight` of an entry of `targets`) asks for that target to be met exactly instead of being traded against the others:

1. the targets with a negative weight are solved first and brought to zero;
2. the remaining cost (the targets with a positive weight and the `penalty`) is then minimised using only the parameter changes that leave the first group unchanged.

For example `net_toa: -50` with positive weights on `rsnt` and `rlnt` fixes the net TOA balance and lets the shortwave and longwave parts be weighted as usual, while `rsnt: -5` and `rlnt: -5` fix both of them (and therefore their sum). The size of a negative weight matters only if the bounds do not allow all such targets to reach zero: they then get as close as possible, sharing the remaining error according to these sizes, a warning is logged, and they are held at the values reached. The size is also used for the reported `score_init` and `score_final`, so that scores stay comparable with a run with positive weights. With `penalty: 0` the second step pushes the parameters towards their bounds whenever the remaining targets cannot be reached, so a penalty is recommended. The outputs list the targets held exactly (`exact_targets`), their residual (`exact_residual`) and the number of parameter directions left for the other targets (`exact_nullspace_dim`). A negative weight with any other method is an error; `weights_season` and `weights_region` cannot be negative.

**In 2D** (`metric: "l2"`) a negative weight in `weights` holds the **global mean** of that variable: the mean first, then the pattern.

1. the global-mean biases of the variables with a negative weight are solved first and brought to zero;
2. the 2D cost, unchanged, is then minimised using only the parameter changes that leave those means unchanged. In that cost the variable counts with the size of its weight, exactly as with a positive weight: `rsnt: -5` holds the global mean of `rsnt` and weights its map with 5. `alpha` keeps its meaning.

The mean that is held is the area-weighted (cos latitude) mean over the whole globe, the value of the `Global` row of the bias table, also when `weights_region` restricts the spatial cost to some regions. The variable needs a 2D reference map, and a negative entry of `weights_region` is an error, as in 1D. If the bounds do not allow a mean to reach zero it is held at the closest value, with a warning, as in 1D. The outputs add `exact_singular_values` (of the held means, per unit relative parameter change) and `spatial_nullspace_singular_values`: the leverage that the remaining parameter directions have on the cost, which shows how much freedom is left for the maps.

---

**Redundant targets (`method: bvls`).** Some targets follow from others: `net_toa` is the sum of `rsnt` and `rlnt`, and a `Global` mean is fixed by the latitude bands that cover the globe (for instance `Tropical`, `North Midlat` and `South Midlat`). In the sensitivity files these relations hold only approximately (to about 1 part in 10^5 for `net_toa`), so a third "independent" target appears that can only be moved with very large parameter changes. `bvls` ignores it (see `bvls_rtol`) and logs a warning, but it is clearer not to ask for it:

* give a weight to `rsnt` and `rlnt` and leave `net_toa` at `0`. It is still reported, and it ends at the sum of the two. To bring all three to zero use `rsnt: -10`, `rlnt: -10`, `net_toa: 0`;
* or give a weight to `net_toa` and to only one of `rsnt` and `rlnt`;
* do not weight a `Global` mean together with all the bands that make it up, nor an annual mean together with all its seasons.
* in 2D, hold the global means of `rsnt` and `rlnt` (negative weights) and give `net_toa` a positive weight or `0`, not a negative one: its mean is already fixed by the other two.

With `penalty: 0`, and bounds that allow the targets to reach zero, holding `net_toa` and weighting `rsnt` and `rlnt` gives the same parameters as holding `rsnt` and `rlnt`. With a penalty the two are different requests: in the first `rsnt` and `rlnt` are traded against the penalty and stay slightly away from zero, in the second they are exactly zero.

## 2. Sensitivity Configurations

Before running the tuner, sensitivities must be computed using an ensemble of perturbed runs via the built-in CLI commands `ectuner-sens-1d` or `ectuner-sens-2d`. These commands require a dedicated configuration file (you can find `config_sens.yaml` and `config_sens_2d.yaml` in the `templates/` directory) that dictates how the tool processes the ensemble members to extract the linear regression slopes. 

> *For a practical, step-by-step guide on how to prepare your data and compute sensitivities, please refer to the **[Usage Guide](usage.md)**.*

---

## 3. Data Catalog & Pre-computed Sensitivities

To save computational time, pre-calculated sensitivities for standard EC-Earth4 configurations are provided in the `data/sensitivities/` folder.

### File Naming Convention
* **1D (YAML):** `sensitivity_{Resolution}_{Version}_{Years}.yaml`
* **2D (NetCDF):** `2D/sensitivity_{Resolution}_{Version}_{Years}_2D.nc`

### Available Standard Configurations
1. **TL255 1991-2000 - Version 2 (Latest):** EC-Earth4 v4.1.5, Nested Namelist format, 16 parameters considered (`namcumf`, `namcldp`, `naerad`).
2. **TL255 (Legacy Versions):** Flat namelist format, 10 parameters.
3. **TL63 (Low Resolution):** Versions 4.1.3 and 4.1.5 available for faster developmental tuning loops.

> *Note:* For an extensive explanation give a look to the README.md in the `data/sensitivities/` folder.
---

## 4. Repository Structure Overview

* `ectuner/ectuner.py`: main Command Line Interface (CLI) and API entry point.
* `ectuner/libs/`: core library: `loader` (data input), `tuner` (1D/2D optimizers), `result` and `exporter` (outputs), `metrics` (bias metrics and emulator validation), `diagnostics` (figures), `automation` (SLURM), `config`, `logger` and `utils`.
* `integrations/`: infrastructure-specific automation tools (e.g., `ecearth4_loop.py` SLURM orchestrator).
* `data/sensitivities/`: pre-computed sensitivity matrices and catalog README.
* `ectuner/templates/`: master configuration templates.
* `generate_tutorial.py`: lightweight sandbox environment to generate a tutorial for quick testing.