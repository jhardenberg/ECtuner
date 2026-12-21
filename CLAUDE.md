# ECtuner

Python package that tunes parameters of the EC-Earth4 / OpenIFS atmosphere
against observed climatologies, using precomputed linear sensitivities.

## Layout

- `ectuner/ectuner.py`: CLI (`ectuner 1d|2d`) and the two workflows,
  `run_1d_tuning` and `run_2d_tuning`.
- `ectuner/libs/tuner.py`: `BaseTuner`, `Tuner1D` (scalar global and regional
  means), `Tuner2D` (pixel-level maps, hybrid cost with `alpha`).
- `ectuner/libs/`: `loader` (input), `config`, `result` and `exporter`
  (output), `metrics` (bias metrics, emulator validation), `diagnostics`
  (figures), `utils` (regions, masks, derived fluxes), `automation`.
- `ectuner/scripts/`: sensitivity computation, 1D and 2D.
- `ectuner/templates/`: configuration templates. The master template is the
  reference for config keys.
- `integrations/ecearth4/`, `jobs/`: HPC and SLURM automation. Cannot run here.
- `data/`: sensitivities, reference climatologies, ecmean outputs. Large;
  read, do not edit.
- `docs/sphinx/`: documentation published on Read the Docs.
- `tests/`: pytest suite, fixtures in `conftest.py`.

## Commands

```bash
conda env create -f environment.yml && conda activate ectuner
pip install -e ".[test]"
pytest tests/
python generate_tutorial.py      # writes a dummy sandbox in tutorial/
ectuner 2d -c tutorial/config_tutorial.yaml -o tutorial/output/tuned_2d.yml dummy_exp 2000 2010
```

The unit tests need only numpy, scipy, xarray, pandas and ruamel.yaml. The
full conda environment (CDO, ESMF, ecmean) is needed for real model output.

## Conventions

- Type hints and Google-style docstrings (`Args:`, `Returns:`, `Raises:`).
- Log through the `logger` passed to the tuner; no `print` in library code.
- English for new comments and docstrings.
- Optimiser variables are absolute parameter changes for the free parameters
  (`opt_params`); frozen parameters are folded into the bias beforehand.
- `rlnt` is positive downward, so `net_toa = rsnt + rlnt`.
- No new dependencies without asking; keep `pyproject.toml` and
  `environment.yml` in step.
- Existing behaviour must not change unless the task says so. Run the tests
  before and after.

## Current work: deterministic and null-space tuning

Two pieces of work are planned, in this order. The briefs are in
`docs/nullspace/`:

1. `PART1_DIRECT_GLOBAL_SOLVER.md`: replace the stochastic search in the 1D
   (global) tuner by a direct solve that returns the solution closest to the
   reference parameters. Small and self-contained. **Start here.**
2. `PART2_SPATIAL_NULLSPACE.md`: spatial tuning restricted to the parameter
   changes that leave the global targets unchanged. Only after part 1 is
   merged and the user asks for it.

`ECtuner_null_space_tuning_note.tex` in the same folder has the mathematics
and notation for both. `prototype_direct_solver.py` and `first_look.py` are
exploratory scripts, not package code.

Each brief ends with decisions that belong to the user: ask, do not choose.
Work through the steps in order and stop for review where the brief says so.
