# Synthetic Sample Reproducibility

This directory documents a synthetic-only run of the Assignment 4 pipeline.
The sample is not copied from or calibrated to UCI measurements and its model
scores are not real-world forecasting performance.

## What the sample contains

`samples/household_power_synthetic_sample.txt` has eight weeks of deterministic,
minute-resolution synthetic readings using the semicolon-separated column
layout expected by `data_preparation.py`. It includes simple generated daily
usage patterns and seeded random variation. The fixed default seed is `42`.
The generated period and values are illustrative, not household observations.

The generator is in `CCP Final Submission/reproducibility/generate_synthetic_sample.py`.
Its schema is based on the column names in the UCI Individual Household
Electric Power Consumption dataset description; no UCI rows or implementation
code are included or adapted.

Reference for the source schema:

- UCI Machine Learning Repository, Individual Household Electric Power
  Consumption: https://archive.ics.uci.edu/dataset/235/individual+household+electric+power+consumption

## Generate and run the synthetic pipeline

Run these commands from the Assignment 4 directory:

```powershell
python "..\CCP Final Submission\reproducibility\generate_synthetic_sample.py"
python data_preparation.py --input-file "..\CCP Final Submission\samples\household_power_synthetic_sample.txt" --output-dir sample_runs\synthetic_data
python model_training.py --data-dir sample_runs\synthetic_data --results-dir results\week3_synthetic_run
```

The generated preparation files are written to `sample_runs/synthetic_data/`.
Training outputs are written to `results/week3_synthetic_run/`. Both locations
are separate from the existing real-data files and existing `results/` outputs.
Every file in `results/week3_synthetic_run/` is from synthetic data only.

The optional path arguments do not change the default commands. Running
`python data_preparation.py` or `python model_training.py` without these
arguments continues to use the project-root files and existing default output
locations. Do not use the default training command for this reproducibility
check: it evaluates the existing real final test split.

## Interpretation limits

Synthetic-run predictions, metrics, plots, and model artifacts demonstrate
that the scripts can process the expected schema. They must not be reported as
evidence of performance on UCI data, a real household, or future electricity
consumption. This sample does not complete peak-load analysis.
