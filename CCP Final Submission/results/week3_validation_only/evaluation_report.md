# Week 3 Task 2: Rigorous Evaluation and Validation

## Scope and data boundary

The evaluation script uses only `train_data.csv`, `validation_data.csv`, and
the selected-model settings in `results/selected_model.json`. It does not open
the real `test_data.csv`, test predictions, residuals, metrics, plots, or saved
model.

The five folds cover the existing validation period from 2009-09-17 21:00
through 2010-04-20 20:00. All new scripts, tables, predictions, and plots are
in `CCP Final Submission/results/week3_validation_only/`. The selected Random
Forest settings were read from the saved metadata and held fixed; this task
did not tune the model.

## Method

The saved validation rows were divided into five consecutive chronological
blocks. For each block:

1. Fit Linear Regression and the selected Random Forest using the original
   training rows plus only validation rows preceding the block.
2. Use the persistence forecast, `Global_active_power_lag_1h`, as the
   non-fitted baseline.
3. Evaluate all three models on the same block rows whose lag features match
   the exact earlier timestamps at 1, 24, and 168 hours.
4. Confirm that the latest training timestamp precedes the block's first
   evaluation timestamp.

The evaluation is rolling one-hour-ahead. For a prediction at time `t`, actual
readings at earlier timestamps may be used as lag inputs; no future target
value is used to predict an earlier timestamp. All models use the same six
features from the existing training pipeline.

The selected Random Forest is `rf_leaf_5`, with the saved settings:
100 trees, max depth 10, minimum leaf size 5, all features considered,
random state 42. The fold fit sizes grow as earlier validation blocks become
available. A total of 4,806 aligned validation rows were evaluated; 319 of the
5,125 saved validation rows were excluded because one or more exact lag
timestamps or values did not align.

## Pooled out-of-fold metrics

Errors are in kW. Lower MAE and RMSE are better; higher R-squared is better.
R-squared is not percentage accuracy.

| Model | Rows | MAE | RMSE | R-squared |
|---|---:|---:|---:|---:|
| Persistence baseline | 4,806 | 0.461360 | 0.689479 | 0.396820 |
| Linear Regression | 4,806 | 0.422074 | 0.595067 | 0.550700 |
| Selected Random Forest | 4,806 | 0.376002 | 0.549511 | 0.616860 |

Across the five folds, the selected Random Forest had the lowest MAE and RMSE
and highest R-squared in each fold. Its pooled MAE was about 18.5% lower than
the persistence baseline and 10.9% lower than Linear Regression for this
validation period.

## Fold variation and uncertainty

The table gives the mean and standard deviation of each metric across the five
chronological folds, with a two-sided 95% t interval using four degrees of
freedom. These intervals describe variation across these folds; they are not
pooled-row confidence intervals.

| Model | Metric | Fold mean | Fold SD | 95% fold-level t interval |
|---|---|---:|---:|---:|
| Persistence | MAE | 0.460439 | 0.028570 | [0.424965, 0.495913] |
| Linear Regression | MAE | 0.422117 | 0.031927 | [0.382474, 0.461759] |
| Selected Random Forest | MAE | 0.375944 | 0.029066 | [0.339854, 0.412034] |
| Persistence | RMSE | 0.687575 | 0.035916 | [0.642979, 0.732171] |
| Linear Regression | RMSE | 0.593725 | 0.041081 | [0.542716, 0.644735] |
| Selected Random Forest | RMSE | 0.548260 | 0.042245 | [0.495805, 0.600715] |
| Persistence | R-squared | 0.380790 | 0.062236 | [0.303515, 0.458067] |
| Linear Regression | R-squared | 0.540146 | 0.029803 | [0.503140, 0.577151] |
| Selected Random Forest | R-squared | 0.608162 | 0.026189 | [0.575643, 0.640680] |

Paired fold differences are Random Forest minus comparator. For MAE and RMSE,
negative differences favor the forest; for R-squared, positive differences
favor it.

| Comparison | Metric | Mean paired difference | 95% fold-level t interval |
|---|---|---:|---:|
| Random Forest minus persistence | MAE | -0.084495 | [-0.112273, -0.056716] |
| Random Forest minus persistence | RMSE | -0.139315 | [-0.165980, -0.112651] |
| Random Forest minus persistence | R-squared | 0.227371 | [0.165535, 0.289207] |
| Random Forest minus Linear Regression | MAE | -0.046173 | [-0.053477, -0.038869] |
| Random Forest minus Linear Regression | RMSE | -0.045466 | [-0.053781, -0.037151] |
| Random Forest minus Linear Regression | R-squared | 0.068016 | [0.053613, 0.082419] |

The paired intervals exclude zero in the direction favoring the selected
Random Forest for all three metrics against both comparators. Its advantage is
consistent across the five folds and meaningful as evidence on this validation
span. It is not proof of a general or future performance advantage: there are
only five sequential folds, their training windows overlap, and the Random
Forest settings were originally selected using this same validation period.

## Assignment 3 objectives and progress comparison

The Assignment 3 README states qualitative objectives rather than numeric
acceptance thresholds. Therefore, no numeric “pass” cutoff is inferred here.
Status below compares the stated objectives and progress against available
project evidence.

| Assignment 3 objective or progress item | Status | Evidence and remaining gap |
|---|---|---|
| Analyze household electricity consumption | Met | Assignment 3's EDA script calculates descriptive statistics and consumption summaries; saved daily, hourly, monthly, and correlation plots are present. |
| Identify daily and weekly usage patterns | Partly Met | Daily and hour-of-day plots exist. The inspected EDA script does not produce an explicit weekday/weekend or weekly-pattern analysis. |
| Study peak electricity consumption periods | Partly Met | The EDA script reports the highest hour, highest daily mean, and maximum recorded active power. No peak threshold, peak-event classification, or peak-prediction evaluation is completed here. |
| Prepare data for machine-learning forecasting | Met | Assignment 4 has hourly features and chronological splits. Exact-timestamp lag checks exclude 319 validation rows in this evaluation; the retained-row count and exclusion are documented above. |
| Assignment 3 progress note: forecasting model not implemented | Met | Assignment 4 now implements baseline, Linear Regression, and Random Forest forecasting for rolling one-hour-ahead prediction. This evaluation does not establish multi-hour or multi-day performance. |

No peak threshold was calculated in this task. Peak-load analysis remains
incomplete.

## Limitations and unresolved issues

- The selected Random Forest settings were chosen earlier using validation
  MAE. Reusing the same validation period for this walk-forward comparison
  means the comparison is not fully independent of that earlier selection.
- The five chronological folds are sequential and use overlapping training
  histories. The t intervals assume more independence than the data can
  guarantee, so they are descriptive uncertainty summaries, not formal
  population-level inference.
- This is a rolling one-hour-ahead protocol with actual past readings
  available at each prediction time. It does not evaluate a multi-hour or
  multi-day forecast made from one origin.
- The data represents one household and a historical 2006–2010 period.
  Results do not establish performance for other households or current usage.
- Exact lag filtering excludes rows and may favor periods with fewer gaps.
- This task does not define a peak threshold or assess peak-specific errors.
- Assignment 3's README links a Kaggle dataset page, while Assignment 4
  identifies the UCI dataset. The dataset citation should be made consistent
  in the final submission.

## Reproducibility and provenance

Run from the Assignment 4 directory:

```powershell
python "..\CCP Final Submission\results\week3_validation_only\run_walk_forward_validation.py"
```

The script reads only the training split, validation split, and selected
Random Forest metadata. It writes all of its outputs beside itself and does
not open `test_data.csv`.

The validation script was written for this task. It reuses the existing
feature names and saved Random Forest settings; no external source code was
copied.

References:

1. Assignment 3 project objectives and progress: `Assignment 3/README.md`.
2. UCI Machine Learning Repository, *Individual Household Electric Power
   Consumption*: https://archive.ics.uci.edu/dataset/235/individual+household+electric+power+consumption
3. scikit-learn, *Time Series Split*: https://scikit-learn.org/stable/modules/cross_validation.html#time-series-split
4. scikit-learn, *Regression metrics*: https://scikit-learn.org/stable/modules/model_evaluation.html#regression-metrics

## Output inventory

- `run_walk_forward_validation.py`
- `walk_forward_predictions.csv`
- `walk_forward_fold_metrics.csv`
- `walk_forward_pooled_metrics.csv`
- `fold_metric_uncertainty.csv`
- `paired_fold_differences.csv`
- `walk_forward_fold_mae.png`
- `evaluation_report.md`
