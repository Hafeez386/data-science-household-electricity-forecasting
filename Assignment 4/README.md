# Household Electricity Consumption Forecasting

## 1. Project Title

**Short-Term Household Electricity Consumption Forecasting and Peak-Load Pattern Analysis Using Machine Learning**

## 2. Project Overview

This project prepares household electricity measurements recorded every minute, converts them to hourly data, and compares forecasting methods for hourly `Global_active_power`.

The current implementation includes data preparation, a persistence baseline, Linear Regression, Random Forest model comparison, validation-based selection, and a final test evaluation. Week 3 adds chronological walk-forward validation and peak-load analysis using validation data only. The peak threshold is calculated from training data and frozen before validation evaluation; the existing final-test artifacts remain separate and are not used by the Week 3 evaluation.

## 3. Project Objectives

- Prepare and organize the household electricity data for analysis.
- Convert minute-level readings to hourly measurements.
- Create calendar features and past-consumption lag features.
- Compare Persistence, Linear Regression, and Random Forest using chronological data splits.
- Select model settings using validation results and reserve the test split for final evaluation.
- Analyze high-consumption hours using a training-only 95th-percentile threshold and validation data, without using the final test split for new analysis.

## 4. Dataset Information

This project uses the **UCI Individual Household Electric Power Consumption** dataset.

- Original dataset page: Kaggle
- (https://www.kaggle.com/datasets/uciml/electric-power-consumption-data-set?)
- Local source file: `household_power_consumption.txt`
- The dataset represents one household in France, with historical measurements from 2006 to 2010.
- The source contains one-minute measurements and uses semicolons between columns.
- `Global_active_power` is measured in kilowatts (kW); the prepared target is its hourly average.

## 5. Technologies and Libraries

- Python 3.12.10 (tested version; other Python versions have not been verified)
- pandas (data loading and preparation)
- NumPy (numerical operations)
- Matplotlib (plots)
- scikit-learn (Linear Regression, Random Forest, and evaluation metrics)
- joblib (saving the selected model)

The required package version ranges are listed in `requirements.txt`. Python standard-library modules such as `pathlib` and `json` are also used; they do not need to be installed separately.

## 6. Project Folder Structure

The following files and results are present in the project:

```text
Assignment 4/
├── README.md
├── requirements.txt
├── household_power_consumption.txt
├── data_preparation.py
├── model_training.py
├── prepared_hourly_data.csv
├── train_data.csv
├── validation_data.csv
├── test_data.csv
├── architecture_diagram.md
├── candidate_models.md
├── data_preparation_review.txt
├── task5_tradeoffs_risks.md
├── results/
│   ├── actual_vs_predicted_test.png
│   ├── actual_vs_predicted_validation.png
│   ├── final_test_metrics.csv
│   ├── random_forest_tuning_validation.csv
│   ├── residuals_test.png
│   ├── residuals_validation.png
│   ├── selected_model.joblib
│   ├── selected_model.json
│   ├── test_predictions.csv
│   ├── test_residuals.csv
│   ├── training_predictions.csv
│   ├── training_validation_error_summary.csv
│   ├── training_validation_residuals.csv
│   ├── validation_model_comparison.csv
│   └── validation_predictions.csv
└── __pycache__/  (generated Python cache)
```

## 7. Installation Instructions

Open a terminal in the project folder and install the listed packages:

```bash
pip install -r requirements.txt
```

## 8. Dataset Setup Instructions

The raw `household_power_consumption.txt` file is not included in this GitHub folder because it exceeds GitHub's 100 MB per-file limit. To run data preparation on another computer:

1. Download the dataset from the UCI link above.
2. Extract the archive.
3. Place `household_power_consumption.txt` beside `data_preparation.py` and `model_training.py`.

The scripts build their input and output paths relative to their own location.

## 9. How to Run the Project

Open a terminal in the project folder and run the preparation script first:

```bash
python data_preparation.py
```

Then train and evaluate the candidate forecasting models:

```bash
python model_training.py
```

Both files exist in the project folder and contain executable `main` sections. The preparation script creates the hourly prepared CSVs and split CSVs. The model script reads training and validation data first, selects a candidate using validation MAE, then reads the test file for the selected model's final evaluation. Running the scripts again recreates or replaces their output files.

## 10. Data Preparation Summary

The saved preparation run reported:

| Dataset stage | Rows |
|---|---:|
| Original TXT data | 2,075,259 |
| Prepared hourly data | 34,165 |
| Training split | 23,915 |
| Validation split | 5,125 |
| Test split | 5,125 |

The saved prepared CSV contains 34,165 rows. During modeling, the script separately checks that the lag values match exact earlier timestamps. The verified sample sizes are smaller: 23,411 training rows, 4,806 validation rows, and 4,789 test rows. See `task5_tradeoffs_risks.md` for the detailed lag-check findings.

## 11. Machine Learning Models

- **Persistence Baseline:** predicts the next hour using the latest verified hourly `Global_active_power` observation.
- **Linear Regression:** fits an additive linear relationship using time features and past-consumption lags.
- **Random Forest Regressor:** averages decision-tree predictions and can learn nonlinear relationships.

The eligible input features are `hour`, `day_of_week`, `weekend`, and the 1-hour, 24-hour, and 168-hour `Global_active_power` lags. The current model script does not use the target itself or same-hour measurement columns as predictors.

## 12. Actual Validation Results

Validation results below are from the saved `validation_model_comparison.csv`. They use **4,806 verified validation rows**. MAE and RMSE are in the target's units; R² is a score, not a percentage accuracy.

| Candidate | Validation MAE | Validation RMSE | Validation R² |
|---|---:|---:|---:|
| Persistence Baseline | 0.461360 | 0.689479 | 0.396820 |
| Linear Regression | 0.421710 | 0.595283 | 0.550373 |
| Random Forest, initial settings | 0.378004 | 0.552583 | 0.612563 |
| Random Forest, `max_depth=6` | 0.386072 | 0.562363 | 0.598728 |
| Random Forest, `min_samples_leaf=5` (selected) | **0.377664** | **0.551452** | **0.614148** |
| Random Forest, `max_features=0.7` | 0.378427 | 0.551509 | 0.614068 |

The Random Forest with `min_samples_leaf=5` was selected by validation MAE. These figures are actual project results, not expected future performance.

## 13. Actual Final Test Results

After selecting the model using validation data, the chosen Random Forest was refitted on verified training plus validation rows, then evaluated on **4,789 verified test rows**:

| Selected model | Test MAE | Test RMSE | Test R² |
|---|---:|---:|---:|
| Random Forest (`min_samples_leaf=5`) | **0.330083** | **0.473755** | **0.550399** |

This is a **rolling one-hour-ahead evaluation**: at each prediction time, actual previous-hour measurements are available as past inputs. It is not a forecast made once for multiple days into the future. The test results were not used to select or change the model settings.

## 14. Results and Visualizations

The `results/` folder contains:

- `validation_model_comparison.csv` and `random_forest_tuning_validation.csv` — validation comparisons and tested Random Forest settings.
- `final_test_metrics.csv` — final metrics for the selected model.
- `training_predictions.csv`, `validation_predictions.csv`, and `test_predictions.csv` — saved actual and predicted values.
- `training_validation_error_summary.csv`, `training_validation_residuals.csv`, and `test_residuals.csv` — error summaries and residual details.
- `actual_vs_predicted_validation.png` and `actual_vs_predicted_test.png` — actual and predicted consumption plots.
- `residuals_validation.png` and `residuals_test.png` — residual distributions.
- `selected_model.joblib` and `selected_model.json` — saved model artifact and selection metadata.

Week 3 submission materials are kept in the sibling
[CCP Final Submission folder](<../CCP Final Submission/>):

- [Walk-forward validation](<../CCP Final Submission/results/week3_validation_only/>) — script, report, fold and pooled metrics, uncertainty and paired-difference tables, and fold plot. Detailed predictions are generated locally for peak analysis and are not committed.
- [Trade-off resolution](<../CCP Final Submission/results/week3_tradeoff_resolution/>) — technical and stakeholder trade-offs.
- [Impact assessment](<../CCP Final Submission/results/week3_impact_assessment/>) — peak-analysis script, frozen training threshold, validation event metrics, hourly/weekday summaries, plots, and report.
- [Synthetic reproducibility instructions](<../CCP Final Submission/reproducibility/README.md>) — instructions and generator. The synthetic sample and run outputs are not committed.

The Week 3 peak results use the aligned validation predictions only; they do not evaluate the final test split.

## 15. Project Limitations

- The data represents one household in France and covers 2006–2010; it may not generalize to other homes, countries, or current usage patterns.
- Forward filling can repeat old values and may smooth real changes. Long unresolved gaps are removed.
- Missing hours can make row-based lags differ from exact elapsed-hour lags. The model script excludes rows that fail timestamp verification, reducing the evaluation sample.
- The reported evaluation is rolling one-hour-ahead, not multi-hour or multi-day forecasting.
- Peak events are defined using a frozen 95th-percentile threshold calculated from training data only, and the Week 3 peak analysis evaluates validation data only. The results describe this single-household dataset and do not establish a general peak-use pattern.
- Reported scores describe the verified samples from this dataset; they do not guarantee future performance.

## 16. Reproducibility Instructions

1. Use Python 3.12.10, the tested version, and install packages with `pip install -r requirements.txt`.
2. Keep the original TXT dataset beside the Python scripts.
3. Run `python data_preparation.py`, followed by `python model_training.py`.
4. The Random Forest uses `random_state=42`. Candidate settings and validation results are saved in `results/random_forest_tuning_validation.csv`.
5. Model selection uses validation MAE. The test data is read only after selection and refitting, for one final evaluation.
6. Review saved tables and plots in `results/`.

The requirements file uses version ranges rather than exact package pins. Small differences in library versions or computing environments may affect exact reproducibility.

For the synthetic-only reproducibility demonstration, follow [the Week 3 instructions](<../CCP Final Submission/reproducibility/README.md>). The generator recreates the sample locally; synthetic metrics are illustrative and are not real-world forecasting performance.

## 17. References

1. UCI Machine Learning Repository. [Individual Household Electric Power Consumption](https://archive.ics.uci.edu/dataset/235/individual%2Bhousehold%2Belectric%2Bpower%2Bconsumption).
2. Hyndman, R. J., & Athanasopoulos, G. [Forecasting: Principles and Practice, 3rd edition](https://otexts.com/fpp3/). OTexts.
3. Breiman, L. (2001). Random Forests. *Machine Learning, 45*, 5–32. [https://doi.org/10.1023/A:1010933404324](https://doi.org/10.1023/A:1010933404324).
4. scikit-learn developers. [Linear Models](https://scikit-learn.org/stable/modules/linear_model.html), [RandomForestRegressor](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.RandomForestRegressor.html), and [Regression Metrics](https://scikit-learn.org/stable/modules/model_evaluation.html#regression-metrics).
