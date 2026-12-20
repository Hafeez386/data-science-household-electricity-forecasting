# Assignment 4 Task 5: Trade-offs and Risks

## Project

**Short-Term Household Electricity Consumption Forecasting and Peak-Load Pattern Analysis Using Machine Learning**

## Results inspected

The prepared data predicts hourly `Global_active_power`. Candidate models were compared using the validation set, and validation MAE was used to select the model. The selected Random Forest was then evaluated once on the test set. Test results were not used to change the model or its settings.

| Candidate | Validation MAE | Validation RMSE | Validation R² |
|---|---:|---:|---:|
| Persistence Baseline | 0.461360 | 0.689479 | 0.396820 |
| Linear Regression | 0.421710 | 0.595283 | 0.550373 |
| Random Forest, initial settings | 0.378004 | 0.552583 | 0.612563 |
| Random Forest, `max_depth=6` | 0.386072 | 0.562363 | 0.598728 |
| Random Forest, `min_samples_leaf=5` | **0.377664** | **0.551452** | **0.614148** |
| Random Forest, `max_features=0.7` | 0.378427 | 0.551509 | 0.614068 |

The `min_samples_leaf=5` Random Forest had the lowest validation MAE and was selected. Its final test evaluation used 4,789 rows:

- MAE: **0.330083**
- RMSE: **0.473755**
- R²: **0.550399**
- Mean residual (`actual - predicted`): **-0.042368**, indicating slight average overprediction on the evaluated rows.

These are results for this dataset and evaluation protocol, not guarantees about future or other-household performance.

## 1. Model simplicity versus predictive performance

**Risk / trade-off:** A simple method is easier to explain and maintain, but may not capture patterns that a more flexible model can learn. A more complex model can improve validation error but may be harder to explain and could fit patterns that do not continue in the future.

**Project evidence:** Persistence was the simplest candidate and had validation MAE **0.461360**. Linear Regression improved to **0.421710**. The selected Random Forest configuration achieved **0.377664** validation MAE, the lowest among the tested candidates. The initial Random Forest configuration scored **0.378004**, so the tested tuning change gave only a small validation improvement.

**Possible effect:** Choosing only for the lowest score may favor small differences that do not persist in later data. Conversely, relying only on the simple baseline could miss useful nonlinear relationships.

**Practical mitigation:** Keep Persistence as a benchmark, report all three metrics, and select using validation data only. Recheck performance on later periods or additional households before making broad claims.

## 2. Model interpretability versus complexity

**Risk / trade-off:** Linear Regression is relatively interpretable because it combines features using coefficients. Random Forest is more complex: this project uses 100 decision trees, each with nonlinear splits, and averages their predictions. The model can represent interactions and thresholds, but its behavior is harder to summarize as one set of understandable coefficients.

**Project evidence:** The selected Random Forest uses `n_estimators=100`, `max_depth=10`, and `min_samples_leaf=5`. Its validation metrics were better than those of Linear Regression, but the improvement comes with a model that is less directly explainable.

**Possible effect:** It may be harder to explain why an individual hourly prediction was made or to communicate the model's behavior to a non-technical audience. Feature importance can also be misleading when input features are correlated.

**Practical mitigation:** Keep Linear Regression and Persistence results as interpretable references. For the Random Forest, report its configuration and use cautious feature-importance or explanation methods; do not describe feature importance as proof of cause.

## 3. Dataset limitations

**Risk:** The dataset represents one household in France and historical measurements from 2006 to 2010. One household and one historical period cannot represent all household sizes, appliances, routines, climates, electricity prices, or countries.

**Project evidence:** The original project file is `household_power_consumption.txt`. The prepared observations cover 2006-12-23 through 2010-11-26 after cleaning, aggregation, and lag creation. The validation and test periods are later than training, but remain records from this same household and dataset.

**Possible effect:** Consumption patterns in another household, country, or more recent period may differ. The reported validation and test metrics may therefore be substantially different from performance in a new setting.

**Practical mitigation:** Describe the results as specific to this dataset. For broader claims, collect data from multiple households and locations, include more recent periods, and evaluate on households or time periods not used for training.

## 4. Missing-data treatment

**Risk:** Forward filling assumes that a missing measurement stays equal to the last observed value. That assumption becomes less reliable as the gap gets longer.

**Project evidence:** The preparation script forward-fills minute measurements for up to 60 minutes and hourly values for up to 24 hours. In the actual preparation run, 181,853 missing measurement values were present before minute-level filling and 176,057 remained afterward. Hourly aggregation had 2,891 missing measurement cells before hourly filling; 256 hourly rows still had missing values after the 24-hour limit and were removed.

**Possible effect:** Forward filling can flatten real changes, hide short consumption peaks, or repeat stale values through an outage. Removing unresolved rows reduces the amount of usable data and may leave the model evaluated mainly on periods with better data coverage.

**Practical mitigation:** Keep track of missing intervals and their duration. For future work, compare forward fill with alternatives such as leaving long gaps missing or excluding affected intervals, and explain the chosen rule. Avoid treating missing consumption as zero unless zero was actually measured.

## 5. Lag verification and row removal

**Risk:** The preparation code creates lag columns with row-based `shift(1)`, `shift(24)`, and `shift(168)`. When missing hourly rows have been removed, 168 rows do not always represent exactly 168 elapsed hours.

**How the check works:** `model_training.py` checks each saved lag against `Global_active_power` at the exact earlier timestamp (`t-1h`, `t-24h`, or `t-168h`). A row is retained only if all three checks pass. A lag fails if its exact source timestamp is unavailable in the loaded history or if the saved lag value differs from the target at that timestamp.

**Project evidence:** The 555 figure is the number of train/validation rows where the exact `t-168h` target was available in the loaded history but the saved 168-hour lag value did not match it. It is not the total number of rows excluded. All 555 rows are included in the 823 train/validation exclusions below; they are not additional exclusions.

| Split | Rows in file | Lag-1h source unavailable | Lag-24h source unavailable | Lag-168h source unavailable | Lag-168h value mismatch when source exists | Total rows excluded | Rows retained |
|---|---:|---:|---:|---:|---:|---:|---:|
| Training | 23,915 | 3 | 72 | 233 | 271 | 504 | 23,411 |
| Validation | 5,125 | 2 | 32 | 35 | 284 | 319 | 4,806 |
| Test, final evaluation | 5,125 | 2 | 48 | 156 | 180 | 336 | 4,789 |

The per-lag unavailable-source counts overlap; do not add them together to get excluded rows. For example, a row can fail both the 24-hour and 168-hour checks. No 1-hour or 24-hour value mismatches were found when their exact source timestamps existed; their failures were due to an unavailable source timestamp. In train and validation, the 555 source-present 168-hour mismatches are 271 training rows plus 284 validation rows. There were also 233 training and 35 validation rows without an exact `t-168h` source in the loaded history. Together, these are 823 rows, exactly the 504 training plus 319 validation exclusions.

Every excluded row failed the 168-hour check. Some also failed the 1-hour or 24-hour check; those are overlapping reasons, not additional unique exclusions:

| Failed checks | Training rows | Validation rows | Test rows |
|---|---:|---:|---:|
| 168-hour only | 432 | 286 | 288 |
| 1-hour and 168-hour | 0 | 1 | 0 |
| 24-hour and 168-hour | 69 | 31 | 46 |
| 1-hour, 24-hour, and 168-hour | 3 | 1 | 2 |

“Source unavailable” means the exact earlier timestamp was not present in the history used by the script's check; for example, the training file does not contain observations before its first timestamp. It does not by itself prove that the original measurement was missing.

This was a post-hoc audit of the saved split files. It did not refit models, change model settings, or recalculate forecast performance.

**Possible effect:** The effective evaluation sample is smaller than the saved CSVs. Excluded rows are linked to gaps or lag alignment problems, so retained rows may not represent every data condition equally.

**Practical mitigation:** Build lags from exact timestamps on a complete hourly timeline, and keep a clear record of unavailable periods. Continue reporting both the original and retained row counts and verify lag timestamps before model fitting.

## 6. Forecasting limitations

**Risk:** The current evaluation is a **rolling one-hour-ahead** evaluation, not a forecast made once for several days into the future. At each evaluated hour, the previous actual reading is treated as available and can be used as a lag. This does not show how errors accumulate over a multi-hour or multi-day forecast horizon.

**Project evidence:** The selected model metadata records `rolling_one_hour_ahead`. The test evaluation used 4,789 rows that passed lag checks. Actual test metrics were MAE **0.330083**, RMSE **0.473755**, and R² **0.550399** under this protocol.

**Possible effect:** A user could incorrectly interpret these metrics as evidence that the model can accurately forecast a whole future day or week. That performance has not been evaluated. The current MAE, RMSE, and R² also do not by themselves measure how well peak events are identified; a finalized peak definition and peak-specific measures are still needed.

**Practical mitigation:** State the one-hour horizon whenever reporting the current results. For a multi-hour or multi-day forecast, define the forecast origin and horizon, then evaluate recursively using predicted values for future lags or train direct models for each horizon. Finalize a peak definition before reporting peak-specific results, and evaluate missed peaks separately.

## Final plan for improving the project

1. Rebuild lag features using exact timestamps on a complete hourly time index, and document gaps instead of relying on row positions.
2. Review missing intervals and compare the current forward-fill limits with a clearly stated alternative.
3. Keep the current chronological train/validation/test protocol. Use validation data for model and setting choices, and reserve test data for final evaluation.
4. Evaluate additional forecast horizons using a defined rolling or multi-step protocol. Do not feed future actual consumption into a multi-step forecast.
5. Finalize a project-specific peak definition and report peak-focused errors in addition to general regression metrics.
6. Test generalization with newer data and, if available, data from additional households and locations.
7. Keep the project conclusions limited to the data, forecast horizon, and sample that were actually evaluated.
