# Task 3: Candidate Techniques and Justification

## Project

**Short-Term Household Electricity Consumption Forecasting and Peak-Load Pattern Analysis Using Machine Learning**

## 1. Prepared data inspected

The existing preparation script creates hourly observations and saves the prepared dataset and chronological splits. The inspected files contain:

- Target: `Global_active_power` (the hourly value to predict).
- Time features: `hour`, `day_of_week`, and `weekend`.
- Past-consumption features: `Global_active_power_lag_1h`, `Global_active_power_lag_24h`, and `Global_active_power_lag_168h`.
- Prepared dataset: 34,165 rows; no missing values in the saved prepared CSV.
- Training set: 23,915 rows, from 2006-12-23 17:00 through 2009-09-17 20:00.
- Validation set: 5,125 rows, from 2009-09-17 21:00 through 2010-04-20 20:00.
- Test set: 5,125 rows, from 2010-04-20 21:00 through 2010-11-26 21:00.

These are dataset facts, not model results. No candidate has been trained and no accuracy scores have been calculated.

For the first comparison, define the prediction as the **next hourly `Global_active_power` value**. Use time and past-consumption features that would actually be known when making that forecast. Do not use the target value itself as a predictor. The other hourly measurement columns (such as `Voltage` or `Global_intensity`) describe the same hour as the target; exclude them unless they are genuinely available at the time the forecast is made.

## 2. Candidate techniques

### 2.1 Persistence baseline

**How it works:** Predict the next hour's consumption using the latest observed hour:

`prediction at hour t = observed Global_active_power at hour t - 1`

In the prepared data, this is represented by `Global_active_power_lag_1h`. A persistence forecast is a standard simple benchmark in time-series forecasting [1].

**Why it is suitable:** Household electricity consumption can remain similar over nearby hours. This method provides a simple reference point: the more complex models should be compared with it to see whether their additional complexity helps.

**Assumptions:** The most recent observed consumption is a reasonable estimate of the next hour. It assumes there is no sudden change that makes the previous hour unrepresentative.

**Strengths:**

- Very easy to understand and explain.
- Requires no model fitting.
- Uses the most recent past consumption and is quick to calculate.
- Gives a useful benchmark for the regression models.

**Weaknesses:**

- Does not learn daily or weekly patterns.
- Can miss rapid changes and consumption peaks.
- For a forecast made several hours ahead, later predictions must use earlier predictions as their lags. Using actual future readings as lags would leak information.

**Important settings:** There are no learned model hyperparameters. The forecast horizon and evaluation method must be specified. For this initial comparison, use a one-hour-ahead forecast.

### 2.2 Linear Regression

**How it works:** Estimates a weighted sum of input features. For example, it learns how the previous-hour, previous-day, and previous-week consumption values and time features relate to the target. Ordinary least squares chooses coefficients to minimize the sum of squared training errors [2].

**Why it is suitable:** It is a clear, fast first machine-learning model for numeric hourly data. The lag features give it recent and repeating historical consumption information, while calendar features give it information about the time of day and week.

**Assumptions:**

- The relationship between the chosen features and expected consumption is approximately linear and additive.
- The same coefficients are useful across the time period being modelled.
- For classical statistical interpretation, residuals are assumed to have appropriate properties (including constant variance and no systematic dependence). Time-series errors can be correlated, so this assumption should not be taken for granted.
- Highly correlated features can make coefficient estimates unstable.

**Strengths:**

- Simple to train and interpret compared with a large tree ensemble.
- Can show the direction and relative size of feature effects.
- Makes a useful benchmark against a more flexible nonlinear model.

**Weaknesses:**

- Does not automatically learn complex nonlinear relationships or feature interactions.
- The current `hour` and `day_of_week` values are numeric; a basic linear model treats them as ordered numbers, not as repeating cycles or separate categories.
- May not respond well when consumption patterns change over time.

**Important settings:** Ordinary least squares has few tuning parameters. `fit_intercept` controls whether the model learns a constant offset. If predictors are scaled, fit the scaler using training data only and apply that same scaler to validation data. Scaling is not normally required simply to calculate ordinary least-squares predictions, but it can help when comparing coefficient sizes.

### 2.3 Random Forest Regressor

**How it works:** Builds many decision trees using sampled training rows and feature choices. Each tree predicts a value, and the forest averages the tree predictions. Averaging helps make the overall model more stable than relying on one tree [3].

**Why it is suitable:** Electricity use may change in nonlinear ways. For example, the effect of a lagged value may depend on the hour or day. A random forest can learn such patterns and feature interactions without requiring a straight-line relationship.

**Assumptions:**

- Training examples and their features represent the patterns the model will encounter later.
- Useful future patterns are represented by the available features, especially the past-consumption lags and time features.
- The time order is not learned automatically. Time-based features and lags must be provided, and data must still be split chronologically.

**Strengths:**

- Can learn nonlinear relationships and interactions.
- Usually needs little feature scaling.
- Averages many trees, which can reduce the instability of a single tree.
- Can provide feature-importance estimates, which should be interpreted cautiously when predictors are correlated.

**Weaknesses:**

- More difficult to explain than linear regression.
- Can require more memory and computation than the persistence baseline or linear regression.
- Tree-based predictions generally do not extrapolate a continuing trend beyond the values represented in training data.
- Does not automatically understand that adjacent rows are successive hours; suitable lag and time features are essential.

**Important hyperparameters** [3]:

- `n_estimators`: number of trees in the forest.
- `max_depth`: maximum depth of each tree; limiting depth can reduce overly detailed trees.
- `min_samples_leaf`: minimum number of training rows in a leaf; larger values make predictions smoother.
- `max_features`: number or fraction of features considered when choosing a split.
- `random_state`: fixes the random sampling so experiments can be repeated.
- `n_jobs`: controls parallel computation; it affects speed, not the forecasting logic.

Any chosen hyperparameter values must be selected using training and validation data only.

### Initial Random Forest Hyperparameter Configuration

The following is a reasonable starting configuration for an initial experiment:

```python
RandomForestRegressor(
    n_estimators=100,
    max_depth=10,
    min_samples_leaf=2,
    max_features=1.0,
    random_state=42,
    n_jobs=-1,
)
```

- `n_estimators=100`: builds 100 decision trees and averages their predictions.
- `max_depth=10`: limits each tree to a depth of 10, which can help control complexity.
- `min_samples_leaf=2`: requires at least two training examples in each leaf, which can make predictions less sensitive to individual rows.
- `max_features=1.0`: considers all available input features when looking for each tree split.
- `random_state=42`: makes the model's random sampling repeatable.
- `n_jobs=-1`: uses all available processor cores to speed up fitting and prediction.

These are initial experimental settings, not proven optimal values. If the settings are tuned, use training and validation data only. Keep the test dataset untouched until the final evaluation.

## 3. Evaluation measures

For each validation row, compare the actual value `y` with the predicted value `ŷ`. MAE and RMSE are measured in the same units as the target. The formulas below describe the measures; they are not results for this project [4].

### Mean Absolute Error (MAE)

`MAE = average of |y - ŷ|`

MAE is the average size of the prediction error, without regard to whether the prediction was too high or too low. A lower value is better; zero means perfect predictions. It is relatively easy to explain but does not penalize a very large error as strongly as RMSE.

### Root Mean Squared Error (RMSE)

`RMSE = square root of the average of (y - ŷ)^2`

RMSE also reports error in the target's units. Squaring errors before averaging means that larger misses receive more weight. A lower value is better; zero means perfect predictions. This can be useful when large errors, including errors around high-consumption hours, are especially important.

### Coefficient of Determination (R²)

`R² = 1 - (sum of squared prediction errors / sum of squared differences from the actual-value mean)`

R² compares the model with a constant prediction based on the evaluation-set mean. A value of 1 is perfect; 0 means no better than that constant-mean reference under this measure; a negative value means worse than the reference. R² is not a percentage accuracy score and can be negative [4].

## 4. Validation-based model selection and test-set protection

Use the splits as follows:

1. **Train candidates on `train_data.csv` only.** Fit Linear Regression and Random Forest using eligible features and the target. The persistence baseline needs no fitting.
2. **Compare on `validation_data.csv`.** Generate predictions for the validation period and calculate MAE, RMSE, and R² for each candidate. Choose the primary selection measure before comparing models; report the other measures as supporting information. For example, RMSE gives more weight to large misses, while MAE describes typical absolute error.
3. **Choose the model and settings using validation only.** If Random Forest settings are tested, compare those settings on validation data. Do not choose settings based on test scores.
4. **Keep `test_data.csv` out of candidate fitting, model selection, and tuning.** Once the model and settings are fixed, evaluate the selected approach on the test period once and report those final metrics separately.

**Forecasting protocol matters:** With a rolling one-hour-ahead evaluation, the previous hour's actual reading is available at each forecast time, so a lag-1 input can be used. For a multi-hour forecast made from a single starting time, actual consumption from later hours is not yet known. In that case, future lag inputs must be generated from model predictions (or from separately designed horizon-specific models), not from actual values in the validation or test period.

The existing preparation script performs deterministic cleaning, hourly aggregation, and lag creation before it divides rows into the saved splits. It does not fit a scaler or model. For the model comparison, do not use test observations to make modelling decisions; if any new learned preprocessing is introduced, fit it using training data only and apply it unchanged to validation and test.

## 5. Summary

The persistence baseline tests whether the last reading is already a useful forecast. Linear Regression tests a simple, interpretable relationship between past consumption, time features, and the next hourly target. Random Forest tests whether nonlinear patterns improve on that linear approach. The validation set is for comparison and selection; the test set is reserved for final evaluation. No models have been trained and no results are claimed in this report.

## References

1. Hyndman, R. J., & Athanasopoulos, G. *Forecasting: Principles and Practice* (3rd ed.), especially Chapter 5, “The forecaster's toolbox.” OTexts. [Simple forecasting methods](https://otexts.com/fpp3/simple-methods.html) and [forecast accuracy](https://otexts.com/fpp3/accuracy.html).
2. scikit-learn developers. [Linear Models: Ordinary Least Squares](https://scikit-learn.org/stable/modules/linear_model.html#ordinary-least-squares). scikit-learn User Guide.
3. Breiman, L. (2001). Random Forests. *Machine Learning, 45*, 5–32. [https://doi.org/10.1023/A:1010933404324](https://doi.org/10.1023/A:1010933404324); see also scikit-learn developers, [RandomForestRegressor documentation](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.RandomForestRegressor.html).
4. scikit-learn developers. [Regression metrics](https://scikit-learn.org/stable/modules/model_evaluation.html#regression-metrics), including [MAE](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.mean_absolute_error.html), [RMSE](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.root_mean_squared_error.html), and [R²](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.r2_score.html). scikit-learn User Guide and API Reference.
