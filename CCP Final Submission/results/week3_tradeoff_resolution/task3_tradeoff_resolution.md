# Week 3 Task 3: Trade-off Resolution

## Purpose and evidence boundary

This note records decisions for the current project scope:
rolling one-hour-ahead prediction of hourly `Global_active_power` for the
single-household dataset. It uses the candidate descriptions in
`candidate_models.md` and the real-data, training/validation-only results in
`results/week3_validation_only/`. It does not use or report the protected final
test results.

The Task 2 walk-forward evaluation used five chronological validation folds
and 4,806 rows aligned to exact 1-, 24-, and 168-hour lags. All three models
were scored on the same rows. The selected Random Forest settings were fixed;
they were not retuned for this task.

## Main options and measured evidence

| Option | Evidence available | Trade-off |
|---|---|---|
| Persistence baseline | Pooled validation MAE 0.461360 kW, RMSE 0.689479 kW, R-squared 0.396820. It is the same previous-hour forecast in all folds. | Simple, transparent, and inexpensive; it does not learn calendar patterns or nonlinear interactions and has the largest measured error of these candidates. |
| Linear Regression | Pooled validation MAE 0.422074 kW, RMSE 0.595067 kW, R-squared 0.550700. | More interpretable than a forest and better than persistence on these metrics, but it models an additive linear relationship and does not automatically capture nonlinear effects. |
| Selected Random Forest (`rf_leaf_5`) | Pooled validation MAE 0.376002 kW, RMSE 0.549511 kW, R-squared 0.616860. It ranked best on all three metrics in each of the five folds. | Lowest observed error in this comparison, at the cost of greater computational and explanation complexity. It does not establish peak detection or multi-step performance. |
| MAE as primary comparison metric | The existing selection record uses validation MAE. Task 2 reports lower MAE for the forest than both alternatives; RMSE and R-squared provide complementary views. | MAE describes typical absolute error but does not weight large misses as heavily as RMSE. None of these metrics specifically measures peak misses. |
| Rolling one-hour-ahead evaluation | Task 2 used past-only features and verified exact earlier timestamps. Evaluation was limited to aligned validation rows. | Matches the current forecast protocol, where the previous actual reading is available. It does not show performance for a forecast several hours or days from one origin. |
| Exact-timestamp lag filtering | 4,806 of 5,125 validation rows remained after lag checks; 319 were excluded. | Avoids scoring rows whose saved row-based lags do not represent the stated elapsed-hour lags, but reduces the sample and may make the scored periods less representative. |

Task 2’s paired fold differences favor the selected Random Forest:

| Comparison (Random Forest minus comparator) | Mean paired MAE difference | 95% fold-level t interval |
|---|---:|---:|
| Persistence | -0.084495 kW | [-0.112273, -0.056716] |
| Linear Regression | -0.046173 kW | [-0.053477, -0.038869] |

The intervals exclude zero across the five folds. They are descriptive, not
formal population-level inference: the folds are sequential, their training
windows overlap, and the forest settings were selected earlier using this same
validation period.

## Decisions and what is given up

### Primary model: retain the selected Random Forest for the present scope

The selected model is the Random Forest with `n_estimators=100`,
`max_depth=10`, `min_samples_leaf=5`, `max_features=1.0`, and
`random_state=42`. These are the saved settings for `rf_leaf_5`; this task
does not change them.

**Reason:** on the available walk-forward validation evidence, it has lower
pooled MAE and RMSE and higher R-squared than persistence and Linear
Regression, with the same ranking in every fold. This makes it the best
supported primary model among the three for the current rolling
one-hour-ahead objective.

**Given up:** the persistence baseline is easier to explain and needs no
fitting; Linear Regression is easier to interpret through coefficients. The
Random Forest requires more computation and its individual predictions are
less directly explainable. The measured improvement is limited to this
validation period and is not an assurance of future performance.

The persistence baseline and Linear Regression remain comparison references;
their lower complexity is useful context even though they are not the primary
model.

### Metrics: retain MAE as the primary general-error measure

Continue to report MAE as the primary comparison measure, with RMSE and
R-squared as supporting measures. This is consistent with the existing
validation-based selection record.

**Given up:** this choice does not prioritize rare large errors as strongly as
RMSE, and none of these overall regression metrics measures missed peak events
directly. The current evidence therefore cannot establish that the forest is
the best peak detector.

### Forecast horizon: limit the current claim to rolling one-hour-ahead

Keep the current conclusion within the evaluated one-hour rolling protocol,
where verified actual previous readings are available as lag inputs.

**Given up:** no claim is made for multi-hour or multi-day forecasts from a
single forecast origin. Those horizons would require a separately defined
evaluation in which unavailable future lags are not replaced with actual
future readings.

### Data alignment: keep exact-lag filtering for this comparison

Use the 4,806 validation rows that pass the exact timestamp checks so each
model is compared on inputs that correspond to the stated elapsed-hour lags.

**Given up:** 319 saved validation rows are omitted. The resulting scores
describe the aligned subset, not every saved validation row or every possible
gap condition.

### Peak-load objective: do not claim a resolved peak-model trade-off

No peak threshold, peak-specific metric, or peak-prediction result was produced
in Tasks 1 or 2. This decision record therefore does not select a peak
definition or claim that the selected Random Forest is peak-ready.

**Given up:** no evidence-based decision between optimizing average error and
prioritizing missed or false peak alerts can be made from the current metrics.
That question remains unresolved pending an explicitly defined peak measure
and its separate evaluation.

## Stakeholder needs and possible conflicts

No stakeholder interviews or stakeholder-specific requirements were provided.
The following are possible perspectives inferred from the project topic, not
reported stakeholder statements:

| Possible stakeholder | Potential interest (assumption) | Possible conflict with current decision |
|---|---|---|
| Household occupants | A useful near-term estimate and an explanation they can understand. | The forest has better validation errors here but is less interpretable than persistence or Linear Regression; no user study establishes which matters more. |
| Energy or grid planners | Reliable load and peak information for planning. | Overall MAE/RMSE does not measure peak recall, and one household cannot establish grid-wide performance. |
| Project evaluator or reviewer | Reproducible, time-ordered evidence and appropriately limited conclusions. | A concise “best model” claim can hide the reused validation selection, excluded rows, and narrow forecast horizon. These limitations are stated rather than hidden. |
| Project developer | A solution that can be reproduced and maintained with the available data and tools. | The forest adds complexity and compute relative to a persistence baseline; the observed validation advantage is the evidence for accepting that cost in this scope. |

These possibilities are not evidence of actual stakeholder preferences.

## Measured evidence, assumptions, and future possibilities

**Measured in Task 2:** five-fold validation metrics, pooled metrics,
fold-level variation, paired fold differences, and exact-lag retained-row
counts. These are limited to the specified validation period and rolling
one-hour protocol.

**Assumptions:** the intended near-term use is a rolling one-hour forecast;
historical patterns in the available household may be informative for later
hours; and the included six calendar/lag features are acceptable for this
initial comparison. These assumptions were not confirmed through stakeholder
interviews.

**Not measured here:** peak detection, multi-step forecasts, performance on
other households or more recent usage, operational savings, user
interpretability, or real-world impacts. These remain possibilities for later
approved work, not findings of this trade-off resolution.

## Sources and provenance

- Assignment 4 candidate descriptions and technical trade-offs:
  `candidate_models.md`.
- Task 2 evidence: `results/week3_validation_only/evaluation_report.md`,
  `walk_forward_pooled_metrics.csv`, and `paired_fold_differences.csv`.
- Dataset description: UCI Machine Learning Repository, *Individual
  Household Electric Power Consumption*:
  https://archive.ics.uci.edu/dataset/235/individual+household+electric+power+consumption
- Random Forest background: Breiman, L. (2001), *Random Forests*,
  https://doi.org/10.1023/A:1010933404324
- Evaluation metrics: scikit-learn regression metrics documentation:
  https://scikit-learn.org/stable/modules/model_evaluation.html#regression-metrics

This document records decisions from existing project evidence; it does not
adapt or add code.
