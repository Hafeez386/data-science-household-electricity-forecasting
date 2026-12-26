# Week 3 Task 4: Impact Assessment

## Scope and evidence labels

This assessment uses the project's training split to define a relative peak
threshold and the existing Task 2 chronological out-of-fold validation
predictions to assess peak events and time patterns. It does not use or
evaluate the real final test set. Synthetic data is not used in this
assessment.

Labels used below:

- **Measured:** calculated from the training split or the aligned validation
  rows described in this report.
- **Documented:** stated in the cited dataset or policy source.
- **Assumption / potential impact:** plausible but not measured for this
  project; it is not presented as an observed outcome.

The dataset page documents measurements from one household in Sceaux, France,
from December 2006 to November 2010, originally sampled at one-minute
intervals. This project uses its prepared hourly data. The dataset contains
missing measurements. [1]

## Peak definition and validation method

**Measured threshold:** `2.9245 kW`, the 95th percentile of non-missing
`Global_active_power` values in `train_data.csv`, calculated with NumPy's
linear quantile method. There were 23,915 training values used, spanning
2006-12-23 17:00 through 2009-09-17 20:00. The frozen rule is
`Global_active_power >= 2.9245 kW`.

The threshold was calculated and written to
`frozen_training_p95_threshold.json` before the validation evaluation. The
threshold command reads only `train_data.csv`; it does not read validation or
final-test data. The event rule and threshold were then held fixed during
validation evaluation.

The evaluation uses the existing Task 2 out-of-fold validation predictions
from five expanding chronological folds. Fold 1 training ended at
2009-09-17 20:00 and its validation began at 21:00; subsequent folds train
only through the previous fold's end before evaluating the next period. The
validation span is 2009-09-17 21:00 through 2010-04-20 20:00. The Task 4
script verifies that each fold's training end precedes its validation start
and that predictions fall within their recorded fold boundaries.

All three prediction methods are assessed on the same 4,806 aligned
validation hours. Task 2 recorded 5,125 validation rows before exact-lag
alignment; 319 rows without the required exact lag values were not included.
Peak metrics below therefore describe the aligned subset, not every hour in
the original validation split.

An actual or predicted peak is determined by comparing the respective
`Global_active_power` value with the same frozen threshold. Precision, recall,
and F1 are point estimates from pooled out-of-fold predictions. No
confidence intervals are reported: adjacent hourly observations are
serially dependent, and this one-household validation span is not a
population sample.

## Measured peak-event results

There were 232 actual peak hours among 4,806 aligned validation hours
(4.83%). This is not expected to equal exactly 5%: the threshold is defined
on the training distribution, while this is a later validation period and a
lag-aligned subset.

| Method | Predicted peak hours | True positives | False positives | False negatives | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Persistence | 232 | 85 | 147 | 147 | 0.366 | 0.366 | 0.366 |
| Linear Regression | 67 | 37 | 30 | 195 | 0.552 | 0.159 | 0.247 |
| Selected Random Forest | 78 | 44 | 34 | 188 | 0.564 | 0.190 | 0.284 |

The selected Random Forest has the highest precision and F1 of the two
regression-model-derived peak forecasts, but its peak F1 (0.284) is below the
persistence baseline (0.366). It missed 188 of the 232 observed peak hours
(81.0%). Its 34 false positives are fewer than persistence's 147, but this
comes with substantially more missed peaks. Linear Regression has similar
precision to the Random Forest but lower recall and F1.

These are meaningful descriptive differences for this validation set, not
proof that one model will be better for another household or future period.
The continuous-value model was not tuned for event recall or peak-warning
costs, and no alert-cost or operational decision threshold was specified.
Therefore, the selected Random Forest should not be described as a validated
peak-warning system.

## Measured time patterns

Within the aligned validation subset, peak events were concentrated in the
evening. The highest hourly rate was at 20:00 (41 of 201 observations,
20.4%), followed by 19:00 (36/201, 17.9%), 21:00 (30/201, 14.9%), and 18:00
(25/200, 12.5%). No peaks occurred from 00:00 through 06:00 in this subset.
These are local timestamps as stored in the project; the analysis does not
apply a timezone conversion.

By weekday, Saturday had 61 peaks among 708 observations (8.6%), and Sunday
had 48 among 693 (6.9%). Friday had 14 among 696 (2.0%), and Tuesday had 16
among 693 (2.3%). These summaries are descriptive and do not establish why
the patterns occurred. Unequal row counts, missing data, serial correlation,
the single-household source, and the historical period limit interpretation.
They must not be generalized into population-wide household or grid peak
claims.

## Stakeholders and potential benefits / conflicts

No stakeholder interviews or requirements were collected for this task. The
following are **assumed interests**, not reported stakeholder statements:

- A household may value lower bills, comfort, and privacy. A recommendation
  to shift use could conflict with comfort, health, work, or appliance needs.
- A utility or demand-response operator may value reliable peak forecasts,
  but may need broader coverage, calibrated uncertainty, and operational
  safeguards. The observed Random Forest recall is too low to claim reliable
  peak detection here.
- Researchers and educators may value reproducibility and transparent
  limitations. Reproducible code does not itself make the historic,
  single-household results representative.
- Data subjects and regulators may prioritize lawful processing, purpose
  limitation, data minimization, security, and meaningful transparency.

**Potential benefit, not measured:** if validated with representative data
and deployed with household choice, accurate forecasts could help schedule
flexible loads or plan demand response. This assessment did not measure bill
savings, grid reliability, emissions, comfort, or user acceptance.

**Potential conflict:** optimizing only for peak reduction could shift costs
or inconvenience to households, overlook accessibility and medical needs, or
create incentives for intrusive monitoring. No intervention or deployment
was tested.

## Privacy, consent, data protection, and legal considerations

The UCI page describes a time series from one household and names its
geographic area. The prepared hourly series does not include a person's name
in the model inputs used here, but absence of direct identifiers is not by
itself proof of anonymisation. Fine-grained electricity patterns may reveal
routine or appliance-use information; in combination with external
information, time patterns and location context could increase
re-identification risk. This is a **risk assessment**, not a finding that
anyone was re-identified.

The dataset page and project files reviewed for this task do not establish
the original household's consent terms or the legal basis for collection.
This project therefore makes no claim that consent was obtained. Consent is
not the only possible legal basis under the GDPR, and which rules apply
depends on the parties, purpose, location, and processing context. GDPR
Recital 26 addresses identifiability and anonymised information; Article 4
defines personal data and pseudonymisation. Pseudonymised data remains
personal data where attribution is possible using additional information.
This report is educational analysis, not legal advice. [2]

The UCI dataset is marked CC BY 4.0, which requires appropriate attribution
for sharing and adaptation. That license does not by itself resolve privacy,
consent, or other legal obligations. The raw UCI data remains outside
GitHub, consistent with the project constraint. [1][3]

For any future continuation, minimize collected fields and retention, document
purpose and lawful basis, restrict access, protect stored data in transit and
at rest, and assess whether a privacy impact assessment or other review is
required before deployment. Avoid publishing fine-grained household-level
series or derived patterns that could facilitate identification. These are
recommended safeguards, not controls audited in this task. NIST's Privacy
Framework offers a voluntary approach to identifying and managing privacy
risk. [4]

## Bias, fairness, and representativeness

The source covers a single French household during 2006–2010. It cannot
establish performance or fairness for households with different climates,
building types, tariffs, household sizes, appliance mixes, income levels,
accessibility needs, or usage routines. There are no demographic or
household-group labels in this evaluation, so subgroup error rates and
fairness comparisons could not be calculated. A training-relative 95th
percentile is a statistical definition for this one training distribution;
it is not a universal grid-capacity limit or a norm for household behavior.

The 319 exact-lag exclusions may also affect which periods are represented
among evaluated rows. This assessment does not establish that the retained
and excluded rows are equivalent. A broader, consented, appropriately
governed multi-household dataset and explicit subgroup/coverage analysis
would be needed before making broader claims.

## Transparency and explainability

The peak rule, training-only threshold, validation data source, excluded-row
count, and event confusion counts are recorded in machine-readable outputs.
This makes the measured evaluation auditable. The selected Random Forest is
an ensemble and is less directly interpretable than a linear model. Task 4
did not calculate feature-importance values, local explanations, or SHAP
values; no feature-level causal explanation is claimed. Any future
explanations should be checked for stability and should not be presented as
causal effects.

The full regression forecast metrics are documented separately in the Task 2
report. Peak-event results here address a distinct question: a good
continuous forecast score does not necessarily mean a model catches peak
events.

## Security, misuse, and unintended consequences

Fine-grained household consumption data could be misused to infer routines,
occupancy windows, or appliance use, or to support unwanted surveillance,
discriminatory pricing, or coercive demand control. These are potential
misuses; none occurred or was tested in this academic analysis. The
single-household scope and low Random Forest peak recall also mean that
operational use could create both missed warnings and unnecessary alerts.

No security testing or deployment threat model was performed. Any future
system should use least-privilege access, encryption, retention limits,
logging, secure model and data handling, and human oversight for actions
affecting household service. Smart-grid security risks are addressed in
NISTIR 7628 Rev. 1; its principles are relevant context, not evidence that
this project meets a security standard. [5]

## Societal and environmental effects

**Potential societal benefit, not measured:** useful, privacy-preserving
forecasts might support household planning or grid operations. **Potential
harm, not measured:** inaccurate alerts or poorly designed incentives could
cause inconvenience, unfairly burden households with less flexible use, or
be used for surveillance or restrictive control. No social outcomes,
household behavior changes, reliability changes, or cost impacts were
measured.

**Potential environmental benefit, not measured:** shifting demand away from
system peaks could reduce reliance on less efficient or higher-emission
generation in some grid contexts. The project has no grid dispatch,
generation mix, emissions, or intervention data, so it cannot quantify or
claim emissions reductions. Shifting demand may also move consumption rather
than reduce it.

**Computational cost:** no runtime, energy, or carbon measurements were made.
The Task 4 analysis evaluates precomputed forecasts and aggregates a small
validation table; it does not train a model. The selected model's
configuration is documented in Task 2, but its training energy and
deployment resource needs were not benchmarked here. Any statement that the
system is environmentally efficient would therefore be unsupported.

## Limitations and conclusions

- The threshold is relative to the training distribution, not an external
  grid peak or safety threshold.
- Validation metrics use only 4,806 lag-aligned rows and exclude 319 saved
  validation rows.
- The validation series is chronological but consists of one historical
  household and has correlated hourly observations.
- Peak classification is derived by thresholding continuous predictions; the
  models were not tuned for peak-specific costs.
- The selected Random Forest does not outperform persistence on peak F1 in
  this validation subset, and its recall is 0.190.
- Privacy, fairness, security, social, environmental, and computational
  impacts are primarily qualitative risk and potential-benefit assessments;
  they were not measured through deployment, interviews, emissions analysis,
  security testing, or benchmarking.

**Conclusion:** the project now has a reproducible, training-only peak
definition and a chronological validation analysis of peak events and time
patterns. The results show evening/weekend concentration in this
single-household subset and a precision/recall trade-off for the selected
Random Forest. They do not establish general household or grid performance,
or justify operational peak warnings. Additional representative data,
peak-specific objectives, privacy/legal review, and deployment testing would
be prerequisites for such claims.

## Reproducibility

Run these commands from the Assignment 4 project folder. Freeze the threshold
once before validation evaluation; the script refuses to overwrite an
existing frozen threshold. The evaluation reads only the frozen threshold
and Task 2's out-of-fold validation predictions and fold boundaries.

```powershell
python "..\CCP Final Submission\results\week3_impact_assessment\run_peak_load_analysis.py" freeze-threshold
python "..\CCP Final Submission\results\week3_impact_assessment\run_peak_load_analysis.py" evaluate-validation
```

The synthetic reproducibility sample is not used by either command and is
not represented as real-world forecasting performance.

## References

1. Hebrail, G. & Berard, A. (2006). *Individual Household Electric Power
   Consumption* [Dataset]. UCI Machine Learning Repository.
   https://doi.org/10.24432/C58K54
   (dataset description and CC BY 4.0 license:
   https://archive.ics.uci.edu/dataset/235/individual+household+electric+power+consumption).
2. European Parliament and Council. Regulation (EU) 2016/679 (General Data
   Protection Regulation), especially Recital 26 and Articles 4, 5, and 6.
   https://eur-lex.europa.eu/eli/reg/2016/679/oj
3. Creative Commons. *Attribution 4.0 International (CC BY 4.0)*.
   https://creativecommons.org/licenses/by/4.0/
4. National Institute of Standards and Technology. *NIST Privacy Framework*.
   https://www.nist.gov/privacy-framework
5. National Institute of Standards and Technology. *Guidelines for Smart
   Grid Cybersecurity*, NISTIR 7628 Rev. 1.
   https://doi.org/10.6028/NIST.IR.7628r1

## Task 4 outputs

- `run_peak_load_analysis.py`
- `frozen_training_p95_threshold.json`
- `validation_peak_event_metrics.csv`
- `validation_peak_patterns_by_hour.csv`
- `validation_peak_patterns_by_weekday.csv`
- `validation_peak_series.png`
- `validation_peak_rate_by_hour.png`
- `validation_peak_rate_by_weekday.png`
- `impact_assessment.md`
