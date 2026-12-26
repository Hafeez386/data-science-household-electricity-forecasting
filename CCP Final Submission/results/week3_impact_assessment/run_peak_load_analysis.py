import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, precision_score, recall_score


REPOSITORY_ROOT = Path(__file__).resolve().parents[3]
PROJECT_FOLDER = REPOSITORY_ROOT / "Assignment 4"
SUBMISSION_FOLDER = Path(__file__).resolve().parents[2]
OUTPUT_FOLDER = Path(__file__).resolve().parent
TRAIN_FILE = PROJECT_FOLDER / "train_data.csv"
VALIDATION_PREDICTIONS_FILE = (
    SUBMISSION_FOLDER
    / "results"
    / "week3_validation_only"
    / "walk_forward_predictions.csv"
)
WALK_FORWARD_FOLDS_FILE = (
    SUBMISSION_FOLDER
    / "results"
    / "week3_validation_only"
    / "walk_forward_fold_metrics.csv"
)
THRESHOLD_FILE = OUTPUT_FOLDER / "frozen_training_p95_threshold.json"

DATETIME_COLUMN = "datetime"
TARGET = "Global_active_power"
PREDICTION_COLUMNS = {
    "persistence": "persistence_prediction",
    "linear_regression": "linear_regression_prediction",
    "selected_random_forest": "selected_random_forest_prediction",
}


def freeze_training_threshold():
    if THRESHOLD_FILE.exists():
        raise FileExistsError(
            f"The frozen threshold already exists and will not be overwritten: "
            f"{THRESHOLD_FILE}"
        )

    training = pd.read_csv(
        TRAIN_FILE,
        usecols=[DATETIME_COLUMN, TARGET],
        parse_dates=[DATETIME_COLUMN],
    )
    target_values = pd.to_numeric(training[TARGET], errors="coerce").dropna()
    if target_values.empty:
        raise ValueError("Training data has no valid active-power values.")

    threshold = float(np.quantile(target_values.to_numpy(), 0.95, method="linear"))
    record = {
        "threshold_kw": threshold,
        "percentile": 95,
        "method": "numpy.quantile(method='linear')",
        "peak_rule": f"{TARGET} >= threshold",
        "source_file": "train_data.csv",
        "training_rows_used": int(len(target_values)),
        "training_start": training[DATETIME_COLUMN].min().isoformat(),
        "training_end": training[DATETIME_COLUMN].max().isoformat(),
        "validation_data_read": False,
        "final_test_data_read": False,
    }

    OUTPUT_FOLDER.mkdir(parents=True, exist_ok=True)
    with THRESHOLD_FILE.open("x", encoding="utf-8") as threshold_file:
        json.dump(record, threshold_file, indent=2)
        threshold_file.write("\n")

    print("Frozen threshold using training data only.")
    print(f"Training rows used: {record['training_rows_used']:,}")
    print(f"Training period: {record['training_start']} to {record['training_end']}")
    print(f"95th-percentile threshold: {threshold:.6f} kW")
    print(f"Saved threshold: {THRESHOLD_FILE}")
    print("Validation and final test data were not read in this command.")


def load_frozen_threshold():
    if not THRESHOLD_FILE.is_file():
        raise FileNotFoundError(
            "Freeze the training-only threshold before validation evaluation."
        )
    with THRESHOLD_FILE.open(encoding="utf-8") as threshold_file:
        threshold_record = json.load(threshold_file)

    if threshold_record.get("source_file") != "train_data.csv":
        raise ValueError("Frozen peak threshold must come from train_data.csv.")
    if threshold_record.get("percentile") != 95:
        raise ValueError("Frozen peak threshold is not the 95th percentile.")
    if threshold_record.get("peak_rule") != f"{TARGET} >= threshold":
        raise ValueError("Frozen peak event rule is not the expected >= rule.")
    return threshold_record


def validate_chronological_folds(predictions):
    if predictions[DATETIME_COLUMN].duplicated().any():
        raise ValueError("Validation predictions contain duplicate timestamps.")
    if not predictions[DATETIME_COLUMN].is_monotonic_increasing:
        raise ValueError("Validation predictions are not chronological.")

    folds = pd.read_csv(
        WALK_FORWARD_FOLDS_FILE,
        parse_dates=["training_end", "fold_start", "fold_end"],
    )
    fold_boundaries = folds.drop_duplicates("fold").set_index("fold")
    prediction_folds = set(predictions["fold"].astype(int).unique())
    if prediction_folds != set(fold_boundaries.index.astype(int)):
        raise ValueError("Prediction fold IDs do not match Task 2 fold evidence.")

    for fold_id, rows in predictions.groupby("fold", sort=True):
        boundary = fold_boundaries.loc[int(fold_id)]
        if boundary["training_end"] >= boundary["fold_start"]:
            raise ValueError(f"Fold {fold_id} training reaches its validation period.")
        if rows[DATETIME_COLUMN].min() < boundary["fold_start"]:
            raise ValueError(f"Fold {fold_id} has a prediction before its validation period.")
        if rows[DATETIME_COLUMN].max() > boundary["fold_end"]:
            raise ValueError(f"Fold {fold_id} has a prediction after its validation period.")


def calculate_peak_metrics(predictions, threshold):
    actual_peak = predictions[TARGET].to_numpy() >= threshold
    rows = []

    for model_name, column in PREDICTION_COLUMNS.items():
        predicted_peak = predictions[column].to_numpy() >= threshold
        true_positive = int(np.sum(actual_peak & predicted_peak))
        false_positive = int(np.sum(~actual_peak & predicted_peak))
        false_negative = int(np.sum(actual_peak & ~predicted_peak))
        true_negative = int(np.sum(~actual_peak & ~predicted_peak))
        rows.append(
            {
                "model": model_name,
                "threshold_kw": threshold,
                "validation_rows": len(predictions),
                "actual_peak_hours": int(np.sum(actual_peak)),
                "predicted_peak_hours": int(np.sum(predicted_peak)),
                "true_positive": true_positive,
                "false_positive": false_positive,
                "false_negative": false_negative,
                "true_negative": true_negative,
                "precision": float(
                    precision_score(actual_peak, predicted_peak, zero_division=0)
                ),
                "recall": float(
                    recall_score(actual_peak, predicted_peak, zero_division=0)
                ),
                "f1_score": float(
                    f1_score(actual_peak, predicted_peak, zero_division=0)
                ),
            }
        )
    return pd.DataFrame(rows)


def summarize_peak_patterns(predictions, group_column, group_values, group_names):
    working = predictions.copy()
    working["actual_peak"] = working[TARGET] >= working.attrs["threshold_kw"]
    grouped = working.groupby(group_column, sort=True)
    summary = grouped.agg(
        validation_hours=(TARGET, "size"),
        actual_peak_hours=("actual_peak", "sum"),
        mean_active_power_kw=(TARGET, "mean"),
        peak_mean_active_power_kw=(
            TARGET,
            lambda values: values[working.loc[values.index, "actual_peak"]].mean(),
        ),
        maximum_active_power_kw=(TARGET, "max"),
    ).reindex(group_values)
    summary.index.name = group_column
    summary = summary.reset_index()
    summary["group_name"] = group_names
    summary["actual_peak_rate"] = (
        summary["actual_peak_hours"] / summary["validation_hours"]
    )
    return summary


def save_peak_figures(predictions, threshold, hourly_patterns, weekday_patterns):
    figure, axis = plt.subplots(figsize=(13, 5))
    axis.plot(
        predictions[DATETIME_COLUMN],
        predictions[TARGET],
        linewidth=0.7,
        color="tab:blue",
        label="Validation actual",
    )
    axis.axhline(
        threshold,
        color="tab:red",
        linestyle="--",
        label="Frozen training 95th-percentile threshold",
    )
    axis.set(
        title="Validation Active Power and Frozen Training Peak Threshold",
        xlabel="Date and time",
        ylabel="Global active power (kW)",
    )
    axis.legend()
    figure.tight_layout()
    figure.savefig(OUTPUT_FOLDER / "validation_peak_series.png", dpi=150)
    plt.close(figure)

    figure, axis = plt.subplots(figsize=(10, 5))
    axis.bar(
        hourly_patterns["hour"],
        hourly_patterns["actual_peak_rate"],
        color="tab:orange",
    )
    axis.set(
        title="Validation Actual Peak Rate by Hour of Day",
        xlabel="Hour of day",
        ylabel="Share of aligned validation hours at/above threshold",
        xticks=range(24),
    )
    figure.tight_layout()
    figure.savefig(OUTPUT_FOLDER / "validation_peak_rate_by_hour.png", dpi=150)
    plt.close(figure)

    figure, axis = plt.subplots(figsize=(9, 5))
    axis.bar(
        weekday_patterns["day_of_week_name"],
        weekday_patterns["actual_peak_rate"],
        color="tab:green",
    )
    axis.set(
        title="Validation Actual Peak Rate by Day of Week",
        xlabel="Day of week",
        ylabel="Share of aligned validation hours at/above threshold",
    )
    figure.tight_layout()
    figure.savefig(OUTPUT_FOLDER / "validation_peak_rate_by_weekday.png", dpi=150)
    plt.close(figure)


def evaluate_validation():
    threshold_record = load_frozen_threshold()
    threshold = float(threshold_record["threshold_kw"])

    predictions = pd.read_csv(
        VALIDATION_PREDICTIONS_FILE,
        parse_dates=[DATETIME_COLUMN],
    )
    required_columns = [
        "fold",
        DATETIME_COLUMN,
        TARGET,
        *PREDICTION_COLUMNS.values(),
    ]
    missing_columns = [
        column for column in required_columns if column not in predictions
    ]
    if missing_columns:
        raise ValueError(f"Task 2 predictions are missing columns: {missing_columns}")
    if predictions[required_columns].isna().any().any():
        raise ValueError("Task 2 validation predictions contain missing required values.")
    validate_chronological_folds(predictions)
    predictions = predictions.sort_values(DATETIME_COLUMN).reset_index(drop=True)
    predictions.attrs["threshold_kw"] = threshold
    predictions["hour"] = predictions[DATETIME_COLUMN].dt.hour
    predictions["day_of_week"] = predictions[DATETIME_COLUMN].dt.dayofweek

    metrics = calculate_peak_metrics(predictions, threshold)
    hourly_patterns = summarize_peak_patterns(
        predictions,
        "hour",
        list(range(24)),
        [f"{hour:02d}:00" for hour in range(24)],
    )
    weekday_patterns = summarize_peak_patterns(
        predictions,
        "day_of_week",
        list(range(7)),
        ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"],
    )
    weekday_patterns = weekday_patterns.rename(
        columns={
            "day_of_week": "day_of_week_number",
            "group_name": "day_of_week_name",
        }
    )

    metrics.to_csv(OUTPUT_FOLDER / "validation_peak_event_metrics.csv", index=False)
    hourly_patterns.to_csv(
        OUTPUT_FOLDER / "validation_peak_patterns_by_hour.csv",
        index=False,
    )
    weekday_patterns.to_csv(
        OUTPUT_FOLDER / "validation_peak_patterns_by_weekday.csv",
        index=False,
    )
    save_peak_figures(predictions, threshold, hourly_patterns, weekday_patterns)

    print("Validation evaluated only after loading the frozen training threshold.")
    print(f"Frozen training 95th-percentile threshold: {threshold:.6f} kW")
    print(f"Aligned validation rows: {len(predictions):,}")
    print("\nPeak event metrics:")
    print(metrics.to_string(index=False, float_format=lambda value: f"{value:.6f}"))
    print(f"\nTask 4 outputs written to: {OUTPUT_FOLDER}")


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Freeze a training-only peak threshold and evaluate validation peaks."
    )
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser(
        "freeze-threshold",
        help="Compute and freeze the threshold using training target values only.",
    )
    commands.add_parser(
        "evaluate-validation",
        help="Evaluate Task 2 validation predictions against the frozen threshold.",
    )
    args = parser.parse_args(argv)

    if args.command == "freeze-threshold":
        freeze_training_threshold()
    elif args.command == "evaluate-validation":
        evaluate_validation()


if __name__ == "__main__":
    main()
