import json
import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


REPOSITORY_ROOT = Path(__file__).resolve().parents[3]
PROJECT_FOLDER = REPOSITORY_ROOT / "Assignment 4"
OUTPUT_FOLDER = Path(__file__).resolve().parent
TRAIN_FILE = PROJECT_FOLDER / "train_data.csv"
VALIDATION_FILE = PROJECT_FOLDER / "validation_data.csv"
SELECTED_MODEL_METADATA = PROJECT_FOLDER / "results" / "selected_model.json"

DATETIME_COLUMN = "datetime"
TARGET = "Global_active_power"
FEATURES = [
    "hour",
    "day_of_week",
    "weekend",
    "Global_active_power_lag_1h",
    "Global_active_power_lag_24h",
    "Global_active_power_lag_168h",
]
LAG_HOURS = (1, 24, 168)
FOLD_COUNT = 5
T_CRITICAL_95_DF4 = 2.7764451051977987
MODEL_NAMES = {
    "persistence": "Persistence baseline",
    "linear_regression": "Linear Regression",
    "selected_random_forest": "Selected Random Forest",
}
METRICS = ("MAE", "RMSE", "R2")


def load_split(file_path, split_name):
    data = pd.read_csv(file_path, parse_dates=[DATETIME_COLUMN])
    required_columns = [DATETIME_COLUMN, TARGET, *FEATURES]
    missing_columns = [column for column in required_columns if column not in data]
    if missing_columns:
        raise ValueError(f"{split_name} data is missing columns: {missing_columns}")
    if data[required_columns].isna().any().any():
        raise ValueError(f"{split_name} data has missing required values.")
    if data[DATETIME_COLUMN].duplicated().any():
        raise ValueError(f"{split_name} data contains duplicate timestamps.")
    if not data[DATETIME_COLUMN].is_monotonic_increasing:
        raise ValueError(f"{split_name} data is not chronological.")
    return data


def get_exact_lag_mask(history, rows):
    target_by_time = history.set_index(DATETIME_COLUMN)[TARGET]
    row_times = rows[DATETIME_COLUMN]
    aligned = np.ones(len(rows), dtype=bool)

    for hours in LAG_HOURS:
        source_times = row_times - pd.Timedelta(hours=hours)
        if not (source_times < row_times).all():
            raise ValueError("A lag source is not strictly earlier than its target.")

        expected = target_by_time.reindex(source_times).to_numpy()
        saved = rows[f"{TARGET}_lag_{hours}h"].to_numpy()
        source_exists = np.isfinite(expected)
        matches = np.zeros(len(rows), dtype=bool)
        matches[source_exists] = np.isclose(
            saved[source_exists],
            expected[source_exists],
            rtol=1e-9,
            atol=1e-9,
        )
        aligned &= matches

    return aligned


def calculate_metrics(actual, predicted):
    return {
        "MAE": float(mean_absolute_error(actual, predicted)),
        "RMSE": float(np.sqrt(mean_squared_error(actual, predicted))),
        "R2": float(r2_score(actual, predicted)),
    }


def load_selected_forest_parameters():
    with SELECTED_MODEL_METADATA.open(encoding="utf-8") as metadata_file:
        metadata = json.load(metadata_file)

    if metadata.get("model_type") != "Random Forest Regressor":
        raise ValueError("Saved selected model is not a Random Forest Regressor.")
    parameters = metadata.get("random_forest_parameters")
    if not isinstance(parameters, dict):
        raise ValueError("Selected Random Forest parameters are missing.")
    required_parameters = {
        "n_estimators",
        "max_depth",
        "min_samples_leaf",
        "max_features",
        "random_state",
        "n_jobs",
    }
    if not required_parameters.issubset(parameters):
        raise ValueError("Selected Random Forest metadata is incomplete.")

    return metadata, parameters


def validate_split_boundaries(train, validation):
    if train[DATETIME_COLUMN].max() >= validation[DATETIME_COLUMN].min():
        raise ValueError("Training data must end before validation data begins.")

    combined = pd.concat([train, validation], ignore_index=True)
    if combined[DATETIME_COLUMN].duplicated().any():
        raise ValueError("Training and validation timestamps overlap.")


def run_walk_forward(train, validation, forest_parameters):
    train_mask = get_exact_lag_mask(train, train)
    safe_train = train.loc[train_mask].copy()
    if safe_train.empty:
        raise ValueError("No training rows remain after exact lag checks.")

    fold_positions = np.array_split(np.arange(len(validation)), FOLD_COUNT)
    prediction_frames = []
    fold_metric_rows = []

    for fold_number, positions in enumerate(fold_positions, start=1):
        if positions.size == 0:
            raise ValueError("A validation fold has no rows.")

        start = int(positions[0])
        stop = int(positions[-1]) + 1
        fold_rows = validation.iloc[start:stop].copy()
        earlier_validation = validation.iloc[:start].copy()

        prior_history = pd.concat(
            [train, earlier_validation],
            ignore_index=True,
        ).sort_values(DATETIME_COLUMN)
        prior_mask = get_exact_lag_mask(prior_history, earlier_validation)
        safe_prior_validation = earlier_validation.loc[prior_mask].copy()
        fold_training = pd.concat(
            [safe_train, safe_prior_validation],
            ignore_index=True,
        ).sort_values(DATETIME_COLUMN)

        if fold_training.empty:
            raise ValueError(f"Fold {fold_number} has no eligible training rows.")
        if fold_training[DATETIME_COLUMN].max() >= fold_rows[DATETIME_COLUMN].min():
            raise ValueError(f"Fold {fold_number} training includes future rows.")

        history_through_fold = pd.concat(
            [train, validation.iloc[:stop]],
            ignore_index=True,
        ).sort_values(DATETIME_COLUMN)
        evaluation_mask = get_exact_lag_mask(history_through_fold, fold_rows)
        evaluation_rows = fold_rows.loc[evaluation_mask].copy()
        if evaluation_rows.empty:
            raise ValueError(f"Fold {fold_number} has no rows with verified lags.")

        actual = evaluation_rows[TARGET].to_numpy()
        predictions = {
            "persistence": evaluation_rows[
                f"{TARGET}_lag_1h"
            ].to_numpy(),
        }

        linear_model = LinearRegression()
        linear_model.fit(fold_training[FEATURES], fold_training[TARGET])
        predictions["linear_regression"] = linear_model.predict(
            evaluation_rows[FEATURES]
        )

        forest = RandomForestRegressor(**forest_parameters)
        forest.fit(fold_training[FEATURES], fold_training[TARGET])
        predictions["selected_random_forest"] = forest.predict(
            evaluation_rows[FEATURES]
        )

        prediction_frame = evaluation_rows[[DATETIME_COLUMN, TARGET]].copy()
        prediction_frame.insert(0, "fold", fold_number)
        prediction_frame["training_rows"] = len(fold_training)
        for model_name, values in predictions.items():
            prediction_frame[f"{model_name}_prediction"] = values
            metrics = calculate_metrics(actual, values)
            fold_metric_rows.append(
                {
                    "fold": fold_number,
                    "training_start": fold_training[DATETIME_COLUMN].min(),
                    "training_end": fold_training[DATETIME_COLUMN].max(),
                    "fold_start": evaluation_rows[DATETIME_COLUMN].min(),
                    "fold_end": evaluation_rows[DATETIME_COLUMN].max(),
                    "training_rows": len(fold_training),
                    "evaluation_rows": len(evaluation_rows),
                    "model": model_name,
                    **metrics,
                }
            )
        prediction_frames.append(prediction_frame)

    predictions = pd.concat(prediction_frames, ignore_index=True).sort_values(
        DATETIME_COLUMN
    )
    fold_metrics = pd.DataFrame(fold_metric_rows)
    return predictions, fold_metrics


def summarize_pooled_metrics(predictions):
    actual = predictions[TARGET].to_numpy()
    rows = []
    for model_name in MODEL_NAMES:
        predicted = predictions[f"{model_name}_prediction"].to_numpy()
        rows.append(
            {
                "model": model_name,
                "evaluation_rows": len(predictions),
                "first_evaluation_time": predictions[DATETIME_COLUMN].min(),
                "last_evaluation_time": predictions[DATETIME_COLUMN].max(),
                **calculate_metrics(actual, predicted),
            }
        )
    return pd.DataFrame(rows)


def summarize_fold_uncertainty(fold_metrics):
    rows = []
    for (model_name, metric), group in fold_metrics.melt(
        id_vars=["fold", "model"],
        value_vars=list(METRICS),
        var_name="metric",
        value_name="value",
    ).groupby(["model", "metric"], sort=False):
        values = group["value"].to_numpy(dtype=float)
        fold_count = len(values)
        mean = float(np.mean(values))
        standard_deviation = float(np.std(values, ddof=1))
        margin = T_CRITICAL_95_DF4 * standard_deviation / math.sqrt(fold_count)
        rows.append(
            {
                "model": model_name,
                "metric": metric,
                "fold_count": fold_count,
                "fold_mean": mean,
                "fold_standard_deviation": standard_deviation,
                "ci95_lower": mean - margin,
                "ci95_upper": mean + margin,
                "interval_type": "two-sided t interval across 5 chronological folds",
            }
        )
    return pd.DataFrame(rows)


def summarize_paired_differences(fold_metrics):
    rows = []
    forest = fold_metrics[
        fold_metrics["model"] == "selected_random_forest"
    ].set_index("fold")

    for comparator in ("persistence", "linear_regression"):
        comparison = fold_metrics[
            fold_metrics["model"] == comparator
        ].set_index("fold")
        for metric in METRICS:
            differences = (
                forest[metric] - comparison[metric]
            ).to_numpy(dtype=float)
            mean = float(np.mean(differences))
            standard_deviation = float(np.std(differences, ddof=1))
            margin = T_CRITICAL_95_DF4 * standard_deviation / math.sqrt(len(differences))
            lower = mean - margin
            upper = mean + margin
            favored = (
                upper < 0
                if metric in ("MAE", "RMSE")
                else lower > 0
            )
            rows.append(
                {
                    "metric": metric,
                    "difference": "selected_random_forest_minus_" + comparator,
                    "fold_count": len(differences),
                    "mean_paired_difference": mean,
                    "fold_standard_deviation": standard_deviation,
                    "ci95_lower": lower,
                    "ci95_upper": upper,
                    "interval_excludes_zero_in_forest_favor": favored,
                    "interpretation": (
                        "interval favors selected Random Forest"
                        if favored
                        else "difference is not clearly separated from fold variation"
                    ),
                }
            )
    return pd.DataFrame(rows)


def save_fold_plot(fold_metrics):
    pivot = fold_metrics.pivot(index="fold", columns="model", values="MAE")
    pivot = pivot.rename(columns=MODEL_NAMES)
    axis = pivot.plot(kind="bar", figsize=(10, 6), rot=0)
    axis.set_title("Validation MAE by chronological walk-forward fold")
    axis.set_xlabel("Chronological validation fold")
    axis.set_ylabel("MAE (kW)")
    axis.legend(title="Model")
    axis.figure.tight_layout()
    axis.figure.savefig(OUTPUT_FOLDER / "walk_forward_fold_mae.png", dpi=150)
    plt.close(axis.figure)


def main():
    OUTPUT_FOLDER.mkdir(parents=True, exist_ok=True)
    train = load_split(TRAIN_FILE, "Training")
    validation = load_split(VALIDATION_FILE, "Validation")
    validate_split_boundaries(train, validation)
    metadata, forest_parameters = load_selected_forest_parameters()

    predictions, fold_metrics = run_walk_forward(
        train,
        validation,
        forest_parameters,
    )
    pooled_metrics = summarize_pooled_metrics(predictions)
    fold_uncertainty = summarize_fold_uncertainty(fold_metrics)
    paired_differences = summarize_paired_differences(fold_metrics)

    predictions.to_csv(OUTPUT_FOLDER / "walk_forward_predictions.csv", index=False)
    fold_metrics.to_csv(OUTPUT_FOLDER / "walk_forward_fold_metrics.csv", index=False)
    pooled_metrics.to_csv(OUTPUT_FOLDER / "walk_forward_pooled_metrics.csv", index=False)
    fold_uncertainty.to_csv(
        OUTPUT_FOLDER / "fold_metric_uncertainty.csv",
        index=False,
    )
    paired_differences.to_csv(
        OUTPUT_FOLDER / "paired_fold_differences.csv",
        index=False,
    )
    save_fold_plot(fold_metrics)

    print("Training and validation only; test_data.csv is not read.")
    print(f"Selected Random Forest: {metadata['selected_candidate']}")
    print(f"Random Forest parameters: {forest_parameters}")
    print(f"Validation prediction rows: {len(predictions):,}")
    print("\nPooled out-of-fold metrics:")
    print(pooled_metrics.to_string(index=False, float_format=lambda x: f"{x:.6f}"))
    print("\nPaired fold differences (Random Forest minus comparator):")
    print(
        paired_differences.to_string(
            index=False,
            float_format=lambda x: f"{x:.6f}",
        )
    )
    print(f"\nTask 2 outputs written to: {OUTPUT_FOLDER}")


if __name__ == "__main__":
    main()
