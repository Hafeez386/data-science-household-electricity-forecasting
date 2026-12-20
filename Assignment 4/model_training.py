"""
Train and evaluate candidate models for rolling one-hour-ahead forecasts.

The test CSV is loaded only after training, validation-based model selection,
and refitting the selected approach on safe training and validation rows.
"""

import json
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)


PROJECT_FOLDER = Path(__file__).resolve().parent
RESULTS_FOLDER = PROJECT_FOLDER / "results"

TRAIN_FILE = PROJECT_FOLDER / "train_data.csv"
VALIDATION_FILE = PROJECT_FOLDER / "validation_data.csv"
TEST_FILE = PROJECT_FOLDER / "test_data.csv"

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

# The initial configuration requested for this assignment.
INITIAL_RF_PARAMS = {
    "n_estimators": 100,
    "max_depth": 10,
    "min_samples_leaf": 2,
    "max_features": 1.0,
    "random_state": 42,
    "n_jobs": -1,
}

# Change one setting at a time for a small validation-only experiment.
RF_EXPERIMENTS = [
    ("rf_initial", INITIAL_RF_PARAMS.copy()),
    ("rf_depth_6", {**INITIAL_RF_PARAMS, "max_depth": 6}),
    ("rf_leaf_5", {**INITIAL_RF_PARAMS, "min_samples_leaf": 5}),
    ("rf_features_0_7", {**INITIAL_RF_PARAMS, "max_features": 0.7}),
]


def load_split(file_path, split_name):
    """Load a training or validation CSV and check its required columns."""
    data = pd.read_csv(file_path, parse_dates=[DATETIME_COLUMN])

    required_columns = [DATETIME_COLUMN, TARGET] + FEATURES
    missing_columns = [column for column in required_columns if column not in data]
    if missing_columns:
        raise ValueError(
            f"{split_name} data is missing required columns: {missing_columns}"
        )

    if data[required_columns].isna().any().any():
        raise ValueError(f"{split_name} data has missing required values.")

    if data[DATETIME_COLUMN].duplicated().any():
        raise ValueError(f"{split_name} data contains duplicate timestamps.")

    if not data[DATETIME_COLUMN].is_monotonic_increasing:
        raise ValueError(f"{split_name} data is not in chronological order.")

    return data


def get_lag_alignment_mask(history, rows):
    """
    Keep rows whose saved lag values match actual past target timestamps.

    Some prepared hourly rows were removed after long missing periods. Because
    the preparation script then shifts rows, a saved 168-row lag may not always
    be exactly 168 clock hours earlier. This check prevents using a mislabeled
    lag as an exact hourly feature.
    """
    target_by_time = history.set_index(DATETIME_COLUMN)[TARGET]
    aligned = np.ones(len(rows), dtype=bool)

    for hours in (1, 24, 168):
        source_times = rows[DATETIME_COLUMN] - pd.Timedelta(hours=hours)
        expected_past_values = target_by_time.reindex(source_times).to_numpy()
        saved_lag_values = rows[f"{TARGET}_lag_{hours}h"].to_numpy()

        source_exists = np.isfinite(expected_past_values)
        lag_matches = np.zeros(len(rows), dtype=bool)
        lag_matches[source_exists] = np.isclose(
            saved_lag_values[source_exists],
            expected_past_values[source_exists],
            rtol=1e-9,
            atol=1e-9,
        )
        aligned &= lag_matches

    return aligned


def get_safe_splits(train, validation):
    """
    Keep only train/validation rows with verified past hourly lag inputs.

    The history lookup only checks timestamps before each forecast timestamp.
    Test data is not read or involved in this step.
    """
    history = pd.concat([train, validation], ignore_index=True)
    if history[DATETIME_COLUMN].duplicated().any():
        raise ValueError("Training and validation timestamps overlap.")

    train_mask = get_lag_alignment_mask(history, train)
    validation_mask = get_lag_alignment_mask(history, validation)
    safe_train = train.loc[train_mask].copy()
    safe_validation = validation.loc[validation_mask].copy()

    if safe_train.empty or safe_validation.empty:
        raise ValueError("No rows remain after checking hourly lag alignment.")

    return safe_train, safe_validation


def make_features(data):
    """Select exactly the six approved input features."""
    return data[FEATURES]


def calculate_metrics(actual, predicted):
    """Calculate regression metrics without rounding their saved values."""
    return {
        "MAE": float(mean_absolute_error(actual, predicted)),
        "RMSE": float(np.sqrt(mean_squared_error(actual, predicted))),
        "R2": float(r2_score(actual, predicted)),
    }


def calculate_error_summary(actual, predicted):
    """Summarize residual direction and size."""
    residuals = np.asarray(actual) - np.asarray(predicted)
    return {
        "mean_residual_actual_minus_predicted": float(np.mean(residuals)),
        "median_absolute_error": float(np.median(np.abs(residuals))),
        "maximum_absolute_error": float(np.max(np.abs(residuals))),
        "underprediction_count": int(np.sum(residuals > 0)),
        "overprediction_count": int(np.sum(residuals < 0)),
    }


def save_predictions(data, prediction_map, file_name):
    """Save actual values and predictions for one split."""
    output = data[[DATETIME_COLUMN, TARGET]].copy()

    for model_name, predicted in prediction_map.items():
        output[f"{model_name}_prediction"] = predicted

    output.to_csv(RESULTS_FOLDER / file_name, index=False)
    return output


def make_residual_rows(data, prediction_map, split_name):
    """Build a long-form table of errors for each model and timestamp."""
    pieces = []
    actual = data[TARGET].to_numpy()

    for model_name, predicted in prediction_map.items():
        predicted = np.asarray(predicted)
        residual = actual - predicted
        pieces.append(
            pd.DataFrame(
                {
                    DATETIME_COLUMN: data[DATETIME_COLUMN].to_numpy(),
                    "split": split_name,
                    "model": model_name,
                    "actual": actual,
                    "predicted": predicted,
                    "residual_actual_minus_predicted": residual,
                    "absolute_error": np.abs(residual),
                }
            )
        )

    return pd.concat(pieces, ignore_index=True)


def add_metrics_row(rows, model_name, split_name, actual, predicted):
    """Append metrics and a short residual summary to a results list."""
    metrics = calculate_metrics(actual, predicted)
    errors = calculate_error_summary(actual, predicted)
    rows.append(
        {
            "model": model_name,
            "split": split_name,
            "rows": len(actual),
            **metrics,
            **errors,
        }
    )
    return metrics


def save_validation_plots(data, prediction_map, selected_name):
    """Create validation actual-versus-predicted and residual plots."""
    actual = data[TARGET].to_numpy()
    plot_names = list(dict.fromkeys(["persistence", "linear_regression", selected_name]))

    plt.figure(figsize=(14, 6))
    plt.plot(data[DATETIME_COLUMN], actual, label="Actual", linewidth=1.2)
    for model_name in plot_names:
        plt.plot(
            data[DATETIME_COLUMN],
            prediction_map[model_name],
            label=model_name.replace("_", " ").title(),
            alpha=0.85,
            linewidth=1.0,
        )
    plt.title("Validation: Actual and Predicted Hourly Consumption")
    plt.xlabel("Date and time")
    plt.ylabel(TARGET)
    plt.legend()
    plt.tight_layout()
    plt.savefig(RESULTS_FOLDER / "actual_vs_predicted_validation.png", dpi=150)
    plt.close()

    plt.figure(figsize=(10, 6))
    for model_name in plot_names:
        residuals = actual - np.asarray(prediction_map[model_name])
        plt.hist(residuals, bins=50, alpha=0.45, label=model_name.replace("_", " ").title())
    plt.axvline(0, color="black", linewidth=1)
    plt.title("Validation Residuals (Actual - Predicted)")
    plt.xlabel("Residual")
    plt.ylabel("Number of hourly rows")
    plt.legend()
    plt.tight_layout()
    plt.savefig(RESULTS_FOLDER / "residuals_validation.png", dpi=150)
    plt.close()


def save_test_plots(data, predicted):
    """Create final-test actual-versus-predicted and residual plots."""
    actual = data[TARGET].to_numpy()
    residuals = actual - np.asarray(predicted)

    plt.figure(figsize=(14, 6))
    plt.plot(data[DATETIME_COLUMN], actual, label="Actual", linewidth=1.2)
    plt.plot(data[DATETIME_COLUMN], predicted, label="Predicted", linewidth=1.0)
    plt.title("Final Test: Actual and Predicted Hourly Consumption")
    plt.xlabel("Date and time")
    plt.ylabel(TARGET)
    plt.legend()
    plt.tight_layout()
    plt.savefig(RESULTS_FOLDER / "actual_vs_predicted_test.png", dpi=150)
    plt.close()

    plt.figure(figsize=(10, 6))
    plt.hist(residuals, bins=50, color="steelblue", alpha=0.8)
    plt.axvline(0, color="black", linewidth=1)
    plt.title("Final Test Residuals (Actual - Predicted)")
    plt.xlabel("Residual")
    plt.ylabel("Number of hourly rows")
    plt.tight_layout()
    plt.savefig(RESULTS_FOLDER / "residuals_test.png", dpi=150)
    plt.close()


def load_test_data_after_selection():
    """
    Load test data only after model choice and refitting are complete.

    This function is called once, at the end of the experiment.
    """
    return load_split(TEST_FILE, "Test")


def main():
    RESULTS_FOLDER.mkdir(parents=True, exist_ok=True)

    print("Rolling One-Hour-Ahead Model Training and Evaluation")
    print("=" * 58)
    print("The test CSV will not be loaded until validation selection is complete.")

    # Load only training and validation at the start of the experiment.
    train = load_split(TRAIN_FILE, "Training")
    validation = load_split(VALIDATION_FILE, "Validation")
    print(f"Training rows in file: {len(train):,}")
    print(f"Validation rows in file: {len(validation):,}")
    print(f"Features: {', '.join(FEATURES)}")
    print(f"Target: {TARGET}")

    # A previous actual hour must exist for all lag features to be usable.
    safe_train, safe_validation = get_safe_splits(train, validation)
    print(
        f"Training rows retained after exact past-lag checks: "
        f"{len(safe_train):,} / {len(train):,}"
    )
    print(
        f"Validation rows retained after exact past-lag checks: "
        f"{len(safe_validation):,} / {len(validation):,}"
    )
    print("Evaluation protocol: rolling one-hour-ahead.")
    print("At each hour, lag inputs refer only to verified earlier observations.")

    y_train = safe_train[TARGET].to_numpy()
    y_validation = safe_validation[TARGET].to_numpy()
    x_train = make_features(safe_train)
    x_validation = make_features(safe_validation)

    training_predictions = {
        "persistence": safe_train["Global_active_power_lag_1h"].to_numpy()
    }
    validation_predictions = {
        "persistence": safe_validation["Global_active_power_lag_1h"].to_numpy()
    }

    candidates = []
    train_metric_rows = []
    validation_metric_rows = []

    # Persistence is a baseline and does not need fitting.
    baseline_train_metrics = add_metrics_row(
        train_metric_rows,
        "persistence",
        "training",
        y_train,
        training_predictions["persistence"],
    )
    baseline_validation_metrics = add_metrics_row(
        validation_metric_rows,
        "persistence",
        "validation",
        y_validation,
        validation_predictions["persistence"],
    )
    candidates.append(
        {
            "candidate": "persistence",
            "model_type": "Persistence Baseline",
            "configuration": "lag_1h",
            "estimator": None,
            "params": None,
            "training_metrics": baseline_train_metrics,
            "validation_metrics": baseline_validation_metrics,
        }
    )

    # Fit Linear Regression using training rows only.
    linear_model = LinearRegression()
    linear_model.fit(x_train, y_train)
    training_predictions["linear_regression"] = linear_model.predict(x_train)
    validation_predictions["linear_regression"] = linear_model.predict(x_validation)
    linear_train_metrics = add_metrics_row(
        train_metric_rows,
        "linear_regression",
        "training",
        y_train,
        training_predictions["linear_regression"],
    )
    linear_validation_metrics = add_metrics_row(
        validation_metric_rows,
        "linear_regression",
        "validation",
        y_validation,
        validation_predictions["linear_regression"],
    )
    candidates.append(
        {
            "candidate": "linear_regression",
            "model_type": "Linear Regression",
            "configuration": "ordinary_least_squares",
            "estimator": linear_model,
            "params": None,
            "training_metrics": linear_train_metrics,
            "validation_metrics": linear_validation_metrics,
        }
    )

    # Train every Random Forest configuration on training data.
    for configuration_name, parameters in RF_EXPERIMENTS:
        print(f"Training {configuration_name}...")
        forest = RandomForestRegressor(**parameters)
        forest.fit(x_train, y_train)

        training_predictions[configuration_name] = forest.predict(x_train)
        validation_predictions[configuration_name] = forest.predict(x_validation)

        train_metrics = add_metrics_row(
            train_metric_rows,
            configuration_name,
            "training",
            y_train,
            training_predictions[configuration_name],
        )
        validation_metrics = add_metrics_row(
            validation_metric_rows,
            configuration_name,
            "validation",
            y_validation,
            validation_predictions[configuration_name],
        )
        candidates.append(
            {
                "candidate": configuration_name,
                "model_type": "Random Forest Regressor",
                "configuration": configuration_name,
                "estimator": forest,
                "params": parameters.copy(),
                "training_metrics": train_metrics,
                "validation_metrics": validation_metrics,
            }
        )

    # Save training and validation predictions and error details.
    save_predictions(safe_train, training_predictions, "training_predictions.csv")
    save_predictions(
        safe_validation,
        validation_predictions,
        "validation_predictions.csv",
    )

    residual_rows = pd.concat(
        [
            make_residual_rows(safe_train, training_predictions, "training"),
            make_residual_rows(safe_validation, validation_predictions, "validation"),
        ],
        ignore_index=True,
    )
    residual_rows.to_csv(RESULTS_FOLDER / "training_validation_residuals.csv", index=False)

    pd.DataFrame(train_metric_rows + validation_metric_rows).to_csv(
        RESULTS_FOLDER / "training_validation_error_summary.csv",
        index=False,
    )

    # Validation MAE is the predeclared primary selection measure.
    comparison_rows = []
    for candidate in candidates:
        row = {
            "candidate": candidate["candidate"],
            "model_type": candidate["model_type"],
            "configuration": candidate["configuration"],
            "training_MAE": candidate["training_metrics"]["MAE"],
            "training_RMSE": candidate["training_metrics"]["RMSE"],
            "training_R2": candidate["training_metrics"]["R2"],
            "validation_MAE": candidate["validation_metrics"]["MAE"],
            "validation_RMSE": candidate["validation_metrics"]["RMSE"],
            "validation_R2": candidate["validation_metrics"]["R2"],
        }
        if candidate["params"] is not None:
            row.update(candidate["params"])
        comparison_rows.append(row)

    comparison = pd.DataFrame(comparison_rows).sort_values(
        ["validation_MAE", "candidate"],
        ascending=[True, True],
    )
    comparison.to_csv(RESULTS_FOLDER / "validation_model_comparison.csv", index=False)

    forest_rows = comparison[
        comparison["model_type"] == "Random Forest Regressor"
    ].copy()
    forest_rows.to_csv(
        RESULTS_FOLDER / "random_forest_tuning_validation.csv",
        index=False,
    )

    selected_name = str(comparison.iloc[0]["candidate"])
    selected_candidate = next(
        candidate for candidate in candidates
        if candidate["candidate"] == selected_name
    )
    print("\nValidation model comparison (sorted by validation MAE):")
    print(
        comparison[
            [
                "candidate",
                "training_MAE",
                "validation_MAE",
                "validation_RMSE",
                "validation_R2",
            ]
        ].to_string(index=False, float_format=lambda value: f"{value:.6f}")
    )
    print(f"\nSelected using validation MAE only: {selected_name}")

    save_validation_plots(
        safe_validation,
        validation_predictions,
        selected_name,
    )

    # Lock the selection, then refit a trainable model on train + validation.
    selected_params = selected_candidate["params"]
    final_estimator = None
    if selected_name == "linear_regression":
        final_estimator = LinearRegression()
    elif selected_candidate["model_type"] == "Random Forest Regressor":
        final_estimator = RandomForestRegressor(**selected_params)

    safe_train_validation = pd.concat(
        [safe_train, safe_validation],
        ignore_index=True,
    ).sort_values(DATETIME_COLUMN)
    if final_estimator is not None:
        final_estimator.fit(
            make_features(safe_train_validation),
            safe_train_validation[TARGET].to_numpy(),
        )

    model_artifact = {
        "selected_candidate": selected_name,
        "model_type": selected_candidate["model_type"],
        "estimator": final_estimator,
        "features": FEATURES,
        "target": TARGET,
        "random_forest_parameters": selected_params,
        "selection_metric": "validation_MAE",
        "forecast_protocol": "rolling_one_hour_ahead",
    }
    joblib.dump(model_artifact, RESULTS_FOLDER / "selected_model.joblib")

    selection_metadata = {
        "selected_candidate": selected_name,
        "model_type": selected_candidate["model_type"],
        "selection_metric": "validation_MAE",
        "validation_metrics": selected_candidate["validation_metrics"],
        "random_forest_parameters": selected_params,
        "training_rows_used_for_final_fit": len(safe_train_validation),
        "forecast_protocol": "rolling_one_hour_ahead",
    }
    with (RESULTS_FOLDER / "selected_model.json").open(
        "w",
        encoding="utf-8",
    ) as output_file:
        json.dump(selection_metadata, output_file, indent=2)

    # TEST PROTECTION: do not move this load above validation selection/refit.
    # This is the only point where the test file is opened.
    test = load_test_data_after_selection()
    test_history = pd.concat(
        [train, validation, test],
        ignore_index=True,
    ).sort_values(DATETIME_COLUMN)
    if test_history[DATETIME_COLUMN].duplicated().any():
        raise ValueError("Training, validation, and test timestamps overlap.")

    test_mask = get_lag_alignment_mask(test_history, test)
    safe_test = test.loc[test_mask].copy()
    if safe_test.empty:
        raise ValueError("No test rows remain after exact past-lag checks.")
    print(
        f"\nTest rows retained for final evaluation after exact past-lag checks: "
        f"{len(safe_test):,} / {len(test):,}"
    )

    y_test = safe_test[TARGET].to_numpy()
    if selected_name == "persistence":
        test_predictions = safe_test["Global_active_power_lag_1h"].to_numpy()
    else:
        test_predictions = final_estimator.predict(make_features(safe_test))

    test_metrics = calculate_metrics(y_test, test_predictions)
    test_error_summary = calculate_error_summary(y_test, test_predictions)
    final_metrics = {
        "selected_candidate": selected_name,
        "model_type": selected_candidate["model_type"],
        "split": "test_final_evaluation",
        "rows": len(safe_test),
        **test_metrics,
        **test_error_summary,
    }
    pd.DataFrame([final_metrics]).to_csv(
        RESULTS_FOLDER / "final_test_metrics.csv",
        index=False,
    )

    test_prediction_map = {selected_name: test_predictions}
    save_predictions(
        safe_test,
        test_prediction_map,
        "test_predictions.csv",
    )
    make_residual_rows(
        safe_test,
        test_prediction_map,
        "test_final_evaluation",
    ).to_csv(RESULTS_FOLDER / "test_residuals.csv", index=False)
    save_test_plots(safe_test, test_predictions)

    print("\nFinal test evaluation (selection was already fixed):")
    print(f"Selected model: {selected_name}")
    print(f"Test rows evaluated: {len(safe_test):,}")
    print(f"MAE:  {test_metrics['MAE']:.6f}")
    print(f"RMSE: {test_metrics['RMSE']:.6f}")
    print(f"R2:   {test_metrics['R2']:.6f}")
    print(f"Mean residual (actual - predicted): "
          f"{test_error_summary['mean_residual_actual_minus_predicted']:.6f}")

    print(f"\nSaved model and evaluation outputs to: {RESULTS_FOLDER}")
    print("The test results were not used to change the selected model or settings.")


if __name__ == "__main__":
    main()
