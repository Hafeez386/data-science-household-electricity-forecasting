

from pathlib import Path

import pandas as pd


# The TXT and output files are in the same folder as this script.
PROJECT_FOLDER = Path(__file__).resolve().parent
DATA_FILE = PROJECT_FOLDER / "household_power_consumption.txt"


def load_and_clean_data():
    """
    Load the TXT file and make Date/Time and numeric values easy to use.
    """
    print("1. Loading and cleaning data...")

    
    data = pd.read_csv(
        DATA_FILE,
        sep=";",
        na_values=["?"],
        low_memory=False,
    )

    original_rows = len(data)

    # Combine Date and Time into one datetime column.
    data["datetime"] = pd.to_datetime(
        data["Date"] + " " + data["Time"],
        format="%d/%m/%Y %H:%M:%S",
        errors="coerce",
    )

    # Remove rows with an invalid datetime.
    data = data.dropna(subset=["datetime"])
    data = data.sort_values("datetime")

    # Convert measurement columns to numbers.
    measurement_columns = [
        "Global_active_power",
        "Global_reactive_power",
        "Voltage",
        "Global_intensity",
        "Sub_metering_1",
        "Sub_metering_2",
        "Sub_metering_3",
    ]

    for column in measurement_columns:
        data[column] = pd.to_numeric(data[column], errors="coerce")

    # Missing values are filled forward only.
    # Forward fill uses only earlier measurements, so it does not use future data.
    # We limit it to 60 minutes to avoid filling a very long outage.
    missing_before = int(data[measurement_columns].isna().sum().sum())
    data[measurement_columns] = data[measurement_columns].ffill(limit=60)
    missing_after = int(data[measurement_columns].isna().sum().sum())

    print(f"   Original rows: {original_rows:,}")
    print(f"   Missing measurement values before forward fill: {missing_before:,}")
    print(f"   Missing measurement values after forward fill: {missing_after:,}")

    # Check for duplicate records and remove exact duplicates.
    duplicate_count = int(data.duplicated().sum())
    data = data.drop_duplicates()

    print(f"   Duplicate rows found and removed: {duplicate_count:,}")
    print(f"   Rows after cleaning: {len(data):,}")

    return data


def aggregate_to_hourly(data):
    """
    Change one-minute measurements into hourly averages.
    """
    print("\n2. Aggregating to hourly data...")

    measurement_columns = [
        "Global_active_power",
        "Global_reactive_power",
        "Voltage",
        "Global_intensity",
        "Sub_metering_1",
        "Sub_metering_2",
        "Sub_metering_3",
    ]

    data = data.set_index("datetime")

    # Mean is used because the hour should represent the average of its minutes.
    hourly = data[measurement_columns].resample("h").mean()

    # Show a complete hourly timeline. Any leading hours remain missing.
    full_hour_index = pd.date_range(
        start=hourly.index.min(),
        end=hourly.index.max(),
        freq="h",
    )
    hourly = hourly.reindex(full_hour_index)
    hourly.index.name = "datetime"

    # Fill missing hourly values only from earlier hours.
    # This is safe for forecasting because it never uses a future hour.
    hourly_before = int(hourly.isna().sum().sum())
    hourly = hourly.ffill(limit=24)

    # Remove leading hours that do not have an earlier measurement.
    hourly = hourly.dropna()
    hourly_after = int(hourly.isna().sum().sum())

    print(f"   Hourly rows created: {len(hourly):,}")
    print(f"   Missing hourly values before fill: {hourly_before:,}")
    print(f"   Missing hourly values after fill: {hourly_after:,}")

    return hourly


def create_features(hourly):
    """
    Add time features and past-only lag features.
    """
    print("\n3. Creating time and lag features...")

    prepared = hourly.copy()

    # Time-based features.
    prepared["hour"] = prepared.index.hour
    prepared["day_of_week"] = prepared.index.dayofweek  # Monday = 0
    prepared["weekend"] = (prepared.index.dayofweek >= 5).astype(int)

    # Lag features use past power only.
    # shift(1) means the previous hour.
    prepared["Global_active_power_lag_1h"] = (
        prepared["Global_active_power"].shift(1)
    )
    prepared["Global_active_power_lag_24h"] = (
        prepared["Global_active_power"].shift(24)
    )
    prepared["Global_active_power_lag_168h"] = (
        prepared["Global_active_power"].shift(168)
    )

    # The first 168 hours cannot have a complete 1-week lag.
    prepared = prepared.dropna()

    print(f"   Rows after adding lag features: {len(prepared):,}")
    print("   Lag features: 1 hour, 24 hours, 168 hours")

    return prepared


def chronological_split(prepared):
    """
    Split data in time order: 70% train, 15% validation, 15% test.
    """
    print("\n4. Creating chronological splits...")

    row_count = len(prepared)
    train_end = int(row_count * 0.70)
    validation_end = int(row_count * 0.85)

    train = prepared.iloc[:train_end].copy()
    validation = prepared.iloc[train_end:validation_end].copy()
    test = prepared.iloc[validation_end:].copy()

    # Store the split name for a clear saved full dataset.
    prepared_with_split = prepared.copy()
    prepared_with_split["split"] = "test"
    prepared_with_split.iloc[:train_end, prepared_with_split.columns.get_loc("split")] = "train"
    prepared_with_split.iloc[
        train_end:validation_end,
        prepared_with_split.columns.get_loc("split"),
    ] = "validation"

    print(f"   Training rows: {len(train):,}")
    print(f"   Validation rows: {len(validation):,}")
    print(f"   Test rows: {len(test):,}")

    return prepared_with_split, train, validation, test


def save_results(prepared_with_split, train, validation, test):
    """
    Save the prepared dataset and each chronological split.
    """
    print("\n5. Saving prepared data...")

    prepared_file = PROJECT_FOLDER / "prepared_hourly_data.csv"
    train_file = PROJECT_FOLDER / "train_data.csv"
    validation_file = PROJECT_FOLDER / "validation_data.csv"
    test_file = PROJECT_FOLDER / "test_data.csv"

    prepared_with_split.to_csv(prepared_file)
    train.to_csv(train_file)
    validation.to_csv(validation_file)
    test.to_csv(test_file)

    print(f"   Prepared data: {prepared_file.name}")
    print(f"   Training data: {train_file.name}")
    print(f"   Validation data: {validation_file.name}")
    print(f"   Test data: {test_file.name}")


def main():
    print("Household Electricity Data Preparation")
    print("=" * 40)

    data = load_and_clean_data()
    hourly = aggregate_to_hourly(data)
    prepared = create_features(hourly)
    prepared_with_split, train, validation, test = chronological_split(prepared)
    save_results(prepared_with_split, train, validation, test)

    print("\nSummary")
    print("-" * 40)
    print(f"Prepared rows: {len(prepared):,}")
    print(f"Prepared columns: {len(prepared.columns):}")
    print(f"First prepared date: {prepared.index.min()}")
    print(f"Last prepared date: {prepared.index.max()}")
    print("Target: Global_active_power")
    print("Model training: not performed")


if __name__ == "__main__":
    main()
