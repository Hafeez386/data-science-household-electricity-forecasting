from pathlib import Path

import matplotlib

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns


DATA_PATH = Path(__file__).with_name("household_power_consumption.txt")
OUTPUT_DIR = Path(__file__).with_name("eda_outputs")
POWER_COLUMN = "Global_active_power"
NUMERIC_COLUMNS = [
    "Global_active_power",
    "Global_reactive_power",
    "Voltage",
    "Global_intensity",
    "Sub_metering_1",
    "Sub_metering_2",
    "Sub_metering_3",
]


def main() -> None:
    if not DATA_PATH.is_file():
        raise FileNotFoundError(f"Dataset not found: {DATA_PATH}")

    data = pd.read_csv(
        DATA_PATH,
        sep=";",
        na_values=["?"],
        low_memory=False,
    )
    expected_columns = {"Date", "Time", *NUMERIC_COLUMNS}
    missing_columns = expected_columns.difference(data.columns)
    if missing_columns:
        raise ValueError(f"Dataset is missing expected columns: {sorted(missing_columns)}")

    for column in NUMERIC_COLUMNS:
        data[column] = pd.to_numeric(data[column], errors="coerce")

    data["Datetime"] = pd.to_datetime(
        data["Date"] + " " + data["Time"],
        format="%d/%m/%Y %H:%M:%S",
        errors="coerce",
    )
    invalid_timestamps = int(data["Datetime"].isna().sum())
    data = data.dropna(subset=["Datetime"]).set_index("Datetime").sort_index()

    OUTPUT_DIR.mkdir(exist_ok=True)

    print("DATASET OVERVIEW")
    print(f"File: {DATA_PATH.name}")
    print(f"Rows: {len(data):,}")
    print(f"Columns: {len(data.columns):,}")
    print(f"Date range: {data.index.min()} to {data.index.max()}")
    print(f"Invalid timestamps excluded: {invalid_timestamps:,}")
    print("\nDATA TYPES")
    print(data.dtypes.to_string())

    missing_counts = data[NUMERIC_COLUMNS].isna().sum()
    missing_percent = (missing_counts / len(data) * 100).round(2)
    missing_summary = pd.DataFrame(
        {"missing_values": missing_counts, "missing_percent": missing_percent}
    )
    print("\nMISSING VALUES")
    print(missing_summary.to_string())
    duplicate_count = int(data.duplicated().sum())
    print(f"\nDuplicate rows: {duplicate_count:,}")

    statistics = data[NUMERIC_COLUMNS].describe().T
    statistics["median"] = data[NUMERIC_COLUMNS].median()
    print("\nDESCRIPTIVE STATISTICS")
    print(statistics.round(3).to_string())

    valid_power = data[POWER_COLUMN].dropna()
    daily = data[POWER_COLUMN].resample("D").mean().dropna()
    hourly_mean = data[POWER_COLUMN].groupby(data.index.hour).mean().dropna()
    monthly_mean = data[POWER_COLUMN].resample("MS").mean().dropna()
    first_month = data.index.min().to_period("M").to_timestamp()
    last_month = data.index.max().to_period("M").to_timestamp()
    complete_monthly_mean = monthly_mean[
        (monthly_mean.index > first_month) & (monthly_mean.index < last_month)
    ]
    if complete_monthly_mean.empty:
        complete_monthly_mean = monthly_mean
    daily_energy_kwh = data[POWER_COLUMN].resample("D").sum(min_count=1).dropna() / 60

    if (
        valid_power.empty
        or daily.empty
        or hourly_mean.empty
        or monthly_mean.empty
        or complete_monthly_mean.empty
    ):
        raise ValueError("Not enough valid active-power readings to analyze consumption patterns.")

    print("\nELECTRICITY CONSUMPTION")
    print(f"Mean active power: {valid_power.mean():.3f} kW")
    print(f"Median active power: {valid_power.median():.3f} kW")
    print(f"Peak recorded active power: {valid_power.max():.3f} kW")
    print(f"Mean daily energy (observed readings): {daily_energy_kwh.mean():.2f} kWh")

    peak_hour = int(hourly_mean.idxmax())
    low_hour = int(hourly_mean.idxmin())
    peak_month = complete_monthly_mean.idxmax()
    low_month = complete_monthly_mean.idxmin()
    peak_day = daily.idxmax()

    print("\nEDA INSIGHTS")
    print(
        f"- Average active power is {valid_power.mean():.3f} kW "
        f"(median {valid_power.median():.3f} kW)."
    )
    print(
        f"- Average usage is highest around {peak_hour:02d}:00 "
        f"({hourly_mean.max():.3f} kW) and lowest around {low_hour:02d}:00 "
        f"({hourly_mean.min():.3f} kW)."
    )
    print(
        f"- Among complete calendar months, average active power is highest in "
        f"{peak_month:%B %Y} ({complete_monthly_mean.max():.3f} kW) and lowest in "
        f"{low_month:%B %Y} ({complete_monthly_mean.min():.3f} kW)."
    )
    print(f"- The highest daily mean active power occurred on {peak_day:%Y-%m-%d}.")
    print(
        f"- Numeric readings contain {int(missing_counts.sum()):,} missing values "
        f"({missing_counts.sum() / (len(data) * len(NUMERIC_COLUMNS)) * 100:.2f}% overall); "
        "they were not imputed."
    )
    print(f"- Exact duplicate rows found: {duplicate_count:,}.")

    sns.set_theme(style="whitegrid")

    fig, ax = plt.subplots(figsize=(13, 5))
    daily.plot(ax=ax, color="tab:blue", linewidth=0.8)
    ax.set(title="Daily Average Global Active Power", xlabel="Date", ylabel="Active power (kW)")
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "daily_consumption.png", dpi=150)

    fig, ax = plt.subplots(figsize=(10, 5))
    hourly_mean.plot(ax=ax, marker="o", color="tab:orange")
    ax.set(
        title="Average Active Power by Hour of Day",
        xlabel="Hour of day",
        ylabel="Average active power (kW)",
        xticks=range(0, 24, 2),
    )
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "hourly_consumption.png", dpi=150)

    fig, ax = plt.subplots(figsize=(13, 5))
    monthly_mean.plot(ax=ax, color="tab:green", marker=".")
    ax.set(title="Monthly Average Global Active Power", xlabel="Month", ylabel="Active power (kW)")
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "monthly_consumption.png", dpi=150)

    fig, ax = plt.subplots(figsize=(9, 7))
    sns.heatmap(
        data[NUMERIC_COLUMNS].corr(),
        cmap="coolwarm",
        center=0,
        annot=True,
        fmt=".2f",
        ax=ax,
    )
    ax.set_title("Correlation Between Numeric Measurements")
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "correlation_heatmap.png", dpi=150)

    print(f"\nFour visualizations saved in: {OUTPUT_DIR}")
    plt.show()


if __name__ == "__main__":
    main()
