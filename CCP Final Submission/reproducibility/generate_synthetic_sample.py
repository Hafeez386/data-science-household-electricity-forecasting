import argparse
import csv
import math
import random
from datetime import datetime, timedelta
from pathlib import Path


COLUMNS = [
    "Date",
    "Time",
    "Global_active_power",
    "Global_reactive_power",
    "Voltage",
    "Global_intensity",
    "Sub_metering_1",
    "Sub_metering_2",
    "Sub_metering_3",
]
DEFAULT_OUTPUT = (
    Path(__file__).resolve().parents[1]
    / "samples"
    / "household_power_synthetic_sample.txt"
)


def create_sample(output_file, weeks=8, seed=42):
    if weeks < 4:
        raise ValueError("Use at least four weeks so the 168-hour lag and splits are usable.")

    random_source = random.Random(seed)
    start = datetime(2024, 1, 1)
    minute_count = weeks * 7 * 24 * 60
    output_file.parent.mkdir(parents=True, exist_ok=True)

    with output_file.open("w", newline="", encoding="utf-8") as sample_file:
        writer = csv.writer(sample_file, delimiter=";")
        writer.writerow(COLUMNS)

        for minute in range(minute_count):
            timestamp = start + timedelta(minutes=minute)
            hour = timestamp.hour + timestamp.minute / 60
            morning_peak = math.exp(-((hour - 7.5) / 2.2) ** 2)
            evening_peak = math.exp(-((hour - 19.0) / 3.0) ** 2)
            weekday_factor = 0.92 if timestamp.weekday() >= 5 else 1.0
            active_power = max(
                0.08,
                (0.18 + 0.26 * morning_peak + 0.72 * evening_peak)
                * weekday_factor
                + random_source.gauss(0, 0.06),
            )
            reactive_power = max(
                0.01,
                active_power * 0.16 + random_source.gauss(0, 0.015),
            )
            voltage = 230 + random_source.gauss(0, 1.5)
            intensity = active_power * 1000 / (voltage * 0.95)
            submeter_1 = max(0, int(7 * morning_peak + 11 * evening_peak))
            submeter_2 = max(0, int(4 * morning_peak + 5 * evening_peak))
            submeter_3 = max(0, int(8 + 4 * evening_peak))

            writer.writerow(
                [
                    timestamp.strftime("%d/%m/%Y"),
                    timestamp.strftime("%H:%M:%S"),
                    f"{active_power:.3f}",
                    f"{reactive_power:.3f}",
                    f"{voltage:.2f}",
                    f"{intensity:.3f}",
                    submeter_1,
                    submeter_2,
                    submeter_3,
                ]
            )

    print(f"Synthetic sample written: {output_file}")
    print(f"Rows written: {minute_count:,}")
    print(f"Seed: {seed}")
    print("Data source: synthetic; no UCI records were read.")


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Generate a clearly labeled synthetic household power sample."
    )
    parser.add_argument(
        "--output-file",
        type=Path,
        default=DEFAULT_OUTPUT,
        help="Destination for the synthetic semicolon-separated TXT sample.",
    )
    parser.add_argument(
        "--weeks",
        type=int,
        default=8,
        help="Synthetic duration in weeks; at least four weeks are required.",
    )
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)

    create_sample(args.output_file, weeks=args.weeks, seed=args.seed)


if __name__ == "__main__":
    main()
