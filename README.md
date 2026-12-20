# Household Electricity Forecasting Assignment 3

## Project Overview

This project explores household electricity consumption. The current work covers exploratory data analysis (EDA); short-term electricity forecasting is a future project objective.

## Objectives

- Analyze household electricity consumption.
- Identify daily and weekly usage patterns.
- Study peak electricity consumption periods.
- Prepare data for machine learning forecasting.

## Dataset

**Name:** Household Electric Power Consumption  
**Source:** [Kaggle](https://www.kaggle.com/datasets/uciml/electric-power-consumption-data-set)

The dataset is not included in this repository. Download `household_power_consumption.txt` from Kaggle and place it in the repository root, next to `eda_household_power.py`. Follow the dataset's terms on Kaggle.

## Tools and Technologies

- Python
- VS Code
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Jupyter

## Project Structure

- `eda_household_power.py` - EDA script: data quality checks, descriptive statistics, consumption patterns, insights, and visualizations.
- `requirements.txt` - Required Python libraries.
- `household_power_consumption.txt` - Download separately; excluded from Git.
- `eda_outputs/` - Generated charts; created when the EDA script runs and excluded from Git.

## Run the EDA

```bash
python -m pip install -r requirements.txt
python eda_household_power.py
```

The script displays four visualizations and saves PNG copies in `eda_outputs/`.

## Current Progress

- Topic approved.
- Dataset selected.
- Exploratory Data Analysis completed.
- Data quality assessment and report documentation Completed.
- Forecasting model not implemented yet.

## Author

Individual Data Science CCP Project

## License and Dataset Reference

Dataset source: [Kaggle](https://www.kaggle.com/datasets/uciml/electric-power-consumption-data-set). The dataset is not redistributed in this repository.
