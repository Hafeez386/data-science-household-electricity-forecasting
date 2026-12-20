# Task 2: Solution Design and Decomposition

## Project

**Short-Term Household Electricity Consumption Forecasting and Peak-Load Pattern Analysis Using Machine Learning**

## Architecture overview

The project has two parts:

1. **Implemented preparation:** the current `data_preparation.py` script loads the raw data, cleans it, aggregates it to hourly values, creates features, makes time-ordered splits, and saves CSV files.
2. **Planned analysis:** model training, forecasting, evaluation, and peak-load analysis are later project stages. They are shown in the design below, but have **not** been implemented or run yet.

```mermaid
flowchart TD
    A["Raw data<br/>household_power_consumption.txt"]

    subgraph P["Implemented in data_preparation.py"]
        B["Load and parse<br/>Read semicolon-separated TXT<br/>Combine Date and Time"]
        C["Clean records<br/>Convert measurements to numbers<br/>Forward-fill short gaps<br/>Remove exact duplicates"]
        D["Hourly aggregation<br/>Calculate hourly means<br/>Create hourly time index"]
        E["Feature engineering<br/>hour, day_of_week, weekend<br/>past power lags: 1h, 24h, 168h"]
        F["Chronological split<br/>70% train / 15% validation / 15% test"]
        G["Prepared CSV files<br/>prepared_hourly_data.csv<br/>train_data.csv<br/>validation_data.csv<br/>test_data.csv"]
        GT["Training CSV"]
        GV["Validation CSV"]
        GX["Test CSV"]
        A --> B --> C --> D --> E --> F --> G
        G --> GT
        G --> GV
        G --> GX
    end

    subgraph M["Planned: model development (not implemented)"]
        H["Training component<br/>Train candidate models<br/>using training data"]
        I["Validation and selection<br/>Compare candidates and select a model<br/>using validation data"]
        J["Final evaluation component<br/>Evaluate the selected model once<br/>using test data"]
        GT --> H --> I
        GV --> I
        I --> J
        GX --> J
    end

    subgraph O["Planned: project outputs (not implemented)"]
        K["Forecast component<br/>Use selected model to predict future<br/>hourly Global_active_power"]
        L["Peak-load analysis<br/>Find high-load hours and summarize patterns<br/>Finalize peak definition during evaluation"]
        N["Results and visualizations<br/>Forecasts, evaluation metrics,<br/>peak-load summaries"]
        J --> K
        J --> L
        K --> N
        L --> N
    end
```

## Components, responsibilities, inputs, and outputs

| Component | Status | Responsibility | Input | Output |
|---|---|---|---|---|
| Raw data source | Exists | Provides household electricity readings recorded at one-minute intervals. | Original TXT file | Raw rows with date, time, and measurement columns |
| Load and parse | Implemented | Reads the semicolon-separated file, treats `?` as missing, and combines `Date` and `Time` into a datetime value. | TXT file | Parsed table with datetime and measurements |
| Data cleaning | Implemented | Converts measurement columns to numeric values, forward-fills up to 60 consecutive missing minutes, and removes exact duplicate records. | Parsed table | Sorted, cleaned minute-level table |
| Hourly aggregation | Implemented | Calculates the hourly mean for each measurement, fills missing hourly values forward for up to 24 hours, then removes rows still containing missing values. | Cleaned minute-level table | Hourly measurements |
| Feature engineering | Implemented | Creates hour, day of week, weekend indicator, and past Global active power lags at 1, 24, and 168 hours. | Hourly measurements | Hourly table with time and lag features |
| Chronological splitting | Implemented | Separates rows by time into 70% training, 15% validation, and 15% test portions. | Feature table | Training, validation, and test datasets |
| CSV output | Implemented | Saves the prepared full dataset and the three splits. | Prepared table and splits | `prepared_hourly_data.csv`, `train_data.csv`, `validation_data.csv`, `test_data.csv` |
| Model training | Planned | Trains candidate forecasting models using the training split only. Model choice is not decided here. | Training dataset | Fitted candidate models |
| Model selection | Planned | Compares candidate models or settings using validation data and selects one. | Fitted candidates and validation dataset | Selected model/settings |
| Final evaluation | Planned | Measures final performance after model selection. The test data should be used once for this final check, not for tuning. | Selected model and test dataset | Test evaluation measures |
| Forecasting | Planned | After final evaluation, uses the selected model to produce future hourly estimates for `Global_active_power`. | Selected fitted model and latest required past features | Forecasted hourly consumption |
| Peak-load analysis | Planned | Examines historical and/or forecast values to identify high-consumption hours and time patterns. The peak definition will be finalized during evaluation. | Hourly consumption or forecast output, and the agreed peak definition | Peak-hour summaries and visualizations |
| Results presentation | Planned | Presents model results and peak-load findings clearly. | Forecasts, evaluation results, and peak summaries | Tables, plots, and written findings |

## Workflow in beginner-friendly steps

1. **Start with the raw TXT file.** It contains the original household measurements, including date and time.
2. **Read and clean the data.** The preparation script parses the date/time, converts measurement columns to numbers, handles short missing-value gaps using earlier values, and checks for exact duplicate rows.
3. **Convert one-minute readings to hourly values.** The script calculates hourly averages so later forecasting works with an hourly time step.
4. **Create useful features.** Calendar features describe the time of each observation. Lag features provide earlier electricity consumption values that may help predict the current hour.
5. **Divide the data in time order.** Earlier rows go into training, the next rows into validation, and the latest rows into testing. This is more suitable for forecasting than randomly shuffling time-series data.
6. **Save the prepared datasets.** The current script writes one prepared CSV and separate train, validation, and test CSV files.
7. **Train candidate models later.** This future stage will train candidate models using training data only. No model has been trained yet.
8. **Compare and select with validation data.** Compare candidate models using validation data and select one. Do not use the test data to make model or tuning decisions.
9. **Evaluate once with test data.** Use the selected model and test period for a final performance check. During evaluation, finalize the definition of a peak-load period.
10. **Forecast and analyze peaks.** After final evaluation, the selected model can produce future hourly consumption estimates. The planned peak-load component can analyze historical and/or forecast values using the agreed peak definition.
11. **Present results.** Show forecasts, evaluation measures, and peak-load plots or summaries after those stages are completed.

## Data-leakage note for the next task

The current script creates features and fills missing values before splitting the resulting table. Its forward-fill operations use earlier observations, and its lag columns use past values. No learned scaler or model is fitted in this script. For a stricter model-development workflow, keep the test period untouched during model choices and tuning; fit any learned preprocessing on training data only, then apply it to validation and test data. The test split should be reserved for final evaluation.

## Current project status

- Data preparation and CSV export are implemented in `data_preparation.py`.
- The raw TXT file and prepared CSV files are present in the project.
- Model training, model evaluation, forecasting, and peak-load analysis are not implemented or run yet.
- This document describes the planned architecture; it does not report model results.
