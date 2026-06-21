# Air Raid Alert Time Series Forecasting

This project builds a time-series forecasting pipeline to model and predict daily air raid alert intensity across Ukrainian regions. The system combines statistical testing, feature engineering, and machine learning models to estimate future alert duration.

---

## Project Structure

- `run_pipeline.py` – Main entry point (runs full workflow)
- `data_loader.py` – Loads and preprocesses raw data
- `statistical_tests.py` – ADF tests, correlations, and change point detection
- `model_forecast.py` – Feature engineering, model training, and forecasting
- `visuals.py` – Plotting and visualization utilities

---

## Methodology

### 1. Data Preparation
- Daily aggregation of alert durations per region
- Time-series alignment with calendar index
- Missing value handling and cleaning

### 2. Feature Engineering
The model uses:
- Lag features
- National-level aggregated signals
- Region interaction effects
- Calendar features (day, month, weekend, holidays)
- External proxy variables (e.g., missile production index)
- Structural regime shifts (key historical breakpoints)

### 3. Models
Two modelling approaches are used:

- **Poisson GLM (GEE framework)** for baseline statistical estimation
- **LightGBM models**:
  - Binary classifier (alert vs no alert)
  - Regression model for intensity conditional on alert
  - Direct Poisson regression baseline

Final predictions are produced using a debiased LightGBM regressor.

---

## Forecast Output

The system generates short-term forecasts (typically 2–3 days ahead) of:

> **Total daily alert duration (in minutes) per region**

Outputs include:
- Predicted alert duration
- Historical comparison plots
- Forecast visualization charts

---

## How to Run

```bash
python run_pipeline.py
