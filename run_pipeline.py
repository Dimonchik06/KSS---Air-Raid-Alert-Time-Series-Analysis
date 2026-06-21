from datetime import datetime

from data_loader import load_data
from statistical_tests import run_tests, run_change_point_detection
from visuals import plot_correlation_matrix
from model_forecast import train_models, generate_forward_forecast_v2


def main():
    excel_path = 'KSE.xlsx'
    json_path = 'neighbours.json'


    print("Loading data...")
    df, neighbors = load_data(excel_path, json_path)
    print("Data loaded successfully.\n")
    alerts_daily_df, adf_df, corr_matrix = run_tests(df)
    print("Running statistical tests (ADF + correlation)...")
    daily_duration, adf_df, corr_matrix = run_tests(df)
    print("Statistical tests completed.\n")

    print("--- ADF Test Results (Top 10 by p-value) ---")
    print(adf_df.sort_values("p_value").head(10).to_string())

    print("\nCalculating and plotting correlation matrix...")
    plot_correlation_matrix(corr_matrix, filename="regional_correlation_matrix.png")
    print("Correlation matrix saved.\n")

    print("Running change point detection...")
    run_change_point_detection(daily_duration, adf_df)
    print("Change point detection completed.\n")

    print("\nRunning forecasting model...")
    holidays = [
        '2022-02-24', '2023-02-24', '2024-02-24', '2025-02-24',
        '2022-08-24', '2023-08-24', '2024-08-24', '2025-08-24',
        '2022-12-25', '2023-12-25', '2024-12-25', '2025-12-25',
        '2022-01-01', '2023-01-01', '2024-01-01', '2025-01-01',
        '2022-01-07', '2023-01-07', '2024-01-07', '2025-01-07'
    ]

    production_map = {
        '2022-01': 10, '2022-02': 10, '2022-03': 10,
        '2023-10': 100, '2023-11': 110, '2023-12': 120,
        '2024-01': 125, '2024-06': 130, '2024-12': 190,
        '2025-01': 180, '2025-06': 185, '2025-12': 205,
        '2026-06': 225
    }

    kyiv_breaks_for_regime_feature = [
        datetime(2022, 6, 27),
        datetime(2024, 6, 11),
        datetime(2026, 1, 27)
    ]

    model, feature_cols = train_models(
        alerts_daily_df,
        target_region="Kyiv City",
        holidays=holidays,
        production_map=production_map
    )

    forecasts = generate_forward_forecast_v2(
        df=alerts_daily_df,
        model=model,
        feature_columns=feature_cols,
        target_region="Kyiv City",
        production_map=production_map,
        holidays=holidays,
        forecast_days=3
    )
    plot_forecast_with_history(alerts_daily_df, forecasts, "Kyiv City")


import matplotlib.pyplot as plt

def plot_forecast_with_history(df, forecasts_df, target_region, last_n_days=30):

    plt.figure(figsize=(12, 6))

    history = df[target_region].iloc[-last_n_days:]

    plt.plot(
        history.index,
        history.values,
        label="History",
        color="blue",
        alpha=0.7
    )

    plt.plot(
        forecasts_df.index,
        forecasts_df["predicted_alerts"],
        label="Forecast",
        color="red",
        linestyle="--",
        marker="o"
    )

    plt.title(f"{target_region} - Forecast vs History")
    plt.grid(True)
    plt.ylabel("Duration (min)")
    plt.legend()
    plt.tight_layout()

    plt.show()

if __name__ == "__main__":
    main()

