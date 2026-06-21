import pandas as pd
from statsmodels.tsa.stattools import adfuller
import ruptures as rpt
import matplotlib.pyplot as plt


# ----------------------------
# Data preparation
# ----------------------------
def build_daily_series(df):
    return (
        df.groupby(['date', 'region'])['duration_min']
        .sum()
        .unstack(fill_value=0)
    )


# ----------------------------
# ADF tests
# ----------------------------
def adf_tests(daily_duration):
    results = []

    for region in daily_duration.columns:
        series = daily_duration[region]

        # skip constant series
        if series.nunique() <= 1:
            continue

        result = adfuller(series)

        results.append({
            "region": region,
            "adf_stat": result[0],
            "p_value": result[1]
        })

    adf_df = pd.DataFrame(results)
    adf_df["stationary"] = adf_df["p_value"] < 0.05
    return adf_df


# ----------------------------
# MAIN pipeline function
# ----------------------------
def run_tests(df):
    daily_duration = build_daily_series(df)
    adf_df = adf_tests(daily_duration)
    corr_matrix = daily_duration.corr(method='pearson')

    return daily_duration, adf_df, corr_matrix


# ----------------------------
# Change point detection
# ----------------------------
def run_change_point_detection(daily_duration, adf_df):
    print("Ruptures Binary Segmentation Change Point Detection Results:\n")

    results = {}
    max_bkps = 3

    non_stationary = adf_df[~adf_df['stationary']]['region'].tolist()

    regions_to_test = [
        r for r in non_stationary
        if r in daily_duration.columns
    ]

    if 'Kyiv City' in daily_duration.columns:
        if 'Kyiv City' not in regions_to_test:
            regions_to_test.append('Kyiv City')

    for region in regions_to_test:
        print(f"Region: {region}")

        series = daily_duration[region].astype(float).values

        if len(series) < 2:
            print("Not enough data.\n")
            continue

        algo = rpt.Binseg(model="rbf").fit(series)

        try:
            bkps = algo.predict(n_bkps=max_bkps)
            bkps = [b - 1 for b in bkps if b < len(series)]

            if not bkps:
                print("No breakpoints detected.\n")
                continue

            break_dates = [daily_duration.index[i] for i in bkps]

            results[region] = {
                "break_indices": bkps,
                "break_dates": break_dates
            }

            print("Detected break dates:", break_dates)

            plt.figure(figsize=(15, 7))
            plt.plot(daily_duration.index, daily_duration[region])

            for i, d in enumerate(break_dates):
                plt.axvline(d, color='red', linestyle='--')

            plt.title(f"Change Point Detection - {region}")
            plt.grid(True)
            plt.tight_layout()
            plt.show()

        except Exception as e:
            print(f"Error: {e}")
            results[region] = {"error": str(e)}

        print("-" * 60)

    return results