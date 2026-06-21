import pandas as pd
from statsmodels.tsa.stattools import adfuller


def build_daily_series(df):
    daily_duration = (
        df.groupby(['date', 'region'])['duration_min']
        .sum()
        .unstack(fill_value=0)
    )
    return daily_duration


def adf_tests(daily_duration):

    results = []

    for region in daily_duration.columns:
        series = daily_duration[region]
        result = adfuller(series)

        results.append({
            "region": region,
            "adf_stat": result[0],
            "p_value": result[1]
        })

    adf_df = pd.DataFrame(results)
    adf_df["stationary"] = adf_df["p_value"] < 0.05
    return adf_df


def correlation_matrix(daily_duration):
    return daily_duration.corr(method='pearson')


def run_analysis(df):
    daily_duration = build_daily_series(df)
    adf_df = adf_tests(daily_duration)
    corr_matrix = correlation_matrix(daily_duration)
    return daily_duration, adf_df, corr_matrix