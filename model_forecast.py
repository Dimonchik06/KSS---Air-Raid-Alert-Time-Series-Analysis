import pandas as pd
import numpy as np
from datetime import timedelta

from lightgbm import LGBMRegressor, LGBMClassifier
from sklearn.metrics import mean_absolute_error, r2_score


# =========================================================
# FEATURE ENGINEERING (same idea as your old v2)
# =========================================================
def build_features_v2_historical(df, target_region, production_map, holidays):

    df = df.copy()
    df.index = pd.to_datetime(df.index)

    X = pd.DataFrame(index=df.index)

    # ---------------- TARGET LAGS (kept but smoothed via history) ----------------
    X[f'{target_region}_lag_1'] = df[target_region].shift(1)
    X[f'{target_region}_lag_7'] = df[target_region].shift(7)
    X[f'{target_region}_lag_14'] = df[target_region].shift(14)

    # ---------------- NATIONAL CONTEXT ----------------
    other_regions = [c for c in df.columns if c != target_region]

    if len(other_regions) > 0:
        national = df[other_regions].sum(axis=1)
    else:
        national = df[target_region]

    X['national_mean'] = national.rolling(7).mean()
    X['national_std'] = national.rolling(7).std()
    X['national_jump'] = national.diff()

    # ---------------- REGION ACTIVITY ----------------
    X['region_density'] = (df > 0).sum(axis=1)
    X['region_density_lag'] = X['region_density'].shift(1)

    # ---------------- CALENDAR ----------------
    X['day_of_week'] = df.index.dayofweek
    X['month'] = df.index.month
    X['is_weekend'] = (df.index.dayofweek >= 5).astype(int)

    holiday_set = set(pd.to_datetime(holidays).date)
    X['is_holiday'] = [int(d.date() in holiday_set) for d in df.index]

    # ---------------- PRODUCTION ----------------
    X['missile_production'] = df.index.to_period('M').astype(str).map(production_map)
    X['missile_production'] = X['missile_production'].fillna(
        pd.Series(list(production_map.values())).mean()
    )

    # ---------------- REGIME (simple version) ----------------
    X['regime'] = 0
    X.loc[X.index >= '2024-06-01', 'regime'] = 1
    X.loc[X.index >= '2025-01-01', 'regime'] = 2

    return X


# =========================================================
# TRAINING PIPELINE (simple + stable)
# =========================================================
def train_models(alerts_daily_df, target_region, holidays, production_map):

    X = build_features_v2_historical(
        alerts_daily_df,
        target_region,
        production_map,
        holidays
    )

    y = alerts_daily_df[target_region]

    data = pd.concat([X, y], axis=1).dropna()

    X = data.drop(columns=[target_region])
    y = data[target_region]

    split = int(len(X) * 0.8)

    X_train, X_test = X.iloc[:split], X.iloc[split:]
    y_train, y_test = y.iloc[:split], y.iloc[split:]

    # ---------------- REGRESSION MODEL ----------------
    reg = LGBMRegressor(
        n_estimators=200,
        learning_rate=0.05,
        objective='poisson',
        random_state=42
    )

    reg.fit(X_train, y_train)

    preds = reg.predict(X_test)

    print("MAE:", mean_absolute_error(y_test, preds))
    print("R2:", r2_score(y_test, preds))

    return reg, X.columns


# =========================================================
# FORECAST (YOUR OLD STYLE — HISTORICAL AVERAGES)
# =========================================================
def generate_forward_forecast_v2(
        df,
        model,
        feature_columns,
        target_region,
        production_map,
        holidays,
        forecast_days=3
):
    df = df.copy()
    df.index = pd.to_datetime(df.index)
    last_date = df.index[-1]
    forecast_dates = pd.date_range(
        start=last_date + pd.Timedelta(days=1),
        periods=forecast_days,
        freq='D'
    )

    forecasts = []

    for d in forecast_dates:

        dow = d.dayofweek
        month = d.month

        X_future = {}

        # ---------------- HISTORICAL SEASONAL TARGET ----------------
        mask = (df.index.dayofweek == dow) & (df.index.month == month)

        if mask.sum() > 0:
            base = df.loc[mask, target_region].mean()
        else:
            base = df[target_region].mean()

        X_future[f'{target_region}_lag_1'] = base
        X_future[f'{target_region}_lag_7'] = df[target_region].mean()
        X_future[f'{target_region}_lag_14'] = df[target_region].mean()

        # ---------------- NATIONAL CONTEXT ----------------
        other = [c for c in df.columns if c != target_region]

        if len(other) > 0:
            nat = df[other].sum(axis=1)
        else:
            nat = df[target_region]

        X_future['national_mean'] = nat.mean()
        X_future['national_std'] = nat.std()
        X_future['national_jump'] = 0

        # ---------------- REGION ACTIVITY ----------------
        X_future['region_density'] = (df > 0).sum(axis=1).mean()
        X_future['region_density_lag'] = (df > 0).sum(axis=1).mean()

        # ---------------- CALENDAR ----------------
        X_future['day_of_week'] = dow
        X_future['month'] = month
        X_future['is_weekend'] = int(dow >= 5)

        holiday_set = set(pd.to_datetime(holidays).date)
        X_future['is_holiday'] = int(d.date() in holiday_set)

        # ---------------- PRODUCTION ----------------
        key = d.strftime('%Y-%m')
        X_future['missile_production'] = production_map.get(
            key,
            np.mean(list(production_map.values()))
        )

        # ---------------- REGIME ----------------
        X_future['regime'] = 0
        if d >= pd.Timestamp('2024-06-01'):
            X_future['regime'] = 1
        if d >= pd.Timestamp('2025-01-01'):
            X_future['regime'] = 2

        # ---------------- ALIGN ----------------
        X_future = pd.DataFrame([X_future], index=[d])
        X_future = X_future.reindex(columns=feature_columns, fill_value=0)

        # ---------------- PREDICT ----------------
        pred = model.predict(X_future)[0]
        pred = max(0, pred)

        forecasts.append({
            "date": d,
            "predicted_alerts": pred
        })

    return pd.DataFrame(forecasts).set_index("date")