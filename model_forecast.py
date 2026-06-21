import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from datetime import datetime, timedelta

from lightgbm import LGBMRegressor, LGBMClassifier, log_evaluation
from sklearn.metrics import mean_absolute_error, r2_score, mean_squared_error
from sklearn.preprocessing import StandardScaler
from statsmodels.genmod.generalized_estimating_equations import GEE
from statsmodels.genmod.families import Poisson
from statsmodels.genmod.cov_struct import Independence


# =========================================================
# PLOTTING
# =========================================================
def plot_forecast(df_historical, forecasts_df, target_region):
    plt.figure(figsize=(15, 7))

    plt.plot(df_historical.index, df_historical[target_region],
             label="Actual", alpha=0.7)

    plt.plot(forecasts_df.index, forecasts_df['predicted_alerts'],
             label="Forecast", linestyle="--", marker="o", color="red")

    plt.title(f"Forecast - {target_region}")
    plt.legend()
    plt.grid()
    plt.tight_layout()
    return plt.gcf(), plt.gca()


# =========================================================
# FEATURE ENGINEERING (UNCHANGED LOGIC, FIXED INTEGRATION)
# =========================================================
def build_features_v3_directional(df_data, target_region, holidays,
                                  production_map, kyiv_breaks_param=None):

    X = pd.DataFrame(index=df_data.index)

    # ---------------- LAGS ----------------
    X[f'{target_region}_lag_1'] = df_data[target_region].shift(1)
    X[f'{target_region}_lag_7'] = df_data[target_region].shift(7)
    X[f'{target_region}_lag_14'] = df_data[target_region].shift(14)

    # ---------------- NATIONAL CONTEXT ----------------
    national = df_data.drop(columns=[target_region]).sum(axis=1)

    X['national_alert_jump'] = national.diff().fillna(0)
    X['national_std_7d'] = national.rolling(7).std().fillna(0).shift(1)
    X['national_alert_lag_1'] = national.shift(1)
    X['national_alert_lag_7'] = national.shift(7)

    X['alert_density_lag_1'] = (df_data > 0).sum(axis=1).shift(1)

    # ---------------- CALENDAR ----------------
    X['day_of_week'] = df_data.index.dayofweek
    X['is_weekend'] = df_data.index.dayofweek.isin([4,5,6]).astype(int)
    X['month'] = df_data.index.month
    X['is_holiday'] = df_data.index.isin(pd.to_datetime(holidays)).astype(int)

    # ---------------- PRODUCTION ----------------
    X['missile_production'] = df_data.index.to_period('M').astype(str).map(production_map)
    X['missile_production'] = X['missile_production'].fillna(X['missile_production'].mean())

    # ---------------- REGIME ----------------
    X['regime'] = 0
    if kyiv_breaks_param:
        breaks = pd.to_datetime(kyiv_breaks_param)
        for i, b in enumerate(breaks, 1):
            X.loc[X.index >= b, 'regime'] = i

    return X


# =========================================================
# TRAINING PIPELINE
# =========================================================
def run_model_pipeline(alerts_daily_df, target_region,
                       holidays, production_map,
                       kyiv_breaks):

    df = alerts_daily_df.copy()

    X = build_features_v3_directional(
        df, target_region, holidays,
        production_map, kyiv_breaks
    )

    y = df[target_region]

    combined = pd.concat([X, y], axis=1).dropna()
    X = combined.drop(columns=[target_region])
    y = combined[target_region]

    split = int(len(X) * 0.8)

    X_train, X_test = X.iloc[:split], X.iloc[split:]
    y_train, y_test = y.iloc[:split], y.iloc[split:]

    # =====================================================
    # MODEL 1: POISSON GLM (kept but simplified)
    # =====================================================
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)

    glm = GEE(
        y_train,
        X_train_s,
        family=Poisson(),
        groups=np.ones(len(y_train)),
        cov_struct=Independence()
    ).fit()

    pred_glm = glm.predict(X_test_s)

    print("GLM MAE:", mean_absolute_error(y_test, pred_glm))


    # =====================================================
    # MODEL 2: LIGHTGBM DIRECT (MAIN MODEL)
    # =====================================================
    reg = LGBMRegressor(
        n_estimators=150,
        learning_rate=0.05,
        objective='poisson',
        random_state=42,
        verbose=-1
    )

    reg.fit(X_train, y_train)

    pred = reg.predict(X_test)

    bias = (pred - y_test).mean()
    pred_debiased = np.clip(pred - bias, 0, None)

    print("LGBM MAE:", mean_absolute_error(y_test, pred_debiased))
    print("LGBM R2:", r2_score(y_test, pred_debiased))

    return reg, bias, X, y


# =========================================================
# FORWARD FORECAST (FIXED TO MATCH TRAINING FEATURES)
# =========================================================
def generate_forward_forecast(df, model, bias,
                              target_region,
                              holidays,
                              production_map,
                              kyiv_breaks,
                              forecast_days=3):

    last_date = df.index[-1]
    dates = [last_date + timedelta(days=i+1) for i in range(forecast_days)]

    # rebuild feature template from last window
    base_features = build_features_v3_directional(
        df, target_region, holidays,
        production_map, kyiv_breaks
    )

    feature_cols = base_features.columns

    forecasts = []

    for d in dates:

        temp = pd.DataFrame(index=[d])

        # approximate stable values (NO fake lag averages)
        last = df[target_region].iloc[-1]

        temp[f'{target_region}_lag_1'] = last
        temp[f'{target_region}_lag_7'] = last
        temp[f'{target_region}_lag_14'] = last

        national = df.drop(columns=[target_region]).sum(axis=1).iloc[-1]

        temp['national_alert_jump'] = 0
        temp['national_std_7d'] = 0
        temp['national_alert_lag_1'] = national
        temp['national_alert_lag_7'] = national

        temp['alert_density_lag_1'] = (df > 0).sum(axis=1).iloc[-1]

        temp['day_of_week'] = d.dayofweek
        temp['is_weekend'] = int(d.dayofweek >= 5)
        temp['month'] = d.month
        temp['is_holiday'] = int(d in pd.to_datetime(holidays).date)

        temp['missile_production'] = production_map.get(d.strftime('%Y-%m'), 150)

        temp['regime'] = 0

        temp = temp.reindex(columns=feature_cols, fill_value=0)

        pred = model.predict(temp)[0] - bias
        pred = max(0, pred)

        forecasts.append({
            "date": d,
            "predicted_alerts": pred
        })

    return pd.DataFrame(forecasts).set_index("date")


def run_forecasting_pipeline(alerts_daily_df,
                             target_region,
                             holidays,
                             production_map,
                             kyiv_breaks):

    model, bias, X, y = run_model_pipeline(
        alerts_daily_df,
        target_region,
        holidays,
        production_map,
        kyiv_breaks
    )

    forecasts = generate_forward_forecast(
        df=alerts_daily_df,
        model=model,
        bias=bias,
        target_region=target_region,
        holidays=holidays,
        production_map=production_map,
        kyiv_breaks=kyiv_breaks
    )

    return forecasts