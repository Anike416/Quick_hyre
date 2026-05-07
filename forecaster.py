"""
End-to-End Time Series Forecasting System
Forecasts next 8 weeks of sales per state using:
- ARIMA/SARIMA
- Facebook Prophet
- XGBoost (with lag features)
- LSTM (deep learning)
Automatically selects best model per state.
"""

import pandas as pd
import numpy as np
import warnings
import json
import os
import pickle
import logging
from datetime import timedelta

warnings.filterwarnings("ignore")
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

# ─────────────────────────── DATA LOADING ──────────────────────────────────

def load_and_clean(filepath: str) -> pd.DataFrame:
    """Load CSV, parse dates, clean Sales column."""
    df = pd.read_csv(filepath)
    df.columns = df.columns.str.strip()

    def parse_date(d):
        d = str(d).strip()
        if '-' in d:
            return pd.to_datetime(d, format='%d-%m-%Y', errors='coerce')
        else:
            return pd.to_datetime(d, format='%m/%d/%Y', errors='coerce')

    df['Date'] = df['Date'].apply(parse_date)
    df['Sales'] = df['Total'].astype(str).str.replace(',', '').str.strip().astype(float)
    df = df[['State', 'Date', 'Sales']].dropna()
    df = df.sort_values(['State', 'Date']).reset_index(drop=True)
    return df


def prepare_state_series(df: pd.DataFrame, state: str) -> pd.DataFrame:
    """
    For a given state, resample to weekly frequency and fill missing values.
    Returns a clean weekly time series.
    """
    s = df[df['State'] == state][['Date', 'Sales']].copy()
    s = s.set_index('Date').sort_index()

    # Resample to weekly (Sunday end) — aggregate if multiple rows fall in same week
    s = s.resample('W').mean()

    # Fill missing weeks via linear interpolation
    s = s.interpolate(method='linear').ffill().bfill()
    s = s.reset_index()
    s.columns = ['Date', 'Sales']
    return s


# ─────────────────────────── FEATURE ENGINEERING ───────────────────────────

def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add lag features, rolling stats, calendar features, holiday flag."""
    df = df.copy().sort_values('Date').reset_index(drop=True)

    # Lag features
    df['lag_1']  = df['Sales'].shift(1)
    df['lag_7']  = df['Sales'].shift(7)
    df['lag_30'] = df['Sales'].shift(30)

    # Rolling statistics (window in weeks)
    df['roll_mean_4']  = df['Sales'].shift(1).rolling(4).mean()
    df['roll_std_4']   = df['Sales'].shift(1).rolling(4).std()
    df['roll_mean_12'] = df['Sales'].shift(1).rolling(12).mean()

    # Calendar features
    df['week']        = df['Date'].dt.isocalendar().week.astype(int)
    df['month']       = df['Date'].dt.month
    df['quarter']     = df['Date'].dt.quarter
    df['year']        = df['Date'].dt.year
    df['day_of_year'] = df['Date'].dt.dayofyear

    # Simple US holiday flag (month-based approximation)
    holiday_months = [11, 12, 1, 7]  # Nov, Dec, Jan (New Year), Jul (Independence)
    df['holiday_flag'] = df['month'].isin(holiday_months).astype(int)

    return df


# ─────────────────────────── TRAIN / VAL SPLIT ──────────────────────────────

def time_split(df: pd.DataFrame, val_weeks: int = 8):
    """Split chronologically — last val_weeks rows are validation."""
    train = df.iloc[:-val_weeks].copy()
    val   = df.iloc[-val_weeks:].copy()
    return train, val


# ─────────────────────────── MODEL 1: ARIMA ─────────────────────────────────

def train_arima(train: pd.DataFrame, val_weeks: int = 8):
    from statsmodels.tsa.statespace.sarimax import SARIMAX

    y = train['Sales'].values
    try:
        model = SARIMAX(y, order=(1, 1, 1), seasonal_order=(1, 1, 1, 52),
                        enforce_stationarity=False, enforce_invertibility=False)
        fit = model.fit(disp=False, maxiter=200)
    except Exception:
        # Fallback to simpler ARIMA
        model = SARIMAX(y, order=(1, 1, 1), seasonal_order=(0, 0, 0, 0),
                        enforce_stationarity=False, enforce_invertibility=False)
        fit = model.fit(disp=False, maxiter=200)

    forecast = fit.forecast(steps=val_weeks)
    return forecast, fit


# ─────────────────────────── MODEL 2: PROPHET ───────────────────────────────

def train_prophet(train: pd.DataFrame, val_weeks: int = 8):
    from prophet import Prophet

    df_p = train[['Date', 'Sales']].rename(columns={'Date': 'ds', 'Sales': 'y'})
    m = Prophet(yearly_seasonality=True, weekly_seasonality=True, daily_seasonality=False,
                seasonality_mode='multiplicative')
    m.fit(df_p)

    future = m.make_future_dataframe(periods=val_weeks, freq='W')
    forecast = m.predict(future)
    preds = forecast.tail(val_weeks)['yhat'].values
    return preds, m


# ─────────────────────────── MODEL 3: XGBOOST ───────────────────────────────

def train_xgboost(train: pd.DataFrame, val: pd.DataFrame):
    import xgboost as xgb

    feat_cols = ['lag_1', 'lag_7', 'lag_30', 'roll_mean_4', 'roll_std_4',
                 'roll_mean_12', 'week', 'month', 'quarter', 'year',
                 'day_of_year', 'holiday_flag']

    tr = train.dropna(subset=feat_cols)
    X_train = tr[feat_cols]
    y_train = tr['Sales']

    model = xgb.XGBRegressor(n_estimators=200, learning_rate=0.05,
                              max_depth=5, subsample=0.8,
                              colsample_bytree=0.8, random_state=42)
    model.fit(X_train, y_train)

    # For validation/forecast we need to build features row by row (recursive)
    history = train[['Date', 'Sales']].copy()
    preds = []
    val_dates = val['Date'].values

    for d in val_dates:
        tmp = add_features(history)
        last = tmp.iloc[-1]
        row = {c: last.get(c, 0) for c in feat_cols}
        # override date-based features
        dt = pd.Timestamp(d)
        row['week']        = dt.isocalendar().week
        row['month']       = dt.month
        row['quarter']     = dt.quarter
        row['year']        = dt.year
        row['day_of_year'] = dt.dayofyear
        row['holiday_flag'] = int(dt.month in [11, 12, 1, 7])

        X = pd.DataFrame([row])[feat_cols]
        p = float(model.predict(X)[0])
        preds.append(p)
        new_row = pd.DataFrame({'Date': [dt], 'Sales': [p]})
        history = pd.concat([history, new_row], ignore_index=True)

    return np.array(preds), model


# ─────────────────────────── MODEL 4: LSTM ──────────────────────────────────

def train_lstm(train: pd.DataFrame, val_weeks: int = 8, look_back: int = 12):
    import tensorflow as tf
    from tensorflow.keras.models import Sequential
    from tensorflow.keras.layers import LSTM, Dense, Dropout
    from sklearn.preprocessing import MinMaxScaler

    tf.random.set_seed(42)

    y = train['Sales'].values.reshape(-1, 1)
    scaler = MinMaxScaler()
    y_scaled = scaler.fit_transform(y)

    # Build supervised sequences
    X_seq, y_seq = [], []
    for i in range(look_back, len(y_scaled)):
        X_seq.append(y_scaled[i - look_back:i, 0])
        y_seq.append(y_scaled[i, 0])

    X_seq = np.array(X_seq).reshape(-1, look_back, 1)
    y_seq = np.array(y_seq)

    model = Sequential([
        LSTM(64, return_sequences=True, input_shape=(look_back, 1)),
        Dropout(0.2),
        LSTM(32),
        Dropout(0.2),
        Dense(1)
    ])
    model.compile(optimizer='adam', loss='mse')
    model.fit(X_seq, y_seq, epochs=50, batch_size=16, verbose=0,
              validation_split=0.1)

    # Recursive forecast
    seed = y_scaled[-look_back:, 0].tolist()
    preds_scaled = []
    for _ in range(val_weeks):
        inp = np.array(seed[-look_back:]).reshape(1, look_back, 1)
        p = model.predict(inp, verbose=0)[0][0]
        preds_scaled.append(p)
        seed.append(p)

    preds = scaler.inverse_transform(np.array(preds_scaled).reshape(-1, 1)).flatten()
    return preds, model, scaler


# ─────────────────────────── EVALUATION ─────────────────────────────────────

def rmse(actual, predicted):
    actual   = np.array(actual)
    predicted = np.array(predicted)
    return np.sqrt(np.mean((actual - predicted) ** 2))


def mae(actual, predicted):
    actual   = np.array(actual)
    predicted = np.array(predicted)
    return np.mean(np.abs(actual - predicted))


# ─────────────────────────── FULL PIPELINE PER STATE ────────────────────────

def forecast_state(df_all: pd.DataFrame, state: str, val_weeks: int = 8):
    """
    Full pipeline for one state:
    1. Prepare series
    2. Add features
    3. Train/val split
    4. Train all 4 models on train set, evaluate on val set
    5. Pick best model (lowest RMSE)
    6. Retrain best model on full data and produce final 8-week forecast
    Returns dict with scores, best model name, and final forecast dates+values.
    """
    logger.info(f"Processing state: {state}")

    series = prepare_state_series(df_all, state)
    series_feat = add_features(series)

    if len(series) < 20:
        logger.warning(f"Not enough data for {state}, skipping.")
        return None

    train_raw, val_raw = time_split(series, val_weeks=val_weeks)
    train_feat, val_feat = time_split(series_feat, val_weeks=val_weeks)

    actual = val_raw['Sales'].values
    scores = {}
    val_preds = {}

    # ARIMA
    try:
        preds_arima, _ = train_arima(train_raw, val_weeks)
        scores['ARIMA']   = rmse(actual, preds_arima)
        val_preds['ARIMA'] = preds_arima
        logger.info(f"  ARIMA RMSE: {scores['ARIMA']:,.0f}")
    except Exception as e:
        logger.warning(f"  ARIMA failed: {e}")

    # Prophet
    try:
        preds_prophet, _ = train_prophet(train_raw, val_weeks)
        scores['Prophet']   = rmse(actual, preds_prophet)
        val_preds['Prophet'] = preds_prophet
        logger.info(f"  Prophet RMSE: {scores['Prophet']:,.0f}")
    except Exception as e:
        logger.warning(f"  Prophet failed: {e}")

    # XGBoost
    try:
        preds_xgb, _ = train_xgboost(train_feat, val_feat)
        scores['XGBoost']   = rmse(actual, preds_xgb)
        val_preds['XGBoost'] = preds_xgb
        logger.info(f"  XGBoost RMSE: {scores['XGBoost']:,.0f}")
    except Exception as e:
        logger.warning(f"  XGBoost failed: {e}")

    # LSTM
    try:
        preds_lstm, _, _ = train_lstm(train_raw, val_weeks)
        scores['LSTM']   = rmse(actual, preds_lstm)
        val_preds['LSTM'] = preds_lstm
        logger.info(f"  LSTM RMSE: {scores['LSTM']:,.0f}")
    except Exception as e:
        logger.warning(f"  LSTM failed: {e}")

    if not scores:
        logger.error(f"All models failed for {state}!")
        return None

    best_model = min(scores, key=scores.get)
    logger.info(f"  ✅ Best model for {state}: {best_model} (RMSE={scores[best_model]:,.0f})")

    # ── Retrain best model on FULL data for final forecast ──
    last_date = series['Date'].max()
    future_dates = [last_date + timedelta(weeks=i+1) for i in range(val_weeks)]

    final_preds = None
    if best_model == 'ARIMA':
        final_preds, _ = train_arima(series, val_weeks)
    elif best_model == 'Prophet':
        final_preds, _ = train_prophet(series, val_weeks)
    elif best_model == 'XGBoost':
        val_stub = pd.DataFrame({'Date': future_dates, 'Sales': [np.nan]*val_weeks})
        val_stub_feat = add_features(pd.concat([series_feat, val_stub], ignore_index=True)).tail(val_weeks)
        final_preds, _ = train_xgboost(series_feat, val_stub_feat)
    elif best_model == 'LSTM':
        final_preds, _, _ = train_lstm(series, val_weeks)

    result = {
        'state': state,
        'best_model': best_model,
        'rmse_scores': {k: round(v, 2) for k, v in scores.items()},
        'mae_scores': {k: round(mae(actual, v), 2) for k, v in val_preds.items()},
        'forecast': [
            {'date': str(d.date()), 'predicted_sales': round(float(p), 2)}
            for d, p in zip(future_dates, final_preds)
        ]
    }
    return result


# ─────────────────────────── MAIN RUNNER ────────────────────────────────────

def run_all_states(filepath: str, output_dir: str = 'outputs'):
    os.makedirs(output_dir, exist_ok=True)

    df = load_and_clean(filepath)
    states = sorted(df['State'].unique())
    logger.info(f"Found {len(states)} states. Starting forecasting...")

    all_results = {}
    for state in states:
        result = forecast_state(df, state)
        if result:
            all_results[state] = result

    # Save results
    output_path = os.path.join(output_dir, 'forecast_results.json')
    with open(output_path, 'w') as f:
        json.dump(all_results, f, indent=2)

    logger.info(f"\n✅ Done! Results saved to {output_path}")
    return all_results


if __name__ == '__main__':
    results = run_all_states(
        filepath='datasets\\Forecasting Case- Study.xlsx - Sheet1.csv',
        output_dir='outputs'
    )

    # Print summary
    print("\n" + "="*60)
    print("FORECAST SUMMARY")
    print("="*60)
    for state, r in results.items():
        print(f"{state:20s} | Best: {r['best_model']:8s} | RMSE: {r['rmse_scores'][r['best_model']]:>15,.0f}")