"""
REST API — Forecasting Service
Endpoints:
  GET  /forecast?state=California              → 8-week forecast for a state
  GET  /forecast?state=California&model=ARIMA  → use a specific model
  GET  /states                                  → list available states
  GET  /models                                  → list available models
  GET  /summary                                 → all states best-model summary
  POST /forecast/batch                          → multiple states at once

Run:
  python api.py
"""

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import JSONResponse
from pydantic import BaseModel
from typing import List, Optional
import json
import os
import sys
import logging

# Add parent dir so we can import forecaster
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from forecaster import load_and_clean, forecast_state

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(
    title="Sales Forecasting API",
    description="Forecast next 8 weeks of sales per US state using ARIMA, Prophet, XGBoost, or LSTM",
    version="1.0.0"
)

# ──────────────── Load / Cache ────────────────────────────────────────────

DATA_PATH    = 'datasets\\Forecasting Case- Study.xlsx - Sheet1.csv'
RESULTS_PATH = 'outputs\\forecast_results.json'

_df_cache      = None
_results_cache = {}

VALID_MODELS = ['ARIMA', 'Prophet', 'XGBoost', 'LSTM']


def get_df():
    global _df_cache
    if _df_cache is None:
        _df_cache = load_and_clean(DATA_PATH)
    return _df_cache


def get_cached_results():
    global _results_cache
    if not _results_cache and os.path.exists(RESULTS_PATH):
        with open(RESULTS_PATH) as f:
            _results_cache = json.load(f)
    return _results_cache


# ──────────────── Request / Response Models ───────────────────────────────

class BatchRequest(BaseModel):
    states: List[str]
    model: Optional[str] = None


# ──────────────── Endpoints ───────────────────────────────────────────────

@app.get("/")
def root():
    return {
        "service": "Sales Forecasting API",
        "version": "1.0.0",
        "endpoints": ["/forecast", "/states", "/models", "/summary", "/forecast/batch"]
    }


@app.get("/states")
def list_states():
    """Return all available states in the dataset."""
    df = get_df()
    return {"states": sorted(df['State'].unique().tolist())}


@app.get("/models")
def list_models():
    """Return available forecasting models."""
    return {
        "models": VALID_MODELS,
        "description": {
            "ARIMA":   "AutoRegressive Integrated Moving Average with seasonal component",
            "Prophet": "Facebook Prophet — handles trend + seasonality automatically",
            "XGBoost": "Gradient Boosting with engineered lag/rolling/calendar features",
            "LSTM":    "Long Short-Term Memory deep learning model"
        }
    }


@app.get("/forecast")
def get_forecast(
    state: str = Query(..., description="US State name, e.g. California"),
    model: Optional[str] = Query(None, description="Force a specific model (optional)")
):
    """
    Forecast next 8 weeks of sales for a given state.
    Optionally force a specific model; otherwise auto-selects best.
    """
    df = get_df()
    available_states = df['State'].unique().tolist()

    if state not in available_states:
        raise HTTPException(
            status_code=404,
            detail=f"State '{state}' not found. Use /states to list available states."
        )

    if model and model not in VALID_MODELS:
        raise HTTPException(
            status_code=400,
            detail=f"Model '{model}' not recognized. Valid models: {VALID_MODELS}"
        )

    # Check cache first
    cached = get_cached_results()
    if state in cached and model is None:
        logger.info(f"Returning cached result for {state}")
        return cached[state]

    # Run forecast
    logger.info(f"Running forecast for {state}" + (f" with {model}" if model else ""))
    result = forecast_state(df, state, val_weeks=8)

    if result is None:
        raise HTTPException(status_code=500, detail=f"Forecast failed for {state}")

    # If a specific model was requested, override
    if model and model in result['rmse_scores']:
        from forecaster import (prepare_state_series, add_features,
                                train_arima, train_prophet, train_xgboost, train_lstm)
        import pandas as pd
        import numpy as np
        from datetime import timedelta

        series = prepare_state_series(df, state)
        series_feat = add_features(series)
        last_date = series['Date'].max()
        future_dates = [last_date + timedelta(weeks=i+1) for i in range(8)]

        if model == 'ARIMA':
            final_preds, _ = train_arima(series, 8)
        elif model == 'Prophet':
            final_preds, _ = train_prophet(series, 8)
        elif model == 'XGBoost':
            val_stub = pd.DataFrame({'Date': future_dates, 'Sales': [np.nan]*8})
            val_stub_feat = add_features(
                pd.concat([series_feat, val_stub], ignore_index=True)
            ).tail(8)
            final_preds, _ = train_xgboost(series_feat, val_stub_feat)
        elif model == 'LSTM':
            final_preds, _, _ = train_lstm(series, 8)

        result['model_used'] = model
        result['forecast'] = [
            {'date': str(d.date()), 'predicted_sales': round(float(p), 2)}
            for d, p in zip(future_dates, final_preds)
        ]

    return result


@app.get("/summary")
def get_summary():
    """Return a summary of best models and RMSE scores for all states."""
    cached = get_cached_results()
    if not cached:
        raise HTTPException(
            status_code=503,
            detail="Results not yet computed. Run forecaster.py first to pre-compute all states."
        )

    summary = []
    for state, r in cached.items():
        best = r['best_model']
        summary.append({
            'state':      state,
            'best_model': best,
            'rmse':       r['rmse_scores'].get(best),
            'mae':        r.get('mae_scores', {}).get(best),
            'next_week_forecast': r['forecast'][0] if r['forecast'] else None
        })

    summary.sort(key=lambda x: x['state'])
    return {'count': len(summary), 'summary': summary}


@app.post("/forecast/batch")
def batch_forecast(request: BatchRequest):
    """Forecast for multiple states in one request."""
    df = get_df()
    available_states = df['State'].unique().tolist()

    invalid = [s for s in request.states if s not in available_states]
    if invalid:
        raise HTTPException(
            status_code=404,
            detail=f"States not found: {invalid}. Use /states to list valid states."
        )

    results = {}
    for state in request.states:
        result = forecast_state(df, state, val_weeks=8)
        if result:
            results[state] = result

    return {'requested': len(request.states), 'completed': len(results), 'results': results}


# ──────────────── Entry Point ─────────────────────────────────────────────

if __name__ == '__main__':
    import uvicorn
    uvicorn.run(app, host='127.0.0.1', port=8000, reload=False)