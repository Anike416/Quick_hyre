# Sales Forecasting API

A REST API service for forecasting weekly sales data across US states using multiple machine learning models. This project provides an easy-to-use interface for generating 8-week sales predictions with options to choose from ARIMA, Facebook Prophet, XGBoost, or LSTM models.

## Features

- **Multi-Model Support**: Choose from ARIMA, Prophet, XGBoost, or LSTM for forecasting
- **State-Level Forecasting**: Get predictions for any US state in the dataset
- **Batch Processing**: Forecast multiple states in a single API call
- **Auto-Model Selection**: Let the system pick the best performing model for each state
- **Caching**: Pre-computed results for faster responses
- **RESTful API**: Clean, documented endpoints using FastAPI

## Quick Start

### Prerequisites

- Python 3.8+
- Virtual environment (recommended)

### Installation

1. Clone or download this repository
2. Create a virtual environment:
   ```bash
   python -m venv myenv
   myenv\Scripts\activate  # On Windows
   ```

3. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

### Running the API

Start the server:
```bash
python api.py
```

The API will be available at `http://localhost:8000`

## API Endpoints

### GET /
Basic service information and available endpoints.

### GET /states
Returns a list of all available US states in the dataset.

**Response:**
```json
{
  "states": ["California", "Texas", "New York", ...]
}
```

### GET /models
Lists available forecasting models with descriptions.

### GET /forecast
Forecast next 8 weeks of sales for a specific state.

**Parameters:**
- `state` (required): US state name
- `model` (optional): Force a specific model (ARIMA, Prophet, XGBoost, LSTM)

**Example:** `GET /forecast?state=California&model=Prophet`

**Response:**
```json
{
  "state": "California",
  "model_used": "Prophet",
  "forecast": [
    {"date": "2024-01-01", "predicted_sales": 12345.67},
    ...
  ],
  "rmse_scores": {...},
  "mae_scores": {...}
}
```

### GET /summary
Summary of best models and performance metrics for all states.

### POST /forecast/batch
Forecast multiple states at once.

**Request Body:**
```json
{
  "states": ["California", "Texas"],
  "model": "ARIMA"  // optional
}
```

## Models Overview

- **ARIMA**: Classical statistical model for time series forecasting
- **Prophet**: Facebook's model that handles trends and seasonality well
- **XGBoost**: Gradient boosting with engineered features
- **LSTM**: Deep learning neural network for sequence prediction

The system automatically evaluates all models on historical data and selects the best performer for each state based on RMSE scores.

## Data

The service uses sales data from `datasets/Forecasting Case- Study.xlsx - Sheet1.csv`. Results are cached in `outputs/forecast_results.json` for improved performance.

## Development

To pre-compute forecasts for all states:
```bash
python forecaster.py
```

This will generate the cached results file used by the API.

## Contributing

Feel free to submit issues or pull requests for improvements!

## License

This project is open source. Please check the license file if included.