import numpy as np
from src.model import WaveBoostGRU
from src.data_processing import load_and_preprocess_data
import joblib
import os
import pandas as pd
from datetime import datetime, timedelta

def make_next_day_prediction(latest_data_date_str):
    """
    Loads the trained model and scaler, fetches data up to the latest_data_date,
    and makes a prediction for the next day.

    Args:
        latest_data_date_str (str): The last date for which actual data is available (e.g., '2022-12-31').
                                    The prediction will be for the day after this date.
    """
    model_dir = 'trained_model'
    
    # Load the trained model
    print("Loading trained model...")
    model = WaveBoostGRU.load(directory=model_dir)

    # Load scaler and features
    print("Loading scaler and features...")
    scaler = joblib.load(os.path.join(model_dir, 'scaler.pkl'))
    features = joblib.load(os.path.join(model_dir, 'features.pkl'))

    # Determine data fetching period
    latest_data_date = datetime.strptime(latest_data_date_str, '%Y-%m-%d')
    # We need enough history to calculate technical indicators (SMA_30, EMA_30, RSI_14, MACD)
    # The longest look-back is for SMA/EMA/RSI which is 30 days. Let's take a safe margin.
    look_back_days = 60 
    history_start_date = latest_data_date - timedelta(days=look_back_days)
    
    print(f"Fetching historical data from {history_start_date.strftime('%Y-%m-%d')} to {latest_data_date_str}...")
    
    # Fetch and preprocess data up to the latest_data_date
    # Note: load_and_preprocess_data will drop NaNs, so we need to ensure enough history.
    # We are using `None` for scaler and features from this call because we loaded our trained scaler.
    full_historical_data_scaled, _, _ = load_and_preprocess_data(
        start_date=history_start_date.strftime('%Y-%m-%d'), 
        end_date=latest_data_date_str
    )
    
    if full_historical_data_scaled.empty:
        print("Not enough historical data to make a prediction after preprocessing.")
        return

    # For a next-day prediction, we need the *last* available row of preprocessed data
    # to feed into the model. This row represents the state of features on latest_data_date.
    last_known_data_point_scaled = full_historical_data_scaled.tail(1)

    # Pass the entire window of historical data to the model's predict method
    # The model will internally segregate features and make predictions for this entire window.
    predicted_scaled_values = model.predict(full_historical_data_scaled, features)

    # The prediction for the 'next day' (day after latest_data_date) is the last element
    # of the predicted_scaled_values array.
    predicted_scaled_value_for_next_day = predicted_scaled_values[-1]

    # Inverse transform the prediction
    dummy_inverse_transform = np.zeros((1, len(features)))
    
    close_idx = features.index('Close')
    dummy_inverse_transform[0, close_idx] = predicted_scaled_value_for_next_day

    original_scale_prediction = scaler.inverse_transform(dummy_inverse_transform)[0, close_idx]

    print(f"Predicted S&P 500 Close Price for {(latest_data_date + timedelta(days=1)).strftime('%Y-%m-%d')}: {original_scale_prediction:.2f}")
    return original_scale_prediction

if __name__ == '__main__':
    # Example: Make a prediction for the day after 2022-12-31
    make_next_day_prediction(latest_data_date_str='2022-12-31')
