import yfinance as yf
import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler

def load_and_preprocess_data(ticker='^GSPC', start_date='2013-01-01', end_date='2022-12-31'):
    """
    Downloads stock data, calculates technical indicators, and scales the features.

    Args:
        ticker (str): The stock ticker symbol.
        start_date (str): The start date for the data.
        end_date (str): The end date for the data.

    Returns:
        pd.DataFrame: Scaled data.
        MinMaxScaler: The scaler object used for scaling.
    """
    # Load S&P 500 data
    sp500 = yf.download(ticker, start=start_date, end=end_date)

    # Calculate technical indicators
    sp500['EMA_30'] = sp500['Close'].ewm(span=30).mean()
    sp500['SMA_30'] = sp500['Close'].rolling(window=30).mean()
    sp500['RSI_14'] = 100 - (100 / (1 + sp500['Close'].pct_change().rolling(14).mean()))
    ema_12 = sp500['Close'].ewm(span=12, adjust=False).mean()
    ema_26 = sp500['Close'].ewm(span=26, adjust=False).mean()
    sp500['MACD'] = ema_12 - ema_26
    sp500['OBV'] = (np.sign(sp500['Close'].diff()) * sp500['Volume']).fillna(0).cumsum()
    sp500.dropna(inplace=True)

    features = ['Open', 'High', 'Low', 'Close', 'Volume', 'EMA_30', 'SMA_30', 'RSI_14', 'MACD', 'OBV']
    
    scaler = MinMaxScaler()
    data_scaled = scaler.fit_transform(sp500[features])
    data_scaled = pd.DataFrame(data_scaled, columns=features)

    return data_scaled, scaler, features
