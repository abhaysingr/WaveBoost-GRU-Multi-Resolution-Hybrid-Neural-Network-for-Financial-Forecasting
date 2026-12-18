# WaveBoost-GRU: A Multi-Resolution Hybrid Model for Robust Stock Price Forecasting

This project implements a hybrid model, WaveBoost-GRU, for stock price forecasting. The model leverages a multi-resolution analysis of time-series data using Discrete Wavelet Transform (DWT) and combines the strengths of XGBoost and a Bidirectional Gated Recurrent Unit (GRU) network.

## Abstract

The WaveBoost-GRU model is a hybrid approach designed for robust stock price forecasting. It decomposes the input time-series data into different frequency components using DWT. The high-frequency components, which are typically noisy and difficult to model, are handled by an XGBoost model. The low and medium-frequency components, which represent the underlying trends, are modeled using a Bidirectional GRU network. The final prediction is a weighted average of the outputs from both models. This multi-resolution approach allows the model to capture both short-term fluctuations and long-term trends in the stock market data.

## Features

- **Multi-Resolution Analysis:** Utilizes Discrete Wavelet Transform (DWT) to decompose time-series data into different frequency components.
- **Hybrid Model:** Combines the strengths of XGBoost for high-frequency components and a Bidirectional GRU for low and medium-frequency components.
- **Technical Indicators:** Incorporates various technical indicators like EMA, SMA, RSI, MACD, and OBV to enrich the feature set.
- **Robust Forecasting:** The hybrid nature of the model makes it robust to the noisy and volatile nature of stock market data.

## Dependencies

The project requires the following Python libraries:

- `numpy`
- `pandas`
- `yfinance`
- `PyWavelets`
- `antropy`
- `xgboost`
- `scikit-learn`
- `tensorflow`
- `matplotlib`
- `seaborn`

You can install all the dependencies using the following command:

```bash
pip install -r requirements.txt
```

## How to Run

The project is designed to be run in a Jupyter Notebook or a similar environment that supports cell-by-cell execution. The main script is `a100_batch_107_waveboost_gru_a_multi_resolution_hybrid_model_for_robust_stock_price_forecasting.py`.

1.  **Clone the repository:**

    ```bash
    git clone https://github.com/abhaysingr/WaveBoost-GRU-Multi-Resolution-Hybrid-Neural-Network-for-Financial-Forecasting.git
    cd WaveBoost-GRU-Multi-Resolution-Hybrid-Neural-Network-for-Financial-Forecasting.git
    ```

2.  **Install dependencies:**

    ```bash
    pip install -r requirements.txt
    ```

3.  **Run the script:**

    Open the `a100_batch_107_waveboost_gru_a_multi_resolution_hybrid_model_for_robust_stock_price_forecasting.py` file in a Jupyter Notebook or any Python IDE and execute the cells.

## Model Architecture

1.  **Data Collection:** S&P 500 data is downloaded using the `yfinance` library.
2.  **Feature Engineering:** Technical indicators are calculated and added to the dataset.
3.  **Data Scaling:** The features are scaled using `MinMaxScaler`.
4.  **Wavelet Decomposition:** Each feature is decomposed into its wavelet components using DWT.
5.  **Complexity-based Feature Segregation:** The wavelet components are segregated into high, medium, and low complexity tiers based on their sample entropy.
6.  **XGBoost for High-Frequency Components:** The high-frequency components are used to train an XGBoost model.
7.  **Bi-GRU for Low and Medium-Frequency Components:** The low and medium-frequency components are used to train a Bidirectional GRU model.
8.  **Hybrid Prediction:** The final prediction is a weighted average of the predictions from the XGBoost and Bi-GRU models.

## Tools and Versions

-   **Python:** 3.10
-   **yfinance:** 0.1.63
-   **PyWavelets:** 1.3.0
-   **antropy:** 0.1.4
-   **xgboost:** 1.5.0
-   **scikit-learn:** 1.0.2
-   **tensorflow:** 2.8.0
-   **matplotlib:** 3.5.1
-   **seaborn:** 0.11.2

## Google Colab Information

This project was developed and tested on **Google Colab Pro+** using a **Tesla A100 GPU**. The environment provides the necessary computational power for training the models efficiently.
