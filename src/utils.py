import pywt
import numpy as np
import matplotlib.pyplot as plt

def dwt_decompose(signal):
    """
    Performs a discrete wavelet transform on a signal.
    """
    coeffs = pywt.wavedec(signal, 'db1', level=3)
    return coeffs

def trim_components(components):
    """
    Trims a list of wavelet components to the minimum length among them.
    """
    min_len = min(len(c) for c in components)
    return [c[:min_len] for c in components]

def plot_predictions(y_true, y_pred, title='Actual vs Predicted Prices'):
    """
    Plots the actual vs predicted values.
    """
    plt.figure(figsize=(12, 6))
    plt.plot(y_true, label='Actual Close Price')
    plt.plot(y_pred, label='WaveBoost-GRU Prediction')
    plt.legend()
    plt.title(title)
    plt.xlabel('Time Step')
    plt.ylabel('Normalized Price')
    plt.grid(True)
    plt.show()
