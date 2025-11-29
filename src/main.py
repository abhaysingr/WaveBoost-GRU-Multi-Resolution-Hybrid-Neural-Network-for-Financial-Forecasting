from src.data_processing import load_and_preprocess_data
from src.model import WaveBoostGRU
from src.evaluate import evaluate
from src.utils import plot_predictions
import joblib
import os

def main():
    """
    Main function to run the stock forecasting pipeline.
    """
    # 1. Load and preprocess data
    print("Loading and preprocessing data...")
    data_scaled, scaler, features = load_and_preprocess_data()
    y_target = data_scaled['Close'].values

    # 2. Initialize the model
    # The BiGRU input shape will be determined dynamically during the fit method
    model = WaveBoostGRU()

    # 3. Train the model
    print("Starting model training...")
    model.fit(data_scaled, features, y_target)

    # 4. Make predictions
    print("Making predictions...")
    # For simplicity, we predict on the same data used for training,
    # mirroring the original script's behavior.
    final_pred = model.predict(data_scaled, features)
    
    # The target `y` was trimmed during the fit process, so we use the stored version.
    y_true = model.y_train

    # 5. Evaluate the model
    print("\nEvaluating model performance:")
    evaluate(y_true, final_pred)

    # 6. Plot the results
    print("\nPlotting results...")
    plot_predictions(y_true, final_pred, title='S&P 500 Close Price Prediction')

    # 7. Save the model
    print("\nSaving trained model...")
    model.save(directory='trained_model')

    # Save scaler and features for future predictions
    if not os.path.exists('trained_model'):
        os.makedirs('trained_model')
    joblib.dump(scaler, os.path.join('trained_model', 'scaler.pkl'))
    joblib.dump(features, os.path.join('trained_model', 'features.pkl'))
    print("Scaler and features saved.")

if __name__ == '__main__':
    main()
