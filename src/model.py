import numpy as np
import antropy as ant
import xgboost as xgb
from tensorflow.keras.models import Sequential, load_model
from tensorflow.keras.layers import Bidirectional, GRU, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping
import os
import joblib
from .utils import dwt_decompose, trim_components

class WaveBoostGRU:
    def __init__(self, xgb_params=None, bigru_input_shape=None, weight_xgb=0.6, weight_bigru=0.4):
        """
        Initializes the WaveBoost-GRU model.
        Args:
            xgb_params (dict): Parameters for the XGBoost regressor.
            bigru_input_shape (tuple): The input shape for the BiGRU model.
            weight_xgb (float): The weight for the XGBoost model's prediction.
            weight_bigru (float): The weight for the BiGRU model's prediction.
        """
        if xgb_params is None:
            self.xgb_params = {'n_estimators': 200, 'learning_rate': 0.1}
        else:
            self.xgb_params = xgb_params

        self.xgb_model = xgb.XGBRegressor(**self.xgb_params)
        
        self.bigru_input_shape = bigru_input_shape
        self.bi_gru_model = self._build_bigru_model()

        self.weight_xgb = weight_xgb
        self.weight_bigru = weight_bigru

        self.n_high_features = None  # To store the expected number of features for X_high
        self.n_medium_low_features = None # To store the expected number of features for X_medium_low

    def _build_bigru_model(self):
        """Builds the BiGRU model."""
        model = Sequential([
            Bidirectional(GRU(64, return_sequences=False), input_shape=self.bigru_input_shape),
            Dropout(0.2),
            Dense(1)
        ])
        model.compile(optimizer='adam', loss='mse')
        return model

    def _segregate_features(self, data_scaled, features):
        """
        Decomposes features using DWT and segregates them by complexity.
        Ensures consistent feature shapes for X_high and X_medium_low.
        """
        dwt_components_dict = {feature: dwt_decompose(data_scaled[feature].values) for feature in features}

        complexity_tiers = {'high': [], 'medium': [], 'low': []}
        for feature in dwt_components_dict:
            for comp in dwt_components_dict[feature]:
                # Only compute entropy if component is long enough
                if len(comp) > 1: # ant.sample_entropy requires at least 2 points
                    entropy = ant.sample_entropy(comp)
                    if entropy > 1.5:
                        complexity_tiers['high'].append(comp)
                    elif 0.5 < entropy <= 1.5:
                        complexity_tiers['medium'].append(comp)
                    else:
                        complexity_tiers['low'].append(comp)
                # If component is too short, it doesn't get categorized by entropy based tiers.
                # It might be implicitly handled by the number of features logic below.

        # Construct X_high
        trimmed_high = trim_components(complexity_tiers['high'])
        if trimmed_high:
            X_high = np.vstack(trimmed_high).T
        else:
            X_high = np.empty((data_scaled.shape[0], 0))

        # Construct X_medium_low
        trimmed_medium_low = trim_components(complexity_tiers['medium'] + complexity_tiers['low'])
        if trimmed_medium_low:
            X_medium_low = np.vstack(trimmed_medium_low).T
        else:
            X_medium_low = np.empty((data_scaled.shape[0], 0))
        
        return X_high, X_medium_low

    def fit(self, data_scaled, features, y_target, epochs=100, batch_size=32):
        """
        Fits the model to the training data.
        """
        X_high, X_medium_low = self._segregate_features(data_scaled, features)
        
        min_len = min(X_high.shape[0], X_medium_low.shape[0], len(y_target))
        self.X_high_train = X_high[:min_len]
        self.X_medium_low_train = X_medium_low[:min_len]
        self.y_train = y_target[:min_len]

        # Store the number of features for consistent prediction
        self.n_high_features = self.X_high_train.shape[1]
        self.n_medium_low_features = self.X_medium_low_train.shape[1]

        print("Training XGBoost model...")
        self.xgb_model.fit(self.X_high_train, self.y_train)

        print("Training BiGRU model...")
        X_mlf = self.X_medium_low_train.reshape((self.X_medium_low_train.shape[0], 1, self.X_medium_low_train.shape[1]))
        
        # Update model input shape if it wasn't set during init
        if self.bigru_input_shape is None:
            self.bigru_input_shape = (X_mlf.shape[1], X_mlf.shape[2])
            self.bi_gru_model = self._build_bigru_model()

        early_stop = EarlyStopping(monitor='loss', patience=10, restore_best_weights=True)
        self.bi_gru_model.fit(X_mlf, self.y_train, epochs=epochs, batch_size=batch_size, callbacks=[early_stop], verbose=1)

    def predict(self, data_scaled, features):
        """
        Makes predictions on new data.
        """
        X_high_raw, X_medium_low_raw = self._segregate_features(data_scaled, features)
        
        # Ensure X_high has the correct number of features
        if X_high_raw.shape[1] < self.n_high_features:
            X_high = np.pad(X_high_raw, ((0, 0), (0, self.n_high_features - X_high_raw.shape[1])), 'constant')
        elif X_high_raw.shape[1] > self.n_high_features:
            X_high = X_high_raw[:, :self.n_high_features]
        else:
            X_high = X_high_raw

        # Ensure X_medium_low has the correct number of features
        if X_medium_low_raw.shape[1] < self.n_medium_low_features:
            X_medium_low = np.pad(X_medium_low_raw, ((0, 0), (0, self.n_medium_low_features - X_medium_low_raw.shape[1])), 'constant')
        elif X_medium_low_raw.shape[1] > self.n_medium_low_features:
            X_medium_low = X_medium_low_raw[:, :self.n_medium_low_features]
        else:
            X_medium_low = X_medium_low_raw

        min_len = min(X_high.shape[0], X_medium_low.shape[0])
        X_high = X_high[:min_len]
        X_medium_low = X_medium_low[:min_len]

        pred_xgb = self.xgb_model.predict(X_high)
        
        X_mlf = X_medium_low.reshape((X_medium_low.shape[0], 1, X_medium_low.shape[1]))
        pred_bigru = self.bi_gru_model.predict(X_mlf).flatten()

        final_pred = self.weight_xgb * pred_xgb + self.weight_bigru * pred_bigru
        return final_pred
        
    def save(self, directory='trained_model'):
        """
        Saves the trained models to a directory.
        """
        if not os.path.exists(directory):
            os.makedirs(directory)
        self.xgb_model.save_model(os.path.join(directory, 'xgb_model.json'))
        self.bi_gru_model.save(os.path.join(directory, 'bigru_model.keras'))
        joblib.dump(self.n_high_features, os.path.join(directory, 'n_high_features.pkl'))
        joblib.dump(self.n_medium_low_features, os.path.join(directory, 'n_medium_low_features.pkl'))
        print(f"Models saved to {directory}")

    @classmethod
    def load(cls, directory='trained_model', weight_xgb=0.6, weight_bigru=0.4):
        """
        Loads the trained models from a directory.
        """
        xgb_model = xgb.XGBRegressor()
        xgb_model.load_model(os.path.join(directory, 'xgb_model.json'))
        
        bi_gru_model = load_model(os.path.join(directory, 'bigru_model.keras'))
        
        n_high_features = joblib.load(os.path.join(directory, 'n_high_features.pkl'))
        n_medium_low_features = joblib.load(os.path.join(directory, 'n_medium_low_features.pkl'))
        
        # Create a new model instance
        instance = cls(weight_xgb=weight_xgb, weight_bigru=weight_bigru)
        instance.xgb_model = xgb_model
        instance.bi_gru_model = bi_gru_model
        instance.n_high_features = n_high_features
        instance.n_medium_low_features = n_medium_low_features
        print(f"Models loaded from {directory}")
        return instance
