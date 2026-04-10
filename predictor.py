import numpy as np
import joblib
import pickle
from tensorflow.keras.models import load_model

class MandiPredictor:
    def __init__(self):
        # Load pre-trained components
        with open('models/prophet_model.pkl', 'rb') as f:
            self.prophet = pickle.load(f)
        self.lstm = load_model('models/lstm_wheat_model.keras')
        self.scaler = joblib.load('models/residual_scaler.gz')

    def predict_next_week(self, recent_data, oi_target_price=None, alpha=0.4):
        # 1. Prophet Trend [cite: 110, 112]
        future = self.prophet.make_future_dataframe(periods=7)
        forecast = self.prophet.predict(future)
        base_preds = forecast.tail(7)[['ds', 'yhat']].reset_index(drop=True)

        # 2. LSTM Residuals [cite: 113, 114]
        # Calculate recent residuals to prime LSTM
        merged = recent_data.merge(forecast[['ds', 'yhat']], on='ds')
        res = (merged['y'] - merged['yhat']).values
        scaled_res = self.scaler.transform(res.reshape(-1, 1))
        
        # Predict 7 days of fluctuations
        input_seq = scaled_res.reshape(1, 30, 1)
        fluctuations = []
        for _ in range(7):
            p = self.lstm.predict(input_seq, verbose=0)
            fluctuations.append(p[0, 0])
            input_seq = np.append(input_seq[:, 1:, :], [[p[0]]], axis=1)
        
        actual_fluctuations = self.scaler.inverse_transform(np.array(fluctuations).reshape(-1, 1))
        
        # 3. Combine for Hybrid Price [cite: 117]
        base_forecast = base_preds['yhat'].values + actual_fluctuations.flatten()
        
        # 4. OI Adjustment (Your specific logic) [cite: 117]
        if oi_target_price:
            # Final Price = Base + alpha * (OI_Target - Base)
            final_prices = base_forecast + alpha * (oi_target_price - base_forecast)
        else:
            final_prices = base_forecast
            
        return base_preds['ds'], final_prices