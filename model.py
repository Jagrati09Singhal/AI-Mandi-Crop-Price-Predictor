import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from prophet import Prophet
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import pickle
import joblib
import random
import os

# --- 0. Global Reproducibility (Run this before anything else) ---
SEED = 42
os.environ['PYTHONHASHSEED'] = str(SEED)
random.seed(SEED)
np.random.seed(SEED)
tf.random.set_seed(SEED)
# Ensures GPU operations are deterministic if using a GPU
tf.config.experimental.enable_op_determinism()

# --- 1. Load and Clean Data ---
df = pd.read_csv('dataset/price_data.csv')
df['date'] = pd.to_datetime(df['date'])
daily_df = df.groupby('date')['modal_price'].mean().reset_index()
daily_df.columns = ['ds', 'y']

split_idx = int(len(daily_df) * 0.8)
train_df = daily_df.iloc[:split_idx]
test_df = daily_df.iloc[split_idx:]

# --- 2. Prophet Component ---
prophet_model = Prophet(yearly_seasonality=True, daily_seasonality=False)
prophet_model.fit(train_df)
forecast = prophet_model.predict(daily_df[['ds']])

# --- 3. LSTM Component (Residuals) ---
merged = pd.merge(daily_df, forecast[['ds', 'yhat']], on='ds')
merged['residuals'] = merged['y'] - merged['yhat']

train_residuals = merged['residuals'].iloc[:split_idx].values.reshape(-1, 1)
scaler = MinMaxScaler(feature_range=(-1, 1))
scaled_train_res = scaler.fit_transform(train_residuals)

def create_sequences(data, seq_length):
    x, y = [], []
    for i in range(len(data) - seq_length):
        x.append(data[i:i+seq_length])
        y.append(data[i+seq_length])
    return np.array(x), np.array(y)

LOOKBACK = 30
X_train, y_train = create_sequences(scaled_train_res, LOOKBACK)

# Build LSTM with Early Stopping for better stability
lstm_model = Sequential([
    LSTM(64, activation='tanh', input_shape=(LOOKBACK, 1)),
    Dropout(0.2),
    Dense(1)
])
lstm_model.compile(optimizer='adam', loss='mse')

# Added early stopping to stop when validation loss plateaus
early_stop = EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True)

lstm_model.fit(
    X_train, y_train, 
    epochs=50, # Increased epochs because early stopping will catch it
    batch_size=16, 
    validation_split=0.1, 
    callbacks=[early_stop],
    verbose=0
)

# --- 4. Performance Parametrics (Testing) ---
test_residuals_all = merged['residuals'].iloc[split_idx - LOOKBACK:].values.reshape(-1, 1)
scaled_test_res = scaler.transform(test_residuals_all)
X_test, _ = create_sequences(scaled_test_res, LOOKBACK)

lstm_pred_res = scaler.inverse_transform(lstm_model.predict(X_test))

actual_test_y = test_df['y'].values
prophet_test_yhat = forecast['yhat'].iloc[split_idx:].values
hybrid_test_yhat = prophet_test_yhat + lstm_pred_res.flatten()

# Metrics
mae = mean_absolute_error(actual_test_y, hybrid_test_yhat)
rmse = np.sqrt(mean_squared_error(actual_test_y, hybrid_test_yhat))
mape = np.mean(np.abs((actual_test_y - hybrid_test_yhat) / actual_test_y)) * 100
r2 = r2_score(actual_test_y, hybrid_test_yhat)

print(f"\n{'='*35}\nHYBRID MODEL PERFORMANCE (TEST SET)\n{'='*35}")
print(f"MAE:  {mae:.2f}\nRMSE: {rmse:.2f}\nMAPE: {mape:.2f}%\nR2:   {r2:.4f}")

# --- 5. Saving ---
with open('prophet_model_1.pkl', 'wb') as f:
    pickle.dump(prophet_model, f)
lstm_model.save('lstm_wheat_model_1.keras')
joblib.dump(scaler, 'residual_scaler_1.gz')

print("\nComponents saved: prophet_model_1.pkl, lstm_wheat_model_1.keras, residual_scaler_1.gz")