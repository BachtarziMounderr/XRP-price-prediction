#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
XRP price forecasting with LSTM (Keras/TensorFlow)
- Fetches XRP-USD daily prices from Yahoo Finance via yfinance
- Uses last 60 closes to predict next-day close
- Train/Val/Test split in chronological order
- EarlyStopping + ModelCheckpoint
- Saves: model.h5, scaler.pkl, metrics.txt, and charts
"""

import os
import math
import json
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import yfinance as yf
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error
import matplotlib.pyplot as plt
import joblib
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

# For reproducibility
SEED = 42
np.random.seed(SEED)
tf.random.set_seed(SEED)


TICKER = "XRP-USD"
START_DATE = "2016-01-01"     # Yahoo has XRP data from ~2014; 2016+ is safe
END_DATE = None               # None = today
SEQ_LEN = 60                  
BATCH_SIZE = 64
EPOCHS = 50
LEARNING_RATE = 1e-3
VAL_RATIO = 0.1               
TEST_RATIO = 0.15             
MODEL_DIR = "artifacts_xrp_lstm"
os.makedirs(MODEL_DIR, exist_ok=True)

# -----------------------------
# 2) Optional: verify GPU
# -----------------------------
gpus = tf.config.list_physical_devices('GPU')
print(f"GPUs visible to TensorFlow: {gpus}")

# -----------------------------
# 3) Download data
# -----------------------------
print("Downloading XRP-USD daily data...")
df = yf.download(TICKER, start=START_DATE, end=END_DATE, auto_adjust=True, progress=False)
if df.empty:
    raise RuntimeError("No data downloaded. Check ticker or internet connectivity.")

# Use only the 'Close' column for a clean baseline.
df = df[['Close']].dropna()
df.rename(columns={'Close': 'close'}, inplace=True)

print(df.tail())

# -----------------------------
# 4) Scale & create sequences
# -----------------------------
scaler = MinMaxScaler(feature_range=(0, 1))
close_scaled = scaler.fit_transform(df[['close']].values).astype(np.float32)

def make_sequences(series, seq_len=60):
    X, y = [], []
    for i in range(seq_len, len(series)):
        X.append(series[i-seq_len:i, 0])
        y.append(series[i, 0])
    X = np.array(X)
    y = np.array(y)
    # reshape X to [samples, timesteps, features]
    X = X.reshape((X.shape[0], seq_len, 1))
    return X, y

X_all, y_all = make_sequences(close_scaled, SEQ_LEN)
print(f"All sequences: X={X_all.shape}, y={y_all.shape}")

# -----------------------------
# 5) Chronological train/val/test split
# -----------------------------
N = len(X_all)
test_size = int(math.ceil(N * TEST_RATIO))
trainval_size = N - test_size

X_trainval, y_trainval = X_all[:trainval_size], y_all[:trainval_size]
X_test, y_test = X_all[trainval_size:], y_all[trainval_size:]

# time-based validation split from the tail of trainval
val_size = int(math.ceil(len(X_trainval) * VAL_RATIO))
X_train, y_train = X_trainval[:-val_size], y_trainval[:-val_size]
X_val, y_val     = X_trainval[-val_size:],  y_trainval[-val_size:]

print(f"Train: {X_train.shape}, Val: {X_val.shape}, Test: {X_test.shape}")

# -----------------------------
# 6) Build LSTM model
# -----------------------------
def build_model(seq_len=60, lr=1e-3):
    model = keras.Sequential([
        layers.Input(shape=(seq_len, 1)),
        layers.LSTM(64, return_sequences=True),
        layers.Dropout(0.2),
        layers.LSTM(64),
        layers.Dropout(0.2),
        layers.Dense(32, activation="relu"),
        layers.Dense(1)  # linear output for regression
    ])
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=lr),
        loss="mse",
        metrics=[keras.metrics.MeanAbsoluteError(name="mae")]
    )
    return model

model = build_model(SEQ_LEN, LEARNING_RATE)
model.summary()

# -----------------------------
# 7) Callbacks: Early stopping & checkpointing
# -----------------------------
ckpt_path = os.path.join(MODEL_DIR, "best_model.h5")
callbacks = [
    keras.callbacks.ModelCheckpoint(
        ckpt_path, monitor="val_loss", save_best_only=True, verbose=1
    ),
    keras.callbacks.EarlyStopping(
        monitor="val_loss", patience=10, restore_best_weights=True, verbose=1
    ),
    keras.callbacks.ReduceLROnPlateau(
        monitor="val_loss", factor=0.5, patience=5, min_lr=1e-6, verbose=1
    )
]

# -----------------------------
# 8) Train
# -----------------------------
history = model.fit(
    X_train, y_train,
    validation_data=(X_val, y_val),
    epochs=EPOCHS,
    batch_size=BATCH_SIZE,
    shuffle=False,   # very important for time series
    callbacks=callbacks,
    verbose=1
)

# Save final model (though best is already checkpointed)
final_model_path = os.path.join(MODEL_DIR, "final_model.keras")
model.save(final_model_path)


# Save scaler for later inference
scaler_path = os.path.join(MODEL_DIR, "scaler.pkl")
joblib.dump(scaler, scaler_path)

# -----------------------------
# 9) Evaluate on test set (inverse transform)
# -----------------------------
def inverse_transform(y_scaled):
    # expects shape (n,) or (n,1)
    y_scaled = np.array(y_scaled).reshape(-1, 1)
    return scaler.inverse_transform(y_scaled).ravel()

y_test_pred_scaled = model.predict(X_test, verbose=0).ravel()
y_test_true = inverse_transform(y_test)
y_test_pred = inverse_transform(y_test_pred_scaled)

mae = mean_absolute_error(y_test_true, y_test_pred)
mse = mean_squared_error(y_test_true, y_test_pred)
rmse = np.sqrt(mse)  # manual RMSE
mape = np.mean(np.abs((y_test_true - y_test_pred) / (y_test_true + 1e-8))) * 100


metrics = {"MAE": float(mae), "RMSE": float(rmse), "MAPE_%": float(mape)}
print("Test metrics:", metrics)

with open(os.path.join(MODEL_DIR, "metrics.txt"), "w") as f:
    f.write(json.dumps(metrics, indent=2))

# -----------------------------
# 10) Plots
# -----------------------------
plt.figure()
plt.plot(y_test_true, label="True (Close)")
plt.plot(y_test_pred, label="Predicted (Close)")
plt.title("XRP Close — Test set")
plt.xlabel("Days (test period)")
plt.ylabel("Price (USD)")
plt.legend()
plt.tight_layout()
plt.savefig(os.path.join(MODEL_DIR, "test_pred_vs_true.png"), dpi=150)

# Training curves
plt.figure()
plt.plot(history.history["loss"], label="train_loss")
plt.plot(history.history["val_loss"], label="val_loss")
plt.title("Training Loss (MSE)")
plt.xlabel("Epoch")
plt.ylabel("MSE")
plt.legend()
plt.tight_layout()
plt.savefig(os.path.join(MODEL_DIR, "learning_curves.png"), dpi=150)

print("Artifacts saved to:", os.path.abspath(MODEL_DIR))

# -----------------------------
# 11) Naive 7-day recursive forecast (demo)
# -----------------------------
# Use the last SEQ_LEN days of the WHOLE scaled series as the seed.
last_window = close_scaled[-SEQ_LEN:, 0].reshape(1, SEQ_LEN, 1)
future_scaled = []
window = last_window.copy()

for step in range(7):
    pred_scaled = model.predict(window, verbose=0)[0, 0]
    future_scaled.append(pred_scaled)
    # slide window: drop first, append pred
    new_seq = np.append(window[0, 1:, 0], pred_scaled).reshape(1, SEQ_LEN, 1)
    window = new_seq

future_prices = inverse_transform(future_scaled)

# Save a small CSV of the 7-day forecast (no dates attached—just next 7 trading days)
forecast_df = pd.DataFrame({"day_ahead": np.arange(1, 8), "pred_close_usd": future_prices})
forecast_path = os.path.join(MODEL_DIR, "forecast_next_7_days.csv")
forecast_df.to_csv(forecast_path, index=False)
print(f"Saved 7-day forecast to: {forecast_path}")

plt.figure()
plt.plot(forecast_df["day_ahead"], forecast_df["pred_close_usd"], marker="o")
plt.title("Naive 7-Day Recursive Forecast (Close)")
plt.xlabel("Days ahead")
plt.ylabel("Price (USD)")
plt.tight_layout()
plt.savefig(os.path.join(MODEL_DIR, "forecast_plot.png"), dpi=150)

print("Done.")
