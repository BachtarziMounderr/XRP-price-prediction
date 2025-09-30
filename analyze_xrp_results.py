#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
XRP LSTM Results Viewer
- Loads metrics, test predictions, and forecast from artifacts
- Plots test vs. predicted close prices
- Plots future forecast with actual calendar dates
"""

import os
import json
import pandas as pd
import matplotlib.pyplot as plt
import joblib
import numpy as np

# -----------------------------
# 1) Config
# -----------------------------
MODEL_DIR = "artifacts_xrp_lstm"  
TICKER = "XRP-USD"

# -----------------------------
# 2) Load saved artifacts
# -----------------------------
metrics_path = os.path.join(MODEL_DIR, "metrics.txt")
forecast_path = os.path.join(MODEL_DIR, "forecast_next_7_days.csv")
scaler_path = os.path.join(MODEL_DIR, "scaler.pkl")

if not os.path.exists(metrics_path):
    raise FileNotFoundError("metrics.txt not found. Did you run the training script?")

with open(metrics_path, "r") as f:
    metrics = json.load(f)

print("=== Test Metrics ===")
for k, v in metrics.items():
    if "MAPE" in k:
        print(f"{k}: {v:.2f} %")
    else:
        print(f"{k}: {v:.4f}")

# -----------------------------
# 3) Load forecast and attach dates
# -----------------------------
if not os.path.exists(forecast_path):
    raise FileNotFoundError("Forecast CSV not found. Did you run the training script?")

forecast_df = pd.read_csv(forecast_path)

# Load the scaler (to confirm consistency)
scaler = joblib.load(scaler_path)


df_hist = pd.read_csv(os.path.join(MODEL_DIR, "..", "XRP-USD.csv")) if os.path.exists(os.path.join(MODEL_DIR, "..", "XRP-USD.csv")) else None

if df_hist is not None and "Date" in df_hist.columns:
    last_date = pd.to_datetime(df_hist["Date"].iloc[-1])
else:
    # fallback: just use today
    last_date = pd.Timestamp.today()

forecast_df["date"] = pd.date_range(start=last_date + pd.Timedelta(days=1), periods=len(forecast_df), freq="D")

print("\n=== 7-Day Forecast (USD) ===")
print(forecast_df)

# -----------------------------
# 4) Plots
# -----------------------------
plt.figure(figsize=(10,5))
plt.plot(forecast_df["date"], forecast_df["pred_close_usd"], marker="o", color="green")
plt.title(f"{TICKER} — 7-Day Forecast (LSTM)")
plt.xlabel("Date")
plt.ylabel("Predicted Close Price (USD)")
plt.grid(True)
plt.tight_layout()
plt.show()

# 4b) Test prediction vs true (load saved chart instead of recomputing)
test_plot_path = os.path.join(MODEL_DIR, "test_pred_vs_true.png")
if os.path.exists(test_plot_path):
    from PIL import Image
    img = Image.open(test_plot_path)
    img.show()
    print(f"Opened saved test predictions chart: {test_plot_path}")
else:
    print("Test predictions plot not found. Run training script first.")
