import json
import random
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.linear_model import LinearRegression

import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Input, SimpleRNN, GRU, LSTM, Dense, Dropout, Bidirectional
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau


# =====================================================
# 1. Reproducibility
# =====================================================

SEED = 42

random.seed(SEED)
np.random.seed(SEED)
tf.random.set_seed(SEED)


# =====================================================
# 2. Folder and file settings
# =====================================================

BASE_DIR = Path(
    r"C:\Users\ASUS\Documents\Codex\2026-06-23\files-mentioned-by-the-user-final\outputs\kie4031_stock_rnn"
)

DATA_DIR = BASE_DIR / "data"

CSV_PATH = DATA_DIR / "1155_KL_2010-01-01_2024-12-31.csv"

OUTPUT_DIR = BASE_DIR / "feature_model_outputs_1155_fixed"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# =====================================================
# 3. Model settings
# =====================================================

TICKER = "1155.KL"
COMPANY = "Malayan Banking Berhad"

LOOKBACK_DAYS = 60

# 1 = next trading day prediction
# 5 = 5 trading days ahead prediction
PREDICTION_HORIZON_DAYS = 5

TRAIN_RATIO = 0.8
EPOCHS = 120
BATCH_SIZE = 32
VALIDATION_SPLIT = 0.2


# =====================================================
# 4. Load CSV
# =====================================================

print("=" * 70)
print("Reading CSV from:")
print(CSV_PATH)
print("=" * 70)

if not CSV_PATH.exists():
    raise FileNotFoundError(
        f"Cannot find CSV file:\n{CSV_PATH}\n\n"
        "Please make sure the CSV is inside the data folder."
    )

df = pd.read_csv(CSV_PATH)

print("\nOriginal columns:")
print(df.columns.tolist())

required_cols = ["Date", "Open", "High", "Low", "Close", "Adj Close", "Volume"]

missing_cols = [col for col in required_cols if col not in df.columns]

if missing_cols:
    raise ValueError(
        f"Missing required columns: {missing_cols}\n"
        f"Available columns: {df.columns.tolist()}"
    )


# =====================================================
# 5. Clean data
# =====================================================

df["Date"] = pd.to_datetime(df["Date"], errors="coerce")

for col in ["Open", "High", "Low", "Close", "Adj Close", "Volume"]:
    df[col] = pd.to_numeric(df[col], errors="coerce")

df = df[required_cols].dropna()
df = df.sort_values("Date").reset_index(drop=True)

df = df[df["Adj Close"] > 0].reset_index(drop=True)

print("\nCleaned data preview:")
print(df.head())

print("\nCleaned data ending:")
print(df.tail())

print("\nDataset information:")
print(f"Ticker: {TICKER}")
print(f"Company: {COMPANY}")
print(f"Start date: {df['Date'].min()}")
print(f"End date:   {df['Date'].max()}")
print(f"Rows after cleaning: {len(df)}")


# =====================================================
# 6. Technical indicator functions
# =====================================================

def compute_rsi(series, window=14):
    delta = series.diff()

    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)

    avg_gain = gain.rolling(window=window).mean()
    avg_loss = loss.rolling(window=window).mean()

    rs = avg_gain / (avg_loss + 1e-8)

    rsi = 100 - (100 / (1 + rs))

    return rsi


def compute_macd(series, fast=12, slow=26, signal=9):
    ema_fast = series.ewm(span=fast, adjust=False).mean()
    ema_slow = series.ewm(span=slow, adjust=False).mean()

    macd = ema_fast - ema_slow
    macd_signal = macd.ewm(span=signal, adjust=False).mean()
    macd_hist = macd - macd_signal

    return macd, macd_signal, macd_hist


def unique_list(items):
    seen = set()
    output = []

    for item in items:
        if item not in seen:
            output.append(item)
            seen.add(item)

    return output


# =====================================================
# 7. Feature engineering
# =====================================================

df["Current_Price"] = df["Adj Close"]

df["Log_Price"] = np.log(df["Adj Close"])
df["Log_Return"] = df["Log_Price"].diff()

df["Daily_Return"] = df["Adj Close"].pct_change()

df["HL_Range"] = (df["High"] - df["Low"]) / df["Close"]
df["OC_Change"] = (df["Close"] - df["Open"]) / df["Open"]

df["Volume_Change"] = df["Volume"].pct_change()
df["Log_Volume"] = np.log1p(df["Volume"])

# Moving averages
df["MA_5"] = df["Adj Close"].rolling(window=5).mean()
df["MA_10"] = df["Adj Close"].rolling(window=10).mean()
df["MA_20"] = df["Adj Close"].rolling(window=20).mean()
df["MA_60"] = df["Adj Close"].rolling(window=60).mean()

# Price relative to moving averages
df["Price_to_MA_5"] = df["Adj Close"] / df["MA_5"] - 1
df["Price_to_MA_10"] = df["Adj Close"] / df["MA_10"] - 1
df["Price_to_MA_20"] = df["Adj Close"] / df["MA_20"] - 1
df["Price_to_MA_60"] = df["Adj Close"] / df["MA_60"] - 1

# Rolling volatility
df["Volatility_5"] = df["Log_Return"].rolling(window=5).std()
df["Volatility_10"] = df["Log_Return"].rolling(window=10).std()
df["Volatility_20"] = df["Log_Return"].rolling(window=20).std()
df["Volatility_60"] = df["Log_Return"].rolling(window=60).std()

# Momentum
df["Momentum_5"] = df["Adj Close"] / df["Adj Close"].shift(5) - 1
df["Momentum_10"] = df["Adj Close"] / df["Adj Close"].shift(10) - 1
df["Momentum_20"] = df["Adj Close"] / df["Adj Close"].shift(20) - 1

# RSI
df["RSI_14"] = compute_rsi(df["Adj Close"], window=14)

# MACD
df["MACD"], df["MACD_Signal"], df["MACD_Hist"] = compute_macd(df["Adj Close"])

# Bollinger Bands
df["BB_Middle"] = df["Adj Close"].rolling(window=20).mean()
df["BB_Std"] = df["Adj Close"].rolling(window=20).std()
df["BB_Upper"] = df["BB_Middle"] + 2 * df["BB_Std"]
df["BB_Lower"] = df["BB_Middle"] - 2 * df["BB_Std"]
df["BB_Width"] = (df["BB_Upper"] - df["BB_Lower"]) / df["BB_Middle"]
df["BB_Position"] = (df["Adj Close"] - df["BB_Lower"]) / ((df["BB_Upper"] - df["BB_Lower"]) + 1e-8)

# Calendar features
df["Day_Of_Week"] = df["Date"].dt.dayofweek
df["Month"] = df["Date"].dt.month

df["Day_Sin"] = np.sin(2 * np.pi * df["Day_Of_Week"] / 5)
df["Day_Cos"] = np.cos(2 * np.pi * df["Day_Of_Week"] / 5)

df["Month_Sin"] = np.sin(2 * np.pi * df["Month"] / 12)
df["Month_Cos"] = np.cos(2 * np.pi * df["Month"] / 12)


# =====================================================
# 8. Prediction target
# =====================================================

df["Future_Price"] = df["Adj Close"].shift(-PREDICTION_HORIZON_DAYS)

df["Future_Log_Return"] = np.log(df["Future_Price"] / df["Adj Close"])

df["Persistence_Price"] = df["Adj Close"]


# =====================================================
# 9. Select features
# =====================================================

feature_cols = [
    "Open",
    "High",
    "Low",
    "Close",
    "Adj Close",
    "Log_Return",
    "Daily_Return",
    "HL_Range",
    "OC_Change",
    "Volume_Change",
    "Log_Volume",
    "Price_to_MA_5",
    "Price_to_MA_10",
    "Price_to_MA_20",
    "Price_to_MA_60",
    "Volatility_5",
    "Volatility_10",
    "Volatility_20",
    "Volatility_60",
    "Momentum_5",
    "Momentum_10",
    "Momentum_20",
    "RSI_14",
    "MACD",
    "MACD_Signal",
    "MACD_Hist",
    "BB_Width",
    "BB_Position",
    "Day_Sin",
    "Day_Cos",
    "Month_Sin",
    "Month_Cos"
]

target_col = "Future_Log_Return"

needed_cols = unique_list([
    "Date",
    "Current_Price",
    "Future_Price",
    "Persistence_Price",
    target_col
] + feature_cols)

model_df = df[needed_cols].replace([np.inf, -np.inf], np.nan).dropna().reset_index(drop=True)

model_df = model_df.loc[:, ~model_df.columns.duplicated()].copy()

print("\nModel dataframe preview:")
print(model_df.head())

print("\nModel dataframe ending:")
print(model_df.tail())

print("\nFeature columns used:")
for i, col in enumerate(feature_cols, start=1):
    print(f"{i}. {col}")

print("\nTarget:")
print(target_col)

print("\nModel dataframe rows:", len(model_df))


# =====================================================
# 10. Chronological train-test split
# =====================================================

train_size = int(len(model_df) * TRAIN_RATIO)

train_df = model_df.iloc[:train_size].reset_index(drop=True)

# For inclusive sequence:
# First test sample needs LOOKBACK_DAYS-1 previous rows plus current test row.
test_sequence_start = train_size - LOOKBACK_DAYS + 1

if test_sequence_start < 0:
    raise ValueError("Not enough data for the selected LOOKBACK_DAYS.")

test_df_for_sequence = model_df.iloc[test_sequence_start:].reset_index(drop=True)
test_info_df = model_df.iloc[train_size:].reset_index(drop=True)

print("\nTrain-test split:")
print(f"Training rows: {len(train_df)}")
print(f"Testing rows:  {len(test_info_df)}")
print(f"Test start date: {test_info_df['Date'].iloc[0]}")
print(f"Test end date:   {test_info_df['Date'].iloc[-1]}")


# =====================================================
# 11. Scaling
# =====================================================

feature_scaler = StandardScaler()
target_scaler = StandardScaler()

X_train_raw = train_df[feature_cols].values
y_train_raw = train_df[target_col].values.reshape(-1, 1)

X_test_raw = test_df_for_sequence[feature_cols].values
y_test_raw_with_lookback = test_df_for_sequence[target_col].values.reshape(-1, 1)

X_train_scaled = feature_scaler.fit_transform(X_train_raw)
y_train_scaled = target_scaler.fit_transform(y_train_raw).flatten()

X_test_scaled = feature_scaler.transform(X_test_raw)
y_test_scaled_with_lookback = target_scaler.transform(y_test_raw_with_lookback).flatten()


# =====================================================
# 12. Create sequences
# =====================================================

def create_sequences_including_current_day(X_scaled, y_scaled, lookback):
    X_seq = []
    y_seq = []

    for i in range(lookback - 1, len(X_scaled)):
        X_seq.append(X_scaled[i - lookback + 1:i + 1, :])
        y_seq.append(y_scaled[i])

    return np.array(X_seq), np.array(y_seq)


X_train_seq, y_train_seq = create_sequences_including_current_day(
    X_train_scaled,
    y_train_scaled,
    LOOKBACK_DAYS
)

X_test_seq, y_test_seq = create_sequences_including_current_day(
    X_test_scaled,
    y_test_scaled_with_lookback,
    LOOKBACK_DAYS
)

print("\nSequence shapes:")
print("X_train_seq:", X_train_seq.shape)
print("y_train_seq:", y_train_seq.shape)
print("X_test_seq:", X_test_seq.shape)
print("y_test_seq:", y_test_seq.shape)
print("test_info_df:", test_info_df.shape)

if len(X_test_seq) != len(test_info_df):
    raise ValueError(
        f"Sequence alignment error: X_test_seq has {len(X_test_seq)} rows, "
        f"but test_info_df has {len(test_info_df)} rows."
    )


# =====================================================
# 13. Helper functions
# =====================================================

def inverse_target(values_scaled):
    values_scaled = np.array(values_scaled).reshape(-1, 1)
    return target_scaler.inverse_transform(values_scaled).flatten()


def future_return_to_price(current_price_array, predicted_future_log_return):
    current_price_array = np.asarray(current_price_array).reshape(-1)
    predicted_future_log_return = np.asarray(predicted_future_log_return).reshape(-1)

    if current_price_array.shape[0] != predicted_future_log_return.shape[0]:
        raise ValueError(
            f"Shape mismatch: current_price has shape {current_price_array.shape}, "
            f"predicted_return has shape {predicted_future_log_return.shape}"
        )

    return current_price_array * np.exp(predicted_future_log_return)


def calculate_metrics(actual, predicted):
    actual = np.array(actual).reshape(-1)
    predicted = np.array(predicted).reshape(-1)

    rmse = np.sqrt(mean_squared_error(actual, predicted))
    mae = mean_absolute_error(actual, predicted)

    epsilon = 1e-8
    mape = np.mean(
        np.abs((actual - predicted) / np.maximum(np.abs(actual), epsilon))
    ) * 100

    r2 = r2_score(actual, predicted)

    return {
        "RMSE": rmse,
        "MAE": mae,
        "MAPE_percent": mape,
        "R2": r2
    }


def directional_accuracy(actual_return, predicted_return):
    actual_return = np.array(actual_return).reshape(-1)
    predicted_return = np.array(predicted_return).reshape(-1)

    actual_direction = np.sign(actual_return)
    predicted_direction = np.sign(predicted_return)

    return np.mean(actual_direction == predicted_direction) * 100


def build_model(model_type, input_shape):
    model = Sequential()
    model.add(Input(shape=input_shape))

    if model_type == "RNN":
        model.add(SimpleRNN(64, return_sequences=False))

    elif model_type == "GRU":
        model.add(GRU(64, return_sequences=True))
        model.add(Dropout(0.2))
        model.add(GRU(32, return_sequences=False))

    elif model_type == "BiGRU":
        model.add(Bidirectional(GRU(64, return_sequences=True)))
        model.add(Dropout(0.2))
        model.add(Bidirectional(GRU(32, return_sequences=False)))

    elif model_type == "LSTM":
        model.add(LSTM(64, return_sequences=True))
        model.add(Dropout(0.2))
        model.add(LSTM(32, return_sequences=False))

    else:
        raise ValueError("model_type must be RNN, GRU, BiGRU, or LSTM")

    model.add(Dropout(0.2))
    model.add(Dense(32, activation="relu"))
    model.add(Dropout(0.1))
    model.add(Dense(1))

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=0.0005),
        loss=tf.keras.losses.Huber(delta=1.0),
        metrics=["mse"]
    )

    return model


# =====================================================
# 14. Prepare actual test values
# =====================================================

actual_future_price = test_info_df["Future_Price"].values.reshape(-1)
current_price = test_info_df["Current_Price"].values.reshape(-1)
actual_future_log_return = test_info_df[target_col].values.reshape(-1)
test_dates = test_info_df["Date"].values

persistence_price_pred = test_info_df["Persistence_Price"].values.reshape(-1)
persistence_return_pred = np.zeros_like(actual_future_log_return)

print("\nShape check:")
print("actual_future_price:", actual_future_price.shape)
print("current_price:", current_price.shape)
print("actual_future_log_return:", actual_future_log_return.shape)
print("persistence_price_pred:", persistence_price_pred.shape)


# =====================================================
# 15. Baseline 1: Mean return baseline
# =====================================================

train_mean_future_log_return = train_df[target_col].mean()

mean_return_pred = np.full_like(actual_future_log_return, train_mean_future_log_return)
mean_price_pred = future_return_to_price(current_price, mean_return_pred)


# =====================================================
# 16. Baseline 2: Persistence baseline
# =====================================================

# Persistence means future price = current price.


# =====================================================
# 17. Baseline 3: Linear Regression
# =====================================================

X_train_linear = X_train_seq.reshape(X_train_seq.shape[0], -1)
X_test_linear = X_test_seq.reshape(X_test_seq.shape[0], -1)

linear_model = LinearRegression()
linear_model.fit(X_train_linear, y_train_seq)

linear_pred_scaled = linear_model.predict(X_test_linear)
linear_return_pred = inverse_target(linear_pred_scaled)
linear_price_pred = future_return_to_price(current_price, linear_return_pred)


# =====================================================
# 18. Train RNN-based models
# =====================================================

models_to_train = ["RNN", "GRU", "BiGRU", "LSTM"]

price_predictions = {
    "Actual": actual_future_price,
    "Mean_Return": mean_price_pred,
    "Persistence": persistence_price_pred,
    "Linear": linear_price_pred
}

return_predictions = {
    "Actual_Return": actual_future_log_return,
    "Mean_Return": mean_return_pred,
    "Persistence": persistence_return_pred,
    "Linear": linear_return_pred
}

history_records = {}

input_shape = (X_train_seq.shape[1], X_train_seq.shape[2])

for model_name in models_to_train:
    print("\n" + "=" * 70)
    print(f"Training {model_name} model...")
    print("=" * 70)

    model = build_model(model_name, input_shape)

    early_stop = EarlyStopping(
        monitor="val_loss",
        patience=15,
        restore_best_weights=True
    )

    reduce_lr = ReduceLROnPlateau(
        monitor="val_loss",
        factor=0.5,
        patience=5,
        min_lr=1e-6,
        verbose=1
    )

    history = model.fit(
        X_train_seq,
        y_train_seq,
        validation_split=VALIDATION_SPLIT,
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        callbacks=[early_stop, reduce_lr],
        verbose=1,
        shuffle=False
    )

    pred_scaled = model.predict(X_test_seq).flatten()
    pred_return = inverse_target(pred_scaled)
    pred_price = future_return_to_price(current_price, pred_return)

    price_predictions[model_name] = pred_price
    return_predictions[model_name] = pred_return
    history_records[model_name] = history.history

    model_path = OUTPUT_DIR / f"{model_name}_feature_model.keras"
    model.save(str(model_path))

    print(f"{model_name} model saved to:")
    print(model_path)


# =====================================================
# 19. Metrics table
# =====================================================

metrics_list = []

for model_name, pred_price in price_predictions.items():
    if model_name == "Actual":
        continue

    metric_result = calculate_metrics(actual_future_price, pred_price)

    pred_return = return_predictions[model_name]
    dir_acc = directional_accuracy(actual_future_log_return, pred_return)

    metrics_list.append({
        "Model": model_name,
        "RMSE": metric_result["RMSE"],
        "MAE": metric_result["MAE"],
        "MAPE_percent": metric_result["MAPE_percent"],
        "R2": metric_result["R2"],
        "Directional_Accuracy_percent": dir_acc
    })

metrics_df = pd.DataFrame(metrics_list)
metrics_df = metrics_df.sort_values("RMSE").reset_index(drop=True)

print("\n" + "=" * 70)
print("Final metrics:")
print("=" * 70)
print(metrics_df)

metrics_path = OUTPUT_DIR / "metrics_feature_model.csv"
metrics_df.to_csv(metrics_path, index=False)

print("\nMetrics saved to:")
print(metrics_path)


# =====================================================
# 20. Identify best models
# =====================================================

best_overall_model = metrics_df.iloc[0]["Model"]

best_recurrent_candidates = metrics_df[
    metrics_df["Model"].isin(["RNN", "GRU", "BiGRU", "LSTM"])
]

best_recurrent_model = best_recurrent_candidates.iloc[0]["Model"]

print("\nBest overall model by RMSE:", best_overall_model)
print("Best RNN-based model by RMSE:", best_recurrent_model)


# =====================================================
# 21. Save test predictions
# =====================================================

results_df = pd.DataFrame({
    "Date": pd.to_datetime(test_dates),
    "Current_Price": current_price,
    "Actual_Future_Price": actual_future_price,
    "Actual_Future_Log_Return": actual_future_log_return,
    "Mean_Return": mean_price_pred,
    "Persistence": persistence_price_pred,
    "Linear": linear_price_pred,
    "RNN": price_predictions["RNN"],
    "GRU": price_predictions["GRU"],
    "BiGRU": price_predictions["BiGRU"],
    "LSTM": price_predictions["LSTM"],
    "Linear_Predicted_Return": linear_return_pred,
    "RNN_Predicted_Return": return_predictions["RNN"],
    "GRU_Predicted_Return": return_predictions["GRU"],
    "BiGRU_Predicted_Return": return_predictions["BiGRU"],
    "LSTM_Predicted_Return": return_predictions["LSTM"]
})

predictions_path = OUTPUT_DIR / "test_predictions_feature_model.csv"
results_df.to_csv(predictions_path, index=False)

print("\nTest predictions saved to:")
print(predictions_path)


# =====================================================
# 22. Plot 1: All models actual vs predicted
# =====================================================

plt.figure(figsize=(14, 6))

plt.plot(results_df["Date"], results_df["Actual_Future_Price"], label="Actual", linewidth=2)
plt.plot(results_df["Date"], results_df["RNN"], label="RNN")
plt.plot(results_df["Date"], results_df["GRU"], label="GRU")
plt.plot(results_df["Date"], results_df["BiGRU"], label="BiGRU")
plt.plot(results_df["Date"], results_df["LSTM"], label="LSTM")
plt.plot(results_df["Date"], results_df["Persistence"], label="Persistence", linestyle="--")
plt.plot(results_df["Date"], results_df["Linear"], label="Linear", linestyle="--")

plt.title(
    f"{TICKER} {PREDICTION_HORIZON_DAYS}-Day Ahead Stock Price Prediction: "
    "Actual vs Predicted"
)
plt.xlabel("Date")
plt.ylabel("Adjusted Close Price (RM)")
plt.legend()
plt.tight_layout()

plot_path = OUTPUT_DIR / "actual_vs_predicted_all_models_feature.png"
plt.savefig(plot_path, dpi=300)
plt.show()

print("\nSaved plot:")
print(plot_path)


# =====================================================
# 23. Plot 2: Main model comparison
# =====================================================

plt.figure(figsize=(14, 6))

plt.plot(results_df["Date"], results_df["Actual_Future_Price"], label="Actual", linewidth=2)
plt.plot(
    results_df["Date"],
    results_df[best_recurrent_model],
    label=f"Best RNN-Based Model: {best_recurrent_model}"
)
plt.plot(results_df["Date"], results_df["Persistence"], label="Persistence", linestyle="--")
plt.plot(results_df["Date"], results_df["Linear"], label="Linear", linestyle="--")

plt.title(
    f"{TICKER} {PREDICTION_HORIZON_DAYS}-Day Ahead Stock Price Prediction: "
    "Main Model Comparison"
)
plt.xlabel("Date")
plt.ylabel("Adjusted Close Price (RM)")
plt.legend()
plt.tight_layout()

plot_path = OUTPUT_DIR / "main_model_comparison_feature.png"
plt.savefig(plot_path, dpi=300)
plt.show()

print("\nSaved plot:")
print(plot_path)


# =====================================================
# 24. Plot 3: Last 6 months zoom
# =====================================================

last_6m_df = results_df.tail(126)

plt.figure(figsize=(14, 6))

plt.plot(last_6m_df["Date"], last_6m_df["Actual_Future_Price"], label="Actual", linewidth=2)
plt.plot(last_6m_df["Date"], last_6m_df[best_recurrent_model], label=best_recurrent_model)
plt.plot(last_6m_df["Date"], last_6m_df["Persistence"], label="Persistence", linestyle="--")
plt.plot(last_6m_df["Date"], last_6m_df["Linear"], label="Linear", linestyle="--")

plt.title(
    f"{TICKER} {PREDICTION_HORIZON_DAYS}-Day Ahead Prediction: Last 6 Months"
)
plt.xlabel("Date")
plt.ylabel("Adjusted Close Price (RM)")
plt.legend()
plt.tight_layout()

plot_path = OUTPUT_DIR / "actual_vs_predicted_zoom_6m_feature.png"
plt.savefig(plot_path, dpi=300)
plt.show()

print("\nSaved plot:")
print(plot_path)


# =====================================================
# 25. Plot 4: Training loss for each RNN-based model
# =====================================================

for model_name, history in history_records.items():
    plt.figure(figsize=(10, 5))

    if "loss" in history:
        plt.plot(history["loss"], label="Training Loss")

    if "val_loss" in history:
        plt.plot(history["val_loss"], label="Validation Loss")

    plt.title(f"{model_name} Training and Validation Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Huber Loss")
    plt.legend()
    plt.tight_layout()

    plot_path = OUTPUT_DIR / f"{model_name}_training_loss_feature.png"
    plt.savefig(plot_path, dpi=300)
    plt.show()

    print("\nSaved plot:")
    print(plot_path)


# =====================================================
# 26. Plot 5: RMSE comparison
# =====================================================

metrics_without_mean = metrics_df[metrics_df["Model"] != "Mean_Return"].copy()

plt.figure(figsize=(10, 5))

plt.bar(metrics_without_mean["Model"], metrics_without_mean["RMSE"])

plt.title("Model Comparison Based on RMSE")
plt.xlabel("Model")
plt.ylabel("RMSE")
plt.xticks(rotation=30)
plt.tight_layout()

plot_path = OUTPUT_DIR / "rmse_comparison_feature.png"
plt.savefig(plot_path, dpi=300)
plt.show()

print("\nSaved plot:")
print(plot_path)


# =====================================================
# 27. Plot 6: MAE comparison
# =====================================================

plt.figure(figsize=(10, 5))

plt.bar(metrics_without_mean["Model"], metrics_without_mean["MAE"])

plt.title("Model Comparison Based on MAE")
plt.xlabel("Model")
plt.ylabel("MAE")
plt.xticks(rotation=30)
plt.tight_layout()

plot_path = OUTPUT_DIR / "mae_comparison_feature.png"
plt.savefig(plot_path, dpi=300)
plt.show()

print("\nSaved plot:")
print(plot_path)


# =====================================================
# 28. Plot 7: MAPE comparison
# =====================================================

plt.figure(figsize=(10, 5))

plt.bar(metrics_without_mean["Model"], metrics_without_mean["MAPE_percent"])

plt.title("Model Comparison Based on MAPE")
plt.xlabel("Model")
plt.ylabel("MAPE (%)")
plt.xticks(rotation=30)
plt.tight_layout()

plot_path = OUTPUT_DIR / "mape_comparison_feature.png"
plt.savefig(plot_path, dpi=300)
plt.show()

print("\nSaved plot:")
print(plot_path)


# =====================================================
# 29. Plot 8: Directional accuracy comparison
# =====================================================

plt.figure(figsize=(10, 5))

plt.bar(metrics_without_mean["Model"], metrics_without_mean["Directional_Accuracy_percent"])

plt.title("Model Comparison Based on Directional Accuracy")
plt.xlabel("Model")
plt.ylabel("Directional Accuracy (%)")
plt.xticks(rotation=30)
plt.tight_layout()

plot_path = OUTPUT_DIR / "directional_accuracy_comparison_feature.png"
plt.savefig(plot_path, dpi=300)
plt.show()

print("\nSaved plot:")
print(plot_path)


# =====================================================
# 30. Plot 9: Residual plot for best RNN-based model
# =====================================================

residual = results_df["Actual_Future_Price"] - results_df[best_recurrent_model]

plt.figure(figsize=(14, 5))

plt.plot(results_df["Date"], residual)
plt.axhline(0, linestyle="--")

plt.title(f"Residual Plot: Actual - {best_recurrent_model} Prediction")
plt.xlabel("Date")
plt.ylabel("Prediction Error (RM)")
plt.tight_layout()

plot_path = OUTPUT_DIR / f"{best_recurrent_model}_residual_plot_feature.png"
plt.savefig(plot_path, dpi=300)
plt.show()

print("\nSaved plot:")
print(plot_path)


# =====================================================
# 31. Save training history
# =====================================================

for model_name, history in history_records.items():
    history_df = pd.DataFrame(history)

    history_path = OUTPUT_DIR / f"{model_name}_training_history_feature.csv"
    history_df.to_csv(history_path, index=False)

    print("\nSaved training history:")
    print(history_path)


# =====================================================
# 32. Save feature list
# =====================================================

feature_list_path = OUTPUT_DIR / "feature_list.txt"

with open(feature_list_path, "w", encoding="utf-8") as f:
    f.write("Features used in the model:\n\n")

    for col in feature_cols:
        f.write(f"- {col}\n")

print("\nFeature list saved to:")
print(feature_list_path)


# =====================================================
# 33. Save run summary
# =====================================================

run_summary = {
    "ticker": TICKER,
    "company": COMPANY,
    "source_csv": str(CSV_PATH),
    "output_folder": str(OUTPUT_DIR),
    "rows_after_feature_engineering": int(len(model_df)),
    "date_start": str(model_df["Date"].min().date()),
    "date_end": str(model_df["Date"].max().date()),
    "lookback_days": LOOKBACK_DAYS,
    "prediction_horizon_days": PREDICTION_HORIZON_DAYS,
    "train_ratio": TRAIN_RATIO,
    "train_samples": int(len(X_train_seq)),
    "test_samples": int(len(X_test_seq)),
    "target": "Future_Log_Return",
    "price_reconstruction": "Predicted future price = current price × exp(predicted future log return)",
    "features_used": feature_cols,
    "models_tested": [
        "Mean_Return",
        "Persistence",
        "Linear",
        "RNN",
        "GRU",
        "BiGRU",
        "LSTM"
    ],
    "best_overall_model_by_rmse": best_overall_model,
    "best_recurrent_model_by_rmse": best_recurrent_model,
    "metrics": metrics_df.to_dict(orient="records")
}

summary_path = OUTPUT_DIR / "run_summary_feature_model.json"

with open(summary_path, "w", encoding="utf-8") as f:
    json.dump(run_summary, f, indent=4)

print("\nRun summary saved to:")
print(summary_path)


# =====================================================
# 34. Final message
# =====================================================

print("\n" + "=" * 70)
print("DONE")
print("=" * 70)

print("CSV used:")
print(CSV_PATH)

print("\nOutput folder:")
print(OUTPUT_DIR)

print("\nBest overall model by RMSE:")
print(best_overall_model)

print("\nBest RNN-based model by RMSE:")
print(best_recurrent_model)

print("\nMetrics:")
print(metrics_df)

print("\nImportant note:")
print(
    "If Persistence still wins, it is acceptable. "
    "Explain in the report that stock price prediction is difficult and "
    "the previous price is already a very strong baseline."
)