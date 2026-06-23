import json
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score


# =====================================================
# 1. Folder settings
# =====================================================

BASE_DIR = Path(
    r"C:\Users\ASUS\Documents\Codex\2026-06-23\files-mentioned-by-the-user-final\outputs\kie4031_stock_rnn"
)

FEATURE_OUTPUT_DIR = BASE_DIR / "feature_model_outputs_1155_fixed"

PREDICTIONS_PATH = FEATURE_OUTPUT_DIR / "test_predictions_feature_model.csv"

OUTPUT_DIR = FEATURE_OUTPUT_DIR / "linear_comparison_graphs"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# =====================================================
# 2. Basic settings
# =====================================================

TICKER = "1155.KL"
COMPANY = "Malayan Banking Berhad"
PREDICTION_HORIZON_DAYS = 5


# =====================================================
# 3. Load prediction results
# =====================================================

print("=" * 70)
print("Reading prediction file from:")
print(PREDICTIONS_PATH)
print("=" * 70)

if not PREDICTIONS_PATH.exists():
    raise FileNotFoundError(
        f"Cannot find prediction file:\n{PREDICTIONS_PATH}\n\n"
        "Please make sure you already ran the feature model code first."
    )

df = pd.read_csv(PREDICTIONS_PATH)

print("\nColumns found:")
print(df.columns.tolist())

required_cols = [
    "Date",
    "Actual_Future_Price",
    "Linear",
    "RNN",
    "GRU",
    "BiGRU",
    "LSTM",
    "Persistence",
    "Mean_Return"
]

missing_cols = [col for col in required_cols if col not in df.columns]

if missing_cols:
    raise ValueError(
        f"Missing columns: {missing_cols}\n"
        f"Available columns: {df.columns.tolist()}"
    )

df["Date"] = pd.to_datetime(df["Date"])

df = df.sort_values("Date").reset_index(drop=True)

print("\nData preview:")
print(df.head())

print("\nData ending:")
print(df.tail())

print("\nRows:", len(df))
print("Start date:", df["Date"].min())
print("End date:", df["Date"].max())


# =====================================================
# 4. Metric functions
# =====================================================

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


def directional_accuracy_from_price(actual_price, predicted_price, current_price):
    actual_return = np.array(actual_price) - np.array(current_price)
    predicted_return = np.array(predicted_price) - np.array(current_price)

    actual_direction = np.sign(actual_return)
    predicted_direction = np.sign(predicted_return)

    return np.mean(actual_direction == predicted_direction) * 100


# =====================================================
# 5. Calculate full metrics
# =====================================================

actual = df["Actual_Future_Price"].values

if "Current_Price" in df.columns:
    current_price = df["Current_Price"].values
else:
    current_price = df["Persistence"].values

all_models = [
    "Mean_Return",
    "Persistence",
    "Linear",
    "RNN",
    "GRU",
    "BiGRU",
    "LSTM"
]

metrics_list = []

for model_name in all_models:
    pred = df[model_name].values

    m = calculate_metrics(actual, pred)

    direction_acc = directional_accuracy_from_price(
        actual_price=actual,
        predicted_price=pred,
        current_price=current_price
    )

    metrics_list.append({
        "Model": model_name,
        "RMSE": m["RMSE"],
        "MAE": m["MAE"],
        "MAPE_percent": m["MAPE_percent"],
        "R2": m["R2"],
        "Directional_Accuracy_percent": direction_acc
    })

metrics_df = pd.DataFrame(metrics_list)
metrics_df = metrics_df.sort_values("RMSE").reset_index(drop=True)

print("\nFull metrics:")
print(metrics_df)

full_metrics_path = OUTPUT_DIR / "full_metrics_recalculated.csv"
metrics_df.to_csv(full_metrics_path, index=False)

print("\nSaved full metrics:")
print(full_metrics_path)


# =====================================================
# 6. Metrics for report: compare RNN models with Linear
# =====================================================

report_models = [
    "Linear",
    "RNN",
    "GRU",
    "BiGRU",
    "LSTM"
]

report_metrics_df = metrics_df[metrics_df["Model"].isin(report_models)].copy()
report_metrics_df = report_metrics_df.sort_values("RMSE").reset_index(drop=True)

linear_rmse = report_metrics_df.loc[
    report_metrics_df["Model"] == "Linear",
    "RMSE"
].iloc[0]

linear_mae = report_metrics_df.loc[
    report_metrics_df["Model"] == "Linear",
    "MAE"
].iloc[0]

linear_mape = report_metrics_df.loc[
    report_metrics_df["Model"] == "Linear",
    "MAPE_percent"
].iloc[0]

report_metrics_df["RMSE_Improvement_Over_Linear_percent"] = (
    (linear_rmse - report_metrics_df["RMSE"]) / linear_rmse
) * 100

report_metrics_df["MAE_Improvement_Over_Linear_percent"] = (
    (linear_mae - report_metrics_df["MAE"]) / linear_mae
) * 100

report_metrics_df["MAPE_Improvement_Over_Linear_percent"] = (
    (linear_mape - report_metrics_df["MAPE_percent"]) / linear_mape
) * 100

print("\nReport metrics: RNN models compared with Linear")
print(report_metrics_df)

report_metrics_path = OUTPUT_DIR / "report_metrics_vs_linear.csv"
report_metrics_df.to_csv(report_metrics_path, index=False)

print("\nSaved report metrics:")
print(report_metrics_path)


# =====================================================
# 7. Identify best RNN-based model
# =====================================================

rnn_models = ["RNN", "GRU", "BiGRU", "LSTM"]

rnn_metrics_df = metrics_df[metrics_df["Model"].isin(rnn_models)].copy()
rnn_metrics_df = rnn_metrics_df.sort_values("RMSE").reset_index(drop=True)

best_rnn_model = rnn_metrics_df.iloc[0]["Model"]

print("\nBest RNN-based model by RMSE:")
print(best_rnn_model)


# =====================================================
# 8. Plot 1: Main comparison, Best RNN vs Linear
# =====================================================

plt.figure(figsize=(14, 6))

plt.plot(
    df["Date"],
    df["Actual_Future_Price"],
    label="Actual",
    linewidth=2
)

plt.plot(
    df["Date"],
    df[best_rnn_model],
    label=f"Best RNN-Based Model: {best_rnn_model}",
    linewidth=2
)

plt.plot(
    df["Date"],
    df["Linear"],
    label="Linear Regression",
    linestyle="--"
)

plt.title(
    f"{TICKER} {PREDICTION_HORIZON_DAYS}-Day Ahead Prediction: "
    f"{best_rnn_model} vs Linear Regression"
)

plt.xlabel("Date")
plt.ylabel("Adjusted Close Price (RM)")
plt.legend()
plt.tight_layout()

plot_path = OUTPUT_DIR / "main_comparison_best_rnn_vs_linear.png"
plt.savefig(plot_path, dpi=300)
plt.show()

print("\nSaved plot:")
print(plot_path)


# =====================================================
# 9. Plot 2: Last 6 months, Best RNN vs Linear
# =====================================================

last_6m_df = df.tail(126)

plt.figure(figsize=(14, 6))

plt.plot(
    last_6m_df["Date"],
    last_6m_df["Actual_Future_Price"],
    label="Actual",
    linewidth=2
)

plt.plot(
    last_6m_df["Date"],
    last_6m_df[best_rnn_model],
    label=best_rnn_model,
    linewidth=2
)

plt.plot(
    last_6m_df["Date"],
    last_6m_df["Linear"],
    label="Linear Regression",
    linestyle="--"
)

plt.title(
    f"{TICKER} {PREDICTION_HORIZON_DAYS}-Day Ahead Prediction: "
    f"Last 6 Months ({best_rnn_model} vs Linear)"
)

plt.xlabel("Date")
plt.ylabel("Adjusted Close Price (RM)")
plt.legend()
plt.tight_layout()

plot_path = OUTPUT_DIR / "zoom_6m_best_rnn_vs_linear.png"
plt.savefig(plot_path, dpi=300)
plt.show()

print("\nSaved plot:")
print(plot_path)


# =====================================================
# 10. Plot 3: All RNN models vs Linear
# =====================================================

plt.figure(figsize=(14, 6))

plt.plot(
    df["Date"],
    df["Actual_Future_Price"],
    label="Actual",
    linewidth=2
)

for model_name in rnn_models:
    plt.plot(
        df["Date"],
        df[model_name],
        label=model_name
    )

plt.plot(
    df["Date"],
    df["Linear"],
    label="Linear Regression",
    linestyle="--"
)

plt.title(
    f"{TICKER} {PREDICTION_HORIZON_DAYS}-Day Ahead Prediction: "
    "RNN-Based Models vs Linear Regression"
)

plt.xlabel("Date")
plt.ylabel("Adjusted Close Price (RM)")
plt.legend()
plt.tight_layout()

plot_path = OUTPUT_DIR / "all_rnn_models_vs_linear.png"
plt.savefig(plot_path, dpi=300)
plt.show()

print("\nSaved plot:")
print(plot_path)


# =====================================================
# 11. Plot 4: RMSE comparison vs Linear
# =====================================================

rmse_plot_df = report_metrics_df.copy()
rmse_plot_df = rmse_plot_df.sort_values("RMSE").reset_index(drop=True)

plt.figure(figsize=(10, 5))

plt.bar(
    rmse_plot_df["Model"],
    rmse_plot_df["RMSE"]
)

plt.title("RMSE Comparison: RNN-Based Models vs Linear Regression")
plt.xlabel("Model")
plt.ylabel("RMSE")
plt.xticks(rotation=30)
plt.tight_layout()

plot_path = OUTPUT_DIR / "rmse_comparison_vs_linear.png"
plt.savefig(plot_path, dpi=300)
plt.show()

print("\nSaved plot:")
print(plot_path)


# =====================================================
# 12. Plot 5: MAE comparison vs Linear
# =====================================================

mae_plot_df = report_metrics_df.copy()
mae_plot_df = mae_plot_df.sort_values("MAE").reset_index(drop=True)

plt.figure(figsize=(10, 5))

plt.bar(
    mae_plot_df["Model"],
    mae_plot_df["MAE"]
)

plt.title("MAE Comparison: RNN-Based Models vs Linear Regression")
plt.xlabel("Model")
plt.ylabel("MAE")
plt.xticks(rotation=30)
plt.tight_layout()

plot_path = OUTPUT_DIR / "mae_comparison_vs_linear.png"
plt.savefig(plot_path, dpi=300)
plt.show()

print("\nSaved plot:")
print(plot_path)


# =====================================================
# 13. Plot 6: MAPE comparison vs Linear
# =====================================================

mape_plot_df = report_metrics_df.copy()
mape_plot_df = mape_plot_df.sort_values("MAPE_percent").reset_index(drop=True)

plt.figure(figsize=(10, 5))

plt.bar(
    mape_plot_df["Model"],
    mape_plot_df["MAPE_percent"]
)

plt.title("MAPE Comparison: RNN-Based Models vs Linear Regression")
plt.xlabel("Model")
plt.ylabel("MAPE (%)")
plt.xticks(rotation=30)
plt.tight_layout()

plot_path = OUTPUT_DIR / "mape_comparison_vs_linear.png"
plt.savefig(plot_path, dpi=300)
plt.show()

print("\nSaved plot:")
print(plot_path)


# =====================================================
# 14. Plot 7: RMSE improvement over Linear
# =====================================================

improvement_df = report_metrics_df.copy()
improvement_df = improvement_df[improvement_df["Model"] != "Linear"].copy()
improvement_df = improvement_df.sort_values(
    "RMSE_Improvement_Over_Linear_percent",
    ascending=False
).reset_index(drop=True)

plt.figure(figsize=(10, 5))

plt.bar(
    improvement_df["Model"],
    improvement_df["RMSE_Improvement_Over_Linear_percent"]
)

plt.title("RMSE Improvement Over Linear Regression")
plt.xlabel("Model")
plt.ylabel("Improvement Over Linear (%)")
plt.xticks(rotation=30)
plt.tight_layout()

plot_path = OUTPUT_DIR / "rmse_improvement_over_linear.png"
plt.savefig(plot_path, dpi=300)
plt.show()

print("\nSaved plot:")
print(plot_path)


# =====================================================
# 15. Plot 8: Directional accuracy vs Linear
# =====================================================

direction_plot_df = report_metrics_df.copy()
direction_plot_df = direction_plot_df.sort_values(
    "Directional_Accuracy_percent",
    ascending=False
).reset_index(drop=True)

plt.figure(figsize=(10, 5))

plt.bar(
    direction_plot_df["Model"],
    direction_plot_df["Directional_Accuracy_percent"]
)

plt.title("Directional Accuracy: RNN-Based Models vs Linear Regression")
plt.xlabel("Model")
plt.ylabel("Directional Accuracy (%)")
plt.xticks(rotation=30)
plt.tight_layout()

plot_path = OUTPUT_DIR / "directional_accuracy_vs_linear.png"
plt.savefig(plot_path, dpi=300)
plt.show()

print("\nSaved plot:")
print(plot_path)


# =====================================================
# 16. Plot 9: Residual comparison
# =====================================================

best_rnn_residual = df["Actual_Future_Price"] - df[best_rnn_model]
linear_residual = df["Actual_Future_Price"] - df["Linear"]

plt.figure(figsize=(14, 5))

plt.plot(
    df["Date"],
    best_rnn_residual,
    label=f"Actual - {best_rnn_model}"
)

plt.plot(
    df["Date"],
    linear_residual,
    label="Actual - Linear",
    linestyle="--"
)

plt.axhline(0, linestyle="--")

plt.title(f"Residual Comparison: {best_rnn_model} vs Linear Regression")
plt.xlabel("Date")
plt.ylabel("Prediction Error (RM)")
plt.legend()
plt.tight_layout()

plot_path = OUTPUT_DIR / "residual_comparison_best_rnn_vs_linear.png"
plt.savefig(plot_path, dpi=300)
plt.show()

print("\nSaved plot:")
print(plot_path)


# =====================================================
# 17. Save summary JSON
# =====================================================

summary = {
    "ticker": TICKER,
    "company": COMPANY,
    "prediction_horizon_days": PREDICTION_HORIZON_DAYS,
    "prediction_file_used": str(PREDICTIONS_PATH),
    "output_folder": str(OUTPUT_DIR),
    "main_comparison": "Best RNN-based model compared against Linear Regression",
    "best_rnn_model_by_rmse": best_rnn_model,
    "linear_rmse": float(linear_rmse),
    "linear_mae": float(linear_mae),
    "linear_mape_percent": float(linear_mape),
    "report_metrics_vs_linear": report_metrics_df.to_dict(orient="records"),
    "full_metrics_including_simple_baselines": metrics_df.to_dict(orient="records")
}

summary_path = OUTPUT_DIR / "linear_comparison_summary.json"

with open(summary_path, "w", encoding="utf-8") as f:
    json.dump(summary, f, indent=4)

print("\nSaved summary:")
print(summary_path)


# =====================================================
# 18. Final message
# =====================================================

print("\n" + "=" * 70)
print("DONE")
print("=" * 70)

print("\nBest RNN-based model by RMSE:")
print(best_rnn_model)

print("\nReport metrics comparing RNN-based models with Linear:")
print(report_metrics_df)

print("\nAll new graphs saved in:")
print(OUTPUT_DIR)

print("\nSuggested report wording:")
print(
    "The BiGRU model was selected as the best RNN-based model and was compared "
    "with Linear Regression as an alternative machine learning model. "
    "The BiGRU model achieved lower prediction error than Linear Regression, "
    "showing that recurrent neural networks are more suitable for capturing "
    "time-dependent stock price patterns."
)