# KIE4031 Stock Price Prediction With RNN, GRU, BiGRU, and LSTM

This project implements the coding part of the KIE4031 machine learning assignment.
It predicts stock prices using several RNN-based models and compares them with
two baseline models.

## Dataset

The default dataset is a Malaysian stock:

- `1155.KL` - Malayan Banking Berhad / Maybank
- Source: Yahoo Finance chart data
- Default date range: `2010-01-01` to `2024-12-31`
- Target: adjusted close price, if available

Other Bursa Malaysia tickers you can try:

- `5347.KL` - Tenaga Nasional Berhad
- `1023.KL` - CIMB Group Holdings Berhad
- `1295.KL` - Public Bank Berhad
- `6947.KL` - CelcomDigi Berhad
- `4863.KL` - Telekom Malaysia Berhad

## What The Code Does

1. Downloads historical daily stock data from Yahoo Finance, or reads a local CSV.
2. Cleans the data by parsing dates, removing missing prices, sorting chronologically,
   and keeping the chosen target column.
3. Normalizes prices with min-max scaling fitted on the training period only.
4. Converts the time series into sliding windows, using the previous 60 trading days
   to predict the next trading day's price.
5. Trains four NumPy-based recurrent models: vanilla RNN, GRU, BiGRU, and LSTM.
   Each model predicts the adjustment from the latest known price.
6. Compares the recurrent models against:
   - Persistence baseline: tomorrow equals the latest known price.
   - Linear baseline: ordinary least squares over the lookback window.
7. Chooses the best recurrent model by test RMSE.
8. Saves metrics, predictions, cleaned data, validation history, and PNG plots.

## Setup

Install dependencies:

```powershell
pip install -r requirements.txt
```

The script uses `numpy`, `pandas`, and `yfinance`. It can generate PNG figures
with either `matplotlib` or the built-in Pillow fallback.

## Run Default Maybank Experiment

From this project folder:

```powershell
python .\src\stock_rnn.py
```

Run a different Malaysian stock experiment:

```powershell
python .\src\stock_rnn.py --ticker 5347.KL --start 2005-01-01 --end 2024-12-31
```

Use a local CSV instead of downloading:

```powershell
python .\src\stock_rnn.py --csv .\data\my_stock_data.csv --target close
```

Run only selected recurrent models:

```powershell
python .\src\stock_rnn.py --models GRU,BiGRU,LSTM
```

Tune the recurrent hidden size:

```powershell
python .\src\stock_rnn.py --lookback 90 --hidden-size 64
```

## Output Files

After running, the script writes:

- `results/cleaned_prices.csv`
- `results/training_history.csv`
- `results/test_predictions.csv`
- `results/metrics.csv`
- `results/run_summary.json`
- `figures/actual_vs_predicted.png`
- `figures/actual_vs_predicted_zoom_6m.png`
- `figures/training_loss.png`

## Suggested Report Mapping

- Assignment part 1: Use `cleaned_prices.csv` and explain the chronological split,
  min-max scaling, and sliding-window transformation.
- Assignment part 2: Explain RNN hidden states, GRU gates, BiGRU bidirectional
  sequence processing, LSTM memory cells, and why recurrent models can learn
  time-dependent patterns.
- Assignment part 3: Use `metrics.csv`, `test_predictions.csv`, and the generated
  figures.
- Assignment part 4: Compare RNN, GRU, BiGRU, LSTM, persistence, and linear
  baselines. The persistence baseline is very strong for daily stock prices,
  which is useful for critical discussion.
