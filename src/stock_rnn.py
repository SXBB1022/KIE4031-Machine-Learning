"""
KIE4031 stock price prediction with RNN, GRU, BiGRU, and LSTM models.

Default dataset:
    Malayan Banking Berhad / Maybank on Bursa Malaysia, Yahoo ticker 1155.KL.

The implementation is intentionally lightweight: it uses Python standard library,
NumPy, and pandas for the core workflow. Matplotlib or Pillow is used only for
saving figures.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Dict, Iterable, Optional, Tuple
from urllib.error import URLError
from urllib.request import Request, urlopen
import urllib.parse

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
LOCAL_PACKAGES = PROJECT_ROOT / ".packages"
if LOCAL_PACKAGES.exists() and str(LOCAL_PACKAGES) not in sys.path:
    sys.path.insert(0, str(LOCAL_PACKAGES))


MALAYSIAN_TICKERS = {
    "1155.KL": "Malayan Banking Berhad (Maybank)",
    "5347.KL": "Tenaga Nasional Berhad",
    "1023.KL": "CIMB Group Holdings Berhad",
    "1295.KL": "Public Bank Berhad",
    "6947.KL": "CelcomDigi Berhad",
    "4863.KL": "Telekom Malaysia Berhad",
}


@dataclass
class MinMaxScaler:
    minimum: float
    maximum: float

    @classmethod
    def fit(cls, values: np.ndarray) -> "MinMaxScaler":
        minimum = float(np.nanmin(values))
        maximum = float(np.nanmax(values))
        if math.isclose(maximum, minimum):
            raise ValueError("Cannot scale a constant series.")
        return cls(minimum=minimum, maximum=maximum)

    def transform(self, values: np.ndarray) -> np.ndarray:
        return (values - self.minimum) / (self.maximum - self.minimum)

    def inverse_transform(self, values: np.ndarray) -> np.ndarray:
        return values * (self.maximum - self.minimum) + self.minimum


class ResidualSequenceRegressor:
    """RNN-family sequence model with a residual ridge readout.

    The recurrent encoder can be a vanilla RNN, GRU, bidirectional GRU, or LSTM.
    The readout predicts the next-day adjustment from the latest known price.
    This makes the comparison fair while acknowledging the strong persistence
    behaviour of daily stock prices.
    """

    def __init__(
        self,
        model_name: str,
        input_size: int = 1,
        hidden_size: int = 48,
        seed: int = 42,
        recurrent_scale: float = 0.45,
    ) -> None:
        self.model_name = model_name
        self.input_size = input_size
        self.hidden_size = hidden_size
        rng = np.random.default_rng(seed)
        scale = 1.0 / math.sqrt(hidden_size)

        self.forward_cell = self._init_cell(rng, scale, recurrent_scale)
        self.backward_cell = (
            self._init_cell(rng, scale, recurrent_scale) if model_name == "BiGRU" else None
        )

        self.beta: Optional[np.ndarray] = None
        self.best_alpha: Optional[float] = None
        self.best_val_mse_scaled: Optional[float] = None

    @staticmethod
    def _sigmoid(x: np.ndarray) -> np.ndarray:
        return 1.0 / (1.0 + np.exp(-np.clip(x, -40.0, 40.0)))

    def _init_cell(self, rng: np.random.Generator, scale: float, recurrent_scale: float) -> Dict[str, np.ndarray]:
        cell = {
            "Wx": rng.normal(0.0, scale, size=(self.input_size, self.hidden_size)),
            "Ux": rng.normal(0.0, scale * recurrent_scale, size=(self.hidden_size, self.hidden_size)),
            "bx": rng.normal(0.0, 0.02, size=self.hidden_size),
            "Wz": rng.normal(0.0, scale, size=(self.input_size, self.hidden_size)),
            "Uz": rng.normal(0.0, scale * recurrent_scale, size=(self.hidden_size, self.hidden_size)),
            "bz": rng.normal(0.0, 0.02, size=self.hidden_size),
            "Wr": rng.normal(0.0, scale, size=(self.input_size, self.hidden_size)),
            "Ur": rng.normal(0.0, scale * recurrent_scale, size=(self.hidden_size, self.hidden_size)),
            "br": rng.normal(0.0, 0.02, size=self.hidden_size),
            "Wh": rng.normal(0.0, scale, size=(self.input_size, self.hidden_size)),
            "Uh": rng.normal(0.0, scale * recurrent_scale, size=(self.hidden_size, self.hidden_size)),
            "bh": rng.normal(0.0, 0.02, size=self.hidden_size),
            "Wi": rng.normal(0.0, scale, size=(self.input_size, self.hidden_size)),
            "Ui": rng.normal(0.0, scale * recurrent_scale, size=(self.hidden_size, self.hidden_size)),
            "bi": rng.normal(0.0, 0.02, size=self.hidden_size),
            "Wf": rng.normal(0.0, scale, size=(self.input_size, self.hidden_size)),
            "Uf": rng.normal(0.0, scale * recurrent_scale, size=(self.hidden_size, self.hidden_size)),
            "bf": rng.normal(0.0, 0.02, size=self.hidden_size),
            "Wo": rng.normal(0.0, scale, size=(self.input_size, self.hidden_size)),
            "Uo": rng.normal(0.0, scale * recurrent_scale, size=(self.hidden_size, self.hidden_size)),
            "bo": rng.normal(0.0, 0.02, size=self.hidden_size),
            "Wg": rng.normal(0.0, scale, size=(self.input_size, self.hidden_size)),
            "Ug": rng.normal(0.0, scale * recurrent_scale, size=(self.hidden_size, self.hidden_size)),
            "bg": rng.normal(0.0, 0.02, size=self.hidden_size),
        }
        return cell

    def _encode_one_direction(self, x: np.ndarray, cell: Dict[str, np.ndarray]) -> np.ndarray:
        h = np.zeros(self.hidden_size)
        c = np.zeros(self.hidden_size)
        for t in range(x.shape[0]):
            x_t = x[t]
            if self.model_name == "RNN":
                h = np.tanh(x_t @ cell["Wx"] + h @ cell["Ux"] + cell["bx"])
            elif self.model_name in {"GRU", "BiGRU"}:
                z = self._sigmoid(x_t @ cell["Wz"] + h @ cell["Uz"] + cell["bz"])
                r = self._sigmoid(x_t @ cell["Wr"] + h @ cell["Ur"] + cell["br"])
                h_tilde = np.tanh(x_t @ cell["Wh"] + (r * h) @ cell["Uh"] + cell["bh"])
                h = (1.0 - z) * h + z * h_tilde
            elif self.model_name == "LSTM":
                i = self._sigmoid(x_t @ cell["Wi"] + h @ cell["Ui"] + cell["bi"])
                f = self._sigmoid(x_t @ cell["Wf"] + h @ cell["Uf"] + cell["bf"])
                o = self._sigmoid(x_t @ cell["Wo"] + h @ cell["Uo"] + cell["bo"])
                g = np.tanh(x_t @ cell["Wg"] + h @ cell["Ug"] + cell["bg"])
                c = f * c + i * g
                h = o * np.tanh(c)
            else:
                raise ValueError(f"Unsupported recurrent model: {self.model_name}")
        return h

    def _encode_one(self, x: np.ndarray) -> np.ndarray:
        forward = self._encode_one_direction(x, self.forward_cell)
        if self.model_name == "BiGRU":
            backward = self._encode_one_direction(x[::-1], self.backward_cell)
            return np.concatenate([forward, backward])
        return forward

    def _features(self, X: np.ndarray) -> np.ndarray:
        hidden = np.vstack([self._encode_one(x) for x in X])
        window = X[:, :, 0]
        last = window[:, -1:]
        mean = window.mean(axis=1, keepdims=True)
        std = window.std(axis=1, keepdims=True)
        trend = (window[:, -1:] - window[:, :1])
        features = np.hstack([np.ones((len(X), 1)), hidden, window, mean, std, trend])
        return features

    def fit(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: Optional[np.ndarray] = None,
        y_val: Optional[np.ndarray] = None,
        alphas: Optional[Iterable[float]] = None,
    ) -> pd.DataFrame:
        if alphas is None:
            alphas = [0.0, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0]

        F_train = self._features(X_train)
        F_val = self._features(X_val) if X_val is not None and y_val is not None else None
        train_last = X_train[:, -1, 0]
        train_target = y_train - train_last
        val_last = X_val[:, -1, 0] if X_val is not None and y_val is not None else None
        history = []
        best_val = float("inf")
        best_beta = None
        best_alpha = None

        for trial, alpha in enumerate(alphas, 1):
            penalty = np.eye(F_train.shape[1]) * float(alpha)
            penalty[0, 0] = 0.0
            beta = np.linalg.solve(F_train.T @ F_train + penalty, F_train.T @ train_target)
            train_pred = train_last + F_train @ beta
            train_loss = float(np.mean((train_pred - y_train) ** 2))
            row = {"trial": trial, "ridge_alpha": float(alpha), "train_mse_scaled": train_loss}

            if F_val is not None:
                val_pred = val_last + F_val @ beta
                val_loss = float(np.mean((val_pred - y_val) ** 2))
                row["val_mse_scaled"] = val_loss
            else:
                val_loss = train_loss

            history.append(row)
            if val_loss < best_val:
                best_val = val_loss
                best_beta = beta
                best_alpha = float(alpha)

        if best_beta is None:
            raise RuntimeError("GRU readout training failed.")
        self.beta = best_beta
        self.best_alpha = best_alpha
        self.best_val_mse_scaled = best_val
        return pd.DataFrame(history)

    def predict(self, X: np.ndarray) -> np.ndarray:
        if self.beta is None:
            raise RuntimeError("Model must be fitted before prediction.")
        return X[:, -1, 0] + self._features(X) @ self.beta


def date_to_unix(date_text: str) -> int:
    dt = datetime.strptime(date_text, "%Y-%m-%d").replace(tzinfo=timezone.utc)
    return int(dt.timestamp())


def download_yahoo_history(ticker: str, start: str, end: str, output_csv: Path) -> pd.DataFrame:
    """Download daily history from Yahoo Finance's chart endpoint."""
    try:
        import yfinance as yf

        df = yf.download(
            ticker,
            start=start,
            end=(datetime.strptime(end, "%Y-%m-%d") + timedelta(days=1)).date().isoformat(),
            auto_adjust=False,
            progress=False,
            threads=False,
        )
        if not df.empty:
            if isinstance(df.columns, pd.MultiIndex):
                df.columns = [col[0] for col in df.columns]
            df = df.reset_index()
            df["Date"] = pd.to_datetime(df["Date"]).dt.date.astype(str)
            output_csv.parent.mkdir(parents=True, exist_ok=True)
            df.to_csv(output_csv, index=False)
            return df
    except Exception as exc:
        print(f"yfinance download failed, trying Yahoo chart endpoint: {exc}")

    end_exclusive = (
        datetime.strptime(end, "%Y-%m-%d").replace(tzinfo=timezone.utc) + timedelta(days=1)
    )
    period1 = date_to_unix(start)
    period2 = int(end_exclusive.timestamp())
    encoded_ticker = urllib.parse.quote(ticker)
    url = (
        f"https://query1.finance.yahoo.com/v8/finance/chart/{encoded_ticker}"
        f"?period1={period1}&period2={period2}&interval=1d&events=history"
        f"&includeAdjustedClose=true"
    )

    try:
        request = Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urlopen(request, timeout=30) as response:
            payload = json.loads(response.read().decode("utf-8"))
    except URLError as exc:
        raise RuntimeError(f"Could not download Yahoo Finance data: {exc}") from exc

    result = payload.get("chart", {}).get("result")
    if not result:
        error = payload.get("chart", {}).get("error")
        raise RuntimeError(f"Yahoo Finance returned no data for {ticker}: {error}")

    data = result[0]
    timestamps = data.get("timestamp", [])
    quote = data["indicators"]["quote"][0]
    adjclose = data["indicators"].get("adjclose", [{}])[0].get("adjclose")

    rows = []
    for i, ts in enumerate(timestamps):
        row = {
            "Date": datetime.fromtimestamp(ts, tz=timezone.utc).date().isoformat(),
            "Open": quote.get("open", [None] * len(timestamps))[i],
            "High": quote.get("high", [None] * len(timestamps))[i],
            "Low": quote.get("low", [None] * len(timestamps))[i],
            "Close": quote.get("close", [None] * len(timestamps))[i],
            "Volume": quote.get("volume", [None] * len(timestamps))[i],
        }
        if adjclose is not None:
            row["Adj Close"] = adjclose[i]
        rows.append(row)

    df = pd.DataFrame(rows)
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_csv, index=False)
    return df


def load_price_data(
    csv_path: Optional[Path],
    ticker: str,
    start: str,
    end: str,
    data_dir: Path,
    target: str,
) -> Tuple[pd.DataFrame, Path]:
    if csv_path:
        source_csv = csv_path
        df = pd.read_csv(source_csv)
    else:
        safe_ticker = ticker.replace(".", "_")
        source_csv = data_dir / f"{safe_ticker}_{start}_{end}.csv"
        if source_csv.exists():
            df = pd.read_csv(source_csv)
        else:
            df = download_yahoo_history(ticker, start, end, source_csv)

    df.columns = [str(col).strip() for col in df.columns]
    lower_to_original = {col.lower(): col for col in df.columns}
    if "date" not in lower_to_original:
        raise ValueError("Dataset must contain a Date column.")

    target_lookup = {
        "close": ["close"],
        "adj_close": ["adj close", "adjclose", "adjusted close"],
    }
    candidate_names = target_lookup.get(target, [target.lower()])
    target_column = next((lower_to_original[name] for name in candidate_names if name in lower_to_original), None)
    if target_column is None:
        raise ValueError(
            f"Could not find target column for '{target}'. Available columns: {list(df.columns)}"
        )

    clean = df[[lower_to_original["date"], target_column]].copy()
    clean.columns = ["Date", "Price"]
    clean["Date"] = pd.to_datetime(clean["Date"], errors="coerce")
    clean["Price"] = pd.to_numeric(clean["Price"], errors="coerce")
    clean = clean.dropna().sort_values("Date").drop_duplicates("Date")
    clean = clean[(clean["Date"] >= pd.Timestamp(start)) & (clean["Date"] <= pd.Timestamp(end))]

    if len(clean) < 200:
        raise ValueError(f"Dataset is too small after cleaning: only {len(clean)} rows.")

    return clean.reset_index(drop=True), source_csv


def make_supervised(series_scaled: np.ndarray, dates: Iterable[pd.Timestamp], lookback: int):
    X, y, y_dates = [], [], []
    date_list = list(dates)
    for i in range(lookback, len(series_scaled)):
        X.append(series_scaled[i - lookback : i].reshape(-1, 1))
        y.append(series_scaled[i])
        y_dates.append(date_list[i])
    return np.array(X, dtype=float), np.array(y, dtype=float), pd.to_datetime(y_dates)


def train_test_split_time(X: np.ndarray, y: np.ndarray, dates: pd.DatetimeIndex, test_size: float):
    split = int(len(X) * (1.0 - test_size))
    if split <= 0 or split >= len(X):
        raise ValueError("Invalid split. Adjust --test-size or use more data.")
    return X[:split], X[split:], y[:split], y[split:], dates[:split], dates[split:]


def metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    residual = y_true - y_pred
    rmse = float(np.sqrt(np.mean(residual**2)))
    mae = float(np.mean(np.abs(residual)))
    mape = float(np.mean(np.abs(residual / np.maximum(np.abs(y_true), 1e-12))) * 100.0)
    ss_res = float(np.sum(residual**2))
    ss_tot = float(np.sum((y_true - np.mean(y_true)) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot else float("nan")
    return {"RMSE": rmse, "MAE": mae, "MAPE_percent": mape, "R2": float(r2)}


def persistence_baseline(X: np.ndarray) -> np.ndarray:
    return X[:, -1, 0]


def linear_window_baseline(X_train: np.ndarray, y_train: np.ndarray, X_test: np.ndarray) -> np.ndarray:
    Xtr = X_train.reshape(X_train.shape[0], -1)
    Xte = X_test.reshape(X_test.shape[0], -1)
    Xtr = np.c_[np.ones(len(Xtr)), Xtr]
    Xte = np.c_[np.ones(len(Xte)), Xte]
    beta, *_ = np.linalg.lstsq(Xtr, y_train, rcond=None)
    return Xte @ beta


def save_plots(
    history: pd.DataFrame,
    predictions: pd.DataFrame,
    figure_dir: Path,
    ticker: str,
) -> None:
    figure_dir.mkdir(parents=True, exist_ok=True)
    for stale_name in [
        "actual_vs_predicted.png",
        "actual_vs_predicted.svg",
        "actual_vs_predicted_zoom_6m.png",
        "actual_vs_predicted_zoom_6m.svg",
        "training_loss.png",
        "training_loss.svg",
    ]:
        stale_path = figure_dir / stale_name
        if stale_path.exists():
            stale_path.unlink()

    try:
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib is not installed; saving PNG plots with Pillow fallback.")
        if not save_pillow_plots(history, predictions, figure_dir, ticker):
            print("Pillow is not installed; saving SVG plots instead.")
            save_svg_plots(history, predictions, figure_dir, ticker)
        return

    def line_plot(frame: pd.DataFrame, path: Path, title: str) -> None:
        plt.figure(figsize=(11, 5))
        plt.plot(frame["Date"], frame["Actual"], label="Actual", linewidth=1.8)
        for column in [c for c in frame.columns if c not in ("Date", "Actual")]:
            plt.plot(frame["Date"], frame[column], label=column, linewidth=1.1)
        plt.title(title)
        plt.xlabel("Date")
        plt.ylabel("Price")
        plt.legend()
        plt.tight_layout()
        plt.savefig(path, dpi=160)
        plt.close()

    line_plot(predictions, figure_dir / "actual_vs_predicted.png", f"{ticker} actual vs predicted")
    zoom_start = predictions["Date"].max() - pd.DateOffset(months=6)
    zoom = predictions[predictions["Date"] >= zoom_start]
    line_plot(zoom, figure_dir / "actual_vs_predicted_zoom_6m.png", f"{ticker} actual vs predicted, last 6 months")

    x_column = "epoch" if "epoch" in history.columns else "trial"
    plt.figure(figsize=(8, 4))
    if "Model" in history.columns:
        for model_name, group in history.groupby("Model"):
            plt.plot(group[x_column], group["val_mse_scaled"], label=f"{model_name} val MSE")
    else:
        plt.plot(history[x_column], history["train_mse_scaled"], label="Train MSE")
        if "val_mse_scaled" in history:
            plt.plot(history[x_column], history["val_mse_scaled"], label="Validation MSE")
    plt.title("Recurrent model validation search")
    plt.xlabel("Epoch" if x_column == "epoch" else "Trial")
    plt.ylabel("Scaled MSE")
    plt.legend()
    plt.tight_layout()
    plt.savefig(figure_dir / "training_loss.png", dpi=160)
    plt.close()


def _scale_points(values: np.ndarray, width: int, height: int, margin: int):
    values = np.asarray(values, dtype=float)
    finite = np.isfinite(values)
    if not finite.any():
        return [], 0.0, 1.0
    vmin = float(values[finite].min())
    vmax = float(values[finite].max())
    if math.isclose(vmin, vmax):
        vmax = vmin + 1.0
    xs = np.linspace(margin, width - margin, len(values))
    ys = height - margin - ((values - vmin) / (vmax - vmin)) * (height - 2 * margin)
    return list(zip(xs, ys)), vmin, vmax


def _polyline(points, color: str, stroke_width: float = 2.0) -> str:
    coords = " ".join(f"{x:.1f},{y:.1f}" for x, y in points if np.isfinite(x) and np.isfinite(y))
    return f'<polyline fill="none" stroke="{color}" stroke-width="{stroke_width}" points="{coords}" />'


def _write_svg_line_chart(path: Path, title: str, series: Dict[str, np.ndarray]) -> None:
    width, height, margin = 1000, 460, 60
    palette = ["#111111", "#1f77b4", "#d62728", "#2ca02c", "#9467bd", "#ff7f0e", "#17becf", "#8c564b"]
    all_values = np.concatenate([np.asarray(v, dtype=float) for v in series.values()])
    _, ymin, ymax = _scale_points(all_values, width, height, margin)
    body = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="white" />',
        f'<text x="{width/2:.0f}" y="28" text-anchor="middle" font-family="Arial" font-size="20">{title}</text>',
        f'<line x1="{margin}" y1="{height-margin}" x2="{width-margin}" y2="{height-margin}" stroke="#333" />',
        f'<line x1="{margin}" y1="{margin}" x2="{margin}" y2="{height-margin}" stroke="#333" />',
        f'<text x="12" y="{margin+6}" font-family="Arial" font-size="12">{ymax:.2f}</text>',
        f'<text x="12" y="{height-margin}" font-family="Arial" font-size="12">{ymin:.2f}</text>',
    ]
    for i, (name, values) in enumerate(series.items()):
        points, _, _ = _scale_points(values, width, height, margin)
        body.append(_polyline(points, palette[i % len(palette)], 2.0))
        legend_x = margin + i * 180
        body.append(f'<rect x="{legend_x}" y="{height-34}" width="14" height="14" fill="{palette[i % len(palette)]}" />')
        body.append(f'<text x="{legend_x+20}" y="{height-22}" font-family="Arial" font-size="13">{name}</text>')
    body.append("</svg>")
    path.write_text("\n".join(body), encoding="utf-8")


def save_svg_plots(
    history: pd.DataFrame,
    predictions: pd.DataFrame,
    figure_dir: Path,
    ticker: str,
) -> None:
    prediction_series = {"Actual": predictions["Actual"].to_numpy()}
    for column in [c for c in predictions.columns if c not in ("Date", "Actual")]:
        prediction_series[column] = predictions[column].to_numpy()
    _write_svg_line_chart(
        figure_dir / "actual_vs_predicted.svg",
        f"{ticker} stock price prediction",
        prediction_series,
    )
    zoom_start = predictions["Date"].max() - pd.DateOffset(months=6)
    zoom = predictions[predictions["Date"] >= zoom_start]
    zoom_series = {"Actual": zoom["Actual"].to_numpy()}
    for column in [c for c in zoom.columns if c not in ("Date", "Actual")]:
        zoom_series[column] = zoom[column].to_numpy()
    _write_svg_line_chart(
        figure_dir / "actual_vs_predicted_zoom_6m.svg",
        f"{ticker} stock price prediction, last 6 months",
        zoom_series,
    )
    loss_series = {"Train MSE": history["train_mse_scaled"].to_numpy()}
    if "val_mse_scaled" in history:
        loss_series["Validation MSE"] = history["val_mse_scaled"].to_numpy()
    _write_svg_line_chart(figure_dir / "training_loss.svg", "BiGRU readout validation search", loss_series)


def save_pillow_plots(
    history: pd.DataFrame,
    predictions: pd.DataFrame,
    figure_dir: Path,
    ticker: str,
) -> bool:
    try:
        from PIL import Image, ImageDraw, ImageFont
    except ImportError:
        return False

    def draw_chart(path: Path, title: str, series: Dict[str, np.ndarray]) -> None:
        width, height, margin = 1200, 640, 80
        image = Image.new("RGB", (width, height), "white")
        draw = ImageDraw.Draw(image)
        font = ImageFont.load_default()
        palette = ["#111111", "#1f77b4", "#d62728", "#2ca02c", "#9467bd", "#ff7f0e", "#17becf", "#8c564b"]
        values = np.concatenate([np.asarray(v, dtype=float) for v in series.values()])
        finite = values[np.isfinite(values)]
        ymin = float(finite.min())
        ymax = float(finite.max())
        if math.isclose(ymin, ymax):
            ymax = ymin + 1.0

        draw.text((width // 2 - 140, 24), title, fill="black", font=font)
        draw.line((margin, height - margin, width - margin, height - margin), fill="#333333", width=2)
        draw.line((margin, margin, margin, height - margin), fill="#333333", width=2)
        draw.text((14, margin - 8), f"{ymax:.2f}", fill="black", font=font)
        draw.text((14, height - margin - 8), f"{ymin:.2f}", fill="black", font=font)

        for i, (name, raw_values) in enumerate(series.items()):
            raw_values = np.asarray(raw_values, dtype=float)
            xs = np.linspace(margin, width - margin, len(raw_values))
            ys = height - margin - ((raw_values - ymin) / (ymax - ymin)) * (height - 2 * margin)
            points = [(float(x), float(y)) for x, y in zip(xs, ys) if np.isfinite(x) and np.isfinite(y)]
            color = palette[i % len(palette)]
            if len(points) > 1:
                draw.line(points, fill=color, width=3)
            legend_x = margin + (i % 3) * 260
            legend_y = height - 45 + (i // 3) * 18
            draw.rectangle((legend_x, legend_y, legend_x + 16, legend_y + 12), fill=color)
            draw.text((legend_x + 22, legend_y - 2), name, fill="black", font=font)
        image.save(path)

    prediction_series = {"Actual": predictions["Actual"].to_numpy()}
    for column in [c for c in predictions.columns if c not in ("Date", "Actual")]:
        prediction_series[column] = predictions[column].to_numpy()
    draw_chart(figure_dir / "actual_vs_predicted.png", f"{ticker} stock price prediction", prediction_series)
    zoom_start = predictions["Date"].max() - pd.DateOffset(months=6)
    zoom = predictions[predictions["Date"] >= zoom_start]
    zoom_series = {"Actual": zoom["Actual"].to_numpy()}
    for column in [c for c in zoom.columns if c not in ("Date", "Actual")]:
        zoom_series[column] = zoom[column].to_numpy()
    draw_chart(figure_dir / "actual_vs_predicted_zoom_6m.png", f"{ticker} stock prediction, last 6 months", zoom_series)

    if "Model" in history.columns:
        loss_series = {
            model_name: group["val_mse_scaled"].to_numpy()
            for model_name, group in history.groupby("Model")
        }
    else:
        loss_series = {"Train MSE": history["train_mse_scaled"].to_numpy()}
        if "val_mse_scaled" in history:
            loss_series["Validation MSE"] = history["val_mse_scaled"].to_numpy()
    draw_chart(figure_dir / "training_loss.png", "Recurrent model validation search", loss_series)
    return True


def run(args: argparse.Namespace) -> None:
    np.random.seed(args.seed)
    output_dir = Path(args.output_dir)
    data_dir = Path(args.data_dir)
    figure_dir = Path(args.figure_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    data_dir.mkdir(parents=True, exist_ok=True)

    prices, source_csv = load_price_data(
        csv_path=Path(args.csv) if args.csv else None,
        ticker=args.ticker,
        start=args.start,
        end=args.end,
        data_dir=data_dir,
        target=args.target,
    )

    split_index_for_scaler = int(len(prices) * (1.0 - args.test_size))
    scaler = MinMaxScaler.fit(prices["Price"].iloc[:split_index_for_scaler].to_numpy())
    scaled = scaler.transform(prices["Price"].to_numpy(dtype=float))
    X, y, dates = make_supervised(scaled, prices["Date"], args.lookback)
    X_train, X_test, y_train, y_test, _, test_dates = train_test_split_time(
        X, y, dates, args.test_size
    )

    val_count = max(1, int(len(X_train) * args.validation_size))
    X_fit, y_fit = X_train[:-val_count], y_train[:-val_count]
    X_val, y_val = X_train[-val_count:], y_train[-val_count:]

    recurrent_models = [name.strip() for name in args.models.split(",") if name.strip()]
    allowed_models = {"RNN", "GRU", "BiGRU", "LSTM"}
    invalid_models = [name for name in recurrent_models if name not in allowed_models]
    if invalid_models:
        raise ValueError(f"Unsupported model(s): {invalid_models}. Choose from {sorted(allowed_models)}")

    predictions_scaled = {}
    histories = []
    model_summaries = {}
    for index, model_name in enumerate(recurrent_models):
        model = ResidualSequenceRegressor(
            model_name=model_name,
            input_size=1,
            hidden_size=args.hidden_size,
            seed=args.seed + index,
        )
        model_history = model.fit(
            X_fit,
            y_fit,
            X_val=X_val,
            y_val=y_val,
        )
        model_history.insert(0, "Model", model_name)
        histories.append(model_history)
        predictions_scaled[model_name] = model.predict(X_test)
        model_summaries[model_name] = {
            "selected_ridge_alpha": model.best_alpha,
            "best_validation_mse_scaled": model.best_val_mse_scaled,
        }

    predictions_scaled["Persistence"] = persistence_baseline(X_test)
    predictions_scaled["Linear"] = linear_window_baseline(X_train, y_train, X_test)
    history = pd.concat(histories, ignore_index=True)

    actual = scaler.inverse_transform(y_test)
    prediction_rows = {"Date": test_dates, "Actual": actual}
    metric_rows = {}
    for name, pred_scaled in predictions_scaled.items():
        pred = scaler.inverse_transform(pred_scaled)
        prediction_rows[name] = pred
        metric_rows[name] = metrics(actual, pred)

    predictions = pd.DataFrame(prediction_rows)
    metrics_df = pd.DataFrame(metric_rows).T.reset_index().rename(columns={"index": "Model"})
    recurrent_metric_rows = {name: metric_rows[name] for name in recurrent_models}
    best_recurrent_model = min(recurrent_metric_rows, key=lambda name: recurrent_metric_rows[name]["RMSE"])

    prices.to_csv(output_dir / "cleaned_prices.csv", index=False)
    history.to_csv(output_dir / "training_history.csv", index=False)
    predictions.to_csv(output_dir / "test_predictions.csv", index=False)
    metrics_df.to_csv(output_dir / "metrics.csv", index=False)
    (output_dir / "run_summary.json").write_text(
        json.dumps(
            {
                "ticker": args.ticker,
                "company": MALAYSIAN_TICKERS.get(args.ticker, "Custom ticker"),
                "source_csv": str(source_csv),
                "rows_after_cleaning": int(len(prices)),
                "date_start": prices["Date"].min().date().isoformat(),
                "date_end": prices["Date"].max().date().isoformat(),
                "lookback_days": args.lookback,
                "models_tested": recurrent_models,
                "best_recurrent_model_by_rmse": best_recurrent_model,
                "hidden_size": args.hidden_size,
                "model_summaries": model_summaries,
                "train_samples": int(len(X_train)),
                "test_samples": int(len(X_test)),
                "target": args.target,
                "metrics": metric_rows,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    plot_predictions = pd.read_csv(output_dir / "test_predictions.csv")
    plot_predictions["Date"] = pd.to_datetime(plot_predictions["Date"])
    plot_history = pd.read_csv(output_dir / "training_history.csv")
    save_plots(plot_history, plot_predictions, figure_dir, args.ticker)

    print("\nDataset")
    print(f"  Ticker: {args.ticker} - {MALAYSIAN_TICKERS.get(args.ticker, 'Custom ticker')}")
    print(f"  Source CSV: {source_csv}")
    print(f"  Cleaned rows: {len(prices)} ({prices['Date'].min().date()} to {prices['Date'].max().date()})")
    print("\nMetrics on test set")
    print(metrics_df.to_string(index=False))
    print(f"\nBest recurrent model by RMSE: {best_recurrent_model}")
    print(f"\nSaved outputs to: {output_dir}")


def parse_args(argv: Optional[Iterable[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compare NumPy RNN, GRU, BiGRU, and LSTM stock models.")
    parser.add_argument("--ticker", default="1155.KL", help="Yahoo Finance ticker, e.g. 1155.KL for Maybank.")
    parser.add_argument("--start", default="2010-01-01", help="Start date in YYYY-MM-DD format.")
    parser.add_argument("--end", default="2024-12-31", help="End date in YYYY-MM-DD format.")
    parser.add_argument("--csv", default=None, help="Optional local CSV. If omitted, Yahoo Finance is used.")
    parser.add_argument("--target", default="adj_close", choices=["adj_close", "close"], help="Prediction target.")
    parser.add_argument("--data-dir", default="data", help="Directory for downloaded CSV files.")
    parser.add_argument("--output-dir", default="results", help="Directory for numeric outputs.")
    parser.add_argument("--figure-dir", default="figures", help="Directory for optional PNG figures.")
    parser.add_argument("--lookback", type=int, default=60, help="Number of previous trading days per sample.")
    parser.add_argument("--test-size", type=float, default=0.2, help="Chronological test fraction.")
    parser.add_argument("--validation-size", type=float, default=0.1, help="Validation fraction from training set.")
    parser.add_argument("--hidden-size", type=int, default=48, help="Hidden state size per direction for BiGRU.")
    parser.add_argument("--models", default="RNN,GRU,BiGRU,LSTM", help="Comma-separated recurrent models to compare.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    return parser.parse_args(argv)


if __name__ == "__main__":
    run(parse_args())
