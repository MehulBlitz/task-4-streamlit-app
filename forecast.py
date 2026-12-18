"""Shared data, Week 2 features, and Week 3 model inference."""

import json
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd
import plotly.graph_objects as go
import yfinance as yf

ROOT = Path(__file__).resolve().parent
TICKERS = {"AAPL": "Apple", "MSFT": "Microsoft", "NVDA": "NVIDIA"}
FEATURES = ["ma_20", "ma_50", "return_1d", "lag_1"]
DISCLAIMER = "Not financial advice. For educational purposes only."


def load_snapshot(ticker):
    return pd.read_csv(
        ROOT / "models" / f"{ticker}_history.csv", index_col="Date", parse_dates=True
    )


def load_history(ticker):
    """Prefer live Yahoo data and fall back to the bundled snapshot."""
    end = pd.Timestamp(datetime.now(ZoneInfo("America/New_York")).date())
    try:
        prices = yf.Ticker(ticker).history(
            start=(end - pd.DateOffset(years=2)).date().isoformat(),
            end=end.date().isoformat(),
            auto_adjust=True,
            raise_errors=True,
            timeout=10,
        )[["Close"]].dropna().sort_index()
        prices.index = pd.DatetimeIndex(prices.index).tz_localize(None).normalize()
        prices = prices.loc[~prices.index.duplicated(keep="last")]
        if len(prices) < 50:
            raise ValueError("Yahoo returned fewer than 50 closing prices.")
        snapshot = load_snapshot(ticker)
        if prices.index[-1] < snapshot.index[-1]:
            raise ValueError("Yahoo returned older data than the bundled snapshot.")
        return prices, "Yahoo Finance"
    except Exception:
        # yfinance raises several provider-specific exceptions for empty or failed downloads.
        return load_snapshot(ticker), "Bundled snapshot (live data unavailable)"


def add_features(history):
    df = history.copy()
    df["ma_20"] = df["Close"].rolling(20).mean()
    df["ma_50"] = df["Close"].rolling(50).mean()
    df["return_1d"] = df["Close"].pct_change()
    df["lag_1"] = df["Close"].shift(1)
    fast, slow = df["ma_20"], df["ma_50"]
    bullish = (fast > slow) & (fast.shift() <= slow.shift())
    bearish = (fast < slow) & (fast.shift() >= slow.shift())
    df["signal"] = bullish.astype(int) - bearish.astype(int)
    return df


def load_model(ticker):
    return json.loads((ROOT / "models" / f"{ticker}.json").read_text(encoding="utf-8"))


def predict(features, model):
    """Apply the saved scikit-learn linear coefficients in feature order."""
    return features[FEATURES].mul(model["coefficients"]).sum(axis=1) + model["intercept"]


def forecast(ticker, data, source):
    model = load_model(ticker)
    latest = data.iloc[[-1]]
    forecast_date = latest.index[0]
    if latest[FEATURES].isna().any(axis=None) or forecast_date < pd.Timestamp(model["test_end"]):
        return model, None, None
    if source == "Yahoo Finance":
        # Align today's adjusted-price scale with the frozen training snapshot.
        reference = load_snapshot(ticker)["Close"].dropna()
        overlap = reference.index.intersection(data.index)
        if overlap.empty:
            return model, None, None
        scale = data.loc[overlap[-1], "Close"] / reference.loc[overlap[-1]]
        latest = latest.copy()
        price_features = ["ma_20", "ma_50", "lag_1"]
        latest[price_features] = latest[price_features] / scale
    else:
        scale = 1.0
    return model, float(predict(latest, model).iloc[0] * scale), float(data["Close"].iloc[-1])


def price_chart(ticker, data, short=20, long=50):
    fig = go.Figure()
    for column, name, color, width in (
        ("Close", "Adjusted close", "#24528e", 3),
        ("ma_20", f"{short}-day average", "#a13573", 2),
        ("ma_50", f"{long}-day average", "#694bad", 2),
    ):
        fig.add_scatter(x=data.index, y=data[column], name=name, mode="lines",
                        line={"color": color, "width": width},
                        hovertemplate="%{y:$.2f}<extra>%{fullData.name}</extra>")
    for signal, name, color, marker in (
        (1, "Bullish crossover", "#00796b", "triangle-up"),
        (-1, "Bearish crossover", "#b82f51", "triangle-down"),
    ):
        events = data[data["signal"] == signal]
        fig.add_scatter(x=events.index, y=events["Close"], name=name, mode="markers",
                        marker={"symbol": marker, "size": 11, "color": color})
    fig.update_layout(
        title=f"{ticker} adjusted close and moving averages",
        template="plotly_white",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(249,252,255,.42)",
        font={"color": "#263758"},
        xaxis={"gridcolor": "rgba(70, 91, 140, .13)"},
        yaxis={"gridcolor": "rgba(70, 91, 140, .13)"},
        height=415,
        margin={"l": 58, "r": 22, "t": 55, "b": 66},
        legend={"orientation": "h", "y": -0.20},
        hovermode="x unified",
        yaxis_title="Adjusted price (USD)",
        separators=".,",
    )
    return fig


def performance_table(model):
    return pd.DataFrame([
        ("Linear regression", model["linear"]["mae"], model["linear"]["rmse"]),
        ("Naive baseline", model["naive"]["mae"], model["naive"]["rmse"]),
    ], columns=["Method", "MAE (USD)", "RMSE (USD)"])


def performance_summary(model):
    lower = [label for key, label in (("mae", "MAE"), ("rmse", "RMSE"))
             if round(model["linear"][key], 4) < round(model["naive"][key], 4)]
    if len(lower) == 2:
        return "Linear regression had lower MAE and RMSE on this holdout."
    if lower:
        return f"Linear regression beat the baseline only on {lower[0]} on this holdout."
    if all(round(model["linear"][key], 4) > round(model["naive"][key], 4)
           for key in ("mae", "rmse")):
        return "The naive baseline had lower MAE and RMSE on this holdout."
    return "Linear regression did not improve either metric at the displayed precision."


def signal_stats(data):
    events = data[data["signal"] != 0]["signal"]
    if events.empty:
        return 0, 0, "None", "No crossover in the selected window"
    label = "Bullish" if events.iloc[-1] == 1 else "Bearish"
    return int((events == 1).sum()), int((events == -1).sum()), label, f"{events.index[-1]:%b %d, %Y}"
