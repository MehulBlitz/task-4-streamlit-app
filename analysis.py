"""Interactive historical analysis using adjusted daily closes."""

import pandas as pd
import plotly.graph_objects as go

from forecast import FEATURES, add_features, load_snapshot, predict


def trend_data(history, short, long):
    data = history.copy()
    fast = data["ma_20"] = data["Close"].rolling(short).mean()
    slow = data["ma_50"] = data["Close"].rolling(long).mean()
    data["signal"] = ((fast > slow) & (fast.shift() <= slow.shift())).astype(int)
    data["signal"] -= ((fast < slow) & (fast.shift() >= slow.shift())).astype(int)
    return data


def holdout_predictions(ticker, model):
    data = add_features(load_snapshot(ticker))
    data["Actual"] = data["Close"].shift(-1)
    data["Date"] = data.index.to_series().shift(-1)
    rows = data.dropna(subset=FEATURES + ["Actual"])
    rows = rows[rows["Date"].between(model["test_start"], model["test_end"])]
    return pd.DataFrame({
        "Actual": rows["Actual"],
        "Linear regression": predict(rows, model),
        "Naive baseline": rows["Close"],
    }).set_index(pd.DatetimeIndex(rows["Date"], name="Target date"))


def backtest(data, start, end, capital, fee_bps):
    # A signal observed at a close can be executed at the following close.
    # Returns accrue from that execution close onward.
    desired = data["signal"].replace(0, float("nan")).ffill().fillna(0).eq(1)
    position = desired.shift(1, fill_value=False)
    window = data.loc[str(start):str(end)]
    position = position.loc[window.index].astype(int)
    returns = window["Close"].pct_change().fillna(0)
    trades = position.diff().abs().fillna(position.iloc[0])
    costs = 1 - trades * fee_bps / 10000
    strategy = capital * ((1 + returns * position.shift(1, fill_value=0)) * costs).cumprod()
    holding = capital * window["Close"] / window["Close"].iloc[0]
    return pd.DataFrame({"Crossover": strategy, "Buy and hold": holding}), int(trades.sum())


def comparison_chart(frame, title, y_title):
    figure = go.Figure()
    for column, color in zip(frame.columns, ("#24528e", "#a13573", "#694bad")):
        figure.add_scatter(x=frame.index, y=frame[column], name=column, mode="lines",
                           line={"color": color, "width": 2.5})
    figure.update_layout(title=title, template="plotly_white", height=385,
                         paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(249,252,255,.42)",
                         font={"color": "#263758"}, hovermode="x unified",
                         yaxis_title=y_title, legend={"orientation": "h", "y": -0.2},
                         margin={"l": 55, "r": 20, "t": 60, "b": 65})
    return figure
