"""Streamlit dashboard for FinanceForecaster."""

import streamlit as st

from analysis import backtest, comparison_chart, holdout_predictions, trend_data

from forecast import (
    DISCLAIMER, ROOT, TICKERS, add_features, forecast, load_history, performance_summary,
    performance_table, price_chart, signal_stats,
)

st.set_page_config(page_title="FinanceForecaster", layout="wide")
st.html(f"<style>{(ROOT / 'glass.css').read_text(encoding='utf-8')}</style>")


@st.cache_data(ttl=3600, show_spinner=False)
def fetch_prices(ticker):
    return load_history(ticker)


with st.container(key="ff_header"):
    st.title("FinanceForecaster")
    st.write("Explore US stock trends and compare next-trading-day close forecasts.")
    st.warning(DISCLAIMER)

with st.container(key="ff_controls"):
    picker, dates = st.columns([1, 2])
    ticker = picker.selectbox("Ticker", list(TICKERS), format_func=lambda symbol: f"{symbol} · {TICKERS[symbol]}")
    if picker.button("Refresh prices", help="Clear this ticker's one-hour cache and try Yahoo Finance again"):
        fetch_prices.clear(ticker)
    with st.spinner(f"Loading {ticker} prices…"):
        history, source = fetch_prices(ticker)
    data = add_features(history)
    first_date = data.index[0].date()
    last_date = data.index[-1].date()
    preset_key = f"preset_{ticker}"
    count_selected, revision = st.session_state.get(preset_key, (126, 0))
    for button, (label, count) in zip(dates.columns(4), (("1M", 21), ("3M", 63), ("6M", 126), ("All", len(data)))):
        if button.button(label, key=f"range_{label}"):
            count_selected, revision = count, revision + 1
            st.session_state[preset_key] = (count_selected, revision)
    start, end = dates.slider(
        "Chart date range",
        min_value=first_date,
        max_value=last_date,
        value=(data.index[max(0, len(data) - count_selected)].date(), last_date),
        format="MMM D, YYYY",
        key=f"dates_{ticker}_{last_date}_{revision}",
    )
    st.caption(f"{source} · Latest session {last_date:%b %d, %Y}")

trends, forecasts, evaluation, strategy = st.tabs(["Price trends", "Forecast", "Model evaluation", "Backtest"])
model, linear, naive = forecast(ticker, data, source)

with trends:
    with st.container(key="ff_indicators"):
        st.subheader("Trend analysis")
        fast_col, slow_col = st.columns(2)
        short = fast_col.select_slider("Short moving average", [5, 10, 20, 30], value=20)
        long = slow_col.select_slider("Long moving average", [35, 50, 100, 200], value=50)
    trend = trend_data(data, short, long)
    window = trend.loc[str(start):str(end)]
    if window.empty:
        st.info("No trading sessions in this date range. Expand the date range to see prices.")
    else:
        bullish, bearish, recent, recent_date = signal_stats(window)
        up, down, signal = st.columns(3)
        with up.container(key="ff_bullish"):
            st.metric("Bullish crossovers", bullish)
        with down.container(key="ff_bearish"):
            st.metric("Bearish crossovers", bearish)
        with signal.container(key="ff_recent"):
            st.metric("Most recent crossover", recent)
            st.caption(recent_date)
        with st.container(key="ff_chart"):
            st.subheader(f"{TICKERS[ticker]} ({ticker})")
            st.plotly_chart(price_chart(ticker, window, short, long), theme=None, width="stretch", config={"displaylogo": False})
            changes = window["Close"].pct_change().dropna()
            gain = window["Close"].iloc[-1] / window["Close"].iloc[0] - 1
            drawdown = (window["Close"] / window["Close"].cummax() - 1).min()
            returns, risk, loss = st.columns(3)
            returns.metric("Period return", f"{gain:.2%}")
            risk.metric("Annualized volatility", f"{changes.std() * 252**.5:.2%}" if len(changes) > 1 else "—")
            loss.metric("Maximum drawdown", f"{drawdown:.2%}")
            st.download_button("Download selected price data", window.to_csv(), f"{ticker}_analysis.csv", "text/csv")

with forecasts:
    with st.container(key="ff_forecast_intro"):
        st.subheader(f"{ticker} next-trading-day forecast")
        st.caption(
            f"Forecast origin {last_date:%b %d, %Y} · Adjusted USD · "
            "Uses the latest available close regardless of the chart date range."
        )
    if linear is None:
        st.info("A forecast requires complete features and recent prices that overlap the model snapshot.")
    else:
        predicted, baseline = st.columns(2)
        with predicted.container(key="ff_prediction"):
            st.metric("Linear regression", f"${linear:,.2f}", f"{(linear / naive - 1):+.2%} vs last close", delta_color="off")
        with baseline.container(key="ff_baseline"):
            st.metric("Naive baseline · carry forward", f"${naive:,.2f}")

with evaluation:
    with st.container(key="ff_evaluation"):
        st.subheader(f"{ticker} historical test performance")
        st.caption(f"{model['test_start']} to {model['test_end']} · {model['test_count']} forecasts · Lower is better")
        st.dataframe(
            performance_table(model), hide_index=True, width="stretch",
            column_config={"MAE (USD)": st.column_config.NumberColumn(format="%.4f"),
                           "RMSE (USD)": st.column_config.NumberColumn(format="%.4f")},
        )
        st.write(performance_summary(model))
        heldout = holdout_predictions(ticker, model)
        display_mode = st.radio("Compare forecasts", ["Prices", "Absolute errors"], horizontal=True)
        chart_data = heldout if display_mode == "Prices" else heldout[["Linear regression", "Naive baseline"]].sub(heldout["Actual"], axis=0).abs()
        st.plotly_chart(comparison_chart(chart_data, f"{ticker} held-out {display_mode.lower()}", "USD"), theme=None, width="stretch")
        st.download_button("Download holdout predictions", heldout.to_csv(), f"{ticker}_holdout.csv", "text/csv")

    with st.expander("Forecast assumptions"):
        st.write(
            "The model was fitted once on the first 80% of the training snapshot's usable rows. "
            " The last 20% supplied the test metrics. Current features use Yahoo Finance adjusted closes."
            " The forecast estimates one trading session ahead and does not include a confidence interval."
        )

with strategy:
    with st.container(key="ff_backtest"):
        st.subheader("Crossover strategy vs. buy and hold")
        st.caption(f"Selected {short}/{long}-session moving averages · Long or cash · Signals execute at the following close.")
        investment_col, fee_col = st.columns(2)
        capital = investment_col.number_input("Starting investment (USD)", min_value=100.0, max_value=1000000.0, value=1000.0, step=100.0)
        fee = fee_col.slider("Trading cost per strategy transaction (bps)", 0, 100, 10)
        if window.empty:
            st.info("Select a date range containing trading sessions.")
        else:
            equity, trades = backtest(trend, start, end, capital, fee)
            first, second, third = st.columns(3)
            first.metric("Crossover ending value", f"${equity['Crossover'].iloc[-1]:,.2f}")
            second.metric("Buy and hold ending value", f"${equity['Buy and hold'].iloc[-1]:,.2f}")
            third.metric("Strategy transactions", trades)
            st.plotly_chart(comparison_chart(equity, "Portfolio value over time", "Investment value (USD)"), theme=None, width="stretch")
            st.caption("Illustrative historical simulation using adjusted closes. Buy and hold assumes no fees. Strategy costs apply at entry and each position change. Taxes and slippage are excluded.")
