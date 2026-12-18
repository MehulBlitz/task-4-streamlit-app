"""Colab-friendly Gradio interface for the same models and data."""

from functools import lru_cache
from time import time

import gradio as gr

from forecast import (
    DISCLAIMER, ROOT, TICKERS, add_features, forecast, load_history, performance_summary,
    performance_table, price_chart, signal_stats,
)


@lru_cache(maxsize=len(TICKERS))
def fetch_prices(ticker, hour):
    return load_history(ticker)


def update(ticker, sessions):
    history, source = fetch_prices(ticker, int(time() // 3600))
    data = add_features(history)
    window = data.tail(int(sessions))
    bullish, bearish, recent, recent_date = signal_stats(window)
    model, linear, naive = forecast(ticker, data, source)
    last = data.index[-1]
    summary = f"**{TICKERS[ticker]} ({ticker})** · {source} · Latest session {last:%b %d, %Y}"
    predicted = f"{linear:,.2f} USD" if linear is not None else "Unavailable"
    baseline = f"{naive:,.2f} USD" if naive is not None else "Unavailable"
    details = (
        f"### {ticker} next-trading-day forecast\n"
        f"Forecast origin {last:%b %d, %Y}. The latest close is used regardless of chart zoom."
    )
    if linear is None:
        details += "\n\nA forecast requires complete features and recent prices that overlap the snapshot."
    holdout = (
        f"### {ticker} historical test performance\n"
        f"{model['test_start']} to {model['test_end']} · {model['test_count']} forecasts · Lower is better\n\n"
        f"{performance_summary(model)}"
    )
    table = performance_table(model)
    table_html = table.to_html(
        index=False, classes="ff-metrics-table", border=0, justify="left",
        float_format="{:.4f}".format,
    )
    return (
        summary, f"### Bullish crossovers\n**{bullish}**",
        f"### Bearish crossovers\n**{bearish}**",
        f"### Most recent crossover\n**{recent}**\n\n{recent_date}",
        price_chart(ticker, window), details, f"### Linear regression\n**{predicted}**",
        f"### Naive baseline\n**{baseline}**", holdout, table_html,
    )


def build_demo():
    card = ["ff-glass", "ff-kpi"]
    with gr.Blocks(title="FinanceForecaster", fill_width=True) as demo, gr.Column(elem_classes=["ff-dashboard"]):
        gr.Markdown(
            f"# FinanceForecaster\nExplore US stock trends and compare next-trading-day close forecasts.\n\n> **{DISCLAIMER}**",
            elem_classes=["ff-glass", "ff-hero"],
        )
        with gr.Row(elem_classes=["ff-glass", "ff-controls"]):
            ticker = gr.Dropdown(
                choices=[(f"{symbol} · {name}", symbol) for symbol, name in TICKERS.items()],
                value="AAPL", label="Ticker",
            )
            sessions = gr.Slider(20, 510, step=1, value=126, label="Chart range (trading sessions)")
        summary = gr.Markdown(elem_classes=["ff-glass"])
        with gr.Tabs():
            with gr.Tab("Price trends"):
                with gr.Row():
                    bullish = gr.Markdown(elem_classes=card)
                    bearish = gr.Markdown(elem_classes=card)
                    recent = gr.Markdown(elem_classes=card)
                with gr.Group(elem_classes=["ff-glass"]):
                    chart = gr.Plot(label="Price history", show_label=False)
            with gr.Tab("Forecast"):
                details = gr.Markdown(elem_classes=["ff-glass"])
                with gr.Row():
                    predicted = gr.Markdown(elem_classes=card)
                    baseline = gr.Markdown(elem_classes=card)
            with gr.Tab("Model evaluation"):
                with gr.Column(elem_classes=["ff-glass", "ff-evaluation"]):
                    holdout = gr.Markdown()
                    metrics = gr.HTML()
        inputs = [ticker, sessions]
        outputs = [summary, bullish, bearish, recent, chart, details, predicted, baseline, holdout, metrics]
        demo.load(update, inputs, outputs)
        ticker.change(update, inputs, outputs, show_progress="minimal")
        sessions.release(update, inputs, outputs, show_progress="minimal")
    return demo


def launch_dashboard(**kwargs):
    css = (ROOT / "glass.css").read_text(encoding="utf-8")
    theme = gr.themes.Soft(primary_hue="indigo").set(
        body_background_fill="#eaf3ff",
        body_background_fill_dark="#eaf3ff",
        body_text_color="#18264a",
        body_text_color_dark="#18264a",
        block_background_fill="#f7faff",
        block_background_fill_dark="#f7faff",
        block_title_text_color_dark="#405274",
        input_background_fill_dark="#f8fbff",
    )
    return build_demo().launch(css=css, theme=theme, **kwargs)


if __name__ == "__main__":
    launch_dashboard()
