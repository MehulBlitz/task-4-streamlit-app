





---
title: FinanceForecaster
colorFrom: blue
colorTo: purple
sdk: gradio
sdk_version: "6.33.0"
python_version: "3.12"
app_file: gradio_app.py
---

# FinanceForecaster · Task 4

FinanceForecaster turns the Week 2 crossover analysis and the Week 3 next-day forecasting exercise into an interactive dashboard for Apple (AAPL), Microsoft (MSFT), and NVIDIA (NVDA).

************************************************************************************************************************************************************

https://github.com/user-attachments/assets/026c3c48-6010-4c8c-af87-c4965ac50f87

************************************************************************************************************************************************************
**Not financial advice. For educational purposes only.**

## Run Streamlit locally

Install Python 3.11 or newer. Open a terminal in this project folder and run:

```bash
python -m venv .venv
```

Activate the environment in PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

On macOS or Linux, run `source .venv/bin/activate` instead. Then install dependencies and start the app:

```bash
python -m pip install -r requirements.txt
streamlit run app.py
```

Open the local URL printed in the terminal, usually `http://localhost:8501`. Pick a ticker and date range in the controls above the tabs. The 1M, 3M, 6M and All buttons select trading-session ranges. Refresh prices clears the ticker cache and requests fresh data.

- **Price trends** includes adjustable short and long moving averages, crossover counts, return, annualized volatility, maximum drawdown and a CSV download. A bullish signal means the short moving average crossed above the long moving average. A bearish signal means it crossed below. Volatility uses daily return standard deviation multiplied by the square root of 252.
- **Forecast** uses the latest available session and the fixed Week 3 features, including 20- and 50-session averages. The adjustable trend indicators affect the trend chart and backtest.
- **Model evaluation** toggles between historical holdout prices and absolute forecast errors and provides a CSV download.
- **Backtest** compares a configurable investment and transaction cost against buy and hold. A crossover determines the position at the following session's close. Returns accrue after execution. The starting position reflects signals before the selected date. The strategy stays long or in cash and applies the chosen per-transaction cost at entry and position changes. Buy and hold assumes zero fees. This is an illustrative simulation with no taxes, slippage or cash interest.

## Deploy to Streamlit Community Cloud

1. Create a GitHub repository and upload the contents of this project folder, including `.streamlit/config.toml`, `models/`, `app.py`, `analysis.py`, `forecast.py`, `glass.css`, and `requirements.txt`.
2. Sign in to [Streamlit Community Cloud](https://share.streamlit.io/) using GitHub and create an app.
3. Select your repository and branch (usually `main`). Set the main file path to `app.py` and choose Python 3.12 under advanced settings.
4. Deploy and open the generated `streamlit.app` URL. The bundled snapshots provide a fallback if the cloud runtime cannot fetch Yahoo Finance data.

[Official deployment documentation](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/deploy)

## Run Gradio in Google Colab

Upload **FinanceForecaster_Task_4_Colab.ipynb** to Colab and run the two cells in **Task 4 — Gradio dashboard**. The notebook continues the earlier project and includes the dashboard files and all three model snapshots. A CPU runtime is sufficient. Colab may display a temporary Gradio share link that anyone with the link can open while the runtime is active. Stop the launch cell or disconnect the runtime to close it.

To run Gradio locally, use the same environment and run `python gradio_app.py`.

## Host Gradio with a permanent link

1. Create a [Hugging Face Space](https://huggingface.co/new-space) and choose the **Gradio** SDK. Choose Public if you want to share the link with anyone.
2. Upload this README, `requirements.txt`, `gradio_app.py`, `forecast.py`, `glass.css`, and the entire `models/` folder to the Space root. The README header selects the Gradio entry point. Once the build succeeds, share the Space URL.
3. Free **CPU Basic** sleeps after inactivity and wakes when visited. For a warm app around the clock, use **CPU Upgrade** and leave the sleep setting at **Never**. Running paid hardware is billed. A GPU is unnecessary for these saved linear models. [Hugging Face hardware and sleep settings](https://huggingface.co/docs/hub/spaces-gpus#set-a-custom-sleep-time)

## How the forecast works

1. For each ticker, sort adjusted closing prices by trading date. Compute 20- and 50-session simple moving averages, the one-session percentage return, and the previous session's close.
2. Shift the adjusted close one row backward to label each feature row with the next trading session's price. Drop rows with incomplete features or targets.
3. Fit a separate scikit-learn `LinearRegression` on the first 80% of usable rows for each ticker. Evaluate on the final 20%. The naive baseline carries the current adjusted close forward one session.
4. Save the model coefficients, intercept, and holdout metrics in `models/<ticker>.json`. The dashboard loads these artifacts and applies the linear equation to the latest feature row. Run `python train_models.py` to reproduce them from the included snapshots.

MAE is the mean absolute miss in USD. RMSE gives larger misses more weight. Lower is better on both metrics. The displayed holdout scores are tied to the bundled training snapshots and remain fixed when live data arrives. Changing the chart window also leaves those scores unchanged.

## Data and limitations

- The app requests roughly two years of adjusted daily closes from Yahoo Finance through yfinance. Streamlit caches each ticker for one hour. The request excludes the current New York calendar day to avoid using an unfinished daily bar. A new close can therefore appear the following day.
- When a live download fails or returns older data than the bundled snapshot, the app uses the included snapshot and labels its source and latest session. If Yahoo revises the price scale due to a corporate action, the live forecast uses the last date shared with the snapshot to align the input and output scales.
- Results apply to three US equities and one holdout per ticker. Market regimes can change, and lower historical errors do not imply profitability. Adjusted prices may be revised by the provider. The model has no prediction interval and does not include trading costs, execution delays, or intraday information.
- Models are frozen until explicitly retrained. If live data no longer overlaps the frozen snapshot, the dashboard can still chart prices and show historical scores, but the next-session forecast is unavailable.
