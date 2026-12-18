"""Recreate the model and chronological holdout metrics for each snapshot."""

import json

from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error

from forecast import FEATURES, ROOT, TICKERS, add_features, load_snapshot, predict


def fit(ticker):
    data = add_features(load_snapshot(ticker))
    data["next_close"] = data["Close"].shift(-1)
    data["target_date"] = data.index.to_series().shift(-1)
    data = data.dropna(subset=FEATURES + ["next_close"])
    split = int(0.8 * len(data))
    train, test = data.iloc[:split], data.iloc[split:]
    if train.empty or test.empty or train["target_date"].max() > test.index.min():
        raise ValueError(f"{ticker} needs a valid chronological split.")

    estimator = LinearRegression().fit(train[FEATURES], train["next_close"])
    model = {
        "ticker": ticker,
        "features": FEATURES,
        "coefficients": estimator.coef_.tolist(),
        "intercept": float(estimator.intercept_),
        "train_count": len(train),
        "train_end": train["target_date"].iloc[-1].date().isoformat(),
        "test_count": len(test),
        "test_start": test["target_date"].iloc[0].date().isoformat(),
        "test_end": test["target_date"].iloc[-1].date().isoformat(),
    }
    actual = test["next_close"]
    for name, predictions in (
        ("linear", predict(test, model)),
        ("naive", test["Close"]),
    ):
        model[name] = {
            "mae": mean_absolute_error(actual, predictions),
            "rmse": mean_squared_error(actual, predictions) ** 0.5,
        }
    path = ROOT / "models" / f"{ticker}.json"
    path.write_text(json.dumps(model, indent=2) + "\n", encoding="utf-8")
    print(ticker, model["test_start"], model["test_end"], model["linear"], model["naive"])


if __name__ == "__main__":
    for symbol in TICKERS:
        fit(symbol)
