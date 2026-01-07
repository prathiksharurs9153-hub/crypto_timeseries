import pandas as pd
import pickle
import os
from statsmodels.tsa.arima.model import ARIMA
import matplotlib.pyplot as pl

PROCESSED_DIR = "data"
MODEL_DIR = "models/arima"

def train_arima(order=(5,1,0), forecast_steps=30):
    df = pd.read_csv(f"{PROCESSED_DIR}/processed_data.csv", index_col="Date", parse_dates=True)

    ts = df["Close"]

    model = ARIMA(ts, order=order)
    model_fit = model.fit()
    print(model_fit.summary())

    os.makedirs(MODEL_DIR, exist_ok=True)
    model_file = f"{MODEL_DIR}/btc_arima.pkl"
    with open(model_file, "wb") as f:
        pickle.dump(model_fit, f)
    print(f"ARIMA model saved to {model_file}")

    forecast = model_fit.forecast(steps=forecast_steps)
    print(f"\nNext {forecast_steps} days forecast:")
    print(forecast)

    plt.figure(figsize=(12,6))
    plt.plot(ts, label="Historical Close")
    plt.plot(forecast.index, forecast.values, label="Forecast", color="red")
    plt.title("Bitcoin ARIMA Forecast")
    plt.xlabel("Date")
    plt.ylabel("Price")
    plt.legend()
    plt.show()

    return model_fit, forecast

if __name__ == "__main__":
    train_arima()
