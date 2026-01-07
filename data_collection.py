import yfinance as yf
import pandas as pd
import os

def download_crypto_data():
    os.makedirs("data", exist_ok=True)

    df = yf.download(
        "BTC-USD",
        start="2018-01-01",
        auto_adjust=False,
        progress=False
    )

    df.reset_index(inplace=True)

    df.to_csv("data/crypto_data.csv", index=False)
    print("Clean data downloaded and saved to data/crypto_data.csv")

if __name__ == "__main__":
    download_crypto_data()
