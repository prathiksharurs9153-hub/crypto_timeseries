import pandas as pd
import matplotlib.pyplot as plt
from statsmodels.tsa.stattools import adfuller

df = pd.read_csv("data/crypto_data.csv")

df["Date"] = pd.to_datetime(df["Date"])
df.set_index("Date", inplace=True)

df["Close"] = pd.to_numeric(df["Close"], errors="coerce")
df.dropna(inplace=True)

print("ADF Test on Original Data")
adf_result = adfuller(df["Close"])

print(f"ADF Statistic: {adf_result[0]}")
print(f"p-value: {adf_result[1]}")

plt.figure(figsize=(10,5))
plt.plot(df["Close"])
plt.title("Original Bitcoin Closing Price")
plt.show()

df["Close_diff"] = df["Close"].diff()
df.dropna(inplace=True)

print("\nADF Test on Differenced Data")
adf_diff = adfuller(df["Close_diff"])

print(f"ADF Statistic: {adf_diff[0]}")
print(f"p-value: {adf_diff[1]}")

plt.figure(figsize=(10,5))
plt.plot(df["Close_diff"])
plt.title("Differenced Bitcoin Price")
plt.show()

df.to_csv("data/processed_data.csv")
print("\nProcessed data saved to data/processed_data.csv")
