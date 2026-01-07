import pandas as pd
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error

df = pd.read_csv("data/crypto_data.csv")

df = df[["Date", "Close"]]

df["Date"] = pd.to_datetime(df["Date"])
df["Close"] = pd.to_numeric(df["Close"], errors="coerce")

df.dropna(inplace=True)

for lag in range(1, 6):
    df[f"lag_{lag}"] = df["Close"].shift(lag)

df.dropna(inplace=True)

X = df[[f"lag_{lag}" for lag in range(1, 6)]]
y = df["Close"]

split = int(len(df) * 0.8)
X_train, X_test = X.iloc[:split], X.iloc[split:]
y_train, y_test = y.iloc[:split], y.iloc[split:]

model = RandomForestRegressor(
    n_estimators=100,
    random_state=42
)
model.fit(X_train, y_train)

predictions = model.predict(X_test)

mae = mean_absolute_error(y_test, predictions)
print("Random Forest MAE:", mae)

plt.figure(figsize=(10,5))
plt.plot(y_test.values, label="Actual Prices")
plt.plot(predictions, label="Predicted Prices")
plt.legend()
plt.title("Bitcoin Price Prediction using Random Forest")
plt.show()
