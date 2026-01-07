import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt

st.set_page_config(page_title="Crypto Time Series Analysis", layout="wide")

st.title("Cryptocurrency Time Series Analysis")
st.write("Bitcoin (BTC-USD) Price Analysis & Forecasting")

@st.cache_data
def load_data():
    df = pd.read_csv("data/crypto_data.csv")
    df["Date"] = pd.to_datetime(df["Date"])
    df["Close"] = pd.to_numeric(df["Close"], errors="coerce")
    df.dropna(inplace=True)
    df.set_index("Date", inplace=True)
    return df

df = load_data()
st.sidebar.header("Options")
days = st.sidebar.slider(
    "Select number of days for Moving Average",
    min_value=5,
    max_value=200,
    value=30
)
st.subheader("Bitcoin Closing Price")
fig1, ax1 = plt.subplots(figsize=(10, 4))
ax1.plot(df.index, df["Close"], label="Close Price")
ax1.set_xlabel("Date")
ax1.set_ylabel("Price (USD)")
ax1.legend()
st.pyplot(fig1)
st.subheader(f"{days}-Day Moving Average")
df["MA"] = df["Close"].rolling(days).mean()

fig2, ax2 = plt.subplots(figsize=(10, 4))
ax2.plot(df.index, df["Close"], label="Close Price", alpha=0.5)
ax2.plot(df.index, df["MA"], label="Moving Average", color="red")
ax2.legend()
st.pyplot(fig2)
st.subheader("Daily Returns (Volatility)")
df["Daily_Return"] = df["Close"].pct_change()

fig3, ax3 = plt.subplots(figsize=(10, 4))
ax3.plot(df.index, df["Daily_Return"])
ax3.set_ylabel("Return")
st.pyplot(fig3)

st.success("Dashboard loaded successfully!")
