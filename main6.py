import pandas as pd
import numpy as np
import requests
import tkinter as tk
from tkinter import messagebox, simpledialog
import matplotlib.pyplot as plt
import time

API_KEY = "297b19ffc76c49ffada341663e72641d"

def fetch_stock_data(symbol, retries=3, delay=5):
    """Fetch 5 years of daily stock data from Twelve Data."""
    url = f"https://api.twelvedata.com/time_series"
    params = {
        "symbol": symbol,
        "interval": "1day",
        "outputsize": 1500,
        "apikey": API_KEY
    }

    for attempt in range(retries):
        try:
            response = requests.get(url, params=params)
            data = response.json()

            if "values" not in data:
                raise ValueError(data.get("message", "No data returned."))

            df = pd.DataFrame(data["values"])
            df["datetime"] = pd.to_datetime(df["datetime"])
            df.set_index("datetime", inplace=True)
            df.sort_index(inplace=True)
            df["close"] = pd.to_numeric(df["close"], errors='coerce')
            return df["close"].dropna()

        except Exception as e:
            if attempt < retries - 1:
                time.sleep(delay)
            else:
                messagebox.showerror("Error Fetching Data", f"Failed to fetch data for {symbol}.\nReason: {str(e)}")
                return None

def geometric_brownian_motion(stock_prices, num_days):
    returns = np.log(stock_prices / stock_prices.shift(1)).dropna()
    mu, sigma = returns.mean(), returns.std()
    S0 = stock_prices.iloc[-1]
    path = [S0]
    dt = 1
    for _ in range(num_days):
        shock = np.random.normal()
        S0 = S0 * np.exp((mu - 0.5 * sigma ** 2) * dt + sigma * shock * np.sqrt(dt))
        path.append(S0)
    return path

def heston_stochastic_volatility(stock_prices, num_days):
    returns = np.log(stock_prices / stock_prices.shift(1)).dropna()
    drift, vol = returns.mean(), returns.std()
    S0, v0 = stock_prices.iloc[-1], vol ** 2
    # kappa: mean-reversion speed, theta: long-run variance, xi: vol-of-vol
    # rho: correlation between asset and variance Brownian motions
    kappa, theta, xi, rho = 2.0, vol ** 2, 0.3, -0.7
    dt = 1
    path = [S0]
    for _ in range(num_days):
        Z1, Z2 = np.random.normal(), np.random.normal()
        # Correlate the two Brownian motions using Cholesky decomposition
        W1 = Z1
        W2 = rho * Z1 + np.sqrt(1 - rho ** 2) * Z2
        v0 = max(v0 + kappa * (theta - v0) * dt + xi * np.sqrt(max(v0, 0) * dt) * W1, 0)
        S0 = S0 * np.exp((drift - 0.5 * v0) * dt + np.sqrt(max(v0, 0) * dt) * W2)
        path.append(S0)
    return path

def mean_reverting_ou_process(stock_prices, num_days):
    returns = np.log(stock_prices / stock_prices.shift(1)).dropna()
    mean_price = stock_prices.mean()
    S0 = stock_prices.iloc[-1]
    # Use a meaningful mean-reversion speed (e.g. ~0.1 per day → ~25 days half-life)
    # and return-based volatility scaled to price level
    theta = 0.1
    sigma = returns.std() * S0  # scale volatility proportionally to current price
    dt = 1
    path = [S0]
    for _ in range(num_days):
        W = np.random.normal()
        S0 = S0 + theta * (mean_price - S0) * dt + sigma * np.sqrt(dt) * W
        # Prevent price going negative
        S0 = max(S0, 0.01)
        path.append(S0)
    return path

def run():
    root = tk.Tk()
    root.withdraw()

    # Ask user for stock symbol
    symbol = simpledialog.askstring("Stock Symbol", "Enter the stock symbol (e.g., AAPL, TSLA, RELIANCE.BSE):")
    if not symbol:
        return

    # Ask user for number of prediction days
    days = simpledialog.askinteger("Prediction Days", "How many days to predict?", minvalue=1, maxvalue=365)
    if not days:
        return

    data = fetch_stock_data(symbol.upper())
    if data is None:
        return

    # Generate prediction paths
    gbm = geometric_brownian_motion(data, days)
    heston = heston_stochastic_volatility(data, days)
    ou = mean_reverting_ou_process(data, days)
    future = pd.date_range(start=data.index[-1], periods=days + 1)

    # Historical graph
    plt.figure(figsize=(10, 4))
    plt.plot(data.index, data.values, color='blue', label='Historical (5y)', linewidth=2)
    plt.title(f"{symbol.upper()} — Historical (up to 5 years)")
    plt.xlabel("Date")
    plt.ylabel("Price")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.show()

    # Prediction graph
    plt.figure(figsize=(10, 4))
    plt.plot(future, gbm, '--', label='GBM (red)', color='red')
    plt.plot(future, heston, '--', label='Heston (green)', color='green')
    plt.plot(future, ou, '--', label='Ornstein–Uhlenbeck (orange)', color='orange')
    plt.title(f"{symbol.upper()} — Predictions (Next {days} Days)")
    plt.xlabel("Date")
    plt.ylabel("Predicted Price")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.show()

    # Combined graph
    plt.figure(figsize=(10, 4))
    plt.plot(data.index, data.values, label='Historical', color='blue', linewidth=2)
    plt.plot(future, gbm, '--', label='GBM', color='red')
    plt.plot(future, heston, '--', label='Heston', color='green')
    plt.plot(future, ou, '--', label='OU', color='orange')
    plt.title(f"{symbol.upper()} — Combined View (History + Predictions)")
    plt.xlabel("Date")
    plt.ylabel("Price")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    run()
