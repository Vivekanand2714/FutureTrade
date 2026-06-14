# FutureTrade

Predict future stock prices using Monte Carlo simulations powered by GBM, Heston, and OU models. Fetches live market data and visualizes historical vs predicted price paths.

Semester Project | Quantitative Finance & Python | Amrita Vishwa Vidyapeetham

---

## Table of Contents

1. [Project Overview](#1-project-overview)
2. [Models Used](#2-models-used)
3. [Architecture](#3-architecture)
4. [Directory Structure](#4-directory-structure)
5. [Prerequisites](#5-prerequisites)
6. [Installation](#6-installation)
7. [How to Run](#7-how-to-run)
8. [How It Works](#8-how-it-works)
9. [Full Source Code](#9-full-source-code)
10. [Tech Stack](#10-tech-stack)
11. [API Reference](#11-api-reference)
12. [Author](#12-author)

---

## 1. Project Overview

| Property       | Details                                      |
|----------------|----------------------------------------------|
| Language       | Python 3.x                                   |
| Data Source    | Twelve Data API (up to 5 years daily OHLCV)  |
| Models         | GBM, Heston Stochastic Volatility, OU Process|
| UI             | Tkinter (dialog boxes) + Matplotlib (charts) |
| Prediction Range | 1 to 365 days                              |
| Supported Symbols | Any global stock (AAPL, TSLA, RELIANCE.BSE, etc.) |

FutureTrade is a Python-based quantitative stock price predictor that:

- Fetches up to **5 years of real daily closing prices** from the Twelve Data API
- Applies **three stochastic models** to simulate future price paths
- Displays **three separate charts** — historical data, future predictions, and a combined view
- Uses a simple **Tkinter GUI** so no command-line arguments are needed

---

## 2. Models Used

### 2.1 Geometric Brownian Motion (GBM)

The classic Black-Scholes model for stock price simulation. Assumes log-normally distributed returns with constant drift and volatility.

```
dS = S * exp((μ - 0.5σ²)dt + σ * W * sqrt(dt))
```

- `μ` — mean of daily log-returns
- `σ` — standard deviation of daily log-returns
- `W` — standard normal random shock

### 2.2 Heston Stochastic Volatility Model

An extension of GBM where volatility itself is stochastic and mean-reverting. Uses correlated Brownian motions (Cholesky decomposition) to model the leverage effect.

```
dS = S * exp((drift - 0.5v)dt + sqrt(v * dt) * W2)
dv = kappa * (theta - v)dt + xi * sqrt(v * dt) * W1
W1, W2 correlated with rho = -0.7
```

- `kappa = 2.0` — mean-reversion speed of variance
- `theta` — long-run variance (set to historical variance)
- `xi = 0.3` — volatility of volatility
- `rho = -0.7` — correlation (negative = leverage effect)

### 2.3 Ornstein–Uhlenbeck Mean-Reverting Process

Models stocks that tend to revert to a long-run mean price (useful for stable/dividend stocks).

```
dS = theta * (mean_price - S) * dt + sigma * sqrt(dt) * W
```

- `theta = 0.1` — mean-reversion speed (~10-day half-life)
- `sigma` — return-based volatility scaled to price level
- `mean_price` — historical average closing price

---

## 3. Architecture

```
┌─────────────────────────────────────────────┐
│                  FutureTrade                 │
│                                             │
│  ┌──────────┐    ┌─────────────────────┐   │
│  │ Tkinter  │───▶│  fetch_stock_data() │   │
│  │  GUI     │    │  (Twelve Data API)  │   │
│  └──────────┘    └────────┬────────────┘   │
│                            │                │
│              ┌─────────────▼──────────────┐ │
│              │     Stock Price Series      │ │
│              └──┬──────────┬──────────┬───┘ │
│                 │          │          │      │
│          ┌──────▼──┐ ┌─────▼───┐ ┌───▼───┐ │
│          │  GBM    │ │ Heston  │ │  OU   │ │
│          └──────┬──┘ └─────┬───┘ └───┬───┘ │
│                 └──────────▼──────────┘      │
│                      │                       │
│              ┌────────▼────────┐             │
│              │  Matplotlib     │             │
│              │  3 Chart Views  │             │
│              └─────────────────┘             │
└─────────────────────────────────────────────┘
```

---

## 4. Directory Structure

```
FutureTrade/
├── futuretrade.py    # Main application — all models + GUI + charts
├── requirements.txt  # Python dependencies
├── .gitignore        # Ignored files (venv, __pycache__, etc.)
└── README.md         # This file
```

---

## 5. Prerequisites

- Python 3.8 or higher
- pip
- A free API key from [Twelve Data](https://twelvedata.com/) (one is already included for demo use)
- Internet connection (to fetch live stock data)

---

## 6. Installation

```bash
# 1. Clone the repository
git clone https://github.com/Vivekanand2714/FutureTrade.git
cd FutureTrade

# 2. Create and activate a virtual environment
python -m venv venv

# On Windows
venv\Scripts\activate

# On macOS/Linux
source venv/bin/activate

# 3. Install dependencies
pip install -r requirements.txt
```

---

## 7. How to Run

```bash
python futuretrade.py
```

The application will:

1. Open a dialog — enter a stock symbol (e.g. `AAPL`, `TSLA`, `RELIANCE.BSE`, `INFY.BSE`)
2. Open a second dialog — enter number of days to predict (1–365)
3. Fetch up to 5 years of historical data from Twelve Data
4. Display **Chart 1** — Historical closing prices (up to 5 years)
5. Display **Chart 2** — Future predictions from all three models
6. Display **Chart 3** — Combined view of history + predictions

---

## 8. How It Works

```
User Input (symbol + days)
        │
        ▼
fetch_stock_data()
  └── GET https://api.twelvedata.com/time_series
  └── Returns daily closing prices as pandas Series
        │
        ▼
Three models run in parallel:
  ├── geometric_brownian_motion()      → GBM path (red)
  ├── heston_stochastic_volatility()   → Heston path (green)
  └── mean_reverting_ou_process()      → OU path (orange)
        │
        ▼
matplotlib renders 3 figures:
  ├── Historical chart
  ├── Predictions-only chart
  └── Combined chart (history + all 3 predictions)
```

---

## 9. Full Source Code

```python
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
    # Use a meaningful mean-reversion speed (~0.1 per day → ~10-day half-life)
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
    plt.plot(future, ou, '--', label='Ornstein-Uhlenbeck (orange)', color='orange')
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
```

---

## 10. Tech Stack

| Library        | Purpose                                      |
|----------------|----------------------------------------------|
| `pandas`       | Data manipulation and time series handling   |
| `numpy`        | Mathematical operations and random sampling  |
| `requests`     | HTTP calls to Twelve Data API                |
| `tkinter`      | GUI dialogs for user input                   |
| `matplotlib`   | Plotting historical and predicted price charts|
| `time`         | Retry delay on API failures                  |

---

## 11. API Reference

Data is fetched from [Twelve Data](https://twelvedata.com/) using the `/time_series` endpoint.

| Parameter    | Value         |
|--------------|---------------|
| `symbol`     | User-provided (e.g. AAPL) |
| `interval`   | `1day`        |
| `outputsize` | `1500` (~5 years of trading days) |
| `apikey`     | Your API key  |

Example request:
```
GET https://api.twelvedata.com/time_series?symbol=AAPL&interval=1day&outputsize=1500&apikey=YOUR_KEY
```

---

## 12. Author

Amrita Vishwa Vidyapeetham

**Venkata Sai Vivekanand Tammana**
Computer Science Engineering Student | AWS Certified Cloud Practitioner
Data Analytics, Machine Learning & NLP Enthusiast

[GitHub](https://github.com/Vivekanand2714)
