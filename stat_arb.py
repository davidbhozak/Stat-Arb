import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import yfinance as yf
from statsmodels.tsa.stattools import coint, adfuller
import warnings
warnings.filterwarnings("ignore")

# CONFIGURATION
# Classic pairs — same sector, highly correlated
PAIR = ("KO", "PEP")   # Coke vs Pepsi
START_DATE = "2021-01-01"
END_DATE = "2025-12-31"

# STEP 1: Fetch price data
print(f"Fetching data for {PAIR[0]} and {PAIR[1]}...")
data = yf.download(list(PAIR), start=START_DATE, end=END_DATE)["Close"]
data = data.dropna()

print(f"Fetched {len(data)} trading days")
print(data.tail())

# STEP 2: Scan energy sector for cointegration
START_DATE = "2010-01-01"
END_DATE = "2019-12-31"

universe = ["XOM", "CVX", "COP", "SLB", "BP", "MPC"]

print(f"Fetching data for {len(universe)} energy stocks...")
raw = yf.download(universe, start=START_DATE, end=END_DATE, progress=False)["Close"].dropna()

print(f"Running cointegration scan on {len(universe)} stocks ({len(universe)*(len(universe)-1)//2} pairs)...")

results = []
for i in range(len(universe)):
    for j in range(i+1, len(universe)):
        s1, s2 = universe[i], universe[j]
        if s1 not in raw.columns or s2 not in raw.columns:
            continue
        try:
            score, pvalue, _ = coint(raw[s1], raw[s2])
            results.append({"pair": f"{s1}/{s2}", "s1": s1, "s2": s2, "pvalue": pvalue})
        except:
            continue

results_df = pd.DataFrame(results).sort_values("pvalue")
cointegrated = results_df[results_df["pvalue"] < 0.05]

print(f"\nFound {len(cointegrated)} cointegrated pairs out of {len(results)} tested:")
print(results_df.to_string(index=False))

# STEP 3: Select best pair and calculate spread
import statsmodels.api as sm

STOCK1, STOCK2 = "XOM", "MPC"
pair_data = raw[[STOCK1, STOCK2]].dropna()

# Calculate hedge ratio
model = sm.OLS(pair_data[STOCK1], sm.add_constant(pair_data[STOCK2])).fit()
hedge_ratio = model.params[STOCK2]
spread = pair_data[STOCK1] - hedge_ratio * pair_data[STOCK2]

# Calculate z-score
spread_mean = spread.mean()
spread_std = spread.std()
zscore = (spread - spread_mean) / spread_std

print(f"Pair: {STOCK1} / {STOCK2}")
print(f"Hedge ratio: {hedge_ratio:.4f}")
print(f"Spread mean: {spread_mean:.4f}")
print(f"Spread std:  {spread_std:.4f}")

# Plot spread and z-score
fig, axes = plt.subplots(2, 1, figsize=(14, 8))

axes[0].plot(spread, label="Spread")
axes[0].axhline(spread_mean, color="black", linestyle="--", label="Mean")
axes[0].set_title(f"{STOCK1}/{STOCK2} Spread")
axes[0].legend()
axes[0].grid(True, alpha=0.3)

axes[1].plot(zscore, label="Z-score")
axes[1].axhline(2, color="red", linestyle="--", label="Entry (+2)")
axes[1].axhline(-2, color="green", linestyle="--", label="Entry (-2)")
axes[1].axhline(0, color="black", linestyle="--", label="Exit (0)")
axes[1].set_title("Z-score")
axes[1].legend()
axes[1].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig("spread_zscore.png")
plt.show()

# STEP 4: Backtest the pairs trading strategy
ENTRY_THRESHOLD = 1.5
EXIT_THRESHOLD = 0.5
CAPITAL = 10000

position = 0
trades = []
pnl = []
capital = CAPITAL

for i in range(1, len(zscore)):
    z = zscore.iloc[i]
    date = zscore.index[i]

    if position == 0:
        if z > ENTRY_THRESHOLD:
            position = -1
            entry_price = spread.iloc[i]
            entry_date = date
        elif z < -ENTRY_THRESHOLD:
            position = 1
            entry_price = spread.iloc[i]
            entry_date = date

    elif position != 0:
        if abs(z) < EXIT_THRESHOLD or (position == -1 and z < 0) or (position == 1 and z > 0):
            exit_price = spread.iloc[i]
            shares = capital / entry_price
            pnl_trade = position * shares * (exit_price - entry_price)
            capital += pnl_trade
            trades.append({
                "entry_date": entry_date,
                "exit_date": date,
                "position": "short spread" if position == -1 else "long spread",
                "entry_price": entry_price,
                "exit_price": exit_price,
                "pnl": pnl_trade
            })
            position = 0

    pnl.append(capital)

trades_df = pd.DataFrame(trades)
pnl_series = pd.Series(pnl, index=zscore.index[1:])

print(f"\nBacktest Results: XOM/MPC (2010-2019)")
print(f"Total trades:     {len(trades_df)}")
print(f"Winning trades:   {len(trades_df[trades_df['pnl'] > 0])}")
print(f"Losing trades:    {len(trades_df[trades_df['pnl'] < 0])}")
print(f"Total PnL:        ${trades_df['pnl'].sum():.2f}")
print(f"Final capital:    ${capital:.2f}")
print(f"Return:           {(capital - CAPITAL) / CAPITAL * 100:.2f}%")
print(f"Sharpe Ratio:     {pnl_series.pct_change().mean() / pnl_series.pct_change().std() * np.sqrt(252):.4f}")

# Plot equity curve
plt.figure(figsize=(14, 6))
plt.plot(pnl_series, label="Strategy Equity Curve")
plt.axhline(CAPITAL, color="black", linestyle="--", label="Starting Capital")
plt.xlabel("Date")
plt.ylabel("Capital ($)")
plt.title("XOM/MPC Pairs Trading Strategy — Equity Curve")
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("equity_curve.png")
plt.show()

# STEP 5: Out-of-sample test (2020-2025)
print("\nFetching out-of-sample data (2020-2025)...")
oos_data = yf.download(["XOM", "MPC"], start="2020-01-01", end="2025-12-31", progress=False)["Close"].dropna()

# Use same hedge ratio from in-sample
oos_spread = oos_data["XOM"] - hedge_ratio * oos_data["MPC"]
oos_zscore = (oos_spread - spread_mean) / spread_std

# Run same backtest on OOS data
position = 0
trades_oos = []
pnl_oos = []
capital_oos = CAPITAL

for i in range(1, len(oos_zscore)):
    z = oos_zscore.iloc[i]
    date = oos_zscore.index[i]

    if position == 0:
        if z > ENTRY_THRESHOLD:
            position = -1
            entry_price = oos_spread.iloc[i]
            entry_date = date
        elif z < -ENTRY_THRESHOLD:
            position = 1
            entry_price = oos_spread.iloc[i]
            entry_date = date

    elif position != 0:
        if abs(z) < EXIT_THRESHOLD or (position == -1 and z < 0) or (position == 1 and z > 0):
            exit_price = oos_spread.iloc[i]
            shares = capital_oos / entry_price
            pnl_trade = position * shares * (exit_price - entry_price)
            capital_oos += pnl_trade
            trades_oos.append({
                "entry_date": entry_date,
                "exit_date": date,
                "position": "short spread" if position == -1 else "long spread",
                "entry_price": entry_price,
                "exit_price": exit_price,
                "pnl": pnl_trade
            })
            position = 0

    pnl_oos.append(capital_oos)

trades_oos_df = pd.DataFrame(trades_oos)
pnl_oos_series = pd.Series(pnl_oos, index=oos_zscore.index[1:])

print(f"\nOut-of-Sample Results: XOM/MPC (2020-2025)")
print(f"Total trades:     {len(trades_oos_df)}")
if len(trades_oos_df) > 0:
    print(f"Winning trades:   {len(trades_oos_df[trades_oos_df['pnl'] > 0])}")
    print(f"Losing trades:    {len(trades_oos_df[trades_oos_df['pnl'] < 0])}")
    print(f"Total PnL:        ${trades_oos_df['pnl'].sum():.2f}")
print(f"Final capital:    ${capital_oos:.2f}")
print(f"Return:           {(capital_oos - CAPITAL) / CAPITAL * 100:.2f}%")

# Plot both equity curves
fig, axes = plt.subplots(2, 1, figsize=(14, 10))

axes[0].plot(pnl_series, label="In-sample (2010-2019)")
axes[0].axhline(CAPITAL, color="black", linestyle="--")
axes[0].set_title("In-Sample Equity Curve")
axes[0].legend()
axes[0].grid(True, alpha=0.3)

axes[1].plot(pnl_oos_series, label="Out-of-sample (2020-2025)", color="orange")
axes[1].axhline(CAPITAL, color="black", linestyle="--")
axes[1].set_title("Out-of-Sample Equity Curve")
axes[1].legend()
axes[1].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig("oos_comparison.png")
plt.show()