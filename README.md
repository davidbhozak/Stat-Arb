# Statistical Arbitrage — Pairs Trading

Built a pairs trading strategy on energy sector stocks using cointegration analysis.

The idea is simple: find two stocks that move together over time. When they diverge, bet on them converging back. It's market-neutral — you don't care if the market goes up or down.

## What it does
- Scans 15 pairs across 6 energy stocks for cointegration
- Selected XOM/MPC (p=0.028) as the best pair
- Trades when the spread z-score exceeds 1.5, exits at 0.5
- Tests in-sample (2010-2019) and out-of-sample (2020-2024)

## Results
| Period | Return | Win Rate |
|---|---|---|
| In-sample | 144.86% | 100% |
| Out-of-sample | 25.20% | 100% |

## Stack
Python, yfinance, statsmodels, pandas, matplotlib