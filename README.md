# SMA Crossover Backtest

Backtests a 20/50-day simple moving average (SMA) crossover strategy on AAPL, GOOGL and MSFT, independently per stock, starting with USD 100,000 per stock. Buy with all available cash when the fast SMA crosses above the slow SMA; sell everything and hold cash when it crosses below. Long only, no leverage, 0.1% cost on every buy and sell.

## Setup

- Python 3.10 or newer.
- Install the libraries:

```bash
pip install -r requirements.txt
```

## How to run

One command runs the full pipeline (load, clean, strategy, metrics, report):

```bash
python main.py --input prices.csv --output output --fast 20 --slow 50 --capital 100000
```

- `--fast` / `--slow`: SMA periods (defaults 20 and 50).
- `--capital`: starting capital per stock in USD (default 100000).
- `--cost`: cost per trade as a fraction (default 0.001 = 0.1%).
- `--risk-free`: annual risk-free rate for the Sharpe ratio (default 0.04).
- `--strategy sma|rsi|both`: main strategy, second strategy, or both compared (bonus B2).
- `--symbol` / `--start` / `--end`: fetch live data instead of the CSV (bonus B1).
- `--sweep`: also runs the bonus parameter sweep (bonus B3).

Run the main task plus bonuses B2 and B3 in one command:

```bash
python main.py --input prices.csv --output output --strategy both --sweep
```

Outputs are written to the `--output` folder and a summary table is printed to the terminal.

## Project structure

- `main.py` — command-line entry point; runs the pipeline, writes outputs, prints the summary.
- `data_loader.py` — reads the raw CSV and returns a clean pandas DataFrame; also fetches live data via yfinance (bonus B1).
- `strategy.py` — SMA crossover and RSI mean-reversion logic (shared accounting); returns the trade log, daily equity curve and any open positions.
- `metrics.py` — total return, CAGR, Sharpe ratio, max drawdown, win rate, profit factor, buy-and-hold benchmark.
- `prices.csv` — the input dataset as provided.
- `output/trades.csv` — one row per closed trade.
- `output/equity_curve.csv` — daily cash, shares and equity per stock.
- `output/equity_curve.png` — equity curve chart.
- `output/report.json` — config, cleaning summary and all metrics per stock.
- `output/strategy_comparison.csv` — SMA vs RSI metrics side by side (with `--strategy both`).
- `output/sweep_results.csv` — bonus parameter sweep results (only with `--sweep`).

## Data cleaning decisions

The raw file had 2,271 shuffled rows with dates in three formats (`YYYY-MM-DD`, `MM/DD/YYYY`, `DD-MM-YYYY`), so each format is parsed explicitly to avoid swapping day and month, volume values with thousands separators (e.g. `"1,502,700"`) have their commas removed, and rows are sorted by symbol and date. 54 rows were dropped because the close was missing (28 rows) or impossible — zero/negative or far outside the day's low–high range (26 rows) — since the strategy trades on the close and inventing or forward-filling a price would fabricate trades. 45 duplicate (symbol, date) rows were removed, leaving 2,172 clean rows from 2023-01-03 to 2025-11-17; 51 rows still have missing volume, left as NaN because volume is not used by the strategy.

## Results summary

Results were mixed: MSFT returned +13.44% (buy-and-hold −26.31%), GOOGL +5.98% (buy-and-hold +14.14%, so it underperformed simply holding), and AAPL −26.46% (buy-and-hold −30.28%, a smaller loss but still a large one). Sharpe ratios were weak (−0.80, 0.02 and 0.11), maximum drawdowns were 25–32%, and each stock had only 6–8 trades, so I would not trade this for real: the edge is inconsistent across stocks, the sample of trades is tiny, and the risk taken for the return is high. Full numbers, including CAGR, win rate, average win/loss and profit factor, are in `output/report.json`. The RSI strategy (bonus B2) returned +15.85% on AAPL, +14.46% on GOOGL and −19.81% on MSFT — better than SMA on two stocks, worse on one, with only 1–3 closed trades each and all three positions still open at the end (returns are marked to market), so it is not clearly better either; see `output/strategy_comparison.csv`.

## Assumptions and limitations

- Trades execute at the close on the day the crossover is seen. In live trading the signal is only known after that close, so execution would happen in the next session and results would differ.
- Fractional shares are allowed, so all cash can be invested.
- A position still open at the end is marked to market in the equity curve and reported in `report.json`; it is not forced closed and not counted in win rate. (The SMA run ended with no open positions; the RSI run ended with all three positions open.)
- Buy-and-hold is the gross first-close to last-close return over the same period, with no trading costs.
- Slippage, taxes, dividends and stock splits are not modelled.

## Bonus challenges (all three)

### B1. Live data fetch

Fetch daily prices from Yahoo Finance instead of the CSV. `--symbol` takes one symbol or a comma-separated list; `--end` is exclusive:

```bash
python main.py --symbol AAPL,MSFT,GOOGL --start 2023-01-01 --end 2025-11-18 --output output_live --strategy both
```

The fetched data is normalised to the same columns as the cleaned CSV, so the rest of the pipeline is unchanged. Needs an internet connection; if Yahoo returns nothing, the script stops with a clear message instead of producing empty outputs.

### B2. Second strategy: RSI mean reversion

Buy when the 14-day RSI crosses below 30 (oversold), sell when it crosses above 70 (overbought), with the same capital, costs and accounting as the SMA strategy. Switch or compare with the `--strategy` flag:

```bash
python main.py --input prices.csv --output output --strategy rsi
python main.py --input prices.csv --output output --strategy both
```

`--strategy both` writes `output/strategy_comparison.csv` with both strategies' metrics per stock. On this dataset RSI beat SMA on AAPL (+15.85% vs −26.46%) and GOOGL (+14.46% vs +5.98%) but lost more on MSFT (−19.81% vs +13.44%), with far fewer trades (1–3 closed per stock) and open positions at the end, so neither strategy is a clear winner.

### B3. Parameter sweep

```bash
python main.py --input prices.csv --output output --sweep
```

Tries fast ∈ {5, 10, 20, 30} × slow ∈ {30, 50, 100, 200} and writes every combination to `output/sweep_results.csv`. Best in-sample combinations were AAPL 30/200 (+2.85%), GOOGL 5/50 (+27.55%) and MSFT 20/50 (+13.44%). These were selected on the same data they were tested on, so they are likely overfitted and should not be traded without out-of-sample testing.
