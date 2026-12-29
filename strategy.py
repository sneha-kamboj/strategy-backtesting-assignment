"""Trading strategies.

Main strategy (SMA crossover): buy with all available cash when the
fast SMA crosses above the slow SMA; sell everything and hold cash
when it crosses below.

Second strategy (bonus B2, RSI mean reversion): buy when the 14-day
RSI crosses below 30 (oversold), sell when it crosses above 70
(overbought).

Both are long only, with no short selling and no leverage. Trades
execute at the close of the day the signal is seen, and a 0.1% cost
is charged on every buy and every sell. The accounting (cash, shares,
trade log, equity curve) is shared, so the two strategies are compared
on exactly the same terms.
"""

import pandas as pd

TRADE_COLUMNS = [
    "symbol",
    "entry_date",
    "entry_price",
    "exit_date",
    "exit_price",
    "shares",
    "pnl",
    "return_pct",
]


def compute_rsi(close: pd.Series, period: int = 14) -> pd.Series:
    """Relative Strength Index with Wilder smoothing.

    RSI = 100 - 100 / (1 + average gain / average loss) over the
    period. It ranges from 0 to 100; below 30 is conventionally
    "oversold" and above 70 "overbought".
    """
    delta = close.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.ewm(alpha=1 / period, adjust=False, min_periods=period).mean()
    avg_loss = loss.ewm(alpha=1 / period, adjust=False, min_periods=period).mean()
    rs = avg_gain / avg_loss.replace(0, float("nan"))
    return 100 - 100 / (1 + rs)


def _signals(data: pd.DataFrame, strategy: str) -> tuple[pd.Series, pd.Series]:
    """Return (buy_signal, sell_signal) boolean Series for one symbol."""
    if strategy == "sma":
        prev_fast = data["fast_sma"].shift(1)
        prev_slow = data["slow_sma"].shift(1)
        buy = (prev_fast <= prev_slow) & (data["fast_sma"] > data["slow_sma"])
        sell = (prev_fast >= prev_slow) & (data["fast_sma"] < data["slow_sma"])
    elif strategy == "rsi":
        prev_rsi = data["rsi"].shift(1)
        buy = (prev_rsi >= 30) & (data["rsi"] < 30)
        sell = (prev_rsi <= 70) & (data["rsi"] > 70)
    else:
        raise ValueError(f"unknown strategy: {strategy!r} (use 'sma' or 'rsi')")
    return buy.fillna(False), sell.fillna(False)


def run_strategy(
    prices: pd.DataFrame,
    fast: int = 20,
    slow: int = 50,
    capital: float = 100_000.0,
    cost_rate: float = 0.001,
    strategy: str = "sma",
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Run one strategy independently for each symbol in *prices*.

    Returns (trades, equity_curve, open_positions):
    - trades: one row per closed round trip.
    - equity_curve: daily cash/shares/equity per symbol. Equity is
      cash + shares * close, so an open position is marked to market.
    - open_positions: positions still open on the last day, keyed by
      symbol. They are not forced closed and not counted as trades.
    """
    if fast >= slow:
        raise ValueError("fast period must be smaller than slow period")

    all_trades = []
    all_equity = []
    open_positions = {}

    for symbol, group in prices.groupby("symbol"):
        data = group.sort_values("date").reset_index(drop=True).copy()
        data["fast_sma"] = data["close"].rolling(fast).mean()
        data["slow_sma"] = data["close"].rolling(slow).mean()
        data["rsi"] = compute_rsi(data["close"])
        buy_signal, sell_signal = _signals(data, strategy)

        cash = float(capital)
        shares = 0.0
        entry = None  # (date, price, cash_before_buy) while a position is open
        rows = []

        for i, row in data.iterrows():
            if buy_signal.loc[i] and shares == 0:
                # Spend all cash including the trading cost, so
                # shares * price * (1 + cost) == cash spent.
                shares = cash / (row["close"] * (1 + cost_rate))
                entry = (row["date"], row["close"], cash)
                cash = 0.0
            elif sell_signal.loc[i] and shares > 0:
                proceeds = shares * row["close"] * (1 - cost_rate)
                entry_date, entry_price, cash_before = entry
                all_trades.append(
                    {
                        "symbol": symbol,
                        "entry_date": entry_date,
                        "entry_price": entry_price,
                        "exit_date": row["date"],
                        "exit_price": row["close"],
                        "shares": shares,
                        "pnl": proceeds - cash_before,
                        "return_pct": (proceeds / cash_before - 1) * 100,
                    }
                )
                cash = proceeds
                shares = 0.0
                entry = None

            rows.append(
                {
                    "date": row["date"],
                    "symbol": symbol,
                    "close": row["close"],
                    "fast_sma": row["fast_sma"],
                    "slow_sma": row["slow_sma"],
                    "rsi": row["rsi"],
                    "cash": cash,
                    "shares": shares,
                    "equity": cash + shares * row["close"],
                }
            )

        if shares > 0 and entry is not None:
            open_positions[symbol] = {
                "entry_date": str(entry[0].date()),
                "entry_price": round(float(entry[1]), 4),
                "shares": round(float(shares), 6),
                "last_close": round(float(data.iloc[-1]["close"]), 4),
                "market_value": round(float(shares * data.iloc[-1]["close"]), 2),
            }
        all_equity.append(pd.DataFrame(rows))

    trades = pd.DataFrame(all_trades, columns=TRADE_COLUMNS)
    if not trades.empty:
        trades = trades.sort_values(["symbol", "entry_date"]).reset_index(drop=True)
    equity = pd.concat(all_equity, ignore_index=True) if all_equity else pd.DataFrame()
    return trades, equity, open_positions
