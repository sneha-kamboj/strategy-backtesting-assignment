"""Performance metrics for a finished backtest."""

import math

import numpy as np
import pandas as pd

TRADING_DAYS = 252


def _max_drawdown(equity: pd.DataFrame) -> tuple[float, str, str]:
    """Largest peak-to-trough fall in equity, with its peak/trough dates."""
    values = equity["equity"]
    drawdown = values / values.cummax() - 1
    trough_idx = drawdown.idxmin()
    peak_idx = values.loc[:trough_idx].idxmax()
    return (
        float(drawdown.loc[trough_idx] * 100),
        str(equity.loc[peak_idx, "date"].date()),
        str(equity.loc[trough_idx, "date"].date()),
    )


def compute_metrics(
    symbol: str,
    prices: pd.DataFrame,
    trades: pd.DataFrame,
    equity: pd.DataFrame,
    capital: float,
    risk_free_rate: float = 0.04,
) -> dict:
    """Compute the report metrics for one symbol.

    Buy-and-hold is the gross return from the first to the last
    cleaned close over the same period (no trading costs), used only
    as a benchmark. Win rate / average win / average loss / profit
    factor use closed trades only.
    """
    eq = equity[equity["symbol"] == symbol].sort_values("date").reset_index(drop=True)
    own_trades = trades[trades["symbol"] == symbol] if not trades.empty else trades
    own_prices = prices[prices["symbol"] == symbol].sort_values("date")

    final_equity = float(eq.iloc[-1]["equity"])
    total_return_pct = (final_equity / capital - 1) * 100

    years = (eq.iloc[-1]["date"] - eq.iloc[0]["date"]).days / 365.25
    cagr_pct = ((final_equity / capital) ** (1 / years) - 1) * 100 if years > 0 else 0.0

    daily_returns = eq["equity"].pct_change().dropna()
    excess = daily_returns - risk_free_rate / TRADING_DAYS
    sharpe = (
        float(excess.mean() / excess.std(ddof=1) * math.sqrt(TRADING_DAYS))
        if len(excess) > 1 and excess.std(ddof=1) > 0
        else 0.0
    )

    max_dd_pct, dd_peak, dd_trough = _max_drawdown(eq)

    if len(own_trades):
        wins = own_trades[own_trades["pnl"] > 0]
        losses = own_trades[own_trades["pnl"] <= 0]
        gross_profit = float(wins["pnl"].sum())
        gross_loss = float(-losses["pnl"].sum())
        win_rate_pct = len(wins) / len(own_trades) * 100
        avg_win_pct = float(wins["return_pct"].mean()) if len(wins) else 0.0
        avg_loss_pct = float(losses["return_pct"].mean()) if len(losses) else 0.0
        profit_factor = gross_profit / gross_loss if gross_loss > 0 else None
    else:
        win_rate_pct = avg_win_pct = avg_loss_pct = 0.0
        profit_factor = None

    buy_and_hold_pct = (
        float(own_prices.iloc[-1]["close"] / own_prices.iloc[0]["close"] - 1) * 100
    )

    return {
        "symbol": symbol,
        "start_date": str(eq.iloc[0]["date"].date()),
        "end_date": str(eq.iloc[-1]["date"].date()),
        "starting_capital": capital,
        "final_equity": round(final_equity, 2),
        "total_return_pct": round(total_return_pct, 2),
        "cagr_pct": round(cagr_pct, 2),
        "sharpe_ratio": round(sharpe, 3),
        "max_drawdown_pct": round(max_dd_pct, 2),
        "max_drawdown_peak_date": dd_peak,
        "max_drawdown_trough_date": dd_trough,
        "num_trades": int(len(own_trades)),
        "win_rate_pct": round(win_rate_pct, 2),
        "avg_win_pct": round(avg_win_pct, 2),
        "avg_loss_pct": round(avg_loss_pct, 2),
        "profit_factor": round(profit_factor, 3) if profit_factor is not None else None,
        "buy_and_hold_return_pct": round(buy_and_hold_pct, 2),
    }
