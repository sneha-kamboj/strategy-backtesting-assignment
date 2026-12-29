"""Run the full backtest pipeline with one command.

Main task (provided CSV, SMA crossover):
    python main.py --input prices.csv --output output --fast 20 --slow 50 --capital 100000

All three bonuses together:
    python main.py --input prices.csv --output output --strategy both --sweep
    python main.py --symbol AAPL,MSFT,GOOGL --start 2023-01-01 --end 2025-11-18 --output output_live --strategy both
"""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from data_loader import fetch_live_data, load_and_clean
from metrics import compute_metrics
from strategy import run_strategy

STRATEGY_LABELS = {"sma": "SMA crossover", "rsi": "RSI mean reversion"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="SMA crossover / RSI backtest")
    parser.add_argument("--input", default="prices.csv", help="raw prices CSV")
    parser.add_argument("--output", default="output", help="output folder")
    parser.add_argument("--fast", type=int, default=20, help="fast SMA period")
    parser.add_argument("--slow", type=int, default=50, help="slow SMA period")
    parser.add_argument("--capital", type=float, default=100_000.0, help="capital per stock (USD)")
    parser.add_argument("--cost", type=float, default=0.001, help="cost per trade (0.001 = 0.1 percent)")
    parser.add_argument("--risk-free", type=float, default=0.04, help="annual risk-free rate")
    # Bonus B2: second strategy.
    parser.add_argument(
        "--strategy",
        choices=["sma", "rsi", "both"],
        default="sma",
        help="sma = main strategy, rsi = second strategy, both = run and compare both",
    )
    # Bonus B1: live data instead of the CSV.
    parser.add_argument(
        "--symbol",
        default=None,
        help="comma-separated symbols to fetch live via yfinance, e.g. AAPL,MSFT "
        "(when given, --input is ignored)",
    )
    parser.add_argument("--start", default="2023-01-01", help="live data start date YYYY-MM-DD")
    parser.add_argument(
        "--end", default="2025-11-18", help="live data end date YYYY-MM-DD (exclusive)"
    )
    # Bonus B3: parameter sweep.
    parser.add_argument(
        "--sweep",
        action="store_true",
        help="also run a fast/slow parameter sweep for the SMA strategy",
    )
    return parser.parse_args()


def save_equity_plot(equity: pd.DataFrame, path: Path, title: str) -> None:
    fig, ax = plt.subplots(figsize=(10, 5))
    for symbol, group in equity.groupby("symbol"):
        ax.plot(group["date"], group["equity"], label=symbol, linewidth=1.2)
    ax.set_title(title)
    ax.set_xlabel("Date")
    ax.set_ylabel("Equity (USD)")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def run_one(prices, args, strategy: str):
    """Run one strategy and return (trades, equity, open_positions, metrics list)."""
    trades, equity, open_positions = run_strategy(
        prices, args.fast, args.slow, args.capital, args.cost, strategy=strategy
    )
    results = [
        compute_metrics(symbol, prices, trades, equity, args.capital, args.risk_free)
        for symbol in sorted(prices["symbol"].unique())
    ]
    return trades, equity, open_positions, results


def print_summary(results, strategy: str) -> None:
    print(f"\n{STRATEGY_LABELS[strategy]} results:\n")
    header = (
        f"{'Symbol':<7}{'Return %':>10}{'CAGR %':>9}{'Sharpe':>8}"
        f"{'MaxDD %':>9}{'Trades':>8}{'Win %':>8}{'Buy&Hold %':>12}"
    )
    print(header)
    print("-" * len(header))
    for m in results:
        print(
            f"{m['symbol']:<7}{m['total_return_pct']:>10.2f}{m['cagr_pct']:>9.2f}"
            f"{m['sharpe_ratio']:>8.3f}{m['max_drawdown_pct']:>9.2f}"
            f"{m['num_trades']:>8}{m['win_rate_pct']:>8.2f}"
            f"{m['buy_and_hold_return_pct']:>12.2f}"
        )


def run_sweep(prices, capital, cost, risk_free) -> pd.DataFrame:
    """Try a small fast/slow grid and return results sorted by total return.

    Caution: the best row is chosen on the same data it was tested on,
    so it is likely overfitted and should not be traded as-is.
    """
    rows = []
    for fast in (5, 10, 20, 30):
        for slow in (30, 50, 100, 200):
            if fast >= slow:
                continue
            trades, equity, _ = run_strategy(prices, fast, slow, capital, cost)
            for symbol in sorted(prices["symbol"].unique()):
                m = compute_metrics(symbol, prices, trades, equity, capital, risk_free)
                rows.append(
                    {
                        "symbol": symbol,
                        "fast": fast,
                        "slow": slow,
                        "total_return_pct": m["total_return_pct"],
                        "sharpe_ratio": m["sharpe_ratio"],
                        "max_drawdown_pct": m["max_drawdown_pct"],
                        "num_trades": m["num_trades"],
                    }
                )
    return pd.DataFrame(rows).sort_values(
        ["symbol", "total_return_pct"], ascending=[True, False]
    )


def main() -> None:
    args = parse_args()
    if args.fast >= args.slow:
        raise SystemExit("--fast must be smaller than --slow")

    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    if args.symbol:
        symbols = [s.strip().upper() for s in args.symbol.split(",") if s.strip()]
        prices = fetch_live_data(symbols, args.start, args.end)
        data_source = f"yfinance live data for {','.join(symbols)} ({args.start} to {args.end})"
    else:
        prices = load_and_clean(args.input)
        data_source = args.input
    print(f"Data: {data_source}")
    print(f"Cleaned data: {prices.attrs.get('cleaning_stats', {})}")

    strategies = ["sma", "rsi"] if args.strategy == "both" else [args.strategy]
    primary = strategies[0]
    all_results = {}
    primary_outputs = None
    for strategy in strategies:
        trades, equity, open_positions, results = run_one(prices, args, strategy)
        all_results[strategy] = results
        print_summary(results, strategy)
        if open_positions:
            print(f"Open positions at end ({strategy}, marked to market): {open_positions}")
        if strategy == primary:
            primary_outputs = (trades, equity, open_positions)

    trades, equity, open_positions = primary_outputs
    trades_out = trades.copy()
    for column in ("entry_date", "exit_date"):
        if column in trades_out:
            trades_out[column] = pd.to_datetime(trades_out[column]).dt.date
    trades_out.to_csv(output_dir / "trades.csv", index=False)

    equity_out = equity.copy()
    equity_out["date"] = pd.to_datetime(equity_out["date"]).dt.date
    equity_out.to_csv(output_dir / "equity_curve.csv", index=False)
    save_equity_plot(
        equity,
        output_dir / "equity_curve.png",
        f"{STRATEGY_LABELS[primary]} equity curve (per stock, USD)",
    )

    report = {
        "config": {
            "strategy": args.strategy,
            "fast_sma": args.fast,
            "slow_sma": args.slow,
            "capital_per_stock_usd": args.capital,
            "cost_per_trade": args.cost,
            "risk_free_rate": args.risk_free,
            "data_source": data_source,
        },
        "data_cleaning": prices.attrs.get("cleaning_stats", {}),
        "results": all_results[primary],
        "open_positions_at_end": open_positions,
    }

    if len(strategies) > 1:
        comparison = []
        for strategy in strategies:
            for m in all_results[strategy]:
                comparison.append({"strategy": strategy, **m})
        pd.DataFrame(comparison).to_csv(output_dir / "strategy_comparison.csv", index=False)
        report["strategy_comparison"] = comparison
        print(f"\nStrategy comparison written to {output_dir}/strategy_comparison.csv")

    with open(output_dir / "report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(
        f"\nOutputs written to {output_dir}/ "
        "(trades.csv, equity_curve.csv, equity_curve.png, report.json)"
    )

    if args.sweep:
        sweep = run_sweep(prices, args.capital, args.cost, args.risk_free)
        sweep.to_csv(output_dir / "sweep_results.csv", index=False)
        print("\nParameter sweep (best per symbol; likely overfitted, do not trade as-is):")
        print(sweep.groupby("symbol").head(1).to_string(index=False))
        print(f"Full sweep written to {output_dir}/sweep_results.csv")


if __name__ == "__main__":
    main()
