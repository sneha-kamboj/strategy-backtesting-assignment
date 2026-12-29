"""Load and clean the raw prices CSV."""

import pandas as pd

DATE_FORMATS = ("%Y-%m-%d", "%m/%d/%Y", "%d-%m-%Y")
NUMERIC_COLUMNS = ["open", "high", "low", "close", "volume"]


def _parse_dates(raw_dates: pd.Series) -> pd.Series:
    """Parse the three date formats present in the raw file.

    The formats are tried explicitly instead of letting pandas guess,
    because guessing can swap day and month (e.g. 12-10-2023 is
    12 October in DD-MM-YYYY, while 12/13/2023 is MM/DD/YYYY).
    """
    parsed = pd.Series(pd.NaT, index=raw_dates.index, dtype="datetime64[ns]")
    remaining = raw_dates.astype(str).str.strip()
    for fmt in DATE_FORMATS:
        mask = parsed.isna()
        parsed.loc[mask] = pd.to_datetime(remaining[mask], format=fmt, errors="coerce")
    return parsed


def load_and_clean(path: str) -> pd.DataFrame:
    """Read the raw CSV at *path* and return a clean DataFrame.

    Cleaning decisions (also documented in the README):
    - Dates appear in three formats; each is parsed explicitly.
    - Volume sometimes contains thousands separators ("1,502,700");
      commas are removed before converting to numbers.
    - Rows are dropped when the close is missing, zero/negative, or
      outside the day's [low, high] range, because the strategy trades
      on the close and such a value cannot be a real price. No price
      is invented or forward-filled.
    - Duplicate (symbol, date) rows are removed, keeping the most
      complete copy.
    - Missing volume is left as NaN: volume is not used by the
      strategy, and filling it would invent data.
    - Rows are sorted by symbol and date (the raw file is shuffled).

    A summary of what was removed is attached as
    ``df.attrs["cleaning_stats"]``.
    """
    raw = pd.read_csv(path, dtype=str)
    stats = {"raw_rows": int(len(raw))}

    df = raw.copy()
    df.columns = [c.strip().lower() for c in df.columns]
    df["symbol"] = df["symbol"].astype(str).str.strip().str.upper()
    df["date"] = _parse_dates(df["date"])

    for column in NUMERIC_COLUMNS:
        cleaned = df[column].astype(str).str.replace(",", "", regex=False).str.strip()
        df[column] = pd.to_numeric(cleaned, errors="coerce")

    # Drop rows whose prices cannot be trusted.
    valid_price = (
        df["date"].notna()
        & df["symbol"].ne("")
        & df[["open", "high", "low", "close"]].notna().all(axis=1)
        & (df[["open", "high", "low", "close"]] > 0).all(axis=1)
        & (df["high"] >= df["low"])
        & (df["close"] >= df["low"])
        & (df["close"] <= df["high"])
    )
    stats["rows_dropped_invalid_price"] = int((~valid_price).sum())
    df = df[valid_price]

    # Remove duplicate (symbol, date) rows, preferring a copy that has volume.
    df = df.sort_values(
        ["symbol", "date", "volume"], ascending=[True, True, False], na_position="last"
    )
    before = len(df)
    df = df.drop_duplicates(subset=["symbol", "date"], keep="first")
    stats["duplicate_rows_removed"] = int(before - len(df))

    df = df.sort_values(["symbol", "date"]).reset_index(drop=True)
    stats["clean_rows"] = int(len(df))
    stats["missing_volume_rows_kept"] = int(df["volume"].isna().sum())
    stats["symbols"] = sorted(df["symbol"].unique().tolist())
    stats["date_start"] = str(df["date"].min().date())
    stats["date_end"] = str(df["date"].max().date())
    df.attrs["cleaning_stats"] = stats
    return df


def fetch_live_data(symbols, start: str, end: str) -> pd.DataFrame:
    """Bonus B1: fetch daily prices from Yahoo Finance via yfinance.

    *symbols* is a list like ["AAPL", "MSFT"]; *start*/*end* are
    "YYYY-MM-DD" strings (end is exclusive, as in yfinance). The
    result has the same columns as load_and_clean(), so the rest of
    the pipeline does not care where the data came from.
    """
    try:
        import yfinance as yf
    except ImportError as exc:
        raise SystemExit(
            "yfinance is not installed. Run: pip install -r requirements.txt"
        ) from exc

    downloaded = yf.download(
        symbols, start=start, end=end, auto_adjust=False, progress=False, group_by="ticker"
    )
    if downloaded is None or downloaded.empty:
        raise SystemExit(
            f"No data returned for {symbols} between {start} and {end}. "
            "Check the symbol names, the dates, and your internet connection."
        )

    frames = []
    for symbol in symbols:
        if isinstance(downloaded.columns, pd.MultiIndex):
            # Columns are (ticker, field) with group_by="ticker"; older
            # yfinance versions use (field, ticker), so handle both.
            level0 = downloaded.columns.get_level_values(0)
            if symbol in level0:
                part = downloaded[symbol]
            else:
                part = downloaded.xs(symbol, axis=1, level=1)
        else:
            part = downloaded
        part = part.reset_index()
        # The first column is the date index (named "Date" by yfinance).
        part = part.rename(
            columns={
                part.columns[0]: "date",
                "Open": "open",
                "High": "high",
                "Low": "low",
                "Close": "close",
                "Volume": "volume",
            }
        )
        part["symbol"] = symbol
        frames.append(part[["symbol", "date", "open", "high", "low", "close", "volume"]])

    df = pd.concat(frames, ignore_index=True)
    df["date"] = pd.to_datetime(df["date"]).dt.tz_localize(None)
    for column in NUMERIC_COLUMNS:
        df[column] = pd.to_numeric(df[column], errors="coerce")
    df = df.dropna(subset=["open", "high", "low", "close"])
    df = df[(df[["open", "high", "low", "close"]] > 0).all(axis=1)]
    df = df.drop_duplicates(subset=["symbol", "date"], keep="first")
    df = df.sort_values(["symbol", "date"]).reset_index(drop=True)
    if df.empty:
        raise SystemExit(f"No usable rows for {symbols} between {start} and {end}.")
    df.attrs["cleaning_stats"] = {
        "source": "yfinance (live)",
        "symbols": sorted(df["symbol"].unique().tolist()),
        "clean_rows": int(len(df)),
        "date_start": str(df["date"].min().date()),
        "date_end": str(df["date"].max().date()),
    }
    return df
