"""
loader.py
---------
Load and parse NIFTY options minute-bar data from raw CSV files.

Expected CSV schema:
    date             : int  (YYYYMMDD)
    minute_end       : int  (HHMMSS)
    symbol           : str  (e.g. "NIFTY2621025700CE", "NIFTY26FEBFUT")
    last_trade_price : float (in paisa — divide by 100 to get rupees if needed)
"""

import re
import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
# Symbol parsers
# ---------------------------------------------------------------------------

_OPTION_RE = re.compile(r"(?P<strike>\d{5})(?P<opt_type>CE|PE)$")


def parse_option_symbol(symbol: str) -> tuple[float | None, str | None]:
    """
    Extract (strike_price_rupees, option_type) from a NIFTY option symbol.

    Symbols follow the pattern: NIFTY<expiry><strike*100>CE|PE
    The last 5 digits before CE/PE encode strike * 100; divide by 100 → rupees.

    Returns (None, None) if the symbol cannot be parsed.
    """
    m = _OPTION_RE.search(symbol)
    if m is None:
        return None, None
    strike_rupees = float(m.group("strike")) * 100.0
    opt_type = "call" if m.group("opt_type") == "CE" else "put"
    return strike_rupees, opt_type


# ---------------------------------------------------------------------------
# Core loader
# ---------------------------------------------------------------------------

def load_options_data(filepath: str) -> pd.DataFrame:
    """
    Load a raw options CSV and return a clean DataFrame with:
        - observation_datetime (datetime64)
        - symbol, last_trade_price (original units)
        - strike, option_type  (for option rows)
        - is_futures           (bool)
    """
    df = pd.read_csv(filepath)

    df["observation_datetime"] = pd.to_datetime(
        df["date"].astype(str) + df["minute_end"].astype(str).str.zfill(6),
        format="%Y%m%d%H%M%S",
    )

    df["is_futures"] = df["symbol"].str.contains("FUT", na=False)

    parsed = df["symbol"].apply(lambda s: pd.Series(parse_option_symbol(s),
                                                     index=["strike", "option_type"]))
    df = pd.concat([df, parsed], axis=1)

    return df.sort_values("observation_datetime").reset_index(drop=True)


def extract_futures_series(df: pd.DataFrame) -> pd.Series:
    """Return a time-indexed Series of futures prices."""
    fut = df[df["is_futures"]].copy()
    fut = fut.set_index("observation_datetime")["last_trade_price"]
    return fut.sort_index()


def extract_option_series(
    df: pd.DataFrame,
    strike: float,
    option_type: str,
) -> pd.DataFrame:
    """
    Return a time-indexed DataFrame for a specific option contract.
    """
    mask = (df["strike"] == strike) & (df["option_type"] == option_type)
    sub  = df[mask].set_index("observation_datetime").sort_index()
    return sub[["last_trade_price", "strike", "option_type"]]


def merge_futures_and_option(
    futures_series: pd.Series,
    option_df: pd.DataFrame,
) -> pd.DataFrame:
    """
    Inner-join futures prices and option prices on observation_datetime.
    """
    merged = pd.merge(
        futures_series.rename("futures_price"),
        option_df["last_trade_price"].rename("option_price"),
        left_index=True,
        right_index=True,
        how="inner",
    )
    return merged.sort_index().reset_index()
