"""
Binance USD-M futures 1-minute klines from data.binance.vision, cached as parquet.

One parquet file per symbol-month in cache/1m/<SYMBOL>/<YYYY-MM>.parquet.
Months that have no monthly zip yet (the current month) are built from daily
zips and are not cached, so they refresh on the next run.
"""
import io
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
import requests

BASE = "https://data.binance.vision/data/futures/um"
CACHE = Path("cache/1m")
COLS = ["open_time", "close", "quote_volume", "taker_buy_quote_volume"]
USECOLS = [0, 4, 7, 10]  # positions of COLS in the kline csv


def _get_zip(url: str) -> pd.DataFrame | None:
    r = requests.get(url, timeout=60)
    if r.status_code == 404:
        return None
    r.raise_for_status()
    with zipfile.ZipFile(io.BytesIO(r.content)) as z:
        raw = z.read(z.namelist()[0])
    df = pd.read_csv(io.BytesIO(raw), header=None, usecols=USECOLS)
    df = df[pd.to_numeric(df[0], errors="coerce").notna()]  # drop header row if present
    df.columns = COLS
    df = df.astype({"open_time": "int64", "close": "float64",
                    "quote_volume": "float64", "taker_buy_quote_volume": "float64"})
    unit = "us" if df["open_time"].iloc[0] > 1e14 else "ms"
    df["open_time"] = pd.to_datetime(df["open_time"], unit=unit)
    return df


def _month(symbol: str, month: pd.Period) -> pd.DataFrame | None:
    m = month.strftime("%Y-%m")
    path = CACHE / symbol / f"{m}.parquet"
    if path.exists():
        return pd.read_parquet(path)
    df = _get_zip(f"{BASE}/monthly/klines/{symbol}/1m/{symbol}-1m-{m}.zip")
    if df is not None:
        path.parent.mkdir(parents=True, exist_ok=True)
        df.to_parquet(path, index=False)
        return df
    today = pd.Timestamp.now("UTC").tz_localize(None).normalize()
    days = pd.date_range(month.start_time, min(month.end_time, today))
    frames = [_get_zip(f"{BASE}/daily/klines/{symbol}/1m/{symbol}-1m-{d:%Y-%m-%d}.zip")
              for d in days]
    frames = [f for f in frames if f is not None]
    return pd.concat(frames) if frames else None


def load_1m(symbol: str, start: str | pd.Timestamp, end: str | pd.Timestamp,
            workers: int = 8) -> pd.DataFrame:
    """1-minute bars indexed by candle open time (UTC): close, quote_volume,
    taker_buy_quote_volume. Missing minutes are left missing."""
    months = list(pd.period_range(pd.Timestamp(start), pd.Timestamp(end), freq="M"))
    with ThreadPoolExecutor(workers) as ex:
        frames = [f for f in ex.map(lambda m: _month(symbol, m), months) if f is not None]
    if not frames:
        raise SystemExit(f"No 1m data for {symbol} {start} -> {end}")
    df = pd.concat(frames).drop_duplicates("open_time").set_index("open_time").sort_index()
    return df.loc[pd.Timestamp(start):pd.Timestamp(end)]
