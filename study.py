"""
XMR hack event study.

Question: after a hack becomes public, does XMR beat BTC over the next
1h / 4h / 24h / 72h, and by more than it does at random times?

Data: Binance USD-M futures hourly klines from data.binance.vision
(public static dumps, no API key). Files are cached in ./cache.

Usage:
    pip install pandas requests matplotlib
    python study.py                     # uses events.csv
    python study.py --lag 30            # assume you trade 30 min after t0
    python study.py --events my.csv
"""
import argparse, io, zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import requests

BASE = "https://data.binance.vision/data/futures/um"
CACHE = Path("cache")
HORIZONS = [1, 4, 24, 72]          # hours after entry
PRE = 24                           # hours before t0 (did it move before the news?)
BETA_WINDOW = 24 * 30              # hours of history for beta vs BTC
N_PLACEBO = 3000


# ---------------------------------------------------------------- data
def _fetch_zip(url: str) -> pd.DataFrame | None:
    CACHE.mkdir(exist_ok=True)
    path = CACHE / url.split("/")[-1]
    if not path.exists():
        r = requests.get(url, timeout=30)
        if r.status_code != 200:
            return None
        path.write_bytes(r.content)
    with zipfile.ZipFile(path) as z:
        raw = z.read(z.namelist()[0]).decode()
    df = pd.read_csv(io.StringIO(raw), header=None, usecols=[0, 1, 4])
    df = df[pd.to_numeric(df[0], errors="coerce").notna()]  # drop header row if present
    df = df.astype(float)
    df.columns = ["open_time", "open", "close"]
    return df


def load_hourly(symbol: str, start: pd.Timestamp, end: pd.Timestamp) -> pd.Series:
    """Hourly OPEN price indexed by candle open time (UTC)."""
    frames = []
    today = pd.Timestamp.utcnow().tz_localize(None).normalize()
    for month in pd.period_range(start, end, freq="M"):
        m = month.strftime("%Y-%m")
        df = _fetch_zip(f"{BASE}/monthly/klines/{symbol}/1h/{symbol}-1h-{m}.zip")
        if df is None:  # current month: fall back to daily files
            for day in pd.date_range(month.start_time, min(month.end_time, today)):
                d = day.strftime("%Y-%m-%d")
                ddf = _fetch_zip(f"{BASE}/daily/klines/{symbol}/1h/{symbol}-1h-{d}.zip")
                if ddf is not None:
                    frames.append(ddf)
        else:
            frames.append(df)
    if not frames:
        raise SystemExit(f"No data for {symbol}")
    df = pd.concat(frames).drop_duplicates("open_time")
    unit = "us" if df["open_time"].iloc[0] > 1e14 else "ms"
    idx = pd.to_datetime(df["open_time"], unit=unit)
    return pd.Series(df["open"].values, index=idx).sort_index()


# ---------------------------------------------------------------- analysis
def price_at(s: pd.Series, t: pd.Timestamp) -> float:
    """Price at time t = open of the first candle at or after t."""
    i = s.index.searchsorted(t)
    return s.iloc[i] if i < len(s) else np.nan


def beta_before(xmr: pd.Series, btc: pd.Series, t: pd.Timestamp) -> float:
    i, j = xmr.index.searchsorted(t), btc.index.searchsorted(t)
    rx = np.log(xmr.iloc[max(0, i - BETA_WINDOW - 1):i]).diff().dropna()
    rb = np.log(btc.iloc[max(0, j - BETA_WINDOW - 1):j]).diff().dropna()
    rx, rb = rx.align(rb, join="inner")
    return float(np.cov(rx, rb)[0, 1] / rb.var()) if len(rb) > 100 else 1.0


def event_returns(xmr, btc, t0, lag_min):
    """Log returns (XMR, BTC, abnormal) for each window, measured from entry."""
    entry = t0 + pd.Timedelta(minutes=lag_min)
    b = beta_before(xmr, btc, t0 - pd.Timedelta(hours=PRE))
    out = {"beta": b}
    windows = [("pre", t0 - pd.Timedelta(hours=PRE), t0)]
    windows += [(f"{h}h", entry, entry + pd.Timedelta(hours=h)) for h in HORIZONS]
    for name, a, z in windows:
        rx = np.log(price_at(xmr, z) / price_at(xmr, a))
        rb = np.log(price_at(btc, z) / price_at(btc, a))
        out[f"xmr_{name}"] = rx
        out[f"abn_{name}"] = rx - b * rb
    return out


def placebo(xmr, btc, n, lag_min, rng):
    lo = xmr.index[0] + pd.Timedelta(hours=BETA_WINDOW + PRE)
    hi = xmr.index[-1] - pd.Timedelta(hours=max(HORIZONS) + 1)
    secs = rng.uniform(lo.value, hi.value, n)
    rows = [event_returns(xmr, btc, pd.Timestamp(int(s)).floor("min"), lag_min) for s in secs]
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--events", default="events.csv")
    ap.add_argument("--lag", type=int, default=0, help="minutes between t0 and your entry")
    ap.add_argument("--placebo", type=int, default=N_PLACEBO)
    args = ap.parse_args()

    ev = pd.read_csv(args.events)
    day_only = ev.t_public_precision == "day"
    if day_only.any():
        print(f"Skipping {day_only.sum()} events with day-only t_public_utc: "
              + ", ".join(ev.loc[day_only, "name"]))
    ev = ev[~day_only].reset_index(drop=True)
    ev["t_public_utc"] = pd.to_datetime(ev.t_public_utc)
    start = ev.t_public_utc.min() - pd.Timedelta(days=45)
    end = ev.t_public_utc.max() + pd.Timedelta(days=4)
    print(f"Loading XMR/BTC hourly {start.date()} -> {end.date()} ...")
    xmr = load_hourly("XMRUSDT", start, end)
    btc = load_hourly("BTCUSDT", start, end)

    rows = []
    for _, e in ev.iterrows():
        r = event_returns(xmr, btc, e.t_public_utc, args.lag)
        rows.append({"name": e["name"], "type": e["type"], "usd_m": e["usd_m"], **r})
    res = pd.DataFrame(rows)

    rng = np.random.default_rng(0)
    pl = placebo(xmr, btc, args.placebo, args.lag, rng)

    cols = ["abn_pre"] + [f"abn_{h}h" for h in HORIZONS]
    for c in cols:  # percentile of each event vs random times
        res[c.replace("abn", "pct")] = res[c].apply(lambda v: (pl[c] < v).mean() * 100)

    pd.set_option("display.width", 200)
    show = res[["name", "type"] + cols].copy()
    show[cols] = (show[cols] * 100).round(2)
    print(f"\nAbnormal return vs BTC, % (entry lag {args.lag} min)\n")
    print(show.to_string(index=False))

    print("\nSummary: mean event abnormal return vs random-time baseline")
    n = len(res)
    for c in cols:
        ev_mean = res[c].mean()
        # bootstrap: how often does a random sample of n times beat the event mean?
        boot = np.array([pl[c].sample(n, random_state=i).mean() for i in range(2000)])
        p = (boot >= ev_mean).mean()
        hit = (res[c] > 0).mean() * 100
        print(f"  {c:8s} events {ev_mean*100:+6.2f}%  random {pl[c].mean()*100:+6.2f}%"
              f"  hit rate {hit:4.0f}%  p~{p:.3f}")

    print("\nBy type (mean abnormal %):")
    print((res.groupby("type")[cols].mean() * 100).round(2).to_string())

    res.to_csv("results.csv", index=False)
    plot_paths(ev, xmr, btc, res)
    print("\nSaved results.csv and paths.png")
    print(f"Note: n={n}. Treat p-values as a sanity check, not proof.")


def plot_paths(ev, xmr, btc, res):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    hours = np.arange(-PRE, max(HORIZONS) + 1)
    fig, ax = plt.subplots(figsize=(10, 5))
    paths = []
    for (_, e), b in zip(ev.iterrows(), res["beta"]):
        t0 = e.t_public_utc
        ts = [t0 + pd.Timedelta(hours=int(h)) for h in hours]
        px = np.array([price_at(xmr, t) for t in ts])
        pb = np.array([price_at(btc, t) for t in ts])
        i0 = PRE
        path = (np.log(px / px[i0]) - b * np.log(pb / pb[i0])) * 100
        paths.append(path)
        ax.plot(hours, path, alpha=0.4, label=e["name"])
    ax.plot(hours, np.nanmean(paths, axis=0), color="black", lw=2.5, label="mean")
    ax.axvline(0, color="red", ls="--", lw=1)
    ax.axhline(0, color="grey", lw=0.5)
    ax.set_xlabel("hours from t0 (headline)")
    ax.set_ylabel("XMR abnormal return vs BTC, %")
    ax.set_title("XMR around hack events")
    ax.legend(fontsize=7, loc="upper left")
    fig.tight_layout()
    fig.savefig("paths.png", dpi=130)


if __name__ == "__main__":
    main()
