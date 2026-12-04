"""
XMR spike study.

Question: when XMR makes an anomalous move against BTC, does that tell us
anything about what XMR, BTC or the broader alt market do next (returns or
volatility)?

Spike: XMR log return minus beta x BTC log return over the last W minutes,
divided by XMR's idiosyncratic hourly volatility scaled to W. Beta and
volatility come from the prior 30 days of hourly returns, lagged 24h, so
nothing looks ahead. A spike fires on the first minute |z| >= k, then that
direction is quiet for 24h.

Outcomes are measured from entry = detection + lag minutes and compared with
the same outcomes at random minutes 7-30 days before or after each spike
(same market regime). "excess" = outcome minus that expectation; p is a
two-sided bootstrap p-value for mean excess = 0.

Data: Binance USD-M futures 1m klines (prices.py). Market basket =
equal-weight ETH, SOL, XRP, BNB, DOGE.

Usage:
    uv run spikes.py                         # primary spec: W=60m, k=5, lag=5m
    uv run spikes.py --window 240 --k 6 --lag 15
"""
import argparse

import numpy as np
import pandas as pd

from prices import load_1m

START = "2021-01-01"
XMR, BTC = "XMRUSDT", "BTCUSDT"
MARKET = ["ETHUSDT", "SOLUSDT", "XRPUSDT", "BNBUSDT", "DOGEUSDT"]
WINDOWS = [15, 60, 240]                 # spike window, minutes
THRESHOLDS = [4, 5, 6]                  # |z| to fire
LAGS = [0, 5, 15, 60]                   # minutes from detection to entry
HORIZONS = {"15m": 15, "1h": 60, "4h": 240, "24h": 1440, "72h": 4320, "7d": 10080}
BETA_HOURS = 24 * 30                    # history for beta and idiosyncratic vol
SKIP_HOURS = 24                         # exclude the last day from that history
COOLDOWN = 24 * 60                      # minutes before the same direction can fire again
VOL_WINDOW = 24 * 60                    # realized-vol window, minutes (before vs after)
FFILL_LIMIT = 30                        # max minutes to carry a price over a data gap
LOCAL_DRAWS = 100                       # random minutes per spike for its expected outcome
LOCAL_MIN, LOCAL_MAX = 7 * 1440, 30 * 1440  # how far from the spike to draw them, minutes
N_BOOT = 5_000
EVENT_BEFORE, EVENT_AFTER = pd.Timedelta(days=7), pd.Timedelta(days=1)
RETURN_OUTCOMES = ["xmr_abn", "xmr", "btc", "mkt"]
VOL_OUTCOMES = ["vol_xmr", "vol_btc", "vol_mkt"]


# ---------------------------------------------------------------- data
def load_prices(start: str, end: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    closes, xmr = {}, None
    for s in [XMR, BTC] + MARKET:
        df = load_1m(s, start, end)
        closes[s] = df["close"]
        if s == XMR:
            xmr = df
    first = max(c.index[0] for c in closes.values())
    last = min(c.index[-1] for c in closes.values())
    grid = pd.date_range(first, last, freq="min")
    lp = np.log(pd.DataFrame(closes).reindex(grid)).ffill(limit=FFILL_LIMIT)
    lp["MKT"] = lp[MARKET].mean(axis=1, skipna=False)  # log of equal-weight geometric index
    vol = xmr[["quote_volume", "taker_buy_quote_volume"]].reindex(grid).fillna(0.0)
    return lp, vol


def risk_model(lp: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Per-minute beta of XMR on BTC and XMR idiosyncratic hourly vol."""
    hourly = lp.loc[lp.index.minute == 0, [XMR, BTC]].diff()
    x, b = hourly[XMR], hourly[BTC]
    roll = dict(window=BETA_HOURS, min_periods=BETA_HOURS // 2)
    cov = x.rolling(**roll).cov(b)
    vb, vx = b.rolling(**roll).var(), x.rolling(**roll).var()
    beta = (cov / vb).shift(SKIP_HOURS)
    sig = np.sqrt(vx - cov**2 / vb).shift(SKIP_HOURS)
    beta = beta.reindex(lp.index, method="ffill").to_numpy()
    sig = sig.reindex(lp.index, method="ffill").to_numpy()
    return beta, sig


def lagged_diff(a: np.ndarray, w: int) -> np.ndarray:
    """a[t] - a[t-w], NaN for t < w."""
    out = np.full_like(a, np.nan)
    out[w:] = a[w:] - a[:-w]
    return out


def zscores(lp: pd.DataFrame, beta: np.ndarray, sig: np.ndarray, w: int) -> np.ndarray:
    abn = lagged_diff(lp[XMR].to_numpy(), w) - beta * lagged_diff(lp[BTC].to_numpy(), w)
    return abn / (sig * np.sqrt(w / 60))


def detect(z: np.ndarray, k: float, sign: int) -> np.ndarray:
    """First minute with sign*z >= k, then COOLDOWN minutes of silence."""
    out, last = [], -COOLDOWN
    for i in np.flatnonzero(sign * z >= k):
        if i - last >= COOLDOWN:
            out.append(i)
            last = i
    return np.array(out, dtype=int)


# ---------------------------------------------------------------- outcomes
class Panel:
    """Arrays shared by every outcome calculation."""

    def __init__(self, lp: pd.DataFrame, vol: pd.DataFrame, beta: np.ndarray, sig: np.ndarray):
        self.index = lp.index
        self.lx, self.lb, self.lm = (lp[c].to_numpy() for c in (XMR, BTC, "MKT"))
        self.beta, self.sig = beta, sig
        self.n = len(lp)
        self.rv = {name: pd.Series(np.diff(a, prepend=np.nan)).rolling(VOL_WINDOW).std().to_numpy()
                   for name, a in (("xmr", self.lx), ("btc", self.lb), ("mkt", self.lm))}
        self.qv = vol["quote_volume"].to_numpy()
        self.tb = vol["taker_buy_quote_volume"].to_numpy()
        self.cum_qv = np.concatenate([[0.0], np.cumsum(self.qv)])
        self.cum_tb = np.concatenate([[0.0], np.cumsum(self.tb)])

    def _at(self, a: np.ndarray, i: np.ndarray) -> np.ndarray:
        ok = (i >= 0) & (i < self.n)
        out = np.full(len(i), np.nan)
        out[ok] = a[i[ok]]
        return out

    def outcomes(self, idx: np.ndarray, lag: int) -> pd.DataFrame:
        e = idx + lag
        b = self.beta[idx]
        cols = {}
        for name, h in HORIZONS.items():
            x = self._at(self.lx, e + h) - self._at(self.lx, e)
            bt = self._at(self.lb, e + h) - self._at(self.lb, e)
            cols[f"xmr_{name}"] = x
            cols[f"btc_{name}"] = bt
            cols[f"xmr_abn_{name}"] = x - b * bt
            cols[f"mkt_{name}"] = self._at(self.lm, e + h) - self._at(self.lm, e)
        for name, rv in self.rv.items():  # log(realized vol next 24h / previous 24h)
            cols[f"vol_{name}"] = np.log(self._at(rv, e + VOL_WINDOW) / self._at(rv, idx))
        return pd.DataFrame(cols)

    def context(self, idx: np.ndarray, w: int) -> pd.DataFrame:
        """What the spike itself looked like."""
        lo = np.maximum(idx - w + 1, 0)
        qv = self.cum_qv[idx + 1] - self.cum_qv[lo]
        tb = self.cum_tb[idx + 1] - self.cum_tb[lo]
        lo30 = np.maximum(idx - 30 * 1440 + 1, 0)
        qv30 = (self.cum_qv[idx + 1] - self.cum_qv[lo30]) / (idx + 1 - lo30) * w
        return pd.DataFrame({
            "t": self.index[idx],
            "xmr_abn_spike": (self._at(self.lx, idx) - self._at(self.lx, idx - w))
            - self.beta[idx] * (self._at(self.lb, idx) - self._at(self.lb, idx - w)),
            "btc_spike": self._at(self.lb, idx) - self._at(self.lb, idx - w),
            "mkt_spike": self._at(self.lm, idx) - self._at(self.lm, idx - w),
            "xmr_abn_pre24h": (self._at(self.lx, idx - w) - self._at(self.lx, idx - w - 1440))
            - self.beta[idx] * (self._at(self.lb, idx - w) - self._at(self.lb, idx - w - 1440)),
            "volume_x30d": qv / qv30,
            "taker_buy_share": tb / qv,
        })


def local_baseline(p: Panel, idx: np.ndarray, lag: int, rng: np.random.Generator) -> pd.DataFrame:
    """Expected outcome for each spike: mean outcome at LOCAL_DRAWS random minutes
    7-30 days before or after it (same regime, outcome windows don't overlap)."""
    m = len(idx)
    off = rng.integers(LOCAL_MIN, LOCAL_MAX, (m, LOCAL_DRAWS)) * rng.choice([-1, 1], (m, LOCAL_DRAWS))
    j = np.clip(idx[:, None] + off, 0, p.n - 1).ravel()
    out = p.outcomes(j, lag)
    return out.groupby(np.repeat(np.arange(m), LOCAL_DRAWS)).mean().reset_index(drop=True)


# ---------------------------------------------------------------- stats
def compare(ev: pd.Series, exp: pd.Series, rng: np.random.Generator) -> dict:
    ok = ev.notna().to_numpy() & exp.notna().to_numpy()
    x, e = ev.to_numpy()[ok], exp.to_numpy()[ok]
    n = len(x)
    if n < 5:
        return {"n": n}
    d = x - e  # outcome in excess of the same-regime expectation
    boot = rng.choice(d - d.mean(), (N_BOOT, n)).mean(axis=1)
    p = (np.abs(boot) >= abs(d.mean())).mean()
    trimmed = np.sort(d)[:-2] if d.mean() > 0 else np.sort(d)[2:]  # drop the 2 that help most
    return {"n": n, "mean": x.mean(), "median": np.median(x), "hit": (x > 0).mean(),
            "expected": e.mean(), "excess": d.mean(), "p": p, "excess_ex_top2": trimmed.mean()}


def table(ev: pd.DataFrame, exp: pd.DataFrame, rng, cols: list[str]) -> pd.DataFrame:
    rows = [{"outcome": c, **compare(ev[c].reset_index(drop=True), exp[c].reset_index(drop=True), rng)}
            for c in cols]
    return pd.DataFrame(rows).set_index("outcome")


def fmt(t: pd.DataFrame, pct_cols=("mean", "median", "expected", "excess", "excess_ex_top2")) -> str:
    t = t.copy()
    for c in pct_cols:
        if c in t:
            t[c] = (t[c] * 100).map("{:+.2f}%".format)
    if "hit" in t:
        t["hit"] = (t["hit"] * 100).map("{:.0f}%".format)
    if "p" in t:
        t["p"] = t["p"].map("{:.3f}".format)
    return t.to_string()


# ---------------------------------------------------------------- hack overlap
def tag_events(times: pd.Series, events_csv: str) -> pd.Series:
    ev = pd.read_csv(events_csv)
    ev["t"] = pd.to_datetime(ev["t_public_utc"], format="ISO8601")
    out = []
    for t in times:
        near = ev[(t >= ev.t - EVENT_BEFORE) & (t <= ev.t + EVENT_AFTER)]
        out.append("; ".join(f"{r['name']} ({(t - r.t).total_seconds() / 3600:+.0f}h)"
                             for _, r in near.iterrows()))
    return pd.Series(out, index=times.index)


# ---------------------------------------------------------------- chart
def plot_paths(p: Panel, spikes: dict[str, np.ndarray], path: str):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    steps = np.arange(-24 * 60, 72 * 60 + 1, 15)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), sharey=True)
    for ax, (label, idx) in zip(axes, spikes.items()):
        for name, a, adj in (("XMR vs BTC", p.lx, True), ("BTC", p.lb, False),
                             ("alt basket", p.lm, False)):
            paths = []
            for i in idx:
                ys = p._at(a, i + steps) - a[i]
                if adj:
                    ys = ys - p.beta[i] * (p._at(p.lb, i + steps) - p.lb[i])
                paths.append(ys)
            paths = np.array(paths) * 100
            m = np.nanmean(paths, axis=0)
            se = np.nanstd(paths, axis=0) / np.sqrt(np.sum(~np.isnan(paths), axis=0))
            h = steps / 60
            ax.plot(h, m, label=name)
            ax.fill_between(h, m - 2 * se, m + 2 * se, alpha=0.15)
        ax.axvline(0, color="red", ls="--", lw=1)
        ax.axhline(0, color="grey", lw=0.5)
        ax.set_title(f"{label} (n={len(idx)})")
        ax.set_xlabel("hours from spike detection")
    axes[0].set_ylabel("cumulative log return from detection, % (mean ± 2 SE)")
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=130)


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", default=START)
    ap.add_argument("--end", default=pd.Timestamp.now("UTC").strftime("%Y-%m-%d"))
    ap.add_argument("--window", type=int, default=60, help="primary spike window, minutes")
    ap.add_argument("--k", type=float, default=5, help="primary |z| threshold")
    ap.add_argument("--lag", type=int, default=5, help="primary entry lag, minutes")
    ap.add_argument("--events", default="events.csv")
    args = ap.parse_args()
    rng = np.random.default_rng(0)
    pd.set_option("display.width", 220)

    print(f"Loading 1m prices {args.start} -> {args.end} ...")
    lp, vol = load_prices(args.start, args.end)
    beta, sig = risk_model(lp)
    p = Panel(lp, vol, beta, sig)
    print(f"{p.n:,} minutes, {lp.index[0]} -> {lp.index[-1]}")

    lags = sorted(set(LAGS) | {args.lag})
    z = {w: zscores(lp, beta, sig, w) for w in sorted(set(WINDOWS) | {args.window})}

    # --- grid scan
    grid_rows, counts = [], []
    scan_cols = [f"{o}_{h}" for o in RETURN_OUTCOMES for h in HORIZONS] + VOL_OUTCOMES
    for w in sorted(z):
        for k in sorted(set(THRESHOLDS) | {args.k}):
            for sign, d in ((1, "up"), (-1, "down")):
                idx = detect(z[w], k, sign)
                counts.append({"window_m": w, "k": k, "dir": d, "n": len(idx)})
                for lag in lags:
                    t = table(p.outcomes(idx, lag), local_baseline(p, idx, lag, rng), rng, scan_cols)
                    t = t.reset_index().assign(window_m=w, k=k, dir=d, lag_m=lag)
                    grid_rows.append(t)
    grid = pd.concat(grid_rows, ignore_index=True)
    grid.to_csv("spike_grid.csv", index=False)
    print("\nSpike counts")
    print(pd.DataFrame(counts).pivot_table(index=["window_m", "k"], columns="dir", values="n").to_string())
    tested = grid.dropna(subset=["p"])
    print(f"\nGrid: {len(tested)} tests; p<0.05 in {(tested.p < 0.05).mean()*100:.0f}%, "
          f"p<0.01 in {(tested.p < 0.01).mean()*100:.0f}% (chance alone: 5% and 1%, "
          "but cells overlap heavily, so these are not independent)")
    family = np.where(tested.outcome.str.startswith("vol_"), "vol",
                      tested.outcome.str.rsplit("_", n=1).str[0])
    for fam, sub in tested.groupby(family):
        print(f"  {fam:8s} p<0.05 in {(sub.p < 0.05).mean()*100:3.0f}% of {len(sub)} cells")

    # --- primary spec
    w, k, lag = args.window, args.k, args.lag
    print("\nExpected = mean outcome at random minutes 7-30 days from each spike; "
          "excess = mean - expected.")
    out_cols = [f"{o}_{h}" for o in RETURN_OUTCOMES for h in HORIZONS] + VOL_OUTCOMES
    all_spikes, plot_idx = [], {}
    for sign, d in ((1, "up"), (-1, "down")):
        idx = detect(z[w], k, sign)
        plot_idx[f"XMR {d}-spikes (W={w}m, |z|>={k:g})"] = idx
        ev = pd.concat([p.context(idx, w), p.outcomes(idx, lag)], axis=1)
        exp = local_baseline(p, idx, lag, rng)
        ev.insert(0, "dir", d)
        ev.insert(2, "z", z[w][idx])
        all_spikes.append(ev)
        print(f"\n=== XMR {d}-spikes: W={w}m, |z|>={k:g}, entry lag {lag}m, n={len(idx)} ===")
        print("Spike itself (median): "
              f"XMR vs BTC {ev.xmr_abn_spike.median()*100:+.2f}%, "
              f"BTC {ev.btc_spike.median()*100:+.2f}%, alts {ev.mkt_spike.median()*100:+.2f}%, "
              f"XMR volume {ev.volume_x30d.median():.1f}x normal, "
              f"taker-buy share {ev.taker_buy_share.median()*100:.0f}%")
        print(fmt(table(ev, exp, rng, out_cols)))

        # time split: first half of spikes vs second half
        half = len(ev) // 2
        for name, sl in (("first half", slice(0, half)), ("second half", slice(half, None))):
            part = ev.iloc[sl]
            if len(part) < 5:
                continue
            span = f"{part.t.iloc[0]:%Y-%m} -> {part.t.iloc[-1]:%Y-%m}"
            cols = [f"{o}_{h}" for o in ("xmr_abn", "btc", "mkt") for h in ("1h", "24h", "72h")]
            print(f"\n  {name} ({span}, n={len(part)}):")
            print("  " + fmt(table(part, exp.iloc[sl], rng, cols)[["mean", "excess", "hit", "p"]])
                  .replace("\n", "\n  "))

    spikes = pd.concat(all_spikes, ignore_index=True)
    spikes["near_event"] = tag_events(spikes.t, args.events)
    spikes.to_csv("spikes.csv", index=False)

    # --- hack overlap
    tagged = spikes[spikes.near_event != ""]
    print(f"\n=== Spikes within -7d/+1d of an events.csv alert: {len(tagged)} of {len(spikes)} ===")
    if len(tagged):
        show = tagged[["dir", "t", "z", "xmr_abn_spike", "xmr_abn_24h", "btc_24h", "near_event"]].copy()
        for c in ("xmr_abn_spike", "xmr_abn_24h", "btc_24h"):
            show[c] = (show[c] * 100).round(2)
        print(show.to_string(index=False))

    print("\n=== Largest spikes ===")
    top = spikes.reindex(spikes.z.abs().sort_values(ascending=False).index).head(15)
    show = top[["dir", "t", "z", "xmr_abn_spike", "xmr_abn_24h", "btc_24h", "near_event"]].copy()
    for c in ("xmr_abn_spike", "xmr_abn_24h", "btc_24h"):
        show[c] = (show[c] * 100).round(2)
    print(show.to_string(index=False))

    plot_paths(p, plot_idx, "spike_paths.png")
    print("\nSaved spikes.csv, spike_grid.csv, spike_paths.png")


if __name__ == "__main__":
    main()
