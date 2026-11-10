# XMR Hack-Event Trader: Build Plan

Nov 2, 2026 · @Randy Tang

## Overview

Build a system that goes long XMR (hedged short BTC) on Hyperliquid when a crypto hack hits the news, but only after an event study shows the edge is real. The phases are gated: no live trading code until Phase 1 passes its go/no-go.

**Hypothesis.** XMR outperforms BTC in the hours after a large hack becomes public, because stolen funds get swapped into XMR and traders front-run that flow. Examples: an Apr 2025 wallet theft (stolen BTC swapped to XMR, XMR +50%), Jan 2026 social engineering theft (XMR to ATH), Bitget (Sep 24, 2026, XMR \~+5% in an hour) and Binance (Oct 29, 2026, XMR $598 to $638 intraday while majors fell).

**Main risk to the thesis.** The move may happen before the headline, or only for some hack types (individual wallet thefts laundered via instant exchanges vs CEX hacks laundered via THORChain to BTC).

**Phase order**

1. Event study: is there an edge, for which hack types, over which window, at which entry delay?
2. News signal: detect hacks in real time and classify them.
3. Execution: paper trade first, then small live size on Hyperliquid.
4. Risk and ops: limits, kill switch, alerts, logging.

**Starting point.** An existing `study.py` + `events.csv` (hourly Binance futures klines from data.binance.vision, abnormal return vs BTC using a 30-day beta, random-time placebo baseline). Reuse and extend it rather than starting over.

## Phase 1: Event study

Goal: decide with data whether to build Phases 2 to 4, and with what parameters (hack types, entry delay, hold time).

**Event dataset**

- Build `events.csv` with 30+ hacks from 2022 to now. Sources: DefiLlama hacks dataset, rekt.news leaderboard, SlowMist/PeckShield reports. Include hacks with no expected XMR move, not just known winners.
- Columns: `name, t_public_utc, t_onchain_utc, type, usd_m, chain, freezable_share, laundering_route, source_url`.
- `t_public_utc` = first public alert (first PeckShield, Cyvers, ZachXBT or exchange post), to the minute. This is when the bot would fire. `t_onchain_utc` = first malicious transaction.
- `type`: `cex`, `defi`, `bridge`, `wallet_theft`, `laundering_flow`.
- `laundering_route`: `xmr_instant_exchange`, `thorchain_btc`, `tornado`, `unknown` (filled in after the fact; used for analysis only, not as a live signal).

**Price data**

- XMRUSDT and BTCUSDT 1-minute klines from data.binance.vision (USD-M futures), cached to disk as parquet. Hourly is too coarse for a minutes-scale trade.
- Cross-check a few events against Hyperliquid candles (only since Jan 2026) to confirm the Binance series is a fair proxy.

**Method**

- Abnormal return = XMR log return minus beta x BTC log return, beta from the prior 30 days excluding the 24h before t0.
- Windows: 24h before t0 (did it move before the news?), then entry at t0 + lag for lag in {0, 2, 5, 15, 30, 60} minutes, held for {15m, 1h, 4h, 24h, 72h}.
- Baseline: 5,000 random timestamps, same calculation. Report each event's percentile and a bootstrap p-value for the mean.
- Net of costs: subtract taker fees on both legs (in and out), an assumed slippage (start with 10 bps on XMR), and funding for the hold time.
- Split results by `type`, size bucket (<$50M, $50M to $500M, >$500M) and `laundering_route`.

**Outputs**

- `results.csv` (one row per event), a heatmap of mean net return by lag x hold time, and a chart of average abnormal path from -24h to +72h by type.
- A short `FINDINGS.md`: what works, for which types, at which lag and hold.

**Go/no-go** (proceed to Phase 2 only if all hold for at least one type/lag/hold combination)

- Mean net abnormal return > 0 with bootstrap p < 0.05.
- Hit rate > 55%.
- Still positive at a lag of at least 5 minutes (realistic detection plus execution delay).
- Not driven by one or two events: still positive with the best two events removed.

## Phase 2: News signal

Goal: turn a raw news feed into a structured `HackEvent` within seconds, with few false positives.

**Feed**

- Primary: Tree of Alpha news websocket. Confirm the current endpoint, auth and message schema from its docs before coding; do not guess them.
- Reconnect with backoff, heartbeat check, and log every raw message to disk (needed for later backtests of the filter).
- Optional second source later (on-chain alert accounts, an exchange status page). Design the feed layer as an interface so sources can be added.

**Stage 1: keyword pre-filter** (cheap, runs on every message)

- Match: hack, hacked, exploit, exploited, drained, compromised, stolen, breach, attacker, suspicious outflow.
- Drop: messages about old hacks ("one year after", "sentenced", "recovered"), price commentary, and duplicates of an event already open.

**Stage 2: LLM classifier** (only on pre-filter hits)

- One API call returning strict JSON: `is_new_hack (bool), victim, type, usd_estimate_m, chain, confidence (0-1), summary`.
- Timeout 5s. On timeout or invalid JSON, fall back to rules: treat as a hack only if a known CEX name plus a dollar amount appears.
- Dedup: one event per victim per 24h; later messages update `usd_estimate_m` but do not trigger a new trade.

**Trigger rule** (parameters come from Phase 1 findings, kept in config)

- `is_new_hack` and `confidence >= 0.8` and `usd_estimate_m >= min_size` and `type in allowed_types`.
- Emit `HackEvent` to the execution layer and post it to Discord whether or not a trade is placed.

**Tests**

- A fixture set of 50+ real past headlines (hacks, non-hacks, follow-up stories) with expected labels. Target: no false trigger on non-hacks, at least 90% recall on real hacks.
- Measure end-to-end latency from message received to `HackEvent` emitted; target under 3s.

## Phase 3: Execution on Hyperliquid

Goal: on a `HackEvent`, open a long XMR / short BTC pair sized by config, then exit on time or stop. Paper mode first, live only after 2+ weeks of clean paper runs.

**Setup**

- Use the official `hyperliquid-python-sdk`. Trade from an API (agent) wallet with trading rights only, never the main wallet's private key.
- Check at startup that the XMR perp exists and read its max leverage (5x at last check), size decimals and tick size from the exchange metadata. Do not hardcode these.

**Entry**

- Long XMR notional N, short BTC notional beta x N (beta from the last 30 days, recomputed daily). Leverage 1x to 2x.
- Limit IOC orders priced at mid plus a slippage cap (config, default 30 bps for XMR, 5 bps for BTC). If the XMR leg fills partially, size the BTC leg to the filled amount.
- Skip the trade if XMR has already moved more than X% (config) since t0, or if the spread is wider than a threshold.

**Exit**

- Time exit at the hold period from Phase 1.
- Hard stop on the pair's combined P&L (config, start at -3% of notional).
- Optional take-profit if Phase 1 shows moves tend to reverse.
- Exits use reduce-only orders. Never stack a second position on the same event.

**Paper mode**

- Same code path, but orders go to a simulator that fills against the live order book (walk the book for slippage) and logs fills, fees and funding.
- A config flag switches paper/live. Default is paper.

**State**

- Persist open positions, events and fills to SQLite. On restart, reconcile local state with the exchange's open positions before doing anything else.

## Phase 4: Risk and ops

Goal: a bug or a bad signal can never lose more than a small, fixed amount.

**Hard limits** (enforced in code before every order, all in config)

- Max notional per trade, max total open notional, max leverage.
- Max trades per day (default 2) and a daily loss limit; hitting it disables trading until a manual reset.
- Margin kept in the Hyperliquid account is capped; the rest stays elsewhere.

**Kill switch**

- A file flag or a Discord command that cancels open orders, closes positions with reduce-only orders, and stops new trades.

**Alerts (Discord webhook)**

- Every `HackEvent` (traded or skipped, with the reason), every fill, every exit with P&L, every error, and a daily heartbeat. Silence for 24h = something is broken.

**Logging and review**

- Structured JSON logs. A weekly report comparing live/paper results with what Phase 1 predicted for the same events; if live results drift well below the study, pause and investigate.

**Deployment**

- One Docker container on an always-on host, restart policy `unless-stopped`. Secrets (agent wallet key, LLM API key, webhook URL) from environment variables or a `.env` file excluded from git.

## Repo layout, stack and testing

Python 3.12, `uv` for dependencies, pandas + pyarrow for data, `hyperliquid-python-sdk`, `websockets`, SQLite, pytest. Config in one YAML file; no magic numbers in code.

```
xmr-hack-trader/
  config.yaml            # all thresholds, sizes, lags, paper/live flag
  study/
    events.csv           # curated hack list
    prices.py            # data.binance.vision download + parquet cache
    event_study.py       # returns, placebo, costs, splits
    report.py            # heatmap, paths chart, FINDINGS.md
  signal/
    feed.py              # feed interface + Tree of Alpha client
    prefilter.py
    classifier.py        # LLM call + rule fallback
    events.py            # HackEvent model, dedup
  execution/
    exchange.py          # Hyperliquid wrapper (metadata, orders, positions)
    paper.py             # simulated fills against live book
    strategy.py          # entry/exit logic
    risk.py              # limit checks, kill switch
  ops/
    alerts.py            # Discord webhook
    store.py             # SQLite state + reconciliation
  main.py                # wires feed -> signal -> strategy -> exchange
  tests/
  Dockerfile
```

**Testing rules**

- Unit tests for return math (known inputs, known outputs), the pre-filter and classifier fallback, sizing and every risk check.
- An integration test that replays a recorded feed day through the whole pipeline in paper mode.
- Hyperliquid calls go through `exchange.py` only, so tests can mock one module.
- Nothing hits a live order endpoint in tests. Ever.

## Milestones and open questions

Each milestone ends with a short report back to Randy; stop at every gate for a decision rather than continuing.

- [ ] **M1: Event dataset.** 30+ events with minute-level `t_public_utc` and a source link each. Gate: Randy reviews the list.
- [ ] **M2: Event study.** Results, heatmap, paths chart and `FINDINGS.md`. Gate: go/no-go from Phase 1. Stop here if it fails.
- [ ] **M3: Signal.** Feed client, filter and classifier, passing the headline fixture tests; runs live for a week posting to Discord only.
- [ ] **M4: Paper trading.** Full pipeline in paper mode for 2+ weeks with risk limits and alerts on.
- [ ] **M5: Live, small size.** Same config with the paper flag off and minimum size. Review after the first 5 trades.

**Open questions**

- Tree of Alpha: current websocket endpoint, auth and message format? Is the subscription in place?
- Is the Binance minute data a close enough proxy for Hyperliquid XMR prices around events?
- Which LLM and model for the classifier, and the budget per call?
- Where does it run (home server vs VPS), and is that location allowed to use Hyperliquid?
- Starting trade size and daily loss limit (Randy to set).
