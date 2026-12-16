# risk-unwind

Typed exception handling for portfolio risk management (CPSC 4900 senior project, advised by Professor Stephen Slade). 
See `proposal.tex` for the original plan.

Includes the data pull, portfolio state, risk metrics, reports, the exception framework, limit rules, a market regime detector (HMM), S3 (net, contain, cap), an S4 LP solver for what S3 escalates, and secondary (book-level) limits: gross, net, expected shortfall, stress tests, drawdown, cash buffer.

## Download and install

Needs Python 3.10+ and [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/yeoliOlivia/risk-unwind.git
cd risk-unwind
uv sync --extra dev
uv run pytest
```

## Running it

### Without WRDS (synthetic data)

The project currently generates fake data with the same core columns as CRSP. This can be replciated with no login:

```bash
uv run python builds/make_synthetic.py
uv run python builds/build_portfolios.py --panel data/raw/crsp_synthetic.csv.gz
uv run python builds/risk_report.py --panel data/raw/crsp_synthetic.csv.gz
uv run python builds/run_scenarios.py --panel data/raw/crsp_synthetic.csv.gz
```

### With WRDS (CRSP 2006-2009, as in the paper)

The paper thesis eventually uses a WRDS login with CRSP access to work on real data. These steps require login and verification with WRDS.

```bash
uv run python builds/pull_crsp.py --tag gfc --start 2006-01-03 --end 2009-12-31
uv run python builds/build_portfolios.py --panel data/raw/crsp_gfc.csv.gz --entry-date 2007-07-02
uv run python builds/risk_report.py --panel data/raw/crsp_gfc.csv.gz
uv run python builds/make_scenarios.py --panel data/raw/crsp_gfc.csv.gz
uv run python builds/run_scenarios.py --panel data/raw/crsp_gfc.csv.gz
```

For other commands that are useful to know: 

`make_scenarios.py` writes the 12 evaluation scenarios (8 from the proposal, 4 for the secondary limits) to `data/scenarios/gfc/` (gitignored, the panels are CRSP). Same `--seed` gives the same scenarios. `run_scenarios.py` builds them in memory, runs the rules and prints PASS/FAIL for each, with S3 alone and with S3 + S4. Add `--html` to also write `data/reports/scenarios_<panel>.html`, which includes the per-breach baseline.

CRSP data is licensed, so data from `data/raw/` or `data/portfolios/` are gitignored.

## Files

All in `src/riskunwind/` unless noted.

| File | What it does |
|---|---|
| `crsp_data.py` | pulls from WRDS (`dsf_v2` or the old `dsf`) into one format |
| `synthetic.py` | makes the fake data |
| `market.py` | turns the data into date x stock tables, handles splits and missing prices |
| `portfolio.py`, `builders.py` | long/short portfolios: baseline, cascade, highvol |
| `state.py` | daily NAV, weights, sector weights |
| `metrics.py` | VaR, expected shortfall, drawdown, days to liquidate, etc. |
| `report.py`, `html_report.py` | text and HTML risk reports |
| `exceptions.py` | exception types and the detect / handle / escalate pipeline |
| `faults.py` | S0 fault injection: price shocks, bad ticks, frozen prices, cut feeds, missing returns, volume droughts |
| `scenarios.py` | the 12 evaluation scenarios, each a portfolio + faulted panel + the expected answer |
| `correlate.py` | S3: nets offsetting breaches, lets a stock trim cover its sector and VaR breaches, caps trades at one day of market capacity |
| `hmm.py` | regime detector: 3-state hidden Markov model of the market (calm, volatile, dangerous), own Baum-Welch fit, state each day from past data only |
| `rules.py` | limit checks; trims stocks and sectors, escalates VaR, liquidity and the secondary limits; drawdown stop cuts the gross limit; bad-price check (DataFault) freezes the day; missing-return check (ModelIntegrityFault) falls back on VaR |
| `solver.py` | S4: one LP per day (scipy, HiGHS) on what S3 escalated: VaR, liquidity, repairs over capacity; turn on with `check(book, solver=True)` |
| `config.py` | limits, parameters, SIC to sector mapping |
| `builds/` | scripts to run everything |

## Assumptions

| Topic | Assumption |
|---|---|
| Portfolio | shares are fixed after entry, no dividends, interest, or borrow cost |
| NAV | cash + sum(shares x price), shorts are negative shares |
| Weights | fraction of NAV |
| Sector limit | applies to net sector weight (absolute value) |
| Splits | adjusted to the first day in the data, so share counts may not match real ones at entry |
| Missing price | held at last price and can't be traded (liquidity breach, escalated) |
| Gone (bought out / failed) | no price 5 trading days in a row = gone: raises Delisted once, the position is booked as cash at its last price (NAV unchanged), weight 0, no more breaches or trades; decided from past days only; delisting returns aren't added |
| VaR | 1-day historical, today's weights over up to 250 past days |
| Days to liquidate | shares / (20% x 20-day average volume) |
| Netting | a long and a short single-name breach in the same sector net; pair under the limit = no trade, over = trim the bigger leg only |
| Repair order | stock, then sector, then VaR; each is re-measured after the trades before it and only repaired for what is left |
| Capacity | a repair trades at most 20% x 20-day average volume per stock per day; the rest is escalated |
| Solver | runs on S3's trades; reduce only (no new positions, no flips), within what is left of capacity; first gets every limit as close as possible, then trades the fewest $ |
| Solver VaR | VaR isn't linear, so the LP limits CVaR (avg loss past the cutoff) instead; CVaR >= VaR, so a bit more trading than needed |
| Solver output | one trade list per day, owned by the first breach it helps; others it clears are COVERED, still over = escalate; trades that would push a fine limit over are dropped |
| Primary / secondary | primary = stock, sector, VaR, liquidity; secondary = gross, net, expected shortfall, stress, drawdown, cash buffer. The solver fixes primary first and never gives any of it back for a secondary limit; reports mark secondary rows |
| Secondary limits | typical mid net long/short fund: gross <= 150%, net -10% to +60%, shortfall <= 4%, stress loss <= 10%, cash buffer >= 30% (notes in `config.py`) |
| Stress tests | market -/+10%, each sector's worst and best day, and the worst whole-book day, all from the VaR window |
| Drawdown | 5% down from the peak = stop: propose cutting gross by a third, the solver trades to it; 10% also goes to a person. A loss can't be traded away, so it shrinks the book |
| Cash buffer | (free cash + longs sellable in 1 day) / NAV; short proceeds are collateral, not free cash |
| Model fault | over 10% of the returns behind VaR missing for stocks that had a price = ModelIntegrityFault; VaR and shortfall fall back to the days that have returns (missing ones would read as 0 and hide risk); stock and sector repairs still go ahead; a VaR breach that day goes to a person, not the solver |
| Regime | market = average stock return + its 20-day SD; HMM first fit on 250 days, refit every quarter on all days so far; a state is volatile / dangerous only if its volatility is 1.5x / 2.5x the calmest state's; a move up needs 3 days in a row and raises RegimeChange |
| Regime response | propose VaR, shortfall, stress and gross limits x0.85 (volatile) or x0.70 (dangerous); a proposal for a person, later days are still checked on the normal limits; moves down raise nothing |
| Bad price | return over 10 SDs of its last 60 days, on under 3x normal volume; any one freezes all trades that day |
| Faults | applied to the raw panel before `MarketData`; price faults scale `ret` too, so they never look like splits |
| Scenarios | seeded (`seed`, scenario number); planted breaches land at 7% on the graded day; no region level in the cascade (US-only data); 9-12 plant a secondary breach with a tighter limit and fail if it is left escalated |

Note: Assumptions and the description of the assumptions above are edited and ideated in conjunction with Claude.

## Known limits

- A buyout paid in the buyer's shares is booked as cash at the last price (the pull has no delisting codes or returns).
- A stock is only called gone after 5 trading days without a price; until then it is an untradeable position and escalates.
