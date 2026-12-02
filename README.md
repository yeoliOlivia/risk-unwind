# risk-unwind

Typed exception handling for portfolio risk management (CPSC 4900 senior project). See `proposal.tex` for the full plan.

So far I have the data pull, portfolio state, risk metrics, reports, the exception framework, and some first limit rules. The solver that combines repairs isn't built yet.

## Setup

```bash
uv venv && uv pip install -e ".[dev,wrds]"
.venv/bin/pytest
```

## Running it

You need a WRDS login for real data (it'll prompt you).

```bash
.venv/bin/python builds/pull_crsp.py --tag gfc --start 2006-01-03 --end 2009-12-31
.venv/bin/python builds/build_portfolios.py --panel data/raw/crsp_gfc.csv.gz --entry-date 2007-07-02
.venv/bin/python builds/risk_report.py --panel data/raw/crsp_gfc.csv.gz
.venv/bin/python builds/make_scenarios.py --panel data/raw/crsp_gfc.csv.gz
```

`make_scenarios.py` writes the 8 evaluation scenarios to `data/scenarios/gfc/` (gitignored, the panels are CRSP). Same `--seed` gives the same scenarios.

Without WRDS, run `builds/make_synthetic.py` to get fake data with the same core columns.

CRSP data is licensed, so don't commit anything in `data/raw/` or `data/portfolios/` (both are gitignored).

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
| `scenarios.py` | the 8 evaluation scenarios, each a portfolio + faulted panel + the expected answer |
| `rules.py` | limit checks; trims stocks and sectors, escalates VaR and liquidity |
| `config.py` | limits, parameters, SIC to sector mapping (limits are placeholders for now) |
| `builds/` | scripts to run everything |

## Assumptions

| Topic | Assumption |
|---|---|
| Portfolio | shares are fixed after entry, no dividends, interest, or borrow cost |
| NAV | cash + sum(shares x price), shorts are negative shares |
| Weights | fraction of NAV |
| Sector limit | applies to net sector weight (absolute value) |
| Splits | adjusted to the first day in the data, so share counts may not match real ones at entry |
| Missing / delisted | held at last price and can't be traded; delisting returns aren't added |
| VaR | 1-day historical, today's weights over up to 250 past days |
| Days to liquidate | shares / (20% x 20-day average volume) |
| Faults | applied to the raw panel before `MarketData`; price faults scale `ret` too, so they never look like splits |
| Scenarios | seeded (`seed`, scenario number); planted breaches land at 7% on the graded day; no region level in the cascade (US-only data) |

## Known issue

Acquired stocks are treated the same as failed ones (like Lehman), so they show up as liquidity breaches. Still need to fix this.
