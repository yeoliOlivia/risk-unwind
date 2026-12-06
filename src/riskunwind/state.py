"""
Creates the state of a portfolio 
- from entry day onward 
-  row per day

Assumptions:
- Same as Portfolio: fixed shares, flat cash
- Split-adjusted prices from MarketData; shares are on the entry-day basis
- Stocks with no price are held at their last price (warned, not an error)
- Gone stocks (market.gone: no price for GONE_DAYS in a row) are settled: the position becomes cash at
  its last price, so NAV does not move, the weight is 0 and there is nothing left to trade or to breach
- If a gone stock trades again (a long halt), the position is back from that day
"""
from __future__ import annotations
import warnings
from dataclasses import dataclass
import pandas as pd
from riskunwind.market import MarketData
from riskunwind.portfolio import Portfolio

@dataclass(frozen=True)
class DailyState:
    values: pd.DataFrame        # $ by stock, shorts are negative
    nav: pd.Series              # cash + sum of values
    weights: pd.DataFrame       # value/nav by stock
    sector_weights: pd.DataFrame 
    settled: pd.DataFrame | None = None   # $ of gone positions booked as cash, by stock

def daily_state(portfolio: Portfolio, market: MarketData) -> DailyState:
    pos = portfolio.positions.set_index("permno")
    entry_dates = pos["entry_date"].unique()
    if len(entry_dates) != 1:
        raise ValueError(f"{portfolio.name} has {len(entry_dates)} entry dates, expected 1")

    prices = market.prices.loc[entry_dates[0]:, pos.index]
    # MarketData fills gaps, so NaN here means no price on or before entry
    missing = prices.columns[prices.isna().any()].tolist()
    if missing:
        raise ValueError(f"{portfolio.name} holds stocks with no price at entry: {missing}")

    gone = market.delisted.reindex(pos.index).dropna()
    gone = gone[gone >= prices.index[0]]
    if not gone.empty:
        names = ", ".join(f"{market.ticker.get(p, p)} (last trade {d.date()})" for p, d in gone.items())
        warnings.warn(f"{portfolio.name}: stopped trading, settled as cash at the last price: {names}")

    # compute daily metrics
    values = prices * pos["shares"]
    gone = market.gone.loc[prices.index, pos.index]
    settled = values.where(gone, 0.0)
    values = values.mask(gone, 0.0)
    nav = portfolio.cash + values.sum(axis=1) + settled.sum(axis=1)
    weights = values.div(nav, axis=0)
    sectors = market.sector.reindex(weights.columns).fillna("Unknown")
    sector_weights = weights.T.groupby(sectors).sum().T
    return DailyState(values, nav, weights, sector_weights, settled)
