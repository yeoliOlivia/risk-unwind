"""
Daily risk metrics from DailyState
- 1 row per day
- 1 col per metric

Assumptions:
- VaR, shortfall, volatility: historical, today's weights on past returns
- Missing returns count as 0 (rules.model_integrity flags the days where that is too many)
- Liquidity: can trade `participation` of ADV per day; inf on days with no price
- Cash buffer: free cash (cash not backing shorts) + longs sellable in 1 day
- Stress: market -/+ shock, each sector's worst / best day and the worst whole-book day in the VaR window
"""

from __future__ import annotations
from dataclasses import replace
import numpy as np
import pandas as pd
from riskunwind.config import Params
from riskunwind.market import MarketData
from riskunwind.portfolio import Portfolio
from riskunwind.state import DailyState, daily_state

MIN_VAR_DAYS = 20       # NaN if less history

def risk_on(day, weights: pd.Series, market: MarketData, params: Params = Params(), returns=None) -> list[float]:
    """[VaR, expected shortfall, volatility] on `day` for any weights (ex: the book after a proposed trade)"""
    if returns is None:
        returns = market.returns[weights.index].fillna(0.0)
    past = returns.loc[:day].tail(params.var_window)
    if len(past) < MIN_VAR_DAYS:
        return [np.nan] * 3
    pnl = past @ weights  # what this book would have made each past day
    cutoff = pnl.quantile(1 - params.var_confidence)
    # VaR = loss at the cutoff, shortfall = avg loss beyond it
    return [-cutoff, -pnl[pnl <= cutoff].mean(), pnl.std()]

def missing_returns(held, market: MarketData, days, params: Params = Params()) -> pd.Series:
    """Share of the VaR window's returns that are missing while the stock had a price, per day"""
    gone = market.returns[held].isna() & market.traded[held]
    gone.iloc[0] = False  # no return on the first day of the data
    return gone.mean(axis=1).rolling(params.var_window, min_periods=1).mean().loc[days]

def fallback_risk(day, weights: pd.Series, market: MarketData, params: Params = Params()) -> list[float]:
    """risk_on, but only over the days of the window that have returns (fewer days, no fake zeros)"""
    returns = market.returns[weights.index]
    past = returns.loc[:day].tail(params.var_window)
    have = past[past.isna().mean(axis=1) < 0.5].fillna(0.0)
    return risk_on(day, weights, market, replace(params, var_window=len(have)), have) if len(have) else [np.nan] * 3

def historical_risk(state: DailyState, market: MarketData, params: Params = Params()) -> pd.DataFrame:
    """VaR, expected shortfall and volatility, all 1-day and as a fraction of NAV"""
    returns = market.returns[state.weights.columns].fillna(0.0)
    rows = {day: risk_on(day, w, market, params, returns) for day, w in state.weights.iterrows()}
    return pd.DataFrame.from_dict(rows, orient="index", columns=["var", "expected_shortfall", "volatility"])

def historical_var(state: DailyState, market: MarketData, params: Params = Params()) -> pd.Series:
    """1-day loss as a fraction of NAV, exceeded on (1 - confidence) of past days"""
    return historical_risk(state, market, params)["var"]

def drawdown(state: DailyState) -> pd.Series:
    """Fall from the highest NAV since entry"""
    return 1 - state.nav / state.nav.cummax()

def days_to_liquidate(portfolio: Portfolio, state: DailyState, market: MarketData,
                      params: Params = Params()) -> pd.DataFrame:
    """Days to close each position trading `participation` of ADV per day"""
    shares = portfolio.positions.set_index("permno")["shares"].abs()
    adv = market.adv(params.adv_window).loc[state.nav.index, shares.index]
    dtl = shares / (params.participation * adv)
    # no price that day (halted): cannot trade at all; gone: nothing left to liquidate
    dtl = dtl.mask(market.stale.loc[state.nav.index, shares.index], np.inf)
    return dtl.mask(market.gone.loc[state.nav.index, shares.index], 0.0)

def daily_capacity(portfolio: Portfolio, state: DailyState, market: MarketData,
                   params: Params = Params()) -> pd.DataFrame:
    """Whole shares of each position tradable per day: participation x ADV, 0 if no price, inf if no ADV yet"""
    held = portfolio.positions["permno"]
    adv = market.adv(params.adv_window).loc[state.nav.index, held]
    room = np.floor(params.participation * adv).fillna(np.inf)
    return room.mask(market.stale.loc[state.nav.index, held], 0.0)

def cash_buffer(state: DailyState, market: MarketData, params: Params = Params()) -> pd.Series:
    """Free cash + long value sellable within 1 day, as a fraction of NAV"""
    longs = state.values.clip(lower=0)
    prices = market.prices.loc[state.nav.index, longs.columns]
    one_day = params.participation * market.adv(params.adv_window).loc[state.nav.index, longs.columns] * prices
    # short proceeds stay as collateral, so free cash = NAV - longs
    free = (state.nav - longs.sum(axis=1)).clip(lower=0)
    return (free + longs.clip(upper=one_day).sum(axis=1)) / state.nav

def stress_shocks(day, held, market: MarketData, sectors: pd.Series, params: Params = Params()) -> pd.DataFrame:
    """
    Stress scenarios on `day`: one row per scenario, one col per stock, the return each stock takes
    loss = -(shocks @ weights)
    """
    held = pd.Index(held)
    shock, n = params.market_shock, len(held)
    names, rows = [f"market -{shock:.0%}", f"market +{shock:.0%}"], [np.full(n, -shock), np.full(n, shock)]
    past = market.returns[held].fillna(0.0).loc[:day].tail(params.var_window)
    if len(past) >= MIN_VAR_DAYS:
        r = past.values
        sector = sectors.reindex(held).fillna("Unknown").values
        for g in sorted(set(sector)):
            inside = (sector == g).astype(float)
            avg = r[:, sector == g].mean(axis=1)  # avg stock in the sector, each day
            names += [f"{g} worst day", f"{g} best day"]
            rows += [inside * avg.min(), inside * avg.max()]
        worst = r.mean(axis=1).argmin()
        names.append(f"replay {past.index[worst].date()}")
        rows.append(r[worst])
    return pd.DataFrame(rows, index=names, columns=held)

def daily_metrics(portfolio: Portfolio, market: MarketData, params: Params = Params()) -> pd.DataFrame:
    """All metrics, compare against config.Limits"""
    state = daily_state(portfolio, market)
    metrics = pd.DataFrame({
        "nav": state.nav,
        "gross": state.weights.abs().sum(axis=1),   # longs + |shorts|
        "net": state.weights.sum(axis=1),           # longs - |shorts|
        "drawdown": drawdown(state),
        "max_name": state.weights.abs().max(axis=1),
        "max_sector": state.sector_weights.abs().max(axis=1),
        "days_to_liquidate": days_to_liquidate(portfolio, state, market, params).max(axis=1),
        "cash_buffer": cash_buffer(state, market, params),
    })
    return metrics.join(historical_risk(state, market, params))
