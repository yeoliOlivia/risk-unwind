"""
Rule detectors and first handlers
- detectors: one exception per day per stock or sector over a limit
- handlers: trim a stock or sector back to its limit, VaR and liquidity escalate
- data check: a held stock's return far outside its own history is a bad print (DataFault)
- dispatch: any DataFault on a day freezes that day, every repair that day is held, no trades

Assumptions:
- Trade at that day's close, selling turns stock into cash, so NAV is unchanged
- Shares rounded up so the trade clears the limit
- Sector trim only touches the side driving it (longs if net long), in proportion to size
- Handlers fix their own breach only; correlate.py (S3) stops same-day repairs from overlapping
- Bad print = |return| > JUMP_Z x SD of the previous JUMP_WINDOW days' returns, on volume under
  VOLUME_CONFIRMS x the previous 20-day average; only held stocks. Real crashes and jumps
  trade heavily (GFC: 4-34x normal volume on the 5 such days in the books), a bad print does not
- A freeze covers the whole book for that day, not only the bad stock (weights, NAV and VaR
  all use every price, so one bad price makes every number that day unreliable)


Note: file rules and assumptiosn are edited in conjunction with Claude Opus.
"""
from __future__ import annotations
from functools import partial
import numpy as np
import pandas as pd
from riskunwind.config import Limits, Params
from riskunwind.exceptions import (Action, DataFault, LiquidityBreach, Pipeline, Response, SectorBreach,
                                   SingleNameBreach, VarBreach, escalate)
from riskunwind.market import MarketData
from riskunwind.metrics import daily_capacity, daily_metrics, days_to_liquidate
from riskunwind.correlate import correlate
from riskunwind.solver import solve
from riskunwind.portfolio import Portfolio
from riskunwind.state import daily_state

JUMP_Z = 10.0       # a 1-day return this many SDs out is a bad print, not a move
JUMP_WINDOW = 60    # days of history for that SD
JUMP_MIN_DAYS = 20  # no check with less history
VOLUME_CONFIRMS = 3.0  # a jump on this many x normal volume is real news, not a bad print

class Book:
    """Portfolio plus everything the rules need, computed once"""
    def __init__(self, portfolio: Portfolio, market: MarketData,
                 limits: Limits = Limits(), params: Params = Params()):
        self.portfolio, self.market, self.limits, self.params = portfolio, market, limits, params
        self.state = daily_state(portfolio, market)
        self.metrics = daily_metrics(portfolio, market, params)
        self.dtl = days_to_liquidate(portfolio, self.state, market, params)
        self.capacity = daily_capacity(portfolio, self.state, market, params)
        self.adv = market.adv(params.adv_window)
        pos = portfolio.positions
        self.permno = pd.Series(pos["permno"].values, index=pos["ticker"])
        self.shares = pos.set_index("permno")["shares"]
        self.sector = market.sector.reindex(self.state.weights.columns).fillna("Unknown")

    def ticker(self, permno) -> str:
        return self.market.ticker[permno]

def over(table: pd.DataFrame, limit: float) -> list[tuple]:
    """(day, column) pairs where |value| > limit, in day order"""
    hits = (table.abs() > limit).stack()
    return list(hits[hits].index)

def single_name(book: Book):
    w, limit = book.state.weights, book.limits.single_name
    for day, permno in over(w, limit):
        yield SingleNameBreach(day, abs(w.at[day, permno]), limit, book.ticker(permno))

def sector(book: Book):
    sw, limit = book.state.sector_weights, book.limits.sector
    for day, name in over(sw, limit):
        yield SectorBreach(day, abs(sw.at[day, name]), limit, name)

def var(book: Book):
    v, limit = book.metrics["var"], book.limits.var
    for day in v.index[v > limit]:
        yield VarBreach(day, v[day], limit)

def liquidity(book: Book):
    limit = book.limits.days_to_liquidate
    for day, permno in over(book.dtl, limit):
        yield LiquidityBreach(day, book.dtl.at[day, permno], limit, book.ticker(permno))

def bad_print(book: Book):
    held = book.state.weights.columns
    returns = book.market.returns[held]
    sd = returns.rolling(JUMP_WINDOW, min_periods=JUMP_MIN_DAYS).std().shift()  # up to yesterday
    normal_volume = book.market.volume[held].rolling(JUMP_MIN_DAYS, min_periods=JUMP_MIN_DAYS).mean().shift()
    confirmed = book.market.volume[held] >= VOLUME_CONFIRMS * normal_volume
    z = (returns / sd).mask(confirmed).loc[book.state.nav.index]
    for day, permno in over(z, JUMP_Z):
        yield DataFault(day, abs(z.at[day, permno]), JUMP_Z, book.ticker(permno))

DETECTORS = [bad_print, single_name, sector, var, liquidity]

def to_shares(book: Book, day, cut: pd.Series) -> pd.Series:
    """Weight to remove (signed like the position) -> shares to trade, rounded up"""
    nav = book.state.nav[day]
    prices = book.market.prices.loc[day, cut.index]
    return (-np.sign(cut) * np.ceil(cut.abs() * nav / prices)).astype(int)

def trim_name(book: Book, exc: SingleNameBreach) -> Response:
    permno = book.permno[exc.subject]
    w = book.state.weights.at[exc.day, permno]
    cut = pd.Series({permno: np.sign(w) * (abs(w) - exc.limit)})
    side = "sell" if w > 0 else "cover"
    return Response(exc, Action.REPAIR, f"{side} {exc.subject} to {exc.limit:.0%}",
                    trades=to_shares(book, exc.day, cut))

def trim_sector(book: Book, exc: SectorBreach) -> Response:
    w = book.state.weights.loc[exc.day]
    in_sector = w[book.sector == exc.subject]
    net = in_sector.sum()
    side = in_sector[np.sign(in_sector) == np.sign(net)]
    # exc.value, not |net|: S3 lowers it when a stock trim already did part of the job
    cut = (exc.value - exc.limit) * side / abs(side.sum())
    return Response(exc, Action.REPAIR, f"trim {exc.subject} to {exc.limit:.0%}",
                    trades=to_shares(book, exc.day, cut))

def needs_solver(exc) -> Response:
    return escalate(exc, "no single-trade fix, needs the solver")

def quarantine(exc: DataFault) -> Response:
    return Response(exc, Action.FREEZE, f"quarantine {exc.subject} price, trade nothing on {exc.day.date()}")

def hold_frozen_days(responses: list[Response]) -> list[Response]:
    """
    Repairs on a day with a DataFault become holds: never trade on bad data
    netted / covered breaches are held too, their numbers came from the same bad day
    """
    frozen = {}
    for r in responses:
        if r.action is Action.FREEZE:
            frozen.setdefault(r.exc.day, r.exc.subject)
    out = []
    for r in responses:
        if r.action in (Action.REPAIR, Action.NET, Action.COVERED) and r.exc.day in frozen:
            r = Response(r.exc, Action.FREEZE, f"held, bad data on {frozen[r.exc.day]}: {r.reason}")
        out.append(r)
    return out

def rule_pipeline(book: Book) -> Pipeline:
    p = Pipeline()
    p.register(DataFault, quarantine)
    p.register(SingleNameBreach, partial(trim_name, book))
    p.register(SectorBreach, partial(trim_sector, book))
    p.register(VarBreach, needs_solver)
    p.register(LiquidityBreach, needs_solver)
    return p

def check(book: Book, joint: bool = True, solver: bool = False) -> list[Response]:
    """
    detect -> correlate (S3: net, contain, cap) -> freeze days with bad data -> solver (S4, optional)
    joint=False is the per-breach baseline: every breach handled on its own
    """
    p = rule_pipeline(book)
    found = p.detect(DETECTORS, book)
    responses = correlate(found, book, p.handle) if joint else [p.handle(e) for e in found]
    responses = hold_frozen_days(responses)
    return solve(responses, book) if solver else responses
