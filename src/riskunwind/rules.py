"""
Rule detectors and first handlers
- detectors: one exception per day per stock or sector over a limit
- handlers: trim a stock or sector back to its limit, VaR and liquidity escalate
- data check: a held stock's return far outside its own history is a bad print (DataFault)
- dispatch: any DataFault on a day freezes that day, every repair that day is held, no trades
- model check: too many returns missing behind VaR (ModelIntegrityFault) --> VaR and shortfall are
  measured on the days that do have returns (FALLBACK); stock and sector repairs go ahead as usual
- regime: the market HMM (hmm.py) moving up a state (calm -> volatile -> dangerous) raises RegimeChange
  --> propose tighter book-level limits (TIGHTEN), no trade; moves down raise nothing
- gone stocks: the first day a held stock counts as gone (market.gone) raises Delisted --> SETTLE,
  the position is cash from then on (state.py); until then it is a stock nobody can trade (liquidity)
- secondary (book level): gross, net, expected shortfall, stress, cash buffer --> escalate for the solver (S4);
  drawdown --> stop loss: propose cutting gross by a third (TIGHTEN), the lower gross limit is then a breach of its own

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
- Model fault = over MODEL_MISSING of the VaR window's returns missing for stocks that had a price
  (a delisted stock has no price, so it does not count). Missing returns read as 0, so VaR looks too low
- On a model fault day a VaR / shortfall breach goes to a person, not the solver (the solver would
  optimise against the same broken history)
- Regime limits are a proposal for a person: later days are still checked against the normal limits
- Drawdown can't be traded away (the loss already happened), so it shrinks the book instead (de-grossing);
  over drawdown_escalate it also goes to a person


Note: file rules and assumptiosn are edited in conjunction with Claude Opus.
"""
from __future__ import annotations
from dataclasses import replace
from functools import partial
import numpy as np
import pandas as pd
from riskunwind.config import Limits, Params
from riskunwind.exceptions import (Action, DataFault, Delisted, DrawdownBreach, GrossBreach, LiquidityBreach,
                                   ModelIntegrityFault, NetBreach, Pipeline, RegimeChange, ReserveBreach, Response, SectorBreach, ShortfallBreach,
                                   SingleNameBreach, StressBreach, VarBreach, escalate)
from riskunwind.hmm import regimes
from riskunwind.market import MarketData
from riskunwind.metrics import (daily_capacity, daily_metrics, days_to_liquidate, fallback_risk, missing_returns,
                                stress_shocks)
from riskunwind.correlate import correlate, weights_after
from riskunwind.solver import solve
from riskunwind.portfolio import Portfolio
from riskunwind.state import daily_state

JUMP_Z = 10.0       # a 1-day return this many SDs out is a bad print, not a move
JUMP_WINDOW = 60    # days of history for that SD
JUMP_MIN_DAYS = 20  # no check with less history
VOLUME_CONFIRMS = 3.0  # a jump on this many x normal volume is real news, not a bad print
REGIME_TIGHTEN = {"volatile": 0.85, "dangerous": 0.70}  # VaR, shortfall, stress and gross limits x this
MODEL_MISSING = 0.10   # share of the VaR window's returns missing before the model is flagged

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

        self._stress = {}
        # model fault days: VaR and shortfall there come from the days that have returns
        gone = missing_returns(self.shares.index, market, self.state.nav.index, params)
        self.model_faults = gone[gone > MODEL_MISSING]
        self.risk = self.metrics[["var", "expected_shortfall"]].copy()
        for day in self.model_faults.index:
            self.risk.loc[day] = fallback_risk(day, self.state.weights.loc[day], market, params)[:2]

    def ticker(self, permno) -> str:
        return self.market.ticker[permno]

    def held(self, day) -> pd.Series:
        """Shares held on `day`: gone positions are 0 (settled as cash)"""
        return self.shares.mask(self.market.gone.loc[day, self.shares.index], 0)

    def stress(self, day) -> pd.DataFrame:
        """Stress scenarios x held stocks on `day` (metrics.stress_shocks), kept after the first call"""
        if day not in self._stress:
            self._stress[day] = stress_shocks(day, self.shares.index, self.market, self.sector, self.params)
        return self._stress[day]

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

def model_integrity(book: Book):
    for day, share in book.model_faults.items():
        yield ModelIntegrityFault(day, share, MODEL_MISSING, "VaR")

def var(book: Book):
    v, limit = book.risk["var"], book.limits.var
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

def delisted(book: Book):
    gone = book.market.gone.loc[book.state.nav.index, book.shares.index]
    first = gone & ~gone.shift(fill_value=False)
    for day, permno in over(first.astype(float), 0.5):
        yield Delisted(day, book.market.prices.at[day, permno], subject=book.ticker(permno))

def regime(book: Book):
    states = regimes(book.market, book.state.nav.index[0])
    if states is None:  # not enough history before entry to fit
        return
    up = states[states["state"] > states["state"].shift(fill_value=states["state"].iloc[0])]
    for day, row in up.iterrows():
        yield RegimeChange(day, row["prob"], subject=f"{row['before']} -> {row['name']}")

# secondary

def gross(book: Book):
    g, limit = book.metrics["gross"], book.limits.gross
    for day in g.index[g > limit]:
        yield GrossBreach(day, g[day], limit)

def net_exposure(book: Book):
    n, lim = book.metrics["net"], book.limits
    for day in n.index[(n > lim.net_max) | (n < lim.net_min)]:
        yield NetBreach(day, n[day], lim.net_max if n[day] > lim.net_max else lim.net_min)

def shortfall(book: Book):
    es, limit = book.risk["expected_shortfall"], book.limits.shortfall
    for day in es.index[es > limit]:
        yield ShortfallBreach(day, es[day], limit)

def stress(book: Book):
    limit = book.limits.stress
    for day, w in book.state.weights.iterrows():
        losses = -(book.stress(day) @ w[book.shares.index])
        for name, loss in losses[losses > limit].items():
            yield StressBreach(day, loss, limit, name)

def drawdown(book: Book):
    dd, limit = book.metrics["drawdown"], book.limits.drawdown
    for day in dd.index[dd >= limit]:
        yield DrawdownBreach(day, dd[day], limit)

def reserve(book: Book):
    cb, limit = book.metrics["cash_buffer"], book.limits.reserve
    for day in cb.index[cb < limit]:
        yield ReserveBreach(day, cb[day], limit)

DETECTORS = [bad_print, model_integrity, delisted, regime, single_name, sector, var, liquidity, gross, net_exposure, shortfall, stress, drawdown, reserve]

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

def settle(book: Book, exc: Delisted) -> Response:
    permno = book.permno[exc.subject]
    cash = book.state.settled.at[exc.day, permno]
    traded = book.market.traded.loc[:exc.day, permno]
    last = traded[traded].index[-1]  # last real price up to today
    return Response(exc, Action.SETTLE, f"{exc.subject} last traded {last.date()} at ${exc.value:,.2f}: position booked as "
                                        f"${cash:,.0f} cash, check what was received (cash or the buyer's shares)")

def tighten_for_regime(book: Book, exc: RegimeChange) -> Response:
    k, lim = REGIME_TIGHTEN[exc.subject.split(" -> ")[1]], book.limits
    tighter = replace(lim, var=lim.var * k, shortfall=lim.shortfall * k, stress=lim.stress * k, gross=lim.gross * k)
    return Response(exc, Action.TIGHTEN, f"market went {exc.subject}: propose limits x{k:.2f} (VaR {lim.var:.1%} -> "
                                         f"{tighter.var:.1%}, gross {lim.gross:.0%} -> {tighter.gross:.0%})", limits=tighter)

def degross(book: Book, exc: DrawdownBreach) -> Response:
    g = book.metrics.at[exc.day, "gross"]
    cut = g * (1 - book.params.degross)
    return Response(exc, Action.TIGHTEN, f"drawdown stop: cut gross by {book.params.degross:.0%} to {cut:.0%}",
                    limits=replace(book.limits, gross=min(cut, book.limits.gross)))

def drawdown_stops(book: Book, responses: list[Response]) -> list[Response]:
    """After each drawdown stop: the lower gross limit as a GrossBreach for the solver, a person over drawdown_escalate"""
    out = []
    for r in responses:
        out.append(r)
        if r.action is Action.TIGHTEN and isinstance(r.exc, DrawdownBreach):
            g = book.metrics.at[r.exc.day, "gross"]
            out.append(Response(GrossBreach(r.exc.day, g, r.limits.gross, "drawdown stop"), Action.ESCALATE,
                                "gross over the lowered limit, needs the solver", cause=r.exc))
            if r.exc.value >= book.limits.drawdown_escalate:
                out.append(escalate(r.exc, f"drawdown over {book.limits.drawdown_escalate:.0%}, needs a person"))
    return out

def fall_back(book: Book, exc: ModelIntegrityFault) -> Response:
    v, raw = book.risk.at[exc.day, "var"], book.metrics.at[exc.day, "var"]
    if np.isnan(v):
        return escalate(exc, f"{exc.value:.0%} of the returns behind VaR are missing and too few days are left to fall back on")
    return Response(exc, Action.FALLBACK, f"{exc.value:.0%} of the returns behind VaR are missing: VaR on the days with "
                                          f"data is {v:.2%} (model said {raw:.2%}), limit {book.limits.var:.0%}")

def model_fault_days(book: Book, responses: list[Response]) -> list[Response]:
    """
    VaR / shortfall breaches on a model fault day: re-measured on the fallback after the day's repairs
    still over --> a person, with the fault as the cause (S3 re-measures with the flagged model)
    """
    faults = {r.exc.day: r.exc for r in responses if isinstance(r.exc, ModelIntegrityFault)}
    out = []
    for r in responses:
        e = r.exc
        if isinstance(e, (VarBreach, ShortfallBreach)) and e.day in faults and r.action is not Action.FREEZE:
            traded = pd.Series(dtype=float)
            for x in responses:
                if x.exc.day == e.day and x.action is Action.REPAIR:
                    traded = traded.add(x.trades, fill_value=0)
            left = fallback_risk(e.day, weights_after(book, e.day, traded), book.market, book.params)[isinstance(e, ShortfallBreach)]
            e = replace(e, value=left)
            if left <= e.limit:
                r = Response(e, Action.COVERED, f"cleared by the day's repairs, measured on the fallback: "
                                                f"{left:.4g} vs limit {e.limit:.4g}", cause=faults[e.day])
            else:
                r = Response(e, Action.ESCALATE, "measured on the fallback, the model is flagged: needs a person",
                             cause=faults[e.day])
        out.append(r)
    return out

def quarantine(exc: DataFault) -> Response:
    return Response(exc, Action.FREEZE, f"quarantine {exc.subject} price, trade nothing on {exc.day.date()}")

def hold_frozen_days(responses: list[Response]) -> list[Response]:
    """
    Repairs on a day with a DataFault become holds: never trade on bad data
    netted / covered breaches and drawdown stops are held too, their numbers came from the same bad day
    """
    frozen = {}
    for r in responses:
        if r.action is Action.FREEZE:
            frozen.setdefault(r.exc.day, r.exc.subject)
    out = []
    for r in responses:
        if r.action in (Action.REPAIR, Action.NET, Action.COVERED, Action.TIGHTEN) and r.exc.day in frozen:
            r = Response(r.exc, Action.FREEZE, f"held, bad data on {frozen[r.exc.day]}: {r.reason}")
        out.append(r)
    return out

def rule_pipeline(book: Book) -> Pipeline:
    p = Pipeline()
    p.register(DataFault, quarantine)
    p.register(ModelIntegrityFault, partial(fall_back, book))
    p.register(SingleNameBreach, partial(trim_name, book))
    p.register(SectorBreach, partial(trim_sector, book))
    p.register(VarBreach, needs_solver)
    p.register(LiquidityBreach, needs_solver)
    for kind in (GrossBreach, NetBreach, ShortfallBreach, StressBreach, ReserveBreach):
        p.register(kind, needs_solver)
    p.register(DrawdownBreach, partial(degross, book))
    p.register(Delisted, partial(settle, book))
    p.register(RegimeChange, partial(tighten_for_regime, book))
    return p

def check(book: Book, joint: bool = True, solver: bool = False, days=None) -> list[Response]:
    """
    detect -> correlate (S3: net, contain, cap) -> freeze days with bad data -> drawdown stops -> solver (S4, optional)
    joint=False is the per-breach baseline: every breach handled on its own
    days: the solver only runs on these days (a scenario is graded on one day, no need to solve 600)
    """
    p = rule_pipeline(book)
    found = p.detect(DETECTORS, book)
    responses = correlate(found, book, p.handle) if joint else [p.handle(e) for e in found]
    responses = drawdown_stops(book, model_fault_days(book, hold_frozen_days(responses)))
    return solve(responses, book, days) if solver else responses
