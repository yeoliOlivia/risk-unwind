"""
S4: one LP per day for what S3 could not fix (VaR, liquidity, repairs over capacity, secondary limits)
- runs after S3 (correlate) and the freeze, only on days with an escalated limit breach
- starts from the book after S3's trades, the solver only adds trades on top
- stage 1: primary limits (stock, sector, VaR, liquidity) as close as possible (sum of excess / limit)
- stage 2: same primary excess, secondary limits (gross, net, shortfall, stress, cash buffer) as close as possible
- stage 3: same excess on both, least $ traded
- cleared --> repair (one trade list per day, the other breaches it clears are COVERED)
- still over --> escalate with what is left

Assumptions:
- Linear program (scipy linprog, HiGHS), shares are continuous then rounded up, capped at capacity
- Reduce only: no new positions, no flips, a long can only be sold and a short only covered
- Capacity: what is left of participation x ADV after S3's trades that day
- VaR is not linear, so the LP limits CVaR (avg loss past the VaR cutoff, Rockafellar-Uryasev) instead;
  CVaR >= VaR, so meeting it meets the VaR limit, maybe with a bit more trading than needed.
  CVaR is also the expected shortfall, so the shortfall limit uses the same block
- VaR, shortfall and cash buffer blocks only go in on days they are breached; stock, sector,
  liquidity, gross, net and stress are always in (cheap, and keeps them from getting worse)
- Liquidity: shares <= days_to_liquidate x participation x ADV; no ADV or no price --> left out (can't trade it)
- Gross after a drawdown stop: the lowered limit from that day's GrossBreach
- After rounding everything is re-measured; a limit that was fine before and is over after --> no trade that day
- Frozen days (DataFault) are never solved; on a model fault day VaR and shortfall are left to a person
"""
from __future__ import annotations
from dataclasses import replace
import numpy as np
import pandas as pd
from scipy.optimize import linprog
from riskunwind.correlate import weights_after
from riskunwind.exceptions import (Action, GrossBreach, LiquidityBreach, ModelIntegrityFault, NetBreach,
                                   ReserveBreach, Response, SectorBreach, ShortfallBreach, SingleNameBreach,
                                   StressBreach, VarBreach)
from riskunwind.metrics import risk_on

PRIMARY = (SingleNameBreach, SectorBreach, VarBreach, LiquidityBreach)
SECONDARY = (GrossBreach, NetBreach, ShortfallBreach, StressBreach, ReserveBreach)
TOL = 1e-9

class LP:
    """Rows A x <= b; a row can carry a slack column, priced 1 / scale in its tier's stage"""
    def __init__(self):
        self.bounds, self.rows, self.b, self.slack = [], [], [], {}

    def var(self, lo, hi) -> int:
        self.bounds.append((lo, hi))
        return len(self.bounds) - 1

    def row(self, coef: dict, b: float, tier: str | None = None, scale: float = 1.0):
        if tier:
            s = self.var(0, None)
            self.slack[s] = (tier, 1 / scale)
            coef = {**coef, s: -1}
        self.rows.append(coef)
        self.b.append(b)

    def matrices(self):
        A = np.zeros((len(self.rows), len(self.bounds)))
        for r, coef in enumerate(self.rows):
            for j, a in coef.items():
                A[r, j] += a
        return A, np.array(self.b)

    def cost(self, tier: str) -> np.ndarray:
        c = np.zeros(len(self.bounds))
        for j, (t, price) in self.slack.items():
            c[j] = price if t == tier else 0
        return c

def free_cash(book, day, shares: pd.Series) -> float:
    """Cash not backing shorts, as a fraction of NAV: NAV - longs (selling turns stock into cash)"""
    nav = book.state.nav[day]
    longs = (shares * book.market.prices.loc[day, shares.index]).clip(lower=0).sum()
    return (nav - longs) / nav

def one_day_value(book, day, permnos) -> pd.Series:
    """Weight of each stock sellable in one day (0 if no price)"""
    p = book.market.prices.loc[day, permnos]
    room = book.params.participation * book.adv.loc[day, permnos] * p / book.state.nav[day]
    return room.fillna(0).mask(book.market.stale.loc[day, permnos], 0.0)

def measures(book, day, traded: pd.Series, limits, need: set) -> dict:
    """Every limit on `day` after `traded`: key -> (value, limit, is_floor)"""
    shares = book.held(day).add(traded, fill_value=0)
    w = weights_after(book, day, traded)
    prm = book.params
    out = {("name", p): (abs(x), limits.single_name, False) for p, x in w.items()}
    out |= {("sector", g): (abs(x), limits.sector, False) for g, x in w.groupby(book.sector).sum().items()}
    adv, stale = book.adv.loc[day, w.index], book.market.stale.loc[day, w.index]
    dtl = (shares.abs() / (prm.participation * adv)).where((adv > 0) & ~stale, np.inf)
    out |= {("dtl", p): (x, limits.days_to_liquidate, False) for p, x in dtl.items()}
    out[("gross",)] = (w.abs().sum(), limits.gross, False)
    out[("net", "max")] = (w.sum(), limits.net_max, False)
    out[("net", "min")] = (w.sum(), limits.net_min, True)
    losses = -(book.stress(day) @ w[book.shares.index])
    out |= {("stress", k): (x, limits.stress, False) for k, x in losses.items()}
    if need & {"var", "shortfall"}:
        var, es, _ = risk_on(day, w, book.market, prm)
        out[("var",)] = (var, limits.var, False)
        out[("shortfall",)] = (es, limits.shortfall, False)
    if "reserve" in need:
        sellable = w.clip(lower=0).clip(upper=one_day_value(book, day, w.index)).sum()
        out[("reserve",)] = (max(free_cash(book, day, shares), 0) + sellable, limits.reserve, True)
    return out

def excess(value, limit, floor) -> float:
    return limit - value if floor else value - limit

def key_of(exc, book) -> tuple:
    if isinstance(exc, SingleNameBreach):
        return ("name", book.permno[exc.subject])
    if isinstance(exc, LiquidityBreach):
        return ("dtl", book.permno[exc.subject])
    if isinstance(exc, SectorBreach):
        return ("sector", exc.subject)
    if isinstance(exc, NetBreach):
        return ("net", "min" if exc.value < exc.limit else "max")
    if isinstance(exc, StressBreach):
        return ("stress", exc.subject)
    return ({VarBreach: "var", ShortfallBreach: "shortfall", GrossBreach: "gross", ReserveBreach: "reserve"}[type(exc)],)

def cvar_block(lp: LP, book, day, permnos, v, w) -> dict:
    """Rockafellar-Uryasev: CVaR <= zeta + sum(u) / (alpha T), u_k >= loss_k - zeta, u >= 0 --> that sum's coefficients"""
    r = book.market.returns[permnos].fillna(0.0).loc[:day].tail(book.params.var_window).values
    t, alpha = len(r), 1 - book.params.var_confidence
    z = lp.var(None, None)
    u = [lp.var(0, None) for _ in range(t)]
    for k in range(t):
        # loss_k = -r_k . (w + v x)
        lp.row({**{i: -r[k, i] * v[i] for i in np.flatnonzero(r[k])}, z: -1, u[k]: -1}, r[k] @ w)
    return {z: 1, **{j: 1 / (alpha * t) for j in u}}

def build_lp(book, day, traded: pd.Series, room: pd.Series, limits, need: set):
    """x (shares per stock) are the first columns -> (LP, permnos, $ traded per share as a fraction of NAV)"""
    prm = book.params
    s = book.held(day).add(traded, fill_value=0)
    permnos, n = s.index, len(s)
    v = (book.market.prices.loc[day, permnos] / book.state.nav[day]).fillna(0).values  # weight per share
    sign, w = np.sign(s.values), s.values * v
    cap = np.minimum(np.abs(s.values), room.reindex(permnos).fillna(0).clip(lower=0).values)
    lp = LP()
    for i in range(n):  # reduce only, within capacity
        lp.var(-cap[i], 0) if sign[i] > 0 else lp.var(0, cap[i])
    held = np.flatnonzero(sign)

    # primary
    for i in held:
        lp.row({i: sign[i] * v[i]}, limits.single_name - abs(w[i]), "primary", limits.single_name)
    sector = book.sector.reindex(permnos).values
    for g in np.unique(sector):
        idx = np.flatnonzero(sector == g)
        lp.row({i: v[i] for i in idx}, limits.sector - w[idx].sum(), "primary", limits.sector)
        lp.row({i: -v[i] for i in idx}, limits.sector + w[idx].sum(), "primary", limits.sector)
    adv, stale = book.adv.loc[day, permnos].values, book.market.stale.loc[day, permnos].values
    for i in held:
        if adv[i] > 0 and not stale[i]:
            k = 1 / (prm.participation * adv[i])
            lp.row({i: sign[i] * k}, limits.days_to_liquidate - abs(s.values[i]) * k, "primary", limits.days_to_liquidate)
    if need & {"var", "shortfall"}:
        cvar = cvar_block(lp, book, day, permnos, v, w)
        if "var" in need:
            lp.row(cvar, limits.var, "primary", limits.var)
        if "shortfall" in need:
            lp.row(cvar, limits.shortfall, "secondary", limits.shortfall)

    # secondary
    lp.row({i: sign[i] * v[i] for i in held}, limits.gross - np.abs(w).sum(), "secondary", limits.gross)
    lp.row({i: v[i] for i in held}, limits.net_max - w.sum(), "secondary", limits.net_max)
    lp.row({i: -v[i] for i in held}, w.sum() - limits.net_min, "secondary", limits.net_max)
    for shock in book.stress(day)[permnos].values:
        # loss = -shock . (w + v x)
        lp.row({i: -shock[i] * v[i] for i in held}, limits.stress + shock @ w, "secondary", limits.stress)
    if "reserve" in need:
        one_day = one_day_value(book, day, permnos).values
        longs = np.flatnonzero(sign > 0)
        y = {i: lp.var(0, one_day[i]) for i in longs}  # sellable part of each long
        for i, j in y.items():
            lp.row({j: 1, i: -v[i]}, w[i])  # y <= long weight after
        # free cash after = free now - sum(x v) over longs (x < 0 sells)
        lp.row({**{i: v[i] for i in longs}, **{j: -1 for j in y.values()}},
               free_cash(book, day, s) - limits.reserve, "secondary", limits.reserve)
    cost = np.zeros(len(lp.bounds))
    cost[:n] = -sign * v  # $ traded / NAV, reduce only so |x| = -sign x
    return lp, permnos, cost

def solve_day(book, day, traded: pd.Series, room: pd.Series, limits, need: set) -> pd.Series:
    """Shares to trade on top of `traded` (empty if the LP finds nothing that helps)"""
    lp, permnos, cost = build_lp(book, day, traded, room, limits, need)
    A, b = lp.matrices()
    x = None
    # primary first, then secondary without giving any of it back, then least $
    for c in (lp.cost("primary"), lp.cost("secondary"), cost):
        res = linprog(c, A_ub=A, b_ub=b, bounds=lp.bounds, method="highs")
        if res.status != 0:
            break
        x = res.x
        A, b = np.vstack([A, c]), np.append(b, res.fun + max(1e-7, 1e-6 * abs(res.fun)))
    if x is None:
        return pd.Series(dtype=int)
    n = len(permnos)
    # round away from zero (clears the limit), but never past capacity
    hi = np.array([max(abs(lo), abs(up)) for lo, up in lp.bounds[:n]])
    shares = np.sign(x[:n]) * np.minimum(np.ceil(np.abs(x[:n]) - 1e-6), np.floor(hi))
    out = pd.Series(shares, index=permnos).astype(int)
    return out[out != 0]

def solve(responses: list[Response], book, days=None) -> list[Response]:
    """S3's responses with every solvable escalation handed to the LP, same order (days: only solve these)"""
    frozen = {r.exc.day for r in responses if r.action is Action.FREEZE}
    flagged = {r.exc.day for r in responses if isinstance(r.exc, ModelIntegrityFault)}
    stuck = {}
    for i, r in enumerate(responses):
        if isinstance(r.exc, (VarBreach, ShortfallBreach)) and r.exc.day in flagged:
            continue  # the LP would use the same broken return history
        if r.action is Action.ESCALATE and isinstance(r.exc, PRIMARY + SECONDARY) and r.exc.day not in frozen:
            stuck.setdefault(r.exc.day, []).append(i)
    out = {}
    for day, idx in stuck.items():
        if days is not None and day not in days:
            continue
        s3 = pd.Series(dtype=float)
        for r in responses:
            if r.exc.day == day and r.action is Action.REPAIR and r.trades is not None:
                s3 = s3.add(r.trades, fill_value=0)
        room = book.capacity.loc[day].sub(s3.abs(), fill_value=0)
        excs = [responses[i].exc for i in idx]
        # a drawdown stop lowers the gross limit for the day
        limits = replace(book.limits, gross=min([book.limits.gross] + [e.limit for e in excs if isinstance(e, GrossBreach)]))
        need = {name for kind, name in ((VarBreach, "var"), (ShortfallBreach, "shortfall"), (ReserveBreach, "reserve"))
                if any(isinstance(e, kind) for e in excs)}
        new = solve_day(book, day, s3, room, limits, need)
        before = measures(book, day, s3, limits, need)
        after = measures(book, day, s3.add(new, fill_value=0), limits, need) if len(new) else before
        # never make a limit worse that was fine before
        if any(excess(*a) > TOL and excess(*before[k]) <= TOL for k, a in after.items()):
            new, after = pd.Series(dtype=int), before
        out |= handed(responses, idx, book, new, before, after)
    result = []
    for i, r in enumerate(responses):
        result += out.get(i, [r])
    return result

def handed(responses, idx, book, new, before, after) -> dict[int, list[Response]]:
    """
    Response index -> what replaces it
    - the first breach the trades help owns them (REPAIR), plus an ESCALATE if still over
    - other breaches cleared --> COVERED, helped --> ESCALATE with the new number, untouched --> as before
    - already cleared by S3's trades that day (ex: a stock trim also brings gross under) --> COVERED
    """
    out, owner = {}, None
    trades = ", ".join(f"{'sell' if n < 0 else 'buy'} {abs(n)} {book.ticker(p)}" for p, n in new.items())
    for i in idx:
        r = responses[i]
        e = r.exc
        key = key_of(e, book)
        floor = e.value < e.limit
        was, now = excess(before[key][0], e.limit, floor), excess(after[key][0], e.limit, floor)
        left = f"{after[key][0]:.4g} vs limit {e.limit:.4g}"
        if was <= TOL:
            out[i] = [Response(e, Action.COVERED, f"cleared by the same day's S3 repairs: "
                                                  f"{before[key][0]:.4g} vs limit {e.limit:.4g}", cause=r.cause)]
        elif not len(new) or not now < was - TOL:
            out[i] = [Response(e, Action.ESCALATE, f"{r.reason}; solver: no trade within capacity helps",
                               cause=r.cause)]
        elif owner is None:
            owner = e
            fix = Response(e, Action.REPAIR, f"solver: {trades}", trades=new, cause=r.cause)
            rest = Response(e, Action.ESCALATE, f"solver: still over, {left}", cause=r.cause)
            out[i] = [fix] if now <= TOL else [fix, rest]
        elif now <= TOL:
            out[i] = [Response(e, Action.COVERED, f"cleared by the solver's trades for "
                                                  f"{owner.subject or type(owner).__name__}: {left}", cause=owner)]
        else:
            out[i] = [Response(e, Action.ESCALATE, f"solver: down to {left}, rest needs a person", cause=owner)]
    return out
