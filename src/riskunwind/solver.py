"""
S4: one LP per day for what S3 could not fix (VaR, liquidity, repairs over capacity)
- runs after S3 (correlate) and the freeze, only on days with an escalated limit breach
- starts from the book after S3's trades, the solver only adds trades on top
- stage 1: get every limit as close as possible (sum of excess / limit)
- stage 2: same excess, least $ traded
- cleared --> repair (one trade list per day, the other breaches it clears are COVERED)
- still over --> escalate with what is left

Assumptions:
- Linear program (scipy linprog, HiGHS), shares are continuous then rounded up, capped at capacity
- Reduce only: no new positions, no flips, a long can only be sold and a short only covered
- Capacity: what is left of participation x ADV after S3's trades that day
- VaR is not linear, so the LP limits CVaR (avg loss past the VaR cutoff, Rockafellar-Uryasev) instead;
  CVaR >= VaR, so meeting it meets the VaR limit, maybe with a bit more trading than needed
- The VaR block is only added on days with a VaR breach
- Liquidity: shares <= days_to_liquidate x participation x ADV; no ADV or no price --> left out (can't trade it)
- After rounding everything is re-measured; a limit that was fine before and is over after --> no trade that day
- Frozen days (DataFault) are never solved
"""
from __future__ import annotations
import numpy as np
import pandas as pd
from scipy.optimize import linprog
from riskunwind.correlate import remeasure, weights_after
from riskunwind.exceptions import (Action, LiquidityBreach, Response, SectorBreach, SingleNameBreach,
                                   VarBreach)
from riskunwind.metrics import risk_on

SOLVABLE = (SingleNameBreach, SectorBreach, VarBreach, LiquidityBreach)
TOL = 1e-9

def dtl_after(book, day, permno, traded: pd.Series) -> float:
    """Days to liquidate one stock after `traded`"""
    shares = book.shares.add(traded, fill_value=0)[permno]
    adv = book.adv.at[day, permno]
    if book.market.stale.at[day, permno] or not adv > 0:
        return np.inf
    return abs(shares) / (book.params.participation * adv)

def measure(exc, book, traded: pd.Series) -> float:
    if isinstance(exc, LiquidityBreach):
        return dtl_after(book, exc.day, book.permno[exc.subject], traded)
    return remeasure(exc, book, traded)

def all_limits(book, day, traded: pd.Series, var: bool) -> dict:
    """Every limit's number on `day` after `traded`: (kind, subject) -> (value, limit)"""
    w = weights_after(book, day, traded)
    lim = book.limits
    out = {("name", p): (abs(x), lim.single_name) for p, x in w.items()}
    out |= {("sector", g): (abs(x), lim.sector) for g, x in w.groupby(book.sector).sum().items()}
    out |= {("dtl", p): (dtl_after(book, day, p, traded), lim.days_to_liquidate) for p in w.index}
    if var:
        out[("var", "")] = (risk_on(day, w, book.market, book.params)[0], lim.var)
    return out

def build_lp(book, day, traded: pd.Series, room: pd.Series, var: bool):
    """
    Variables: [x (shares per stock), slack per limit, zeta, u per past day]
    -> (c_stage1, c_stage2, A, b, bounds, n)
    """
    lim, prm = book.limits, book.params
    s = book.shares.add(traded, fill_value=0)
    permnos = s.index
    n = len(s)
    v = (book.market.prices.loc[day, permnos] / book.state.nav[day]).fillna(0).values  # weight per share
    sign = np.sign(s.values)
    w = s.values * v
    rows, rhs, slack_cost = [], [], []

    def add(coef_x, b, scale):
        # coef_x . x - slack <= b, slack priced at 1 / scale
        rows.append((coef_x, len(slack_cost)))
        rhs.append(b)
        slack_cost.append(1 / scale)

    for i in range(n):
        if sign[i] != 0:
            add({i: sign[i] * v[i]}, lim.single_name - abs(w[i]), lim.single_name)
    for g, idx in pd.Series(range(n), index=permnos).groupby(book.sector.reindex(permnos).values):
        idx = list(idx)
        net = w[idx].sum()
        add({i: v[i] for i in idx}, lim.sector - net, lim.sector)
        add({i: -v[i] for i in idx}, lim.sector + net, lim.sector)
    adv = book.adv.loc[day, permnos].values
    stale = book.market.stale.loc[day, permnos].values
    for i in range(n):
        if sign[i] != 0 and adv[i] > 0 and not stale[i]:
            k = 1 / (prm.participation * adv[i])
            add({i: sign[i] * k}, lim.days_to_liquidate - abs(s.values[i]) * k, lim.days_to_liquidate)

    returns = book.market.returns[permnos].fillna(0.0).loc[:day].tail(prm.var_window).values if var else np.zeros((0, n))
    t = len(returns)
    m = len(slack_cost)
    width = n + m + (1 + t if var else 0)
    A = np.zeros((len(rows) + (t + 1 if var else 0), width))
    b = np.zeros(len(A))
    for r, (coef, j) in enumerate(rows):
        for i, a in coef.items():
            A[r, i] = a
        A[r, n + j] = -1
        b[r] = rhs[r]
    if var:
        z = n + m
        alpha = 1 - prm.var_confidence
        r0 = len(rows)
        # u_k >= loss_k - zeta, loss_k = -R_k . (w + x v)
        A[r0:r0 + t, :n] = -returns * v
        A[r0:r0 + t, z] = -1
        A[r0:r0 + t, z + 1:] = -np.eye(t)
        b[r0:r0 + t] = returns @ w
        # zeta + sum(u) / (alpha T) - slack <= var limit
        A[-1, z], A[-1, z + 1:] = 1, 1 / (alpha * t)
        A = np.hstack([A, np.zeros((len(A), 1))])
        A[-1, -1] = -1
        b[-1] = lim.var
        slack_cost.append(1 / lim.var)
    # reduce only, within capacity
    cap = np.minimum(np.abs(s.values), room.reindex(permnos).fillna(0).clip(lower=0).values)
    bounds = [(-cap[i], 0) if sign[i] > 0 else (0, cap[i]) for i in range(n)]
    bounds += [(0, None)] * m + ([(None, None)] + [(0, None)] * t if var else [])
    if var:
        bounds.append((0, None))
    c1 = np.zeros(A.shape[1])
    slack_cols = list(range(n, n + m)) + ([A.shape[1] - 1] if var else [])
    c1[slack_cols] = slack_cost
    c2 = np.zeros(A.shape[1])
    c2[:n] = -sign * v  # $ traded / NAV, reduce only so |x| = -sign x
    return c1, c2, A, b, bounds, permnos

def solve_day(book, day, traded: pd.Series, room: pd.Series, var: bool) -> pd.Series:
    """Shares to trade on top of `traded` (empty if the LP finds nothing that helps)"""
    c1, c2, A, b, bounds, permnos = build_lp(book, day, traded, room, var)
    first = linprog(c1, A_ub=A, b_ub=b, bounds=bounds, method="highs")
    if first.status != 0:
        return pd.Series(dtype=int)
    # stage 2: keep stage 1's excess, trade as little as possible
    A2, b2 = np.vstack([A, c1]), np.append(b, first.fun + max(1e-7, 1e-6 * abs(first.fun)))
    second = linprog(c2, A_ub=A2, b_ub=b2, bounds=bounds, method="highs")
    x = (second if second.status == 0 else first).x[:len(permnos)]
    # round away from zero (clears the limit), but never past capacity
    hi = np.array([max(abs(lo), abs(up)) for lo, up in bounds[:len(permnos)]])
    shares = np.sign(x) * np.minimum(np.ceil(np.abs(x) - 1e-6), np.floor(hi))
    out = pd.Series(shares, index=permnos).astype(int)
    return out[out != 0]

def solve(responses: list[Response], book) -> list[Response]:
    """S3's responses with every solvable escalation handed to the LP, same order"""
    frozen = {r.exc.day for r in responses if r.action is Action.FREEZE}
    stuck = {}
    for i, r in enumerate(responses):
        if r.action is Action.ESCALATE and isinstance(r.exc, SOLVABLE) and r.exc.day not in frozen:
            stuck.setdefault(r.exc.day, []).append(i)
    out = {}
    for day, idx in stuck.items():
        s3 = pd.Series(dtype=float)
        for r in responses:
            if r.exc.day == day and r.action is Action.REPAIR and r.trades is not None:
                s3 = s3.add(r.trades, fill_value=0)
        room = book.capacity.loc[day].sub(s3.abs(), fill_value=0)
        var = any(isinstance(responses[i].exc, VarBreach) for i in idx)
        new = solve_day(book, day, s3, room, var)
        both = s3.add(new, fill_value=0)
        if len(new):
            # never make a limit worse that was fine before
            before, after = all_limits(book, day, s3, var), all_limits(book, day, both, var)
            if any(a > lim + TOL and before[k][0] <= lim + TOL for k, (a, lim) in after.items()):
                new, both = pd.Series(dtype=int), s3
        out |= handed(responses, idx, book, s3, new, both)
    result = []
    for i, r in enumerate(responses):
        result += out.get(i, [r])
    return result

def handed(responses, idx, book, s3, new, both) -> dict[int, list[Response]]:
    """
    Response index -> what replaces it
    - the first breach the trades help owns them (REPAIR), plus an ESCALATE if still over
    - other breaches cleared --> COVERED, helped --> ESCALATE with the new number, untouched --> as before
    """
    out, owner = {}, None
    trades = ", ".join(f"{'sell' if n < 0 else 'buy'} {abs(n)} {book.ticker(p)}" for p, n in new.items())
    for i in idx:
        r = responses[i]
        e = r.exc
        was, now = measure(e, book, s3), measure(e, book, both)
        left = f"{now:.4g} vs limit {e.limit:.4g}"
        if not len(new) or not now < was - TOL:
            out[i] = [Response(e, Action.ESCALATE, f"{r.reason}; solver: no trade within capacity helps",
                               cause=r.cause)]
        elif owner is None:
            owner = e
            fix = Response(e, Action.REPAIR, f"solver: {trades}", trades=new, cause=r.cause)
            rest = Response(e, Action.ESCALATE, f"solver: still over, {left}", cause=r.cause)
            out[i] = [fix] if now <= e.limit + TOL else [fix, rest]
        elif now <= e.limit + TOL:
            out[i] = [Response(e, Action.COVERED, f"cleared by the solver's trades for {owner.subject or 'VaR'}: "
                                                  f"{left}", cause=owner)]
        else:
            out[i] = [Response(e, Action.ESCALATE, f"solver: down to {left}, rest needs a person", cause=owner)]
    return out
