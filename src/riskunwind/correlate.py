"""
S3: work out which breaches are real, which share a cause, and which can't be traded
- runs between detect and handle, replaces "one handler call per breach"
- one idea used 3 times: apply what we already know, re-measure, drop what disappears

1. net: a long and a short single-name breach in the same sector combine
   - |pair| <= limit --> both netted (Action.NET), no trade
   - |pair| > limit --> only the bigger leg is repaired
2. contain: repair from the inside out (stock --> sector --> whole-book VaR)
   - after each level's trades, re-measure the next level on the book as it would be
   - breach gone --> Action.COVERED, the inner repair was the cause (ex: cascade = 1 trim, not 5)
   - breach smaller --> repaired for what is left only
3. cap: no trade bigger than one day of market capacity (participation x ADV)
   - part fits --> trade that part, escalate the rest
   - nothing fits --> escalate, no trade
   - the next level is re-measured on the capped trades, so a blocked stock trim does not hide a sector breach

Assumptions:
- Same sector = a hedge for netting, no correlation check; only breaches net with breaches
- Selling turns stock into cash at that day's close, so NAV does not change
- Inside-out is the cheapest order here: a stock trim also lowers its sector and VaR, never the reverse
- Capacity (metrics.daily_capacity) is shared across repairs of the same stock on the same day
- Every detected exception keeps a response (cause = the exception behind it), detection counts never change
"""
from __future__ import annotations
from dataclasses import replace
from typing import Callable
import numpy as np
import pandas as pd
from riskunwind.exceptions import (Action, LiquidityBreach, Response, RiskException, SectorBreach,
                                   SingleNameBreach, VarBreach)
from riskunwind.metrics import risk_on

LEVELS = (SingleNameBreach, SectorBreach, VarBreach)  # inside out

# 1. net

def find_offsets(excs: list[RiskException], book) -> list[tuple]:
    """(long breach, short breach, pair weight) for opposite single-name breaches, same day and sector"""
    by_group = {}
    for e in excs:
        if isinstance(e, SingleNameBreach):
            permno = book.permno[e.subject]
            w = book.state.weights.at[e.day, permno]
            by_group.setdefault((e.day, book.sector[permno]), []).append((w, e))
    pairs = []
    for legs in by_group.values():
        longs = sorted((l for l in legs if l[0] > 0), key=lambda l: -l[0])
        shorts = sorted((l for l in legs if l[0] < 0), key=lambda l: l[0])
        # biggest long with biggest short
        pairs += [(lo, sh, wl + ws) for (wl, lo), (ws, sh) in zip(longs, shorts)]
    return pairs

def net(excs: list[RiskException], book) -> dict[int, Response]:
    """id(exception) -> NET response, for every breach an offsetting pair makes unnecessary"""
    done = {}
    for long, short, pair in find_offsets(excs, book):
        pair = round(pair, 6) + 0.0  # no "-0.0%"
        cleared = abs(pair) <= long.limit
        for e, other in [(long, short), (short, long)]:
            is_bigger_leg = (pair > 0) == (e is long)
            if cleared or not is_bigger_leg:
                done[id(e)] = Response(e, Action.NET, f"offset by {other.subject}: pair net {pair:+.1%} "
                                                      f"vs limit {e.limit:.0%}", cause=other)
    return done

# 2. contain

def weights_after(book, day, traded: pd.Series) -> pd.Series:
    """Weights on `day` if `traded` (permno -> shares) were done at the close"""
    shares = book.held(day).add(traded, fill_value=0)
    return shares * book.market.prices.loc[day, shares.index] / book.state.nav[day]

def remeasure(exc: RiskException, book, traded: pd.Series) -> float:
    """The breached number again, on the book after `traded`"""
    w = weights_after(book, exc.day, traded)
    if isinstance(exc, SingleNameBreach):
        return abs(w[book.permno[exc.subject]])
    if isinstance(exc, SectorBreach):
        return abs(w[book.sector == exc.subject].sum())
    return risk_on(exc.day, w, book.market, book.params)[0]

# 3. cap

def cap(response: Response, book, room: pd.Series, liquidity: dict) -> list[Response]:
    """
    Fit a repair into what is left of the day's capacity (`room`, updated in place)
    --> [repair as is] or [smaller repair, escalation for the rest] or [escalation]
    """
    wanted = response.trades
    fits = (np.sign(wanted) * np.minimum(wanted.abs(), room[wanted.index])).astype(int)
    room[wanted.index] -= fits.abs()
    if fits.equals(wanted.astype(int)):
        return [response]
    short = wanted[fits != wanted]
    names = ", ".join(f"{book.ticker(p)} ({abs(fits[p])} of {abs(n)} shares)" for p, n in short.items())
    blocker = next((liquidity[key] for p in short.index if (key := (response.exc.day, book.ticker(p))) in liquidity),
                   None)
    rest = Response(response.exc, Action.ESCALATE, f"over one day of market capacity: {names}", cause=blocker)
    if not fits.any():
        return [rest]
    part = replace(response, trades=fits[fits != 0], reason=f"{response.reason}, capped at one day of volume")
    return [part, rest]

# all three

def correlate(excs: list[RiskException], book, handle: Callable[[RiskException], Response]) -> list[Response]:
    """Responses for every detected exception, in the order detected"""
    netted = net(excs, book)
    liquidity = {(e.day, e.subject): e for e in excs if isinstance(e, LiquidityBreach)}
    out = {}        # id(exception) -> its responses
    traded = {}     # day -> shares traded so far by inner levels
    room = {}       # day -> capacity left
    causes = {}     # day -> breaches repaired so far
    for level in LEVELS:
        new_trades = {}
        for e in excs:
            if type(e) is not level:
                continue
            key = id(e)
            if key in netted:
                out[key] = [netted[key]]
                continue
            before = causes.get(e.day, [])
            if before:
                left = remeasure(e, book, traded[e.day])
                names = ", ".join(c.subject or type(c).__name__ for c in before)
                if left <= e.limit:
                    out[key] = [Response(e, Action.COVERED, f"cleared by the repair of {names}: "
                                                              f"{left:.4g} vs limit {e.limit:.4g}", cause=before[0])]
                    continue
                e = replace(e, value=left)  # repair only what the inner trades leave
            response = handle(e)
            if response.action is Action.REPAIR and response.trades is not None:
                if e.day not in room:
                    room[e.day] = book.capacity.loc[e.day].copy()
                responses = cap(response, book, room[e.day], liquidity)
            else:
                responses = [response]
            out[key] = responses
            for r in responses:
                if r.action is Action.REPAIR:
                    new_trades.setdefault(e.day, []).append(r)
        # this level's trades count for the next level out, not for its own
        for day, repairs in new_trades.items():
            total = traded.get(day, pd.Series(dtype=float))
            for r in repairs:
                total = total.add(r.trades, fill_value=0)
            traded[day] = total
            causes.setdefault(day, []).extend(r.exc for r in repairs)
    ordered = []
    for e in excs:
        ordered += out[id(e)] if id(e) in out else [handle(e)]
    return ordered
