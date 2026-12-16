"""
S3 solver layer

1. net: a long and a short single-name breach in the same sector combine
2. contain: repair stock then sector then whole-book VaR
3. cap: fit all trades under participation x ADV

Assumptions:
- Selling turns stock into cash at that day's close -  NAV does not change
- Inside-out is cheapest order here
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
# |pair| compared to limit to determine if bigger leg can clear
# long breach, short breach, or pair weight
def find_offsets(excs: list[RiskException], book) -> list[tuple]:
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
    """Responses for every detected exception, in order detected"""
    netted = net(excs, book)
    liquidity = {(e.day, e.subject): e for e in excs if isinstance(e, LiquidityBreach)}
    out = {}        
    traded = {}     # day = shares traded so far by inner levels
    room = {}       
    causes = {}     # day = breaches repaired so far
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
                e = replace(e, value=left)  # repair leftovers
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
        # cannot be done in inner loop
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
