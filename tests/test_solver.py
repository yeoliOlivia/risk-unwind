"""
Testing S4: the LP on what S3 escalates

Note: tests scenarios are ideated and edited in conjunction with Claude Opus 5.5.
"""
import pandas as pd
import pytest
from riskunwind.config import Limits
from riskunwind.exceptions import Action, DataFault, LiquidityBreach, Response, SectorBreach, VarBreach
from riskunwind.metrics import risk_on
from riskunwind.correlate import weights_after
from riskunwind.rules import Book, check
from riskunwind.solver import solve
from test_correlate import DAY, actions, one_day_book, total_trades, var_book

def test_sector_left_over_by_the_cap_solved_with_other_names():
    # A 13%, C 9%, D 9%, A can only sell 30: S3 escalates part of Banks, the solver sells C / D for it
    book = one_day_book([(1, "A", 6022, 130), (3, "C", 6022, 90), (4, "D", 6022, 90)], 0.10, 0.25, {"A": 150})
    s3, s4 = check(book), check(book, solver=True)
    assert Action.ESCALATE in actions(s3)["Banks"]
    sector = [r for r in s4 if isinstance(r.exc, SectorBreach)]
    assert Action.ESCALATE not in [r.action for r in sector]
    assert any(r.reason.startswith("solver:") for r in sector)
    w = weights_after(book, DAY, pd.Series(total_trades(s4), dtype=float))
    assert abs(w[[1, 3, 4]].sum()) <= 0.25 + 1e-9
    assert total_trades(s4)[1] == -30   # A still only its capacity

def test_var_breach_solved():
    # S3 trims A to 10% and VaR is still 2x the limit --> the solver sells more A
    book, _ = var_book(0.50)
    s3, s4 = check(book), check(book, solver=True)
    assert [r.action for r in s3 if isinstance(r.exc, VarBreach)] == [Action.ESCALATE]
    [fix] = [r for r in s4 if isinstance(r.exc, VarBreach)]
    assert fix.action is Action.REPAIR and set(fix.trades.index) == {1} and fix.trades[1] < 0
    day = book.state.nav.index[-1]
    w = weights_after(book, day, pd.Series(total_trades(s4), dtype=float))
    assert risk_on(day, w, book.market, book.params)[0] <= book.limits.var + 1e-9

def test_liquidity_breach_solved():
    # A 4% = 40 shares, ADV 36 -> 5.6 days to liquidate, needs <= 36 shares: sell 4, capacity 7
    book = one_day_book([(1, "A", 6022, 40)], volume={"A": 36})
    [r] = check(book, solver=True)
    assert isinstance(r.exc, LiquidityBreach)
    assert (r.action, r.trades.to_dict()) == (Action.REPAIR, {1: -4})

def test_liquidity_partly_solved_escalates_the_rest():
    # ADV 30 -> needs <= 30 shares (sell 10), capacity only 6: sell 6, escalate the rest
    book = one_day_book([(1, "A", 6022, 40)], volume={"A": 30})
    fix, rest = check(book, solver=True)
    assert fix.action is Action.REPAIR and fix.trades.to_dict() == {1: -6}
    assert rest.action is Action.ESCALATE and rest.exc is fix.exc and "still over" in rest.reason

def test_nothing_tradeable_stays_escalated():
    book = one_day_book([(1, "A", 6022, 80)], volume={"A": 0})
    s3, s4 = check(book), check(book, solver=True)
    assert [r.action for r in s4] == [r.action for r in s3] == [Action.ESCALATE, Action.ESCALATE]
    assert all("no trade within capacity helps" in r.reason for r in s4)
    assert total_trades(s4) == {}

def test_frozen_day_not_solved():
    book = one_day_book([(1, "A", 6022, 40)], volume={"A": 36})
    liq = LiquidityBreach(DAY, 5.6, 5.0, "A")
    frozen = [Response(DataFault(DAY, subject="A"), Action.FREEZE), Response(liq, Action.ESCALATE, "x")]
    assert solve(frozen, book) == frozen

def test_highvol_var_breaches_solved_reduce_only(highvol, market):
    # synthetic highvol VaR sits at 1.1-1.4%: a 1% limit breaches most days, S3 can only escalate them
    book = Book(highvol, market, Limits(var=0.01))
    shares = highvol.positions.set_index("permno")["shares"]
    s4 = check(book, solver=True)
    var = [r for r in s4 if isinstance(r.exc, VarBreach)]
    assert var and {r.action for r in var} == {Action.REPAIR}
    for day in {r.exc.day for r in var}:
        todays = total_trades([r for r in s4 if r.exc.day == day])
        for p, n in todays.items():
            assert abs(n) <= abs(shares[p]) and n * shares[p] <= 0   # no flips, no adds
            assert abs(n) <= book.capacity.at[day, p]
        w = weights_after(book, day, pd.Series(todays, dtype=float))
        assert risk_on(day, w, market, book.params)[0] <= 0.01 + 1e-9
        assert w.abs().max() <= book.limits.single_name + 1e-9

def test_solver_off_is_s3(cascade, market):
    book = Book(cascade, market)
    assert [(r.action, r.reason) for r in check(book)] == [(r.action, r.reason) for r in check(book, solver=False)]
