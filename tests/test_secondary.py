"""
Testing the secondary limits: gross, net, shortfall, stress, drawdown, cash buffer

Note: tests scenarios are ideated and edited in conjunction with Claude Opus 5.5.
"""
from dataclasses import replace
import pandas as pd
import pytest
from riskunwind.config import Limits, Params
from riskunwind.correlate import weights_after
from riskunwind.exceptions import (Action, DrawdownBreach, GrossBreach, NetBreach, ReserveBreach, SecondaryBreach,
                                   ShortfallBreach, SingleNameBreach, StressBreach)
from riskunwind.market import MarketData
from riskunwind.metrics import stress_shocks
from riskunwind.portfolio import PORTFOLIO_COLS, Portfolio
from riskunwind.rules import Book, check
from test_correlate import DAY, one_day_book, total_trades, var_book

def responses_for(responses, kind):
    return [r for r in responses if isinstance(r.exc, kind)]

def test_secondary_types_are_limit_breaches():
    for kind in (GrossBreach, NetBreach, ShortfallBreach, StressBreach, DrawdownBreach, ReserveBreach):
        assert issubclass(kind, SecondaryBreach)

# detect, S3 escalates

def test_gross_and_net_detected_and_escalated():
    # longs 4% x 20 = 80%, gross limit 60%, net max 50%
    stocks = [(i, f"L{i}", 6022 + i, 40) for i in range(1, 21)]
    book = one_day_book(stocks)
    book = Book(book.portfolio, book.market, replace(book.limits, gross=0.6, net_max=0.5), book.params)
    responses = check(book)
    [g], [n] = responses_for(responses, GrossBreach), responses_for(responses, NetBreach)
    assert (g.exc.value, g.exc.limit) == (pytest.approx(0.8), 0.6) and g.action is Action.ESCALATE
    assert (n.exc.limit, n.action) == (0.5, Action.ESCALATE)

def test_net_floor():
    # short 4% x 5 = -20%, net min -10%
    book = one_day_book([(i, f"S{i}", 6022 + i, -40) for i in range(1, 6)])
    [n] = responses_for(check(book), NetBreach)
    assert (n.exc.value, n.exc.limit) == (pytest.approx(-0.2), -0.1)

def test_stress_scenarios():
    held = pd.Index([1, 2])
    book, _ = var_book(1.0)
    day = book.state.nav.index[-1]
    shocks = stress_shocks(day, held, book.market, book.sector, book.params)
    assert shocks.loc["market -10%"].tolist() == [-0.1, -0.1]
    assert {"Banks worst day", "Banks best day"} <= set(shocks.index)
    assert any(k.startswith("replay ") for k in shocks.index)
    # A swings -3%: Banks (A) worst day is -3%, B is not in it
    assert shocks.loc["Banks worst day"].tolist() == pytest.approx([-0.03, 0.0], abs=1e-3)

def test_drawdown_stop_tightens_then_solver_trades():
    # A falls 1% a day for 10 days --> about 10% down: stop, gross cut by a third, a person told
    days = pd.bdate_range("2020-01-01", periods=10)
    prices = [100 * 0.99 ** i for i in range(10)]
    market = MarketData(pd.DataFrame([{"date": d, "permno": 1, "ticker": "A", "siccd": 6022, "price": p,
                                       "ret": -0.01 if i else 0.0, "volume": 1e6, "shares_out": 1000}
                                      for i, (d, p) in enumerate(zip(days, prices))]))
    positions = pd.DataFrame({"permno": [1], "ticker": ["A"], "shares": [100], "entry_price": [100.0],
                              "entry_date": days[0]})[PORTFOLIO_COLS]
    pf = Portfolio("dd", positions, capital=10_000.0)  # 100% long, gross 100%
    limits = Limits(single_name=1.0, sector=1.0, net_max=1.0, stress=1.0, drawdown=0.05, drawdown_escalate=0.08)
    book = Book(pf, market, limits, Params(adv_window=1))
    last = days[-1]
    on_day = [r for r in check(book) if r.exc.day == last]
    assert [r.action for r in on_day if isinstance(r.exc, DrawdownBreach)] == [Action.TIGHTEN, Action.ESCALATE]
    [tighten] = [r for r in on_day if r.action is Action.TIGHTEN]
    gross = book.metrics.at[last, "gross"]
    assert tighten.limits.gross == pytest.approx(gross * 2 / 3)
    [g] = [r for r in on_day if isinstance(r.exc, GrossBreach)]
    assert g.action is Action.ESCALATE and g.cause is tighten.exc
    # with the solver: A is sold down to the lowered gross
    solved = [r for r in check(book, solver=True) if r.exc.day == last and isinstance(r.exc, GrossBreach)]
    assert [r.action for r in solved] == [Action.REPAIR]
    w = weights_after(book, last, solved[0].trades.astype(float))
    assert w.abs().sum() <= gross * 2 / 3 + 1e-9

def test_reserve_counts_free_cash():
    # 90% long in A that trades 1 share a day: free cash 10%, sellable ~0 --> under 30%
    book = one_day_book([(1, "A", 6022, 900)], single_name=1.0, volume={"A": 5})
    [r] = responses_for(check(book), ReserveBreach)
    assert r.exc.value == pytest.approx(0.1 + 0.001) and r.action is Action.ESCALATE

# solver: primary first, then secondary

def test_solver_brings_gross_under():
    stocks = [(i, f"L{i}", 6022 + i, 40) for i in range(1, 21)]
    book = one_day_book(stocks)
    book = Book(book.portfolio, book.market, replace(book.limits, gross=0.6, net_max=1.0), book.params)
    responses = check(book, solver=True)
    [g] = responses_for(responses, GrossBreach)
    assert g.action is Action.REPAIR and g.reason.startswith("solver:")
    w = weights_after(book, DAY, pd.Series(total_trades(responses), dtype=float))
    assert w.abs().sum() <= 0.6 + 1e-9

def test_solver_shortfall_breach():
    book, _ = var_book(1.0)
    es = book.metrics["expected_shortfall"].iloc[-1]
    book = Book(book.portfolio, book.market, replace(book.limits, shortfall=es * 0.5), book.params)
    responses = check(book, solver=True)
    [r] = responses_for(responses, ShortfallBreach)
    assert r.action is Action.REPAIR

def test_secondary_never_undoes_primary():
    # A 8% (limit 5%), gross 48% with limit 44%: A's trim gets gross to 45%, the solver does the last 1%
    stocks = [(1, "A", 6022, 80)] + [(i, f"L{i}", 6000 + i, 40) for i in range(2, 12)]
    book = one_day_book(stocks)
    book = Book(book.portfolio, book.market, replace(book.limits, gross=0.44), book.params)
    responses = check(book, solver=True)
    assert {r.action for r in responses_for(responses, SingleNameBreach)} == {Action.REPAIR}
    assert Action.ESCALATE not in {r.action for r in responses_for(responses, GrossBreach)}
    w = weights_after(book, DAY, pd.Series(total_trades(responses), dtype=float))
    assert w.abs().max() <= 0.05 + 1e-9 and w.abs().sum() <= 0.44 + 1e-9

def test_gross_covered_by_the_stock_trim():
    # same book, gross limit 45%: A's trim alone gets there, no solver trade
    stocks = [(1, "A", 6022, 80)] + [(i, f"L{i}", 6000 + i, 40) for i in range(2, 12)]
    book = one_day_book(stocks)
    book = Book(book.portfolio, book.market, replace(book.limits, gross=0.45), book.params)
    [g] = responses_for(check(book, solver=True), GrossBreach)
    assert g.action is Action.COVERED and "S3 repairs" in g.reason
