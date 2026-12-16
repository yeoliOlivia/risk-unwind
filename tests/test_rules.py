"""
Testing the rule detectors and handlers

Note: tests scenarios are ideated and edited in conjunction with Claude Opus 5.5.
"""
import pandas as pd
import pytest
from riskunwind.config import Limits
from riskunwind.exceptions import (Action, LiquidityBreach, RegimeChange, SecondaryBreach, SectorBreach, SingleNameBreach,
                                   VarBreach)
from riskunwind.market import MarketData
from riskunwind.portfolio import PORTFOLIO_COLS, Portfolio
from riskunwind.rules import Book, check

# Decision of what type of tests to create were done in conjunction/consultation with Claude.
def one_day_book(stocks, limits):
    # stocks: (permno, ticker, sic, price, shares), NAV = $10,000
    day = pd.Timestamp("2020-02-03")
    market = MarketData(pd.DataFrame([
        {"date": day, "permno": p, "ticker": t, "siccd": sic, "price": px, "ret": 0.0,
         "volume": 1000.0, "shares_out": 1000} for p, t, sic, px, _ in stocks]))
    positions = pd.DataFrame({
        "permno": [s[0] for s in stocks],
        "ticker": [s[1] for s in stocks],
        "shares": [s[4] for s in stocks],
        "entry_price": [s[3] for s in stocks],
        "entry_date": day,
    })[PORTFOLIO_COLS]
    return Book(Portfolio("tiny", positions, capital=10_000.0), market, limits)

def test_hand_worked_stock_trims():
    # long A $1,000 (10%), short B $800 (-8%), limit 5%
    book = one_day_book([(1, "A", 6022, 10.0, 100), (2, "B", 7372, 20.0, -40)], Limits(single_name=0.05))
    responses = check(book)
    assert [type(r.exc) for r in responses] == [SingleNameBreach, SingleNameBreach]
    # sell 5% of $10,000 / $10 = 50 A, cover 3% of $10,000 / $20 = 15 B
    assert responses[0].trades.to_dict() == {1: -50}
    assert responses[1].trades.to_dict() == {2: 15}
    assert responses[0].reason == "sell A to 5%"

def test_hand_worked_sector_trim():
    # banks: long A 10%, long C 25%, short D -5% -> net 30%, 5% over
    book = one_day_book([(1, "A", 6022, 10.0, 100), (3, "C", 6022, 25.0, 100), (4, "D", 6022, 10.0, -50)],
                        Limits(single_name=1.0, sector=0.25))
    [r] = check(book)
    assert isinstance(r.exc, SectorBreach) and r.exc.subject == "Banks"
    # longs only, split 10:25 -> $142.86 of A, $357.14 of C, rounded up to whole shares
    assert r.trades.to_dict() == {1: -15, 3: -15}

def test_baseline_is_clean(baseline, market):
    # primary limits only: the 2020 crash puts it in drawdown, a secondary breach (test_secondary.py)
    # (and the market regime moves, test_hmm.py)
    assert [r for r in check(Book(baseline, market)) if not isinstance(r.exc, (SecondaryBreach, RegimeChange))] == []

def test_detects_every_breach_day(cascade, market):
    book = Book(cascade, market)
    flagged = {r.exc.day for r in check(book) if isinstance(r.exc, SingleNameBreach)}
    m = book.metrics
    assert flagged == set(m.index[m["max_name"] > book.limits.single_name])

def test_repairs_clear_the_limit(cascade, market):
    book = Book(cascade, market)
    shares = cascade.positions.set_index("permno")["shares"]
    for r in check(book, joint=False):  # each handler on its own; joint repairs are in test_correlate.py
        if isinstance(r.exc, (SecondaryBreach, RegimeChange)):
            continue
        prices = market.prices.loc[r.exc.day]
        nav = book.state.nav[r.exc.day]
        new = (shares + r.trades.reindex(shares.index, fill_value=0)) * prices[shares.index] / nav
        if isinstance(r.exc, SingleNameBreach):
            assert abs(new[r.trades.index[0]]) <= r.exc.limit
        else:
            assert abs(new[book.sector == r.exc.subject].sum()) <= r.exc.limit
            assert r.exc.limit > abs(new[book.sector == r.exc.subject].sum()) - 0.001  # not over-trimmed

def test_var_and_liquidity_escalate(highvol, market):
    responses = check(Book(highvol, market, Limits(var=0.001, days_to_liquidate=0.0)))
    hard = [r for r in responses if isinstance(r.exc, (VarBreach, LiquidityBreach))]
    assert {type(r.exc) for r in hard} == {VarBreach, LiquidityBreach}
    assert all(r.action is Action.ESCALATE for r in hard)

# data check and freeze (scenario 1)
def jump_book(jump, jump_volume=1000.0):
    # 30 days: A wiggles +/-1% a day, then moves by `jump` on the last day; B flat
    days = pd.bdate_range("2020-01-01", periods=30)
    a = [10.0]
    for i in range(1, 29):
        a.append(a[-1] * (1.01 if i % 2 else 0.99))
    a.append(a[-1] * (1 + jump))
    rows = []
    for permno, ticker, sic, prices in [(1, "A", 6022, a), (2, "B", 7372, [20.0] * 30)]:
        rets = pd.Series(prices).pct_change().tolist()
        for i, (day, px, ret) in enumerate(zip(days, prices, rets)):
            vol = jump_volume if (permno == 1 and i == 29) else 1000.0
            rows.append({"date": day, "permno": permno, "ticker": ticker, "siccd": sic, "price": px,
                         "ret": ret, "volume": vol, "shares_out": 1000})
    positions = pd.DataFrame({"permno": [1, 2], "ticker": ["A", "B"], "shares": [30, -10],
                              "entry_price": [10.0, 20.0], "entry_date": days[0]})[PORTFOLIO_COLS]
    return Book(Portfolio("tiny", positions, capital=10_000.0), MarketData(pd.DataFrame(rows)),
                Limits(single_name=0.05))

def test_bad_print_freezes_the_day():
    # A x3 on normal volume: about 200 SDs, a bad print. A goes over 5% too, but nothing trades
    responses = check(jump_book(2.0))
    assert {type(r.exc).__name__ for r in responses} == {"DataFault", "SingleNameBreach"}
    assert all(r.action is Action.FREEZE for r in responses)
    assert all(r.exc.day == pd.Timestamp("2020-02-11") for r in responses)

def test_jump_on_heavy_volume_is_real():
    # same jump on 10x volume: real news, so the breach is repaired as usual
    [r] = check(jump_book(2.0, jump_volume=10_000.0))
    assert isinstance(r.exc, SingleNameBreach) and r.action is Action.REPAIR

def test_normal_move_is_not_a_bad_print():
    assert check(jump_book(0.03)) == []

def test_freeze_only_holds_its_own_day(cascade, market):
    # cascade book breaches every day; a bad print on one day holds that day only
    from riskunwind.faults import PriceSpike, inject
    from riskunwind.synthetic import make_panel
    day = market.dates[market.dates.get_loc(pd.Timestamp("2020-02-03")) + 10]
    victim = int(cascade.positions["permno"].iloc[-1])
    book = Book(cascade, MarketData(inject(make_panel(), [PriceSpike(victim, day, 3.0)])))
    responses = check(book)
    assert {r.action for r in responses if r.exc.day == day} <= {Action.FREEZE, Action.ESCALATE}
    assert not any(isinstance(r.exc, SingleNameBreach) and r.action is not Action.FREEZE
                   for r in responses if r.exc.day == day)
    assert any(r.action is Action.REPAIR for r in responses if r.exc.day != day)

# gone stocks (bought out or failed)

def gone_book(shares_a=80, days_gone=8):
    # A (8% long) trades for 3 days, then never again; B keeps trading
    from riskunwind.config import Params
    days = pd.bdate_range("2020-02-03", periods=3 + days_gone)
    rows = []
    for permno, ticker, sic in [(1, "A", 6022), (2, "B", 7372)]:
        for i, day in enumerate(days):
            dead = permno == 1 and i >= 3
            rows.append({"date": day, "permno": permno, "ticker": ticker, "siccd": sic,
                         "price": float("nan") if dead else 10.0, "ret": float("nan") if dead else 0.0,
                         "volume": float("nan") if dead else 1e6, "shares_out": 1000})
    positions = pd.DataFrame({"permno": [1, 2], "ticker": ["A", "B"], "shares": [shares_a, 10],
                              "entry_price": 10.0, "entry_date": days[0]})[PORTFOLIO_COLS]
    with pytest.warns(UserWarning):
        return Book(Portfolio("tiny", positions, capital=10_000.0), MarketData(pd.DataFrame(rows)),
                    Limits(), Params(adv_window=1)), days

def test_gone_stock_settles_once_and_stops_breaching():
    from riskunwind.exceptions import Delisted
    from riskunwind.market import GONE_DAYS
    book, days = gone_book()
    responses = check(book)
    first_gone = days[3 + GONE_DAYS - 1]
    [settle] = [r for r in responses if isinstance(r.exc, Delisted)]
    assert (settle.exc.day, settle.exc.subject, settle.action) == (first_gone, "A", Action.SETTLE)
    assert "booked as $800 cash" in settle.reason and "2020-02-05" in settle.reason
    # while it might still come back: over the limit and untradeable --> escalated
    waiting = [r for r in responses if days[3] <= r.exc.day < first_gone]
    assert {type(r.exc) for r in waiting} == {SingleNameBreach, LiquidityBreach}
    assert {r.action for r in waiting} == {Action.ESCALATE}
    # once gone: no stock, no breach, no trade
    after = [r for r in responses if r.exc.day >= first_gone and not isinstance(r.exc, Delisted)]
    assert after == []
    assert book.held(first_gone).to_dict() == {1: 0, 2: 10}
    assert book.state.nav[days[-1]] == book.state.nav[days[0]]
