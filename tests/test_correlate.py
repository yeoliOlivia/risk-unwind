"""
Testing S3: net, contain, cap
"""
import pandas as pd
import pytest
from riskunwind.config import Limits, Params
from riskunwind.correlate import find_offsets
from riskunwind.exceptions import Action, LiquidityBreach, SectorBreach, VarBreach
from riskunwind.market import MarketData
from riskunwind.portfolio import PORTFOLIO_COLS, Portfolio
from riskunwind.rules import Book, check

# Decision of what type of tests to create were done in conjunction/consultation with Claude.
DAY = pd.Timestamp("2020-02-03")

def one_day_book(stocks, single_name=0.05, sector=1.0, volume=None):
    # stocks: (permno, ticker, sic, shares) at $10, NAV = $10,000, so 10 shares = 1%
    # volume: ticker -> shares traded that day (default: plenty), capacity = 20% of it
    volume = volume or {}
    market = MarketData(pd.DataFrame([
        {"date": DAY, "permno": p, "ticker": t, "siccd": sic, "price": 10.0, "ret": 0.0,
         "volume": volume.get(t, 1e6), "shares_out": 1000} for p, t, sic, _ in stocks]))
    positions = pd.DataFrame({
        "permno": [s[0] for s in stocks],
        "ticker": [s[1] for s in stocks],
        "shares": [s[3] for s in stocks],
        "entry_price": 10.0,
        "entry_date": DAY,
    })[PORTFOLIO_COLS]
    limits = Limits(single_name=single_name, sector=sector, days_to_liquidate=5.0)
    return Book(Portfolio("tiny", positions, capital=10_000.0), market, limits, Params(adv_window=1))

def actions(responses):
    found = {}
    for r in responses:
        found.setdefault(r.exc.subject, []).append(r.action)
    return {k: v[0] if len(v) == 1 else v for k, v in found.items()}

def total_trades(responses) -> dict:
    total = pd.Series(dtype=float)
    for r in responses:
        if r.action is Action.REPAIR:
            total = total.add(r.trades, fill_value=0)
    return {int(p): int(n) for p, n in total.items()}

# 1. net

def test_offsetting_pair_nets_to_nothing():
    # banks: long A 8%, short B -7% -> pair +1%, under 5%: both netted, no trade
    book = one_day_book([(1, "A", 6022, 80), (2, "B", 6022, -70)])
    a, b = check(book)
    assert (a.action, b.action) == (Action.NET, Action.NET)
    assert a.trades is None and b.trades is None
    assert a.reason == "offset by B: pair net +1.0% vs limit 5%"
    assert a.cause is b.exc and b.cause is a.exc

def test_pair_still_over_keeps_the_bigger_leg():
    # long A 12%, short B -6% -> pair +6%: A still trimmed, B netted
    book = one_day_book([(1, "A", 6022, 120), (2, "B", 6022, -60)])
    assert actions(check(book)) == {"A": Action.REPAIR, "B": Action.NET}

def test_what_does_not_net():
    other_sector = one_day_book([(1, "A", 6022, 80), (2, "B", 7372, -70)])
    same_side = one_day_book([(1, "A", 6022, 80), (2, "B", 6022, 70)])
    assert actions(check(other_sector)) == actions(check(same_side)) == {"A": Action.REPAIR, "B": Action.REPAIR}
    # B at -4% is not a breach, so it does not offset A
    under_limit = one_day_book([(1, "A", 6022, 80), (2, "B", 6022, -40)])
    assert actions(check(under_limit)) == {"A": Action.REPAIR}

def test_biggest_pairs_with_biggest():
    # longs A 9%, C 6%, short B -8%: A pairs with B (+1%), C keeps its breach
    book = one_day_book([(1, "A", 6022, 90), (3, "C", 6022, 60), (2, "B", 6022, -80)])
    [(long, short, pair)] = find_offsets([r.exc for r in check(book, joint=False)], book)
    assert (long.subject, short.subject, round(pair, 4)) == ("A", "B", 0.01)
    assert actions(check(book)) == {"A": Action.NET, "B": Action.NET, "C": Action.REPAIR}

# 2. contain

def test_stock_trim_covers_its_sector():
    # banks A 13%, C 8%, D 6% = 27%; limits 10% / 25%. Trim A by 3% -> sector 24%: one trade
    book = one_day_book([(1, "A", 6022, 130), (3, "C", 6022, 80), (4, "D", 6022, 60)], 0.10, 0.25)
    name, sector = check(book)
    assert total_trades([name, sector]) == {1: -30}
    assert sector.action is Action.COVERED and sector.cause is name.exc
    assert sector.reason == "cleared by the repair of A: 0.24 vs limit 0.25"
    # per-breach baseline trims A, then trims the whole sector again
    baseline = total_trades(check(book, joint=False))
    assert set(baseline) == {1, 3, 4} and baseline[1] < -30

def test_sector_repaired_only_for_what_the_stock_trim_leaves():
    # A 13%, C 9%, D 9% = 31%. After A's 3% trim the sector is 28%: 3% left, not 6%
    book = one_day_book([(1, "A", 6022, 130), (3, "C", 6022, 90), (4, "D", 6022, 90)], 0.10, 0.25)
    responses = check(book)
    assert actions(responses) == {"A": Action.REPAIR, "Banks": Action.REPAIR}
    sold = -sum(total_trades(responses).values())
    assert 60 <= sold <= 63          # 6% of NAV in $10 shares, plus rounding up per stock
    assert -sum(total_trades(check(book, joint=False)).values()) >= 90  # baseline: 3% + 6%

def var_book(var_limit_share):
    # 30 days: A swings +/-3% a day, B flat. A is 12% (limit 10%), so VaR is all A
    days = pd.bdate_range("2020-01-01", periods=30)
    a = [10.0]
    for i in range(1, 30):
        a.append(a[-1] * (1.03 if i % 2 else 0.97))
    rows = []
    for permno, ticker, sic, prices in [(1, "A", 6022, a), (2, "B", 7372, [20.0] * 30)]:
        for day, px, ret in zip(days, prices, pd.Series(prices).pct_change().tolist()):
            rows.append({"date": day, "permno": permno, "ticker": ticker, "siccd": sic, "price": px,
                         "ret": ret, "volume": 1e6, "shares_out": 1000})
    market = MarketData(pd.DataFrame(rows))
    shares = round(1200 / a[-1])
    positions = pd.DataFrame({"permno": [1, 2], "ticker": ["A", "B"], "shares": [shares, 5],
                              "entry_price": [a[-1], 20.0], "entry_date": days[-1]})[PORTFOLIO_COLS]
    pf = Portfolio("tiny", positions, capital=10_000.0)
    var = Book(pf, market).metrics["var"].iloc[-1]
    return Book(pf, market, Limits(single_name=0.10, var=var * var_limit_share)), var

def test_var_breach_covered_by_the_stock_trim():
    # trimming A from 12% to 10% takes VaR to 10/12 = 83% of what it was; limit at 95% --> covered
    book, _ = var_book(0.95)
    name, var = check(book)
    assert isinstance(var.exc, VarBreach) and var.action is Action.COVERED and var.cause is name.exc

def test_var_breach_left_over_escalates_with_the_new_number():
    book, var_before = var_book(0.50)
    _, var = check(book)
    assert var.action is Action.ESCALATE
    assert var.exc.value == pytest.approx(var_before * 10 / 12, rel=0.02)

# 3. cap

def test_repair_capped_at_one_day_of_volume():
    # A 8%: sell 30 shares. Volume 100 -> capacity 20: sell 20, escalate the other 10
    book = one_day_book([(1, "A", 6022, 80)], volume={"A": 100})
    part, rest = check(book)
    assert (part.action, part.trades.to_dict()) == (Action.REPAIR, {1: -20})
    assert rest.action is Action.ESCALATE and "A (20 of 30 shares)" in rest.reason
    assert part.exc is rest.exc

def test_untradeable_breach_escalates_and_names_the_liquidity_breach():
    book = one_day_book([(1, "A", 6022, 80)], volume={"A": 0})
    name, liquidity = check(book)
    assert isinstance(liquidity.exc, LiquidityBreach)
    assert name.action is Action.ESCALATE and name.trades is None
    assert name.cause is liquidity.exc
    assert check(book, joint=False)[0].action is Action.REPAIR  # baseline proposes a trade nobody can do

def test_blocked_stock_trim_does_not_hide_the_sector_breach():
    # same book as test_stock_trim_covers_its_sector, but A cannot trade: the sector is still 27%
    book = one_day_book([(1, "A", 6022, 130), (3, "C", 6022, 80), (4, "D", 6022, 60)], 0.10, 0.25, {"A": 0})
    responses = check(book)
    sector = [r for r in responses if isinstance(r.exc, SectorBreach)]
    assert [r.action for r in sector] == [Action.REPAIR, Action.ESCALATE]
    assert set(total_trades(responses)) == {3, 4}   # only what can trade

def test_capacity_is_shared_within_a_day():
    # A's stock trim (30) uses all of its capacity (30), so the sector's share of A is escalated
    book = one_day_book([(1, "A", 6022, 130), (3, "C", 6022, 90), (4, "D", 6022, 90)], 0.10, 0.25, {"A": 150})
    responses = check(book)
    assert total_trades(responses)[1] == -30
    assert Action.ESCALATE in actions(responses)["Banks"]

# all three

def test_every_exception_keeps_a_response_in_order(cascade, market):
    book = Book(cascade, market)
    alone, together = check(book, joint=False), check(book)
    seen = []
    for r in together:
        if not seen or seen[-1] is not r.exc:
            seen.append(r.exc)
    assert [(type(e), e.day, e.subject) for e in seen] == [(type(r.exc), r.exc.day, r.exc.subject) for r in alone]

def test_joint_repairs_clear_every_limit_with_less_trading(cascade, market):
    book = Book(cascade, market)
    together, alone = check(book), check(book, joint=False)
    shares = cascade.positions.set_index("permno")["shares"]
    sold = lambda rs: sum(r.trades.abs().sum() for r in rs if r.action is Action.REPAIR)
    assert sold(together) < sold(alone)
    for day in {r.exc.day for r in together}:
        todays = [r for r in together if r.exc.day == day]
        after = shares.add(pd.Series(total_trades(todays), dtype=float), fill_value=0)
        w = after * market.prices.loc[day, shares.index] / book.state.nav[day]
        assert w.abs().max() <= book.limits.single_name + 1e-9
        assert w.groupby(book.sector).sum().abs().max() <= book.limits.sector + 1e-9
