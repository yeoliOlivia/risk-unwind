"""
Testing S3 netting
"""
import pandas as pd
from riskunwind.config import Limits
from riskunwind.exceptions import Action, SingleNameBreach
from riskunwind.market import MarketData
from riskunwind.netting import find_offsets
from riskunwind.portfolio import PORTFOLIO_COLS, Portfolio
from riskunwind.rules import Book, check

# Decision of what type of tests to create were done in conjunction/consultation with Claude Opus.
def one_day_book(stocks, limits=Limits(single_name=0.05, sector=1.0)):
    # stocks: (permno, ticker, sic, shares) at $10, NAV = $10,000, so 10 shares = 1%
    day = pd.Timestamp("2020-02-03")
    market = MarketData(pd.DataFrame([
        {"date": day, "permno": p, "ticker": t, "siccd": sic, "price": 10.0, "ret": 0.0,
         "volume": 1e6, "shares_out": 1000} for p, t, sic, _ in stocks]))
    positions = pd.DataFrame({
        "permno": [s[0] for s in stocks],
        "ticker": [s[1] for s in stocks],
        "shares": [s[3] for s in stocks],
        "entry_price": 10.0,
        "entry_date": day,
    })[PORTFOLIO_COLS]
    return Book(Portfolio("tiny", positions, capital=10_000.0), market, limits)

def actions(responses):
    return {r.exc.subject: r.action for r in responses}

def test_offsetting_pair_nets_to_nothing():
    # banks: long A 8%, short B -7% -> pair +1%, under 5%: both netted, no trade
    book = one_day_book([(1, "A", 6022, 80), (2, "B", 6022, -70)])
    responses = check(book)
    assert actions(responses) == {"A": Action.NET, "B": Action.NET}
    assert all(r.trades is None for r in responses)
    assert "offset by B in Banks: pair net +1.0%" in responses[0].reason

def test_pair_still_over_keeps_the_bigger_leg():
    # long A 12%, short B -6% -> pair +6%: A still trimmed, B netted
    book = one_day_book([(1, "A", 6022, 120), (2, "B", 6022, -60)])
    assert actions(check(book)) == {"A": Action.REPAIR, "B": Action.NET}

def test_different_sectors_do_not_net():
    book = one_day_book([(1, "A", 6022, 80), (2, "B", 7372, -70)])
    assert actions(check(book)) == {"A": Action.REPAIR, "B": Action.REPAIR}

def test_same_side_does_not_net():
    book = one_day_book([(1, "A", 6022, 80), (2, "B", 6022, 70)])
    assert actions(check(book)) == {"A": Action.REPAIR, "B": Action.REPAIR}

def test_under_limit_hedge_does_not_count():
    # B at -4% is not a breach, so it does not offset A
    book = one_day_book([(1, "A", 6022, 80), (2, "B", 6022, -40)])
    assert actions(check(book)) == {"A": Action.REPAIR}

def test_biggest_pairs_with_biggest():
    # longs A 9%, C 6%, short B -8%: A pairs with B (+1%), C keeps its breach
    book = one_day_book([(1, "A", 6022, 90), (3, "C", 6022, 60), (2, "B", 6022, -80)])
    [o] = find_offsets([r.exc for r in check(book, netting=False)], book)
    assert (o.long, o.short, round(o.net, 4), o.cleared) == ("A", "B", 0.01, True)
    assert actions(check(book)) == {"A": Action.NET, "B": Action.NET, "C": Action.REPAIR}

def test_netting_off_is_the_per_breach_baseline():
    book = one_day_book([(1, "A", 6022, 80), (2, "B", 6022, -70)])
    responses = check(book, netting=False)
    assert actions(responses) == {"A": Action.REPAIR, "B": Action.REPAIR}
    # netting keeps every breach in the output: detection counts don't change
    assert len(check(book)) == len(responses) == 2
    assert all(isinstance(r.exc, SingleNameBreach) for r in check(book))
