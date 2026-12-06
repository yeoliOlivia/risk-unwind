"""
Testing the state metrics 
"""
import pandas as pd
import pytest
# importing from other files
from riskunwind import builders
from riskunwind.market import MarketData
from riskunwind.portfolio import PORTFOLIO_COLS, Portfolio
from riskunwind.state import daily_state

# Test bank
# Decision of what type of tests to create and help with generating test scenarios were done in conjunction/consultation with Claude.
def tiny_market(prices_a, prices_b, rets_a=None, factor_a=None):
    # A = Banks (6022)
    # B = Software (7372)
    # ret defaults to the price change, so nothing looks like a split
    dates = pd.bdate_range("2020-02-03", periods=len(prices_a))
    rows = []
    for permno, ticker, sic, prices, rets in [(1, "A", 6022, prices_a, rets_a), (2, "B", 7372, prices_b, None)]:
        if rets is None:
            rets = pd.Series(prices, dtype=float).pct_change(fill_method=None).tolist()
        for i, (day, price, ret) in enumerate(zip(dates, prices, rets)):
            row = {"date": day, "permno": permno, "ticker": ticker, "siccd": sic, "price": price,
                   "ret": ret, "volume": 1000.0, "shares_out": 1000}
            if factor_a is not None:
                row["cfacpr"] = row["cfacshr"] = factor_a[i] if permno == 1 else 1.0
            rows.append(row)
    return MarketData(pd.DataFrame(rows))

def tiny_book(entry="2020-02-03"):
    # long 100 A at $10 
    # short 50 B at $20 
    # cash = 10000 - 1000 + 1000 = 10000
    positions = pd.DataFrame({
        "permno": [1, 2],
        "ticker": ["A", "B"],
        "shares": [100, -50],
        "entry_price": [10.0, 20.0],
        "entry_date": pd.Timestamp(entry),
    })[PORTFOLIO_COLS]
    return Portfolio("tiny", positions, capital=10_000.0)

def test_hand_worked_book():
    market = tiny_market([10.0, 12.0], [20.0, 30.0])
    state = daily_state(tiny_book(), market)
    # day 2: long 1200, short -1500, cash 10000 --> nav 9700
    assert state.values.iloc[1].tolist() == [1200.0, -1500.0]
    assert state.nav.tolist() == [10_000.0, 9_700.0]
    assert state.weights.iloc[1, 0] == pytest.approx(1200 / 9700)
    assert state.weights.iloc[1, 1] == pytest.approx(-1500 / 9700)
    assert state.sector_weights.iloc[1]["Banks"] == pytest.approx(1200 / 9700)
    assert state.sector_weights.iloc[1]["Software & IT Services"] == pytest.approx(-1500 / 9700)

def test_starts_on_entry_day(baseline, market, entry):
    state = daily_state(baseline, market)
    first = market.trading_day_on_or_after(entry)
    assert state.nav.index[0] == first
    assert state.nav.index[-1] == market.dates[-1]

def test_entry_day_matches_builder(cascade, market):
    state = daily_state(cascade, market)
    assert state.nav.iloc[0] == pytest.approx(cascade.capital)

    w = builders.entry_weights(cascade, market).set_index("permno")
    pd.testing.assert_series_equal(state.weights.iloc[0], w["weight"], check_names=False)
    sector_net = w.groupby("sector")["weight"].sum()
    pd.testing.assert_series_equal(state.sector_weights.iloc[0], sector_net, check_names=False)

def test_sector_weights_add_up_to_stock_weights(highvol, market):
    state = daily_state(highvol, market)
    pd.testing.assert_series_equal(state.sector_weights.sum(axis=1), state.weights.sum(axis=1))

def test_nav_change_is_position_pnl(baseline, market):
    state = daily_state(baseline, market)
    pnl = state.values.diff().sum(axis=1).iloc[1:]
    pd.testing.assert_series_equal(state.nav.diff().iloc[1:], pnl)

def test_no_price_at_entry_raises():
    market = tiny_market([float("nan"), 10.0], [20.0, 30.0])
    with pytest.raises(ValueError, match="no price at entry"):
        daily_state(tiny_book(), market)

def test_delisted_stock_held_at_last_price():
    # A stops trading after day 2 (think Lehman): held at $12, warned, volume 0
    market = tiny_market([10.0, 12.0, float("nan"), float("nan")], [20.0, 20.0, 20.0, 20.0])
    with pytest.warns(UserWarning, match="A \\(last trade 2020-02-04\\)"):
        state = daily_state(tiny_book(), market)
    assert state.values[1].tolist() == [1000.0, 1200.0, 1200.0, 1200.0]
    assert market.stale[1].tolist() == [False, False, True, True]
    assert market.volume[1].tolist()[2:] == [0.0, 0.0]
    assert list(market.delisted.index) == [1]

def test_gone_stock_is_settled_as_cash():
    # A stops trading after day 2: held at $12 for GONE_DAYS, then the $1200 is cash and the weight is 0
    from riskunwind.market import GONE_DAYS
    nan = float("nan")
    market = tiny_market([10.0, 12.0] + [nan] * (GONE_DAYS + 1), [20.0] * (GONE_DAYS + 3))
    with pytest.warns(UserWarning):
        state = daily_state(tiny_book(), market)
    assert market.gone[1].tolist() == [False] * (GONE_DAYS + 1) + [True, True]
    assert state.values[1].tolist() == [1000.0, 1200.0] + [1200.0] * (GONE_DAYS - 1) + [0.0, 0.0]
    assert state.settled[1].tolist()[-2:] == [1200.0, 1200.0]
    assert state.weights[1].iloc[-1] == 0.0
    assert state.nav.iloc[-1] == state.nav.iloc[1]   # booked at the last price: NAV does not move

def test_zero_price_counts_as_missing():
    market = tiny_market([10.0, 0.0, 11.0], [20.0, 20.0, 20.0])
    assert market.prices[1].tolist() == [10.0, 10.0, 11.0]
    assert market.stale[1].tolist() == [False, True, False]

def test_split_with_crsp_factor_is_not_a_loss():
    # 2-for-1 split on day 2: price 10 -> 5.2, true return +4%; CRSP factor 2 -> 1
    market = tiny_market([10.0, 5.2], [20.0, 20.0], rets_a=[None, 0.04], factor_a=[2.0, 1.0])
    state = daily_state(tiny_book(), market)
    assert market.split_source == "crsp"
    assert state.values[1].tolist() == pytest.approx([1000.0, 1040.0])
    assert market.volume[1].tolist() == [1000.0, 500.0]  # volume on the entry share basis

def test_split_inferred_from_ret_without_factor():
    market = tiny_market([10.0, 5.2, 5.0], [20.0, 20.0, 20.0], rets_a=[None, 0.04, -0.2 / 5.2])
    state = daily_state(tiny_book(), market)
    assert market.split_source == "inferred"
    assert state.values[1].tolist() == pytest.approx([1000.0, 1040.0, 1000.0])

def test_big_move_matching_ret_is_not_a_split():
    market = tiny_market([10.0, 5.0], [20.0, 20.0])  # ret = -50%, a real crash
    state = daily_state(tiny_book(), market)
    assert state.values[1].tolist() == [1000.0, 500.0]

def test_mixed_entry_dates_raise():
    market = tiny_market([10.0, 12.0], [20.0, 30.0])
    book = tiny_book()
    book.positions.loc[0, "entry_date"] = pd.Timestamp("2020-02-04")
    with pytest.raises(ValueError, match="entry dates"):
        daily_state(book, market)

def test_csv_round_trip_gives_same_state(cascade, market, tmp_path):
    path = tmp_path / "cascade.csv"
    cascade.to_csv(path)
    back = daily_state(Portfolio.from_csv(path), market)
    pd.testing.assert_series_equal(back.nav, daily_state(cascade, market).nav)
