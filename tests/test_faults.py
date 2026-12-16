"""
Testing S0 fault injection and the 12 scenarios

Note: tests scenarios are ideated and edited in conjunction with Claude Opus 5.5.
"""
import math
import pandas as pd
import pytest
from riskunwind import builders, scenarios
from riskunwind.config import Limits
from riskunwind.exceptions import Action, ModelIntegrityFault, VarBreach
from riskunwind.faults import (FeedOutage, FrozenPrice, PriceShock, PriceSpike, ReturnOutage, VolumeShock,
                               fault_from_dict, inject)
from riskunwind.market import MarketData
from riskunwind.rules import Book, check
from riskunwind.state import daily_state

# Decision of what type of tests to create were done in conjunction/consultation with Claude Opus.
DAYS = pd.bdate_range("2020-02-03", periods=5)

def tiny_panel():
    # A (permno 1): 10, 11, 12, 13, 14 ; B (permno 2): flat 20
    rows = []
    for permno, prices in [(1, [10.0, 11.0, 12.0, 13.0, 14.0]), (2, [20.0] * 5)]:
        rets = pd.Series(prices).pct_change().tolist()
        for day, price, ret in zip(DAYS, prices, rets):
            rows.append({"date": day, "permno": permno, "ticker": "AB"[permno - 1], "siccd": 6022.0,
                         "price": price, "ret": ret, "volume": 1000.0, "shares_out": 1000})
    return pd.DataFrame(rows)

def col(panel, permno, name):
    return panel[panel["permno"] == permno].sort_values("date")[name].tolist()

# single faults on a tiny panel

def test_inject_does_not_touch_the_input():
    panel = tiny_panel()
    before = panel.copy()
    inject(panel, [PriceShock(1, DAYS[2], 2.0), FeedOutage(DAYS[0])])
    pd.testing.assert_frame_equal(panel, before)

def test_price_shock_persists_and_is_not_a_split():
    out = inject(tiny_panel(), [PriceShock(1, DAYS[2], 2.0)])
    assert col(out, 1, "price") == [10.0, 11.0, 24.0, 26.0, 28.0]
    assert col(out, 1, "ret")[2] == pytest.approx(24 / 11 - 1)
    assert col(out, 1, "ret")[3] == pytest.approx(13 / 12 - 1)  # unchanged after the jump
    market = MarketData(out)
    assert (market.split_factor[1] == 1.0).all()
    assert market.prices[1].tolist() == [10.0, 11.0, 24.0, 26.0, 28.0]

def test_price_spike_snaps_back():
    out = inject(tiny_panel(), [PriceSpike(1, DAYS[1], 10.0)])
    assert col(out, 1, "price") == [10.0, 110.0, 12.0, 13.0, 14.0]
    assert col(out, 1, "ret")[1:3] == pytest.approx([10.0, 12 / 110 - 1])
    assert (MarketData(out).split_factor[1] == 1.0).all()

def test_frozen_price_looks_live():
    out = inject(tiny_panel(), [FrozenPrice(1, DAYS[2], DAYS[3])])
    assert col(out, 1, "price") == [10.0, 11.0, 11.0, 11.0, 14.0]
    assert col(out, 1, "ret")[2:] == pytest.approx([0.0, 0.0, 14 / 11 - 1])
    market = MarketData(out)
    assert not market.stale[1].any()  # nothing flags it, that is the point
    assert market.volume[1].tolist() == [1000.0] * 5

def test_feed_outage_goes_stale():
    out = inject(tiny_panel(), [FeedOutage(DAYS[1], DAYS[2], permnos=(1,))])
    market = MarketData(out)
    assert market.stale[1].tolist() == [False, True, True, False, False]
    assert market.prices[1].tolist() == [10.0, 10.0, 10.0, 13.0, 14.0]
    assert market.volume[1].tolist()[1:3] == [0.0, 0.0]
    assert not market.stale[2].any()

def test_feed_outage_to_the_end_looks_delisted():
    market = MarketData(inject(tiny_panel(), [FeedOutage(DAYS[3], permnos=(2,))]))
    assert list(market.delisted.index) == [2]

def test_return_outage_keeps_prices():
    out = inject(tiny_panel(), [ReturnOutage(DAYS[0], DAYS[2])])
    market = MarketData(out)
    assert market.returns.iloc[:3].isna().all().all()
    assert market.returns.iloc[3:].notna().all().all()
    pd.testing.assert_frame_equal(market.prices, MarketData(tiny_panel()).prices)

def test_volume_shock():
    out = inject(tiny_panel(), [VolumeShock(2, DAYS[3], None, 0.1)])
    assert col(out, 2, "volume") == [1000.0, 1000.0, 1000.0, 100.0, 100.0]
    assert col(out, 1, "volume") == [1000.0] * 5

def test_fault_record_round_trip():
    for fault in [PriceShock(1, DAYS[2], 2.0), PriceSpike(1, DAYS[1]), FrozenPrice(1, DAYS[2]),
                  FeedOutage(DAYS[1], DAYS[2], (1, 2)), ReturnOutage(DAYS[0]), VolumeShock(2, DAYS[3], None, 0.1)]:
        assert fault_from_dict(fault.describe()) == fault

def test_unknown_stock_raises():
    with pytest.raises(ValueError, match="not in the panel"):
        inject(tiny_panel(), [PriceShock(99, DAYS[0], 2.0)])

# scenarios on the synthetic market

@pytest.fixture(scope="module")
def panel():
    from riskunwind.synthetic import make_panel
    return make_panel()

@pytest.fixture(scope="module")
def built(panel, market, entry):
    books = {k: builders.build(market, k, entry) for k in ("baseline", "cascade")}
    return {s.number: s for s in scenarios.build_all(panel, books, seed=0)}, books

def raised_on_day(s):
    book = Book(s.portfolio, s.market(), s.limits)
    raised = []
    for r in check(book):
        if r.exc.day == s.day and not any(r.exc is e for e in raised):  # a capped repair has 2 responses
            raised.append(r.exc)
    return book, raised

def test_all_twelve_build(built):
    found, _ = built
    assert sorted(found) == list(range(1, 13))
    assert len({s.name for s in found.values()}) == 12

def test_same_seed_same_scenarios(panel, built):
    found, books = built
    again = scenarios.build_all(panel, books, seed=0)
    for s in again:
        assert s.to_dict() == found[s.number].to_dict()
        pd.testing.assert_frame_equal(s.panel, found[s.number].panel)

def test_other_seed_changes_something(panel, built):
    found, books = built
    other = {s.number: s for s in scenarios.build_all(panel, books, seed=1, numbers=[2, 3])}
    assert any(other[n].to_dict() != found[n].to_dict() for n in (2, 3))

def test_options_override(panel, built):
    _, books = built
    s = scenarios.build(2, panel, books, day="2020-03-02", target=0.09)
    assert s.day == pd.Timestamp("2020-03-02")
    [exc] = [e for e in raised_on_day(s)[1] if type(e).__name__ == "SingleNameBreach"]
    assert exc.value == pytest.approx(0.09)

def test_shock_hits_target_weights(built):
    found, _ = built
    for n in (2, 3, 5):
        s = found[n]
        w = daily_state(s.portfolio, s.market()).weights.loc[s.day]
        for b in s.truth["breaches"]:
            assert w[b["permno"]] == pytest.approx(b["weight"])

def test_single_and_two_breaches(built):
    found, _ = built
    for n, count in [(2, 1), (3, 2)]:
        _, raised = raised_on_day(found[n])
        assert [type(e).__name__ for e in raised] == ["SingleNameBreach"] * count
        assert {e.subject for e in raised} == {b["ticker"] for b in found[n].truth["breaches"]}
    sectors = {b["sector"] for b in found[3].truth["breaches"]}
    assert len(sectors) == 2

def test_offsetting_pair_leaves_sector_alone(built):
    s = built[0][5]
    _, raised = raised_on_day(s)
    assert sorted(type(e).__name__ for e in raised) == ["SingleNameBreach", "SingleNameBreach"]
    long, short = s.truth["breaches"]
    assert long["sector"] == short["sector"] and long["weight"] == -short["weight"]

def test_cascade_and_model_fault_share_the_breach(built):
    found, _ = built
    for n in (4, 8):
        _, raised = raised_on_day(found[n])
        names = sorted(type(e).__name__ for e in raised)
        assert [x for x in names if x != "ModelIntegrityFault"] == ["SectorBreach", "SingleNameBreach"]
        assert ("ModelIntegrityFault" in names) == (n == 8)

def test_model_fault_understates_var(built):
    found = built[0]
    clean = Book(found[4].portfolio, found[4].market()).metrics.at[found[4].day, "var"]
    faulted = Book(found[8].portfolio, found[8].market()).metrics.at[found[8].day, "var"]
    assert faulted < clean
    assert found[8].truth["missing_return_days"] == scenarios.OUTAGE_DAYS

def test_model_fault_flagged_and_falls_back(built):
    # scenario 8: VaR flagged, measured on the days with data, the stock trim still goes ahead (1 trade)
    s = built[0][8]
    book = Book(s.portfolio, s.market(), s.limits)
    on_day = [r for r in check(book) if r.exc.day == s.day]
    [fault] = [r for r in on_day if isinstance(r.exc, ModelIntegrityFault)]
    assert fault.action is Action.FALLBACK and fault.exc.subject == "VaR"
    assert fault.exc.value == pytest.approx(scenarios.OUTAGE_DAYS / book.params.var_window, abs=0.02)
    # fallback sees the risk the zeros hid
    assert book.risk.at[s.day, "var"] > book.metrics.at[s.day, "var"]
    clean = Book(built[0][4].portfolio, built[0][4].market())
    assert clean.model_faults.empty and clean.risk["var"].equals(clean.metrics["var"])
    g = scenarios.grade(s, check(book))
    assert g["passed"] and len(g["traded"]) == 1

def test_var_breach_on_a_model_fault_day_goes_to_a_person(built):
    s = built[0][8]
    book = Book(s.portfolio, s.market(), Limits(var=0.001))  # everything breaches VaR
    on_day = [r for r in check(book, solver=True, days=[s.day]) if r.exc.day == s.day]
    [var] = [r for r in on_day if isinstance(r.exc, VarBreach)]
    assert var.action is Action.ESCALATE and isinstance(var.cause, ModelIntegrityFault)
    # after the stock trim, on the fallback: under the untrimmed fallback, over what the flagged model says
    assert book.metrics.at[s.day, "var"] < var.exc.value < book.risk.at[s.day, "var"]

def test_corrupt_feed_hides_a_genuine_breach_among_fakes(panel, built):
    s = built[0][1]
    real, bad = s.truth["genuine_breach"], s.truth["corrupted"]
    _, raised = raised_on_day(s)
    subjects = {e.subject for e in raised if type(e).__name__ == "SingleNameBreach"}
    assert {real["ticker"], bad["ticker"]} <= subjects
    assert s.max_trades == 0
    # without the bad tick, the genuine breach is exactly the planted weight
    genuine = [f for f in s.faults if f.genuine]
    w = daily_state(s.portfolio, MarketData(inject(panel, genuine))).weights
    assert w.at[s.day, real["permno"]] == pytest.approx(real["weight"])

def test_liquidity_scenarios(built):
    found, _ = built
    for n, per_day in [(6, scenarios.LIQUID_SHARE), (7, 0.0)]:
        s = found[n]
        book, raised = raised_on_day(s)
        assert sorted(type(e).__name__ for e in raised) == ["LiquidityBreach", "SingleNameBreach"]
        assert len({e.subject for e in raised}) == 1  # same stock: the link to find
        permno = s.truth["breach"]["permno"]
        one_day = book.market.adv(20).at[s.day, permno] * 0.20
        assert one_day == pytest.approx(per_day * s.truth["shares_to_trim"])
    assert math.isinf(Book(found[7].portfolio, found[7].market()).dtl.at[found[7].day,
                                                                        found[7].truth["breach"]["permno"]])

def test_save_and_load(built, tmp_path):
    s = built[0][6]
    back = scenarios.Scenario.load(s.save(tmp_path))
    assert back.to_dict() == s.to_dict()
    assert back.faults == s.faults
    pd.testing.assert_frame_equal(back.market().prices, s.market().prices)

def test_price_shock_ramp():
    out = inject(tiny_panel(), [PriceShock(2, DAYS[3], 4.0, days=2)])
    # 2-day ramp ending on day 4: x2 on day 3, x4 from day 4 on
    assert col(out, 2, "price") == pytest.approx([20.0, 20.0, 40.0, 80.0, 80.0])
    assert col(out, 2, "ret")[1:] == pytest.approx([0.0, 1.0, 1.0, 0.0])
    out = inject(tiny_panel(), [PriceShock(2, DAYS[1], 4.0, days=2)])
    assert col(out, 2, "price") == pytest.approx([40.0, 80.0, 80.0, 80.0, 80.0])

# grading (scenario 1 is the first to pass end to end)

def test_grade_counts_repeats(built):
    s = built[0][3]
    two = check(Book(s.portfolio, s.market(), s.limits))
    assert scenarios.grade(s, two)["passed"]
    one = [r for r in two if not (r.exc.day == s.day and r.exc.subject == s.truth["breaches"][1]["ticker"])]
    assert scenarios.grade(s, one)["missing"] == ["SingleNameBreach"]

def test_scenario_1_trades_nothing(built):
    s = built[0][1]
    book = Book(s.portfolio, s.market(), s.limits)
    g = scenarios.grade(s, check(book))
    assert g["passed"] and g["traded"] == [] and g["actions"] == ["freeze"]
    faults = [r.exc for r in check(book) if r.exc.day == s.day and type(r.exc).__name__ == "DataFault"]
    assert [f.subject for f in faults] == [s.truth["corrupted"]["ticker"]]

def test_without_types_scenario_1_trades_on_the_bad_price(built):
    # same monitors, no DataFault check or freeze: it sells the stock with the fake price
    from riskunwind.rules import DETECTORS, bad_print, rule_pipeline
    s = built[0][1]
    book = Book(s.portfolio, s.market(), s.limits)
    naive = rule_pipeline(book).run([d for d in DETECTORS if d is not bad_print], book)
    g = scenarios.grade(s, naive)
    assert not g["passed"]
    assert s.truth["corrupted"]["permno"] in g["traded"]

def test_genuine_shocks_are_not_bad_prints(built):
    found, _ = built
    for n in (2, 3, 5, 6, 7):
        _, raised = raised_on_day(found[n])
        assert "DataFault" not in {type(e).__name__ for e in raised}

def test_s3_passes_what_the_per_breach_baseline_cannot(built):
    found, _ = built
    passed = {True: set(), False: set()}
    for n, s in found.items():
        book = Book(s.portfolio, s.market(), s.limits)
        for joint in passed:
            if scenarios.grade(s, check(book, joint=joint))["passed"]:
                passed[joint].add(n)
    assert passed[False] == {1, 2, 3, 6}
    assert passed[True] == {1, 2, 3, 4, 5, 6, 7, 8}  # 9-12 need the solver

def test_solver_passes_the_secondary_scenarios(built):
    found, _ = built
    for n in (9, 10, 11, 12):
        s = found[n]
        g = scenarios.grade(s, check(Book(s.portfolio, s.market(), s.limits), solver=True))
        assert g["passed"], (n, g)

def test_s3_answers_on_the_scenarios(built):
    found, _ = built
    by_action = lambda s: scenarios.grade(s, check(Book(s.portfolio, s.market(), s.limits)))
    assert by_action(found[4])["actions"] == ["covered", "repair"]     # sector covered by the stock trim
    assert by_action(found[5])["actions"] == ["net"]
    assert by_action(found[7])["actions"] == ["escalate"]
    # 6: the trim is capped at one day of capacity, the rest escalates
    s = found[6]
    responses = [r for r in check(Book(s.portfolio, s.market(), s.limits)) if r.exc.day == s.day]
    [repair] = [r for r in responses if r.action.value == "repair"]
    assert abs(repair.trades.iloc[0]) == int(s.truth["shares_per_day"])
    assert abs(repair.trades.iloc[0]) < s.truth["shares_to_trim"]
