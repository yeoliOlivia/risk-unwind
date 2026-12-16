"""
Testing the regime detector (HMM)

Note: tests scenarios are ideated and edited in conjunction with Claude Opus 5.5.
"""
import numpy as np
import pandas as pd
import pytest
from riskunwind import hmm
from riskunwind.config import Limits
from riskunwind.exceptions import Action, RegimeChange
from riskunwind.market import MarketData
from riskunwind.rules import REGIME_TIGHTEN, Book, check
from riskunwind.synthetic import CRASH_END, CRASH_START, make_panel

def two_state_obs(seed=0, n=600):
    # quiet (SD 1) and loud (SD 4) stretches of 100 days each; second column = the SD it was drawn with
    rng = np.random.default_rng(seed)
    loud = (np.arange(n) // 100) % 2 == 1
    sd = np.where(loud, 4.0, 1.0)
    return np.column_stack([rng.normal(0, sd), sd + rng.normal(0, 0.1, n)]), loud

def test_fit_finds_the_two_volatility_states():
    obs, loud = two_state_obs()
    model = hmm.fit(obs, k=2)
    assert model.means[0, 1] == pytest.approx(1.0, abs=0.1) and model.means[1, 1] == pytest.approx(4.0, abs=0.1)
    assert model.trans.sum(axis=1) == pytest.approx([1, 1])
    assert model.trans[0, 0] > 0.95 and model.trans[1, 1] > 0.95   # states are sticky, like the data
    states = model.forward(obs).argmax(axis=1)
    assert (states == loud).mean() > 0.98

def test_forward_only_uses_the_past():
    obs, _ = two_state_obs()
    model = hmm.fit(obs, k=2)
    changed = obs.copy()
    changed[300:] = 0.0
    assert np.allclose(model.forward(obs)[:300], model.forward(changed)[:300])

def test_confirmation_stops_flicker():
    raw = pd.Series([0, 1, 0, 1, 1, 1, 0, 1, 0, 0, 0])
    assert hmm.confirmed(raw, days=3).tolist() == [0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 0]

def test_regimes_on_the_synthetic_crash(market, entry):
    states = hmm.regimes(market, pd.Timestamp(entry))
    assert set(states["name"]) <= set(hmm.STATES)
    before, during = states.loc[:CRASH_START].iloc[:-1], states.loc[CRASH_START:CRASH_END]
    assert (before["name"] == "calm").all()        # quiet data is all calm, not split in thirds
    assert "dangerous" in set(during["name"])
    assert states.index[0] == pd.Timestamp(entry)

def test_regimes_do_not_look_ahead(market, entry):
    # cut the panel right after the crash starts: the days before the cut get the same states
    cut = pd.Timestamp("2020-03-06")
    panel = make_panel()
    short = MarketData(panel[panel["date"] <= cut])
    a, b = hmm.regimes(market, pd.Timestamp(entry)), hmm.regimes(short, pd.Timestamp(entry))
    assert a.loc[:cut, "name"].tolist() == b["name"].tolist()

def test_no_regime_without_history():
    # entry 30 days into the data: nothing to fit on, the detector stays quiet
    m = MarketData(make_panel())
    assert hmm.regimes(m, m.dates[30]) is None

def test_regime_change_raised_and_tightens(baseline, market):
    book = Book(baseline, market)
    moves = [r for r in check(book) if isinstance(r.exc, RegimeChange)]
    assert [r.exc.subject for r in moves] == ["calm -> volatile", "volatile -> dangerous"]
    assert all(pd.Timestamp(CRASH_START) < r.exc.day <= pd.Timestamp(CRASH_END) for r in moves)
    for r in moves:
        k = REGIME_TIGHTEN[r.exc.subject.split(" -> ")[1]]
        assert r.action is Action.TIGHTEN and r.trades is None
        assert r.limits.var == pytest.approx(Limits().var * k) and r.limits.gross == pytest.approx(Limits().gross * k)
        assert r.limits.single_name == Limits().single_name   # stock and sector limits stay
