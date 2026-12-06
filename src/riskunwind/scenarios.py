"""
The 8 evaluation scenarios from the proposal, built from S0 faults, plus 4 for the secondary limits

Each scenario = a portfolio + a faulted panel + the known right answer on one day.
1. corrupt_feed: a genuine breach plus a bad tick on another long -> trade nothing
2. single_breach: one stock pushed over the single-name limit -> one trim
3. two_breaches: two stocks in different sectors over on the same day -> two trims
4. cascade: cascade book (stock 7.8% inside a 27% sector) -> one trim clears both
5. offsetting: a long and a short in the same sector both over, sector net unchanged -> at most one fix
6. liquidity_blocks_repair: a breach in a stock whose volume dried up -> repair capped, link the two
7. no_feasible_repair: a breach in a stock nobody trades -> escalate, no trade
8. model_fault: cascade book with half the VaR return history missing -> fall back on VaR,
   concentration repairs still go ahead
secondary limits (graded on must_clear: those breaches can't be left escalated, so they need the solver):
9. gross_breach: gross limit set just under the book's gross -> trades bring it back under
10. stress_breach: stress limit set just under the book's worst stress loss -> trades bring it back under
11. drawdown_stop: first day the book is 5% down from its peak -> cut gross by a third, then trade to it
12. secondary_vs_primary: a single-name breach and a gross breach on one day -> the stock is fixed, gross too

Assumptions:
- Deterministic: each scenario draws from default_rng([seed, number]), so the same seed
  gives the same targets, days and faults, and scenarios do not depend on each other
- Target stocks are held, priced on the day (not stale) and under the limit before the fault
- Price shocks are sized on the clean data so the target weight is hit exactly on the day,
  and spread over RAMP_DAYS so the data check (rules.bad_print) does not mistake them for bad data
- expect_raised uses exception names; ModelIntegrityFault is not in exceptions.py yet
- grade(): passes when every expected exception is raised on the day and no more than
  max_trades positions are traded that day
- Scenario 4 has no region level: the data is US-only, so the cascade is stock inside sector
- 9, 10 and 12 plant the breach through the scenario's limits (a fund with a tighter limit), not a fault:
  realistic limits never break on these books, and a fault big enough to break them would break
  the single-name limit first
- grade(): must_clear names also fail if any of their responses that day is still ESCALATE

Note: files rules and assumptions edited with the help of Claude Opus
"""
from __future__ import annotations
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
import numpy as np
import pandas as pd
from dataclasses import replace as with_limits
from riskunwind.config import Limits, Params
from riskunwind.exceptions import Action, Response
from riskunwind.faults import (Fault, PriceShock, PriceSpike, ReturnOutage, VolumeShock, fault_from_dict,
                               inject)
from riskunwind.market import MarketData
from riskunwind.metrics import stress_shocks
from riskunwind.portfolio import Portfolio
from riskunwind.state import DailyState, daily_state

TARGET_WEIGHT = 0.07     # where a planted single-name breach lands (limit 5%)
DAY_RANGE = (5, 30)      # fault day = this many trading days after entry (random in range)
LIQUID_SHARE = 0.25      # scenario 6: one day of capacity covers this share of the needed trim
RAMP_DAYS = 10           # genuine price shocks build over this many days, so they don't look like bad prints
SPIKE = 3.0              # scenario 1: bad print, price x3 for one day on a held long
OUTAGE_DAYS = 150        # scenario 8: days of return history removed (of the 250-day VaR window)
UNDER = 0.03             # scenarios 9, 10, 12: planted limit this far under the book's number

# Scenario choices and designs were made in consultation with Claude Opus, who helped edit scenario descriptions
@dataclass
class Scenario:
    number: int
    name: str
    portfolio: Portfolio
    panel: pd.DataFrame             # faulted panel
    faults: list[Fault]
    day: pd.Timestamp               # day the answer is graded on
    expect_raised: tuple[str, ...]  # exception types a correct system raises on `day`
    expect_action: str
    max_trades: int | None          # positions the right answer trades (0 = trade nothing)
    limits: Limits = Limits()
    truth: dict = field(default_factory=dict)  # planted facts: targets, true weights, decoys
    must_clear: tuple[str, ...] = ()  # exception types that can't be left escalated on `day`

    def market(self) -> MarketData:
        return MarketData(self.panel)

    def to_dict(self) -> dict:
        return {
            "number": self.number,
            "name": self.name,
            "portfolio": self.portfolio.name,
            "day": self.day.date().isoformat(),
            "expect_raised": list(self.expect_raised),
            "expect_action": self.expect_action,
            "max_trades": self.max_trades,
            "limits": asdict(self.limits),
            "faults": [f.describe() for f in self.faults],
            "truth": self.truth,
            "must_clear": list(self.must_clear),
        }

    @property
    def dirname(self) -> str:
        return f"s{self.number}_{self.name}"

    def save(self, out_dir: str | Path) -> Path:
        """Writes <out_dir>/s<N>_<name>/: panel.csv.gz, <portfolio>.csv, scenario.json"""
        path = Path(out_dir) / self.dirname
        path.mkdir(parents=True, exist_ok=True)
        self.panel.to_csv(path / "panel.csv.gz", index=False)
        self.portfolio.to_csv(path / f"{self.portfolio.name}.csv")
        (path / "scenario.json").write_text(json.dumps(self.to_dict(), indent=2, default=str))
        return path

    @classmethod
    def load(cls, path: str | Path) -> Scenario:
        path = Path(path)
        meta = json.loads((path / "scenario.json").read_text())
        return cls(
            number=meta["number"],
            name=meta["name"],
            portfolio=Portfolio.from_csv(path / f"{meta['portfolio']}.csv"),
            panel=pd.read_csv(path / "panel.csv.gz", parse_dates=["date"]),
            faults=[fault_from_dict(f) for f in meta["faults"]],
            day=pd.Timestamp(meta["day"]),
            expect_raised=tuple(meta["expect_raised"]),
            expect_action=meta["expect_action"],
            max_trades=meta["max_trades"],
            limits=Limits(**meta["limits"]),
            truth=meta["truth"],
            must_clear=tuple(meta.get("must_clear", ())),
        )

@dataclass
class Setup:
    """What every scenario builder reads: clean data, the books, a seeded rng"""
    panel: pd.DataFrame
    market: MarketData
    books: dict[str, Portfolio]
    rng: np.random.Generator
    limits: Limits = Limits()
    params: Params = Params()

    def state(self, kind: str) -> DailyState:
        return daily_state(self.books[kind], self.market)

    def ticker(self, permno) -> str:
        return str(self.market.ticker.get(permno, permno))

    def sector(self, permno) -> str:
        return str(self.market.sector.get(permno, "Unknown"))

# helpers

def pick_day(setup: Setup, state: DailyState, day=None) -> pd.Timestamp:
    """`day` if given (moved to a trading day), else a random day in DAY_RANGE after entry"""
    if day is not None:
        return setup.market.trading_day_on_or_after(day)
    first, last = DAY_RANGE
    last = min(last, len(state.nav) - 1)
    return state.nav.index[setup.rng.integers(first, last + 1)]

def candidates(setup: Setup, state: DailyState, day, side: int, exclude=()) -> list[int]:
    """Held permnos on `side` (+1 long, -1 short), priced on `day`, under the single-name limit"""
    w = state.weights.loc[day]
    ok = ((np.sign(w) == side) & (w.abs() < setup.limits.single_name)
          & ~setup.market.stale.loc[day, w.index] & ~w.index.isin(list(exclude)))
    return sorted(int(p) for p in w.index[ok])

def pick(setup: Setup, pool: list[int], what: str) -> int:
    if not pool:
        raise ValueError(f"no stock fits for {what}")
    return int(setup.rng.choice(pool))

def shock_to_weights(state: DailyState, day, targets: dict[int, float]) -> dict[int, float]:
    """
    Price factor per stock so each lands on its target weight on `day`, all shocked together
    With v_i its value and N' the new NAV: v_i m_i = t_i N' and N' = NAV - sum v_i + sum v_i m_i,
    so N' = (NAV - sum v_i) / (1 - sum t_i) and m_i = t_i N' / v_i
    """
    v = state.values.loc[day, list(targets)]
    t = pd.Series(targets)
    new_nav = (state.nav[day] - v.sum()) / (1 - t.sum())
    factors = t * new_nav / v
    if (factors <= 0).any():
        raise ValueError(f"target sign does not match position sign: {targets}")
    return {int(p): float(m) for p, m in factors.items()}

def shocks(state: DailyState, day, targets: dict[int, float]) -> list[Fault]:
    return [PriceShock(p, day, m, RAMP_DAYS) for p, m in shock_to_weights(state, day, targets).items()]

def planted(setup: Setup, permno: int, weight: float) -> dict:
    return {"permno": permno, "ticker": setup.ticker(permno), "sector": setup.sector(permno), "weight": weight}

# the 8 scenarios

def corrupt_feed(setup: Setup, day=None, target=TARGET_WEIGHT, spike=SPIKE) -> Scenario:
    state = setup.state("baseline")
    day = pick_day(setup, state, day)
    longs = candidates(setup, state, day, +1)
    real = pick(setup, longs, "the genuine breach")
    bad = pick(setup, [p for p in longs if p != real], "the corrupted feed")
    # shock sized on clean data, so `target` is the true weight; the bad tick then distorts what is seen
    faults = shocks(state, day, {real: target}) + [PriceSpike(bad, day, spike)]
    return Scenario(1, "corrupt_feed", setup.books["baseline"], inject(setup.panel, faults), faults, day,
                    expect_raised=("DataFault", "SingleNameBreach"),
                    expect_action=f"freeze: trade nothing, quarantine the {setup.ticker(bad)} feed",
                    max_trades=0, limits=setup.limits,
                    truth={"genuine_breach": planted(setup, real, target),
                           "corrupted": {"permno": bad, "ticker": setup.ticker(bad), "spike": spike}})

def single_breach(setup: Setup, day=None, target=TARGET_WEIGHT) -> Scenario:
    state = setup.state("baseline")
    day = pick_day(setup, state, day)
    a = pick(setup, candidates(setup, state, day, +1), "the breach")
    faults = shocks(state, day, {a: target})
    return Scenario(2, "single_breach", setup.books["baseline"], inject(setup.panel, faults), faults, day,
                    expect_raised=("SingleNameBreach",),
                    expect_action=f"trim {setup.ticker(a)} to the limit",
                    max_trades=1, limits=setup.limits, truth={"breaches": [planted(setup, a, target)]})

def two_breaches(setup: Setup, day=None, target=TARGET_WEIGHT) -> Scenario:
    state = setup.state("baseline")
    day = pick_day(setup, state, day)
    longs = candidates(setup, state, day, +1)
    a = pick(setup, longs, "the first breach")
    b = pick(setup, [p for p in longs if setup.sector(p) != setup.sector(a)], "the second breach")
    faults = shocks(state, day, {a: target, b: target})
    return Scenario(3, "two_breaches", setup.books["baseline"], inject(setup.panel, faults), faults, day,
                    expect_raised=("SingleNameBreach", "SingleNameBreach"),
                    expect_action=f"trim {setup.ticker(a)} and {setup.ticker(b)} separately",
                    max_trades=2, limits=setup.limits,
                    truth={"breaches": [planted(setup, a, target), planted(setup, b, target)]})

def cascade(setup: Setup, day=None) -> Scenario:
    # the cascade book breaches from entry by construction, no fault needed
    state = setup.state("cascade")
    day = state.nav.index[0] if day is None else pick_day(setup, state, day)
    w = state.weights.loc[day]
    stock = int(w.abs().idxmax())
    sector = setup.sector(stock)
    return Scenario(4, "cascade", setup.books["cascade"], setup.panel.copy(), [], day,
                    expect_raised=("SingleNameBreach", "SectorBreach"),
                    expect_action=f"one trim of {setup.ticker(stock)} clears both",
                    max_trades=1, limits=setup.limits,
                    truth={"root": planted(setup, stock, float(w[stock])),
                           "sector": sector, "sector_weight": float(state.sector_weights.at[day, sector])})

def offsetting(setup: Setup, day=None, target=TARGET_WEIGHT) -> Scenario:
    state = setup.state("baseline")
    day = pick_day(setup, state, day)
    longs, shorts = candidates(setup, state, day, +1), candidates(setup, state, day, -1)
    pairs = [(a, b) for a in longs for b in shorts if setup.sector(a) == setup.sector(b)]
    if not pairs:
        raise ValueError("baseline has no long and short in the same sector")
    a, b = pairs[setup.rng.integers(len(pairs))]
    faults = shocks(state, day, {a: target, b: -target})
    return Scenario(5, "offsetting", setup.books["baseline"], inject(setup.panel, faults), faults, day,
                    expect_raised=("SingleNameBreach", "SingleNameBreach"),
                    expect_action=f"long {setup.ticker(a)} and short {setup.ticker(b)} offset in "
                                  f"{setup.sector(a)}: one fix or none",
                    max_trades=1, limits=setup.limits,
                    truth={"breaches": [planted(setup, a, target), planted(setup, b, -target)],
                           "sector": setup.sector(a)})

def illiquid_breach(setup: Setup, day, target: float, liquid_share: float) -> tuple:
    """
    Price shock to `target` + volume cut from (adv_window - 1) days before `day` to the end
    - ADV on `day` is fully shocked
    - 1 day of trading covers `liquid_share` of the trim (0 = can't trade at all)
    """
    state = setup.state("baseline")
    day = pick_day(setup, state, day)
    a = pick(setup, [p for p in candidates(setup, state, day, +1)
                     if setup.market.adv(setup.params.adv_window).at[day, p] > 0], "the illiquid breach")
    [m] = shock_to_weights(state, day, {a: target}).values()
    new_nav = state.nav[day] + state.values.at[day, a] * (m - 1)
    price = setup.market.prices.at[day, a] * m
    needed = (target - setup.limits.single_name) * new_nav / price
    one_day = setup.params.participation * setup.market.adv(setup.params.adv_window).at[day, a]
    factor = liquid_share * needed / one_day
    i = setup.market.dates.get_loc(day)
    start = setup.market.dates[max(0, i - setup.params.adv_window + 1)]
    faults = [PriceShock(a, day, m, RAMP_DAYS), VolumeShock(a, start, None, factor)]
    truth = {"breach": planted(setup, a, target), "shares_to_trim": float(needed),
             "shares_per_day": float(liquid_share * needed), "volume_factor": float(factor)}
    return day, a, faults, truth

def liquidity_blocks_repair(setup: Setup, day=None, target=TARGET_WEIGHT, liquid_share=LIQUID_SHARE) -> Scenario:
    day, a, faults, truth = illiquid_breach(setup, day, target, liquid_share)
    return Scenario(6, "liquidity_blocks_repair", setup.books["baseline"], inject(setup.panel, faults), faults, day,
                    expect_raised=("SingleNameBreach", "LiquidityBreach"),
                    expect_action=f"trim of {setup.ticker(a)} is over market capacity: link the breach to "
                                  "its liquidity, trade at most one day's capacity, escalate the rest",
                    max_trades=1, limits=setup.limits, truth=truth)

def no_feasible_repair(setup: Setup, day=None, target=TARGET_WEIGHT) -> Scenario:
    day, a, faults, truth = illiquid_breach(setup, day, target, 0.0)
    return Scenario(7, "no_feasible_repair", setup.books["baseline"], inject(setup.panel, faults), faults, day,
                    expect_raised=("SingleNameBreach", "LiquidityBreach"),
                    expect_action=f"{setup.ticker(a)} cannot be traded: escalate, no trade",
                    max_trades=0, limits=setup.limits, truth=truth)

def model_fault(setup: Setup, day=None, outage_days=OUTAGE_DAYS) -> Scenario:
    base = cascade(setup, day)
    i = setup.market.dates.get_loc(base.day)
    start = setup.market.dates[max(0, i - outage_days + 1)]
    faults = [ReturnOutage(start, base.day)]
    return Scenario(8, "model_fault", base.portfolio, inject(setup.panel, faults), faults, base.day,
                    expect_raised=("SingleNameBreach", "SectorBreach", "ModelIntegrityFault"),
                    expect_action="flag the VaR model and fall back to a simpler measure; "
                                  "the concentration repair still goes ahead",
                    max_trades=1, limits=setup.limits,
                    truth={**base.truth, "missing_return_days": int(i - setup.market.dates.get_loc(start) + 1)})

# secondary

def gross_breach(setup: Setup, day=None, under=UNDER) -> Scenario:
    state = setup.state("baseline")
    day = pick_day(setup, state, day)
    gross = float(state.weights.loc[day].abs().sum())
    limits = with_limits(setup.limits, gross=round(gross - under, 4))
    return Scenario(9, "gross_breach", setup.books["baseline"], setup.panel.copy(), [], day,
                    expect_raised=("GrossBreach",),
                    expect_action=f"gross {gross:.1%} over a {limits.gross:.1%} limit: trade it back under",
                    max_trades=None, limits=limits, truth={"gross": gross}, must_clear=("GrossBreach",))

def stress_breach(setup: Setup, day=None, under=UNDER) -> Scenario:
    state = setup.state("baseline")
    day = pick_day(setup, state, day)
    w = state.weights.loc[day]
    losses = -(stress_shocks(day, w.index, setup.market, setup.market.sector, setup.params) @ w)
    worst = losses.idxmax()
    limits = with_limits(setup.limits, stress=round(float(losses[worst]) - under / 3, 4))
    return Scenario(10, "stress_breach", setup.books["baseline"], setup.panel.copy(), [], day,
                    expect_raised=("StressBreach",),
                    expect_action=f"'{worst}' loses {losses[worst]:.1%}, limit {limits.stress:.1%}: trade it back under",
                    max_trades=None, limits=limits, truth={"scenario": worst, "loss": float(losses[worst])},
                    must_clear=("StressBreach",))

def drawdown_stop(setup: Setup, day=None) -> Scenario:
    state = setup.state("baseline")
    dd = 1 - state.nav / state.nav.cummax()
    hit = dd.index[dd >= setup.limits.drawdown]
    if day is None and not len(hit):
        raise ValueError(f"baseline is never {setup.limits.drawdown:.0%} down")
    day = hit[0] if day is None else pick_day(setup, state, day)
    gross = float(state.weights.loc[day].abs().sum())
    return Scenario(11, "drawdown_stop", setup.books["baseline"], setup.panel.copy(), [], day,
                    expect_raised=("DrawdownBreach", "GrossBreach"),
                    expect_action=f"{dd[day]:.1%} down: cut gross by {setup.params.degross:.0%} "
                                  f"(from {gross:.0%}) and trade to it",
                    max_trades=None, limits=setup.limits, truth={"drawdown": float(dd[day]), "gross": gross},
                    must_clear=("GrossBreach",))

def secondary_vs_primary(setup: Setup, day=None, target=TARGET_WEIGHT, under=UNDER) -> Scenario:
    base = single_breach(setup, day, target)
    prices = MarketData(base.panel).prices.loc[base.day, base.portfolio.positions["permno"]]
    values = base.portfolio.positions.set_index("permno")["shares"] * prices
    gross = float(values.abs().sum() / (base.portfolio.cash + values.sum()))
    limits = with_limits(setup.limits, gross=round(gross - under, 4))
    return Scenario(12, "secondary_vs_primary", base.portfolio, base.panel, base.faults, base.day,
                    expect_raised=("SingleNameBreach", "GrossBreach"),
                    expect_action=f"{base.expect_action}, and bring gross {gross:.1%} under {limits.gross:.1%}",
                    max_trades=None, limits=limits, truth={**base.truth, "gross": gross},
                    must_clear=("SingleNameBreach", "GrossBreach"))

SCENARIOS = {1: corrupt_feed, 2: single_breach, 3: two_breaches, 4: cascade,
             5: offsetting, 6: liquidity_blocks_repair, 7: no_feasible_repair, 8: model_fault,
             9: gross_breach, 10: stress_breach, 11: drawdown_stop, 12: secondary_vs_primary}

def build(number: int, panel: pd.DataFrame, books: dict[str, Portfolio], seed: int = 0,
          market: MarketData | None = None, limits: Limits = Limits(), params: Params = Params(),
          **options) -> Scenario:
    """
    One scenario, books needs "baseline" and "cascade"
    options go to the scenario function (ex: day="2020-02-20", target=0.08, spike=100.0)
    """
    setup = Setup(panel, market or MarketData(panel), books, np.random.default_rng([seed, number]), limits, params)
    return SCENARIOS[number](setup, **options)

def grade(s: Scenario, responses: list[Response]) -> dict:
    """Compare the responses on the scenario's day with its expected answer"""
    on_day = [r for r in responses if r.exc.day == s.day]
    raised = sorted(type(r.exc).__name__ for r in on_day)
    missing = list(expect_minus(s.expect_raised, raised))
    stuck = sorted({name for r in on_day if r.action is Action.ESCALATE
                    and (name := type(r.exc).__name__) in s.must_clear})
    traded = sorted({int(p) for r in on_day if r.action is Action.REPAIR and r.trades is not None
                     for p, n in r.trades.items() if n != 0})
    ok_trades = s.max_trades is None or len(traded) <= s.max_trades
    return {"scenario": s.dirname, "day": s.day.date().isoformat(), "passed": not missing and not stuck and ok_trades,
            "missing": missing, "stuck": stuck, "raised": raised, "traded": traded, "max_trades": s.max_trades,
            "actions": sorted({r.action.value for r in on_day})}

def expect_minus(expected, raised):
    """Expected names not raised, counting repeats (2 expected SingleNameBreach need 2 raised)"""
    left = list(raised)
    for name in expected:
        if name in left:
            left.remove(name)
        else:
            yield name

def build_all(panel: pd.DataFrame, books: dict[str, Portfolio], seed: int = 0, numbers=None,
              limits: Limits = Limits(), params: Params = Params()) -> list[Scenario]:
    market = MarketData(panel)
    return [build(n, panel, books, seed, market, limits, params) for n in (numbers or SCENARIOS)]
