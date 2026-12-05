"""
S0 fault injection: 
break the input data on purpose so the right answer is known

- Each fault takes the raw panel (CRSP columns, 1 row per date x permno) 
- Returns a changed copy
- Faults run before MarketData, so a faulted panel goes through the same cleaning (splits, stale prices) as real data

Two kinds:
- genuine: a real market event the system should act on (price move, volume dries up)
- corrupt: bad data the system should not trade on (bad tick, frozen price, cut feed, missing returns)

Assumptions:
- Price faults scale ret by the same factor as the price, so a fault never looks like a
  split to MarketData, and dividends already in ret are kept
- Day ranges are inclusive
- end=None means to the last day of the panel
- Faults applied in list order
- `scenarios.py` picks targets and days with a seeded RNG
"""
from __future__ import annotations
from dataclasses import asdict, dataclass, fields
from typing import ClassVar
import numpy as np
import pandas as pd

def _ts(day) -> pd.Timestamp | None:
    return None if day is None else pd.Timestamp(day)

def _in_window(dates: pd.Series, start, end) -> pd.Series:
    """start <= date <= end, end=None means no upper bound"""
    keep = dates >= _ts(start)
    if end is not None:
        keep &= dates <= _ts(end)
    return keep

def _stock_rows(panel: pd.DataFrame, permno: int) -> pd.DataFrame:
    rows = panel[panel["permno"] == permno].sort_values("date")
    if rows.empty:
        raise ValueError(f"permno {permno} is not in the panel")
    return rows

def scale_price(panel: pd.DataFrame, permno: int, factor: pd.Series) -> pd.DataFrame:
    """
    Multiply one stock's price by factor (indexed by date, 1 where missing)
    ret is changed to match: (1 + ret) * factor today / factor yesterday
    """
    out = panel.copy()
    rows = _stock_rows(out, permno)
    k = rows["date"].map(factor).fillna(1.0)
    k_prev = k.shift(fill_value=1.0)
    out.loc[rows.index, "price"] = rows["price"] * k
    out.loc[rows.index, "ret"] = (1 + rows["ret"]) * k / k_prev - 1
    return out

@dataclass(frozen=True)
class Fault:
    genuine: ClassVar[bool]

    def apply(self, panel: pd.DataFrame) -> pd.DataFrame:
        raise NotImplementedError

    def describe(self) -> dict:
        """JSON-ready record of the fault (dates as ISO strings)"""
        out = {"fault": type(self).__name__, "genuine": self.genuine}
        for k, v in asdict(self).items():
            if isinstance(v, pd.Timestamp):
                v = v.date().isoformat()
            elif isinstance(v, tuple):
                v = list(v)
            out[k] = v
        return out

@dataclass(frozen=True)
class PriceShock(Fault):
    """
    Genuine move: price reaches `factor` x its real level on `day` and stays there.
    days > 1 spreads the move evenly (in log terms) over the `days` trading days ending
    on `day`, so no single day's return looks like a bad print.
    """
    genuine: ClassVar[bool] = True
    permno: int
    day: pd.Timestamp
    factor: float
    days: int = 1

    def apply(self, panel):
        dates = _stock_rows(panel, self.permno)["date"].reset_index(drop=True)
        ramp = dates[dates <= _ts(self.day)].tail(self.days)
        k = pd.Series(np.where(dates > _ts(self.day), self.factor, 1.0), index=dates.values)
        steps = np.arange(1, len(ramp) + 1) / len(ramp)
        k[ramp.values] = self.factor ** steps
        return scale_price(panel, self.permno, k)

@dataclass(frozen=True)
class PriceSpike(Fault):
    """Bad tick: price is multiplied by `factor` for `days` trading days, then snaps back"""
    genuine: ClassVar[bool] = False
    permno: int
    day: pd.Timestamp
    factor: float = 10.0  # decimal-place error
    days: int = 1

    def apply(self, panel):
        dates = _stock_rows(panel, self.permno)["date"]
        hit = dates[dates >= _ts(self.day)].head(self.days)
        k = pd.Series(np.where(dates.isin(hit), self.factor, 1.0), index=dates.values)
        return scale_price(panel, self.permno, k)

@dataclass(frozen=True)
class FrozenPrice(Fault):
    """
    Stuck feed: price repeats the last value before `start`, ret is 0, volume still prints.
    Unlike a cut feed, MarketData does not mark these days stale.
    """
    genuine: ClassVar[bool] = False
    permno: int
    start: pd.Timestamp
    end: pd.Timestamp | None = None

    def apply(self, panel):
        rows = _stock_rows(panel, self.permno)
        frozen = _in_window(rows["date"], self.start, self.end)
        before = rows.loc[(rows["date"] < _ts(self.start)) & rows["price"].notna(), "price"]
        if before.empty:
            raise ValueError(f"permno {self.permno} has no price before {_ts(self.start).date()} to freeze at")
        k = (before.iloc[-1] / rows["price"]).where(frozen)
        out = scale_price(panel, self.permno, pd.Series(k.values, index=rows["date"].values))
        out.loc[rows.index[frozen.values], "ret"] = 0.0
        return out

@dataclass(frozen=True)
class FeedOutage(Fault):
    """Cut feed: price, ret and volume missing. MarketData holds the last price and marks it stale"""
    genuine: ClassVar[bool] = False
    start: pd.Timestamp
    end: pd.Timestamp | None = None
    permnos: tuple[int, ...] = ()  # empty = every stock

    def apply(self, panel):
        out = panel.copy()
        hit = _in_window(out["date"], self.start, self.end)
        if self.permnos:
            hit &= out["permno"].isin(self.permnos)
        out.loc[hit, ["price", "ret", "volume"]] = np.nan
        return out

@dataclass(frozen=True)
class ReturnOutage(Fault):
    """
    Return history missing, prices fine. Positions still value correctly, but the
    VaR model reads missing returns as 0 and understates risk (a model input fault).
    """
    genuine: ClassVar[bool] = False
    start: pd.Timestamp
    end: pd.Timestamp | None = None
    permnos: tuple[int, ...] = ()  # empty = every stock

    def apply(self, panel):
        out = panel.copy()
        hit = _in_window(out["date"], self.start, self.end)
        if self.permnos:
            hit &= out["permno"].isin(self.permnos)
        out.loc[hit, "ret"] = np.nan
        return out

@dataclass(frozen=True)
class VolumeShock(Fault):
    """Genuine liquidity drought: volume multiplied by `factor` (0 = nobody trades it)"""
    genuine: ClassVar[bool] = True
    permno: int
    start: pd.Timestamp
    end: pd.Timestamp | None = None
    factor: float = 0.0

    def apply(self, panel):
        out = panel.copy()
        hit = (out["permno"] == self.permno) & _in_window(out["date"], self.start, self.end)
        out.loc[hit, "volume"] = out.loc[hit, "volume"] * self.factor
        return out

FAULTS = {cls.__name__: cls for cls in (PriceShock, PriceSpike, FrozenPrice, FeedOutage, ReturnOutage, VolumeShock)}

def inject(panel: pd.DataFrame, faults) -> pd.DataFrame:
    """Apply faults in order to a copy of the panel"""
    out = panel.copy()
    for fault in faults:
        out = fault.apply(out)
    return out

def fault_from_dict(record: dict) -> Fault:
    """Inverse of Fault.describe()"""
    cls = FAULTS[record["fault"]]
    kwargs = {}
    for f in fields(cls):
        v = record.get(f.name)
        if f.name in ("day", "start", "end"):
            v = _ts(v)
        elif f.name == "permnos":
            v = tuple(int(p) for p in v)
        elif f.name == "permno":
            v = int(v)
        kwargs[f.name] = v
    return cls(**kwargs)
