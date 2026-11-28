"""
Takes in panel to reshape into matrices:
- 1 row per day, 1 col per stock

Cleaning done here so every downstream module sees the same numbers:
- Splits: prices and volumes are put on each stock's first-day share basis, so a
  2-for-1 split does not look like a 50% loss. Uses CRSP cfacpr/cfacshr when the
  panel has them, otherwise infers splits from price jumps that ret does not explain.
- Missing prices: after a stock's first price, gaps are filled with the last price
  (stale). That includes stocks that stop trading for good (delisted, e.g. Lehman in
  Sept 2008): they are held at their last price. Volume on stale days is 0, so the
  position shows up as impossible to liquidate. Delisting returns are not applied.
"""
from __future__ import annotations
import warnings
from pathlib import Path
import numpy as np
import pandas as pd
from riskunwind.crsp_data import COLS
from riskunwind.config import sic_to_sector

# |log(price ratio / (1 + ret))| above this counts as a split (about +/-22%)
SPLIT_TOLERANCE = 0.2

def infer_split_factor(prices: pd.DataFrame, returns: pd.DataFrame) -> pd.DataFrame:
    """
    Cumulative factor (1 on each stock's first day) such that price / factor is
    split-adjusted. Each day: factor jumps by (price change) / (1 + ret) when that
    ratio is far from 1. Days with no ret or no price are skipped.
    """
    ratio = (prices / prices.shift()) / (1 + returns)  # NaN unless both days traded
    jump = ratio.where(np.log(ratio).abs() > SPLIT_TOLERANCE)
    return jump.fillna(1.0).cumprod()


def unexplained_jump(prices: pd.DataFrame, returns: pd.DataFrame, days: pd.DataFrame) -> float:
    """Median |log(price change / (1 + ret))| over the `days` mask: ~0 when prices match ret"""
    gap = np.log((prices / prices.shift()) / (1 + returns)).abs()
    return float(gap[days].stack().median())


def rebased(factor: pd.DataFrame) -> pd.DataFrame:
    """Fill gaps and divide by each stock's first factor, so day 1 = 1"""
    factor = factor.ffill().bfill().fillna(1.0)
    return factor / factor.iloc[0]


class MarketData:
    def __init__(self, panel: pd.DataFrame):
        missing = [c for c in COLS if c not in panel.columns]
        if missing:
            raise ValueError(f"panel is missing columns {missing}")

        def wide(col):
            return panel.pivot(index="date", columns="permno", values=col).sort_index()

        raw_prices = wide("price")
        raw_prices = raw_prices.where(raw_prices > 0)  # 0 / negative = no price
        self.returns = wide("ret")
        raw_volume = wide("volume")

        # split factors, CRSP convention: adjusted price = price / cfacpr
        if "cfacpr" in panel.columns and panel["cfacpr"].notna().any():
            price_factor = rebased(wide("cfacpr"))
            share_factor = rebased(wide("cfacshr")) if "cfacshr" in panel.columns else price_factor
            self.split_source = "crsp"
            changed = price_factor.ne(price_factor.shift()) & price_factor.shift().notna()
            if changed.any().any():
                before = unexplained_jump(raw_prices, self.returns, changed)
                after = unexplained_jump(raw_prices / price_factor, self.returns, changed)
                if after > before:
                    warnings.warn(f"cfacpr adjustment makes split days worse ({before:.2f} -> {after:.2f}); "
                                  "check the factor convention in crsp_data.py")
        else:
            price_factor = rebased(infer_split_factor(raw_prices, self.returns))
            share_factor = price_factor
            self.split_source = "inferred"
        self.split_factor = price_factor
        adj_prices = raw_prices / price_factor
        adj_volume = raw_volume * share_factor

        # fill gaps after first price; mark them stale and give them 0 volume
        self.traded = adj_prices.notna()
        self.prices = adj_prices.ffill()
        self.stale = self.prices.notna() & ~self.traded
        self.volume = adj_volume.mask(self.stale, 0.0)

        # last real price per stock; stocks whose last price is before the panel ends
        self.last_trade = self.traded.apply(lambda c: c[c].index.max())
        self.delisted = self.last_trade[self.last_trade < self.dates[-1]]

        # recent ticker and SIC for each stock
        latest = panel.sort_values("date").groupby("permno").last()
        self.ticker = latest["ticker"]
        self.sector = latest["siccd"].map(sic_to_sector)

    @classmethod
    def from_csv(cls, path: str | Path) -> MarketData:
        return cls(pd.read_csv(path, parse_dates=["date"]))

    @property
    def dates(self) -> pd.DatetimeIndex:
        return self.prices.index

    def trading_day_on_or_after(self, day) -> pd.Timestamp:
        """First trading day on or after `day` (weekend -> Monday)"""
        later = self.dates[self.dates >= pd.Timestamp(day)]
        if later.empty:
            raise ValueError(f"no trading day on or after {pd.Timestamp(day).date()}")
        return later[0]

    def adv(self, window: int) -> pd.DataFrame:
        """Average daily volume (shares) over the last `window` days, including today"""
        return self.volume.rolling(window, min_periods=window).mean()
