"""
S3 step 1: netting
- recompute concentration with offsetting breaches combined, drop the ones that disappear
- runs after detect, before handle, so handlers never see breaches that aren't real

What nets:
- 2 SingleNameBreaches on the same day, same sector, opposite sides (long over + short over)
- pair exposure = long weight + short weight (signed)
- |pair| <= single-name limit --> both netted, no trade
- |pair| > limit --> the bigger leg keeps its breach (one fix), the smaller leg is netted

What doesn't (already net when measured):
- SectorBreach: sector weight is longs - shorts
- VarBreach: VaR uses the whole book's P&L
- LiquidityBreach: days to sell one position, a short can't make a long easier to sell

Assumptions:
- Same sector = a hedge. Sectors come from SIC codes, there is no correlation check
- Only breaches net with breaches, a short under the limit doesn't offset a long over it
- Pairs are matched biggest long with biggest short, within each sector
- Netted breaches stay in the output (Action.NET), so detection counts don't change

Note: This file's desctiption above is edited with the help of Claude Opus.
"""
from __future__ import annotations
from dataclasses import dataclass
import pandas as pd
from riskunwind.exceptions import Action, Response, RiskException, SingleNameBreach

@dataclass(frozen=True)
class Offset:
    day: pd.Timestamp
    sector: str
    long: str       # tickers
    short: str
    net: float      # long weight + short weight
    limit: float

    @property
    def cleared(self) -> bool:
        return abs(self.net) <= self.limit

    @property
    def kept(self) -> str | None:
        """Ticker whose breach survives, None if both cleared"""
        return None if self.cleared else (self.long if self.net > 0 else self.short)

def find_offsets(excs: list[RiskException], book) -> list[Offset]:
    """Opposite-side single-name breaches in the same sector on the same day"""
    rows = []
    for e in excs:
        if isinstance(e, SingleNameBreach):
            permno = book.permno[e.subject]
            rows.append({"day": e.day, "ticker": e.subject, "sector": book.sector[permno],
                         "weight": book.state.weights.at[e.day, permno], "limit": e.limit})
    if not rows:
        return []
    found = []
    for (day, sector), g in pd.DataFrame(rows).groupby(["day", "sector"], sort=False):
        longs = g[g["weight"] > 0].sort_values("weight", ascending=False)
        shorts = g[g["weight"] < 0].sort_values("weight")
        for (_, lo), (_, sh) in zip(longs.iterrows(), shorts.iterrows()):
            found.append(Offset(day, sector, lo["ticker"], sh["ticker"],
                                lo["weight"] + sh["weight"], lo["limit"]))
    return found

def net(excs: list[RiskException], book) -> tuple[list[RiskException], list[Response]]:
    """Split detected exceptions into (still to handle, netted as Action.NET responses)"""
    netted = {}
    for o in find_offsets(excs, book):
        for ticker, other in [(o.long, o.short), (o.short, o.long)]:
            if ticker != o.kept:
                netted[(o.day, ticker)] = (f"offset by {other} in {o.sector}: pair net {o.net:+.1%}"
                                           f" vs limit {o.limit:.0%}")
    keep, done = [], []
    for e in excs:
        reason = netted.get((e.day, e.subject)) if isinstance(e, SingleNameBreach) else None
        if reason:
            done.append(Response(e, Action.NET, reason))
        else:
            keep.append(e)
    return keep, done
