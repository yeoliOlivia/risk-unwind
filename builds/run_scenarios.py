"""
Builds the 8 scenarios in memory, runs the rules on each and grades the answer

A scenario passes when every expected exception is raised on its day and no more than
max_trades positions are traded that day.

To run (after build_portfolios.py, same panel):
1. python builds/run_scenarios.py --panel data/raw/crsp_gfc.csv.gz
OR other seeds / only some scenarios
2. python builds/run_scenarios.py --panel data/raw/crsp_gfc.csv.gz --seed 1 --only 1
"""
import argparse
import warnings
from pathlib import Path
import pandas as pd
from riskunwind import scenarios
from riskunwind.portfolio import Portfolio
from riskunwind.rules import Book, check

DATA = Path(__file__).resolve().parents[1] / "data"

def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--panel", type=Path, required=True, help="same panel the books were built from")
    ap.add_argument("--portfolios", type=Path, default=DATA / "portfolios",
                    help="folder with baseline.csv and cascade.csv")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--only", type=int, nargs="*", default=None, help="scenario numbers (default: all 8)")
    a = ap.parse_args()

    books = {k: Portfolio.from_csv(a.portfolios / f"{k}.csv") for k in ("baseline", "cascade")}
    panel = pd.read_csv(a.panel, parse_dates=["date"])
    warnings.simplefilter("ignore", UserWarning)  # delisted-stock warnings, already in the risk report
    passed = 0
    for s in scenarios.build_all(panel, books, a.seed, a.only):
        g = scenarios.grade(s, check(Book(s.portfolio, s.market(), s.limits)))
        passed += g["passed"]
        print(f"{'PASS' if g['passed'] else 'FAIL'}  {g['scenario']:26s} {g['day']}  "
              f"actions {'/'.join(g['actions']) or '-'}  traded {len(g['traded'])} (max {g['max_trades']})"
              + (f"  missing {', '.join(g['missing'])}" if g["missing"] else ""))
        print(f"      expected: {s.expect_action}")
    print(f"{passed} passed")


if __name__ == "__main__":
    main()
