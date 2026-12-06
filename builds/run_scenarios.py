"""
Builds the 12 scenarios in memory, runs the rules on each (S3, then S3 + S4) and grades the answer

Pass = every expected exception raised on its day, <= max_trades positions traded that day

To run (after build_portfolios.py, same panel):
1. python builds/run_scenarios.py --panel data/raw/crsp_gfc.csv.gz
OR other seeds / only some scenarios
2. python builds/run_scenarios.py --panel data/raw/crsp_gfc.csv.gz --seed 1 --only 1
OR also write an HTML report (each scenario step by step, per-breach vs S3 vs S3 + S4, whole period on the clean books)
3. python builds/run_scenarios.py --panel data/raw/crsp_gfc.csv.gz --html
"""
import argparse
import warnings
from pathlib import Path
import pandas as pd
from riskunwind import scenarios
from riskunwind.html_report import scenario_report
from riskunwind.market import MarketData
from riskunwind.portfolio import Portfolio
from riskunwind.rules import Book, check

DATA = Path(__file__).resolve().parents[1] / "data"

def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--panel", type=Path, required=True, help="same panel the books were built from")
    ap.add_argument("--portfolios", type=Path, default=DATA / "portfolios",
                    help="folder with baseline.csv and cascade.csv")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--only", type=int, nargs="*", default=None, help="scenario numbers (default: all 12)")
    ap.add_argument("--html", action="store_true", help="write data/reports/scenarios_<panel>.html")
    a = ap.parse_args()

    books = {k: Portfolio.from_csv(a.portfolios / f"{k}.csv") for k in ("baseline", "cascade")}
    panel = pd.read_csv(a.panel, parse_dates=["date"])
    warnings.simplefilter("ignore", UserWarning)  # delisted-stock warnings, already in the risk report
    built = scenarios.build_all(panel, books, a.seed, a.only)
    passed = solved = 0
    for s in built:
        book = Book(s.portfolio, s.market(), s.limits)
        g, g4 = scenarios.grade(s, check(book)), scenarios.grade(s, check(book, solver=True, days=[s.day]))
        passed += g["passed"]
        solved += g4["passed"]
        print(f"{'PASS' if g['passed'] else 'FAIL'}  {g['scenario']:26s} {g['day']}  "
              f"actions {'/'.join(g['actions']) or '-'}  traded {len(g['traded'])} (max {g['max_trades']})"
              + (f"  missing {', '.join(g['missing'])}" if g["missing"] else "")
              + f"  | S3 + S4 {'PASS' if g4['passed'] else 'FAIL'} traded {len(g4['traded'])}")
        print(f"      expected: {s.expect_action}")
    print(f"{passed} passed, {solved} with S3 + S4")

    if a.html:
        tag = a.panel.name.split(".")[0].removeprefix("crsp_")
        everything = {p.stem: Portfolio.from_csv(p) for p in sorted(a.portfolios.glob("*.csv"))}
        out = DATA / "reports" / f"scenarios_{tag}.html"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(scenario_report(built, MarketData(panel), everything,
                                       f"Scenarios on {tag.upper()}, seed {a.seed}"))
        print(f"wrote {out}")


if __name__ == "__main__":
    main()
