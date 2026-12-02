"""
Builds the 8 evaluation scenarios (S0 fault injection) into data/scenarios/<panel>/

Each scenario folder has the faulted panel, the portfolio and scenario.json (faults,
grading day, expected exceptions and action, planted facts). Load one with
riskunwind.scenarios.Scenario.load(folder).

To run (after build_portfolios.py, same panel):
1. python builds/make_scenarios.py --panel data/raw/crsp_gfc.csv.gz
OR another seed / only some scenarios
2. python builds/make_scenarios.py --panel data/raw/crsp_gfc.csv.gz --seed 1 --only 1 4 8
"""
import argparse
import json
from pathlib import Path
from riskunwind import scenarios
from riskunwind.portfolio import Portfolio
import pandas as pd

DATA = Path(__file__).resolve().parents[1] / "data"

def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--panel", type=Path, required=True, help="same panel the books were built from")
    ap.add_argument("--portfolios", type=Path, default=DATA / "portfolios",
                    help="folder with baseline.csv and cascade.csv")
    ap.add_argument("--seed", type=int, default=0, help="same seed gives the same scenarios")
    ap.add_argument("--only", type=int, nargs="*", default=None, help="scenario numbers (default: all 8)")
    ap.add_argument("--out-dir", type=Path, default=None, help="default: data/scenarios/<panel name>")
    a = ap.parse_args()

    books = {}
    for kind in ("baseline", "cascade"):
        path = a.portfolios / f"{kind}.csv"
        if not path.exists():
            raise SystemExit(f"{path} not found, run builds/build_portfolios.py first")
        books[kind] = Portfolio.from_csv(path)

    panel = pd.read_csv(a.panel, parse_dates=["date"])
    tag = a.panel.name.split(".")[0].removeprefix("crsp_")
    out_dir = a.out_dir or DATA / "scenarios" / tag
    for s in scenarios.build_all(panel, books, a.seed, a.only):
        path = s.save(out_dir)
        faults = ", ".join(f["fault"] for f in s.to_dict()["faults"]) or "none"
        print(f"{s.number} {s.name:24s} {s.day.date()} | faults: {faults}\n"
              f"  expect {', '.join(s.expect_raised)} -> {s.expect_action}\n"
              f"  truth {json.dumps(s.truth, default=str)}\n  wrote {path}")


if __name__ == "__main__":
    main()
