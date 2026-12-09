"""
Generates a one-file HTML risk report for one portfolio
- NAV headline and chart
- key risk statistics vs limits
- limit charts, breaches, daily table

Charts are matplotlib PNGs embedded in the page (no extra files)
"""
from __future__ import annotations
import base64
import io
import re
import matplotlib.dates as mdates
import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from matplotlib.ticker import FuncFormatter, PercentFormatter
from riskunwind.config import Limits, Params
from riskunwind.market import MarketData
from riskunwind.metrics import daily_metrics
from riskunwind.portfolio import Portfolio
from riskunwind.report import LIMITED, OTHER, format_to_report as fmt, runs
from riskunwind.state import daily_state

SHOW_DAYS = 10  # daily rows shown before "Show all"

INK, MUTED, RULE = "#0f0f14", "#5b636a", "#e0e4e9"
RED, GREEN, LINE = "#eb0f29", "#008a3c", "#2c2c2c"
SMALL_WORDS = {"a", "an", "and", "of", "the", "to", "vs", "per"}

def title(text: str) -> str:
    """Title Case, small words stay lower"""
    words = text.split()
    return " ".join(w if (i and w.lower() in SMALL_WORDS) or not w[0].isalpha() else w[0].upper() + w[1:]
                    for i, w in enumerate(words))

def day_str(d: pd.Timestamp, year: bool = False) -> str:
    return f"{d:%b} {d.day}" + (f", {d.year}" if year else "")

def to_png(fig: Figure) -> str:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=170, bbox_inches="tight", facecolor="white")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()

def flat_axes(ax, yfmt) -> None:
    """No box, y axis on the right, dotted grid"""
    for side in ("top", "left", "right"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(RULE)
    ax.yaxis.tick_right()
    ax.tick_params(length=0, pad=6, colors=MUTED, labelsize=8.5)
    ax.grid(axis="y", color=RULE, lw=0.7, ls=(0, (2, 2)))
    ax.set_axisbelow(True)
    ax.yaxis.set_major_formatter(yfmt)
    ax.xaxis.set_major_locator(mdates.WeekdayLocator(byweekday=0, interval=2))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: day_str(mdates.num2date(x))))

def nav_chart(m: pd.DataFrame) -> str:
    nav = m["nav"] / 1e6
    color = GREEN if nav.iloc[-1] >= nav.iloc[0] else RED
    floor = nav.min() * 0.98
    fig = Figure(figsize=(9.6, 3.2))
    ax = fig.subplots()
    ax.plot(nav.index, nav, color=color, lw=1.4)
    ax.fill_between(nav.index, nav, floor, color=color, alpha=0.07, lw=0)
    ax.axhline(nav.iloc[0], color=MUTED, lw=0.8, ls=(0, (1, 2)))  # starting NAV
    ax.set_ylim(floor, nav.max() * 1.01)
    ax.set_xlim(nav.index[0], nav.index[-1])
    flat_axes(ax, FuncFormatter(lambda v, _: f"{v:.2f}M"))
    return to_png(fig)

def limits_chart(m: pd.DataFrame, limits: Limits) -> str:
    """2x2: each limited metric, red line = limit, shaded = days over"""
    fig = Figure(figsize=(9.6, 5.2))
    axes = fig.subplots(2, 2, sharex=True)
    for ax, (col, label, field) in zip(axes.flat, LIMITED):
        limit, s = getattr(limits, field), m[col]
        for days in runs(s > limit):
            half = pd.Timedelta(hours=12)
            ax.axvspan(days[0] - half, days[-1] + half, color=RED, alpha=0.08, lw=0)
        # delisted names have infinite days to liquidate: draw them at the top edge
        top = max(s[np.isfinite(s)].max(), limit) * 1.18 if np.isfinite(s).any() else limit * 1.18
        ax.plot(s.index, s.clip(upper=top), color=LINE, lw=1.1)
        ax.axhline(limit, color=RED, lw=0.9)
        ax.set_ylim(0, top)
        ax.set_xlim(m.index[0], m.index[-1])
        ax.set_title(title(label), loc="left", fontsize=10, color=INK, fontweight="bold", pad=6)
        days_fmt = FuncFormatter(lambda v, _: f"{v:.0f}d")
        flat_axes(ax, days_fmt if col == "days_to_liquidate" else PercentFormatter(1.0, decimals=None))
    fig.tight_layout(w_pad=3, h_pad=2.5)
    return to_png(fig)

def html_report(portfolio: Portfolio, market: MarketData,
                limits: Limits = Limits(), params: Params = Params()) -> str:
    m = daily_metrics(portfolio, market, params)
    state = daily_state(portfolio, market)

    def driver(col: str, day) -> str:
        if col == "max_name":
            return market.ticker[state.weights.loc[day].abs().idxmax()]
        if col == "max_sector":
            return state.sector_weights.loc[day].abs().idxmax()
        return "-"

    # key stats: limited metrics (latest / limit, days over), then the rest
    stats = []
    for col, label, field in LIMITED:
        limit, latest = getattr(limits, field), m[col].iloc[-1]
        n_over = int((m[col] > limit).sum())
        red = " class=neg" if latest > limit else ""
        stats.append((label, f"<span{red}>{fmt(col, latest)}</span> <span class=lim>/ {fmt(col, limit)}</span>"))
        stats.append((f"{label}: days over", f"<span{' class=neg' if n_over else ''}>{n_over} / {len(m)}</span>"))
    for col, label in OTHER:
        stats.append((label, fmt(col, m[col].iloc[-1])))
    worst_dd = m["drawdown"].idxmax()
    stats.append(("Worst drawdown", f"{m['drawdown'].max():.1%} <span class=lim>{day_str(worst_dd)}</span>"))
    shares = portfolio.positions["shares"]
    stats.append(("Positions", f"{(shares > 0).sum()} long / {(shares < 0).sum()} short"))
    half = (len(stats) + 1) // 2
    stat_cols = ["".join(f"<tr><td>{a}</td><td class=v>{b}</td></tr>" for a, b in part)
                 for part in (stats[:half], stats[half:])]

    breach_rows = ""
    for col, label, field in LIMITED:
        for days in runs(m[col] > getattr(limits, field)):
            worst = m.loc[days, col].idxmax()
            dates = day_str(days[0]) + (f" – {day_str(days[-1])}" if len(days) > 1 else "")
            breach_rows += (f"<tr><td>{label}</td><td>{dates}</td><td class=n>{len(days)}</td>"
                            f"<td class='n neg'>{fmt(col, m.at[worst, col])}</td><td>{driver(col, worst)}</td></tr>")
    breach_rows = breach_rows or "<tr><td colspan=5>None</td></tr>"

    # daily table, newest first; rows past SHOW_DAYS hidden until "Show all"
    daily = m.assign(change=m["nav"].pct_change().fillna(0.0)).iloc[::-1]
    daily_rows = ""
    for i, (day, r) in enumerate(daily.iterrows()):
        hidden = " class=more" if i >= SHOW_DAYS else ""
        sign = "neg" if r["change"] < 0 else "pos"
        daily_rows += (f"<tr{hidden}><td>{day_str(day, year=True)}</td><td class=n>{r['nav']:,.0f}</td>"
                       f"<td class='n {sign}'>{r['change']:+.2%}</td><td class=n>{r['gross']:.1%}</td>"
                       f"<td class=n>{r['net']:.1%}</td><td class=n>{fmt('var', r['var'])}</td>"
                       f"<td class=n>{r['drawdown']:.1%}</td></tr>")
    show_all = f"Show all {len(m)} days"
    button = (f"<button id=more onclick=\"document.body.classList.toggle('all');"
              f"this.textContent=document.body.classList.contains('all')?'Show less':'{show_all}'\">{show_all}</button>"
              if len(m) > SHOW_DAYS else "")

    nav0, nav1 = m["nav"].iloc[0], m["nav"].iloc[-1]
    up = "pos" if nav1 >= nav0 else "neg"
    name = title(portfolio.name)
    return f"""<!doctype html>
<html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>{name} Risk</title>
<style>{CSS}</style></head>
<body><main id="top">
<div class="crumb">Long/short equity ; ${portfolio.capital / 1e6:,.0f}M ; {len(portfolio.positions)} positions</div>
<h1>{name}</h1>
<div><span class="px">${nav1:,.0f}</span><span class="chg {up}">{nav1 - nav0:+,.0f} ({nav1 / nav0 - 1:+.2%})</span></div>
<div class="asof">NAV as of {day_str(m.index[-1], year=True)} ; since entry {day_str(m.index[0], year=True)}</div>
<nav><a class="on" href="#top">Summary</a><a href="#limits">Limits</a><a href="#breaches">Breaches</a><a href="#daily">Daily</a></nav>
<img src="{nav_chart(m)}" alt="NAV since entry">
<h2>Key Risk Statistics</h2>
<div class="stats"><table>{stat_cols[0]}</table><table>{stat_cols[1]}</table></div>
<h2 id="limits">Limits</h2>
<img src="{limits_chart(m, limits)}" alt="Limited metrics over time; red line is the limit, shaded days are over it">
<h2 id="breaches">Breaches</h2>
<div class="scroll"><table class="grid"><tr><th>Limit</th><th>Dates</th><th class=n>Days</th><th class=n>Worst</th><th>Driver</th></tr>{breach_rows}</table></div>
<h2 id="daily">Daily</h2>
<div class="scroll"><table class="grid"><tr><th>Date</th><th class=n>NAV</th><th class=n>Change</th><th class=n>Gross</th><th class=n>Net</th><th class=n>VaR</th><th class=n>Drawdown</th></tr>{daily_rows}</table></div>
{button}
<div class="foot">Values in % are fractions of NAV. VaR and shortfall: 1-day, {params.var_confidence:.0%}, historical.
Liquidity: at most {params.participation:.0%} of average daily volume.</div>
</main></body></html>
"""

CSS = f"""
*{{border-radius:0;box-sizing:border-box}}
body{{margin:0;background:#fff;color:{INK};font:13px/1.4 Helvetica,Arial,sans-serif}}
main{{max-width:1000px;margin:0 auto;padding:20px 16px 40px}}
.crumb{{color:{MUTED};font-size:12px}}
h1{{font-size:24px;font-weight:700;margin:2px 0 10px}}
h2{{font-size:16px;font-weight:700;margin:26px 0 6px}}
.px{{font-size:34px;font-weight:700;letter-spacing:-.5px}}
.chg{{font-size:20px;font-weight:600;margin-left:8px}}
.asof{{color:{MUTED};font-size:12px;margin:2px 0 14px}}
.neg{{color:{RED}}} .pos{{color:{GREEN}}} .lim{{color:{MUTED};font-weight:400}}
nav{{border-bottom:1px solid {RULE};margin-bottom:12px}}
nav a{{display:inline-block;padding:8px 0;margin-right:22px;color:{MUTED};font-weight:600;text-decoration:none}}
nav a.on{{color:{INK};border-bottom:3px solid {INK}}}
img{{width:100%;height:auto;display:block}}
.stats{{display:grid;grid-template-columns:1fr 1fr;column-gap:40px}}
@media(max-width:640px){{.stats{{grid-template-columns:1fr}}}}
table{{border-collapse:collapse;width:100%}}
td,th{{padding:7px 0;border-bottom:1px solid {RULE};white-space:nowrap}}
.stats td{{color:{MUTED}}} .stats td.v{{text-align:right;color:{INK};font-weight:700}}
.grid th{{font-size:11px;color:{MUTED};font-weight:400;text-align:left;text-transform:uppercase}}
.grid th.n,.grid td.n{{text-align:right;font-variant-numeric:tabular-nums}}
.grid td+td,.grid th+th{{padding-left:14px}}
.scroll{{overflow-x:auto}}
tr.more{{display:none}} body.all tr.more{{display:table-row}}
#more{{margin-top:10px;background:#fff;border:1px solid {INK};color:{INK};font:600 12px Helvetica,Arial,sans-serif;padding:7px 14px;cursor:pointer}}
#more:hover{{background:{INK};color:#fff}}
.foot{{color:{MUTED};font-size:11px;margin-top:18px}}
"""

# scenario report: how each scenario goes through the pipeline, per-breach baseline vs S3 vs S3 + S4

BEFORE, BASE, JOINT = "#a5aab1", "#7c8ca8", "#12366a"   # gray / orange / blue
WINDOW = (40, 10)   # trading days shown before / after the graded day

def repairs(responses) -> pd.Series:
    """permno -> total shares traded by the REPAIR responses"""
    total = pd.Series(dtype=float)
    for r in responses:
        if r.action.value == "repair":
            total = total.add(r.trades, fill_value=0)
    return total[total != 0]

def dollars(trades: pd.Series, market: MarketData, day) -> float:
    return float((trades.abs() * market.prices.loc[day, trades.index]).sum()) if len(trades) else 0.0

def trade_text(trades: pd.Series | None, market: MarketData) -> str:
    if trades is None or not len(trades):
        return ""
    return ", ".join(f"{'buy' if n > 0 else 'sell'} {abs(int(n)):,} {market.ticker[p]}" for p, n in trades.items())

def window_index(index: pd.DatetimeIndex, day) -> pd.DatetimeIndex:
    i = index.get_loc(day)
    return index[max(0, i - WINDOW[0]): i + WINDOW[1] + 1]

def small_axes(ax, yfmt, label: str) -> None:
    flat_axes(ax, yfmt)
    ax.xaxis.set_major_locator(mdates.WeekdayLocator(byweekday=0, interval=3))
    ax.set_title(label, loc="left", fontsize=9, color=INK, fontweight="bold")

def injection_chart(s, clean: MarketData, faulted: MarketData, book) -> str | None:
    """What the fault did: clean vs faulted price, average volume or VaR around the graded day"""
    panels = []
    for f in s.faults:
        kind = type(f).__name__
        if kind in ("PriceShock", "PriceSpike", "FrozenPrice"):
            p = f.permno
            panels.append((f"{clean.ticker[p]} price ({kind})", clean.prices[p], faulted.prices[p],
                           FuncFormatter(lambda v, _: f"${v:,.0f}")))
        elif kind == "VolumeShock":
            p, w = f.permno, book.params.adv_window
            panels.append((f"{clean.ticker[p]} {w}-day avg volume (VolumeShock)", clean.adv(w)[p], faulted.adv(w)[p],
                           FuncFormatter(lambda v, _: f"{v / 1e6:.1f}M" if v >= 1e5 else f"{v:,.0f}")))
        elif kind == "ReturnOutage":  # VaR only exists from entry, so the window starts there
            from riskunwind.metrics import historical_var
            days = window_index(book.state.nav.index, s.day)
            clean_var = historical_var(daily_state(s.portfolio, clean), clean).reindex(days)
            panels.append(("Book 1-day VaR (ReturnOutage)", clean_var, book.metrics["var"].reindex(days),
                           PercentFormatter(1.0, decimals=2)))
    seen, unique = set(), []
    for p in panels:  # one panel per title
        if p[0] not in seen:
            seen.add(p[0])
            unique.append(p)
    if not unique:
        return None
    fig = Figure(figsize=(9.6, 2.5))
    axes = fig.subplots(1, len(unique), squeeze=False)[0]
    for ax, (label, before, after, yfmt) in zip(axes, unique):
        days = window_index(before.index, s.day)
        ax.plot(days, before.reindex(days), color=BEFORE, lw=2, label="clean data")
        ax.plot(days, after.reindex(days), color=JOINT, lw=2, label="with fault")
        ax.axvline(s.day, color=MUTED, lw=0.8, ls=(0, (1, 2)))
        small_axes(ax, yfmt, label)
    axes[0].legend(frameon=False, fontsize=8, loc="upper left", ncols=2, bbox_to_anchor=(0, -0.14))
    fig.tight_layout()
    return to_png(fig)

def outcome_chart(s, book, joint, after_base: pd.Series, after_joint: pd.Series) -> str | None:
    """Breached numbers on the graded day: before repair, after per-breach repairs, after S3 repairs"""
    w0 = book.state.weights.loc[s.day]
    names, sectors = [], []
    for r in joint:
        if r.exc.day != s.day:
            continue
        if type(r.exc).__name__ == "SingleNameBreach" and r.exc.subject not in names:
            names.append(r.exc.subject)
        if type(r.exc).__name__ == "SectorBreach" and r.exc.subject not in sectors:
            sectors.append(r.exc.subject)
    groups = []
    if names:
        p = [book.permno[n] for n in names]
        groups.append(("Stock weight", names, [w0[p].abs(), after_base[p].abs(), after_joint[p].abs()],
                       book.limits.single_name))
    if sectors:
        vals = [[abs(w[book.sector == x].sum()) for x in sectors] for w in (w0, after_base, after_joint)]
        groups.append(("Sector weight", sectors, vals, book.limits.sector))
    if not groups:
        return None
    n = sum(len(g[1]) for g in groups)
    fig = Figure(figsize=(9.6, 2.6))  # bars kept narrow by the page: see `share` below
    axes = fig.subplots(1, len(groups), squeeze=False, gridspec_kw={"width_ratios": [len(g[1]) for g in groups]})[0]
    width = 0.2
    for ax, (label, subjects, series, limit) in zip(axes, groups):
        x = np.arange(len(subjects))
        for k, (vals, color, name) in enumerate(zip(series, (BEFORE, BASE, JOINT),
                                                    ("before repair", "per-breach repairs", "S3 repairs"))):
            ax.bar(x + (k - 1) * (width + 0.02), list(vals), width, color=color, label=name)
        ax.axhline(limit, color=RED, lw=1, ls=(0, (4, 2)))
        ax.text(-0.5, limit, f" limit {limit:.0%}", color=RED, fontsize=8, va="bottom", ha="left")
        ax.set_xlim(-0.5, len(subjects) - 0.5)
        flat_axes(ax, PercentFormatter(1.0, decimals=0))
        ax.set_xticks(x, subjects, fontsize=8.5)
        ax.set_title(label, loc="left", fontsize=9, color=INK, fontweight="bold")
    axes[0].legend(frameon=False, fontsize=8, loc="upper left", ncols=3, bbox_to_anchor=(0, -0.12))
    fig.tight_layout()
    share = min(1.0, (1.6 + 2.4 * n) / 9.6)
    fig.set_size_inches(9.6 * share, 2.6)
    fig.tight_layout()
    return f'<img src="{to_png(fig)}" style="width:{share:.0%}" alt="Breached weights before and after repairs">'

def poster_excerpt(rows: str, results: str, date: str, charts: str = "") -> str:
    """A compact, data-derived excerpt for a poster or printed report."""
    rows = re.sub(r"(?<![\w.])(0\.\d+) vs limit (0\.\d+)",
                  lambda m: f"{float(m[1]):.1%} vs limit {float(m[2]):.1%}", rows)
    return f"""<section class="poster-example" id="cascade-poster">
<h2>One repair addresses two breaches</h2>
<p class="example-date">Cascade scenario, {date}</p>
<table class="grid"><thead><tr><th>Breach</th><th>Measured / limit</th><th>S3 proposed response</th></tr></thead>
<tbody>{rows}</tbody></table>
<table class="grid"><thead><tr><th>Configuration</th><th>Result</th><th class="n">Positions</th><th class="n">Proposed dollars</th></tr></thead>
<tbody>{results}</tbody></table>
{f'<div class="example-charts">{charts}</div>' if charts else ''}
<p class="example-note">The stock repair also clears the sector breach, avoiding a separate sector repair. Trade proposals require human approval.</p>
</section>"""


def scenario_report(built: list, clean: MarketData, books: dict[str, Portfolio], title_text: str) -> str:
    from riskunwind import scenarios as sc
    from riskunwind.correlate import weights_after
    from riskunwind.exceptions import SecondaryBreach
    from riskunwind.rules import Book, check

    def secondary(e) -> bool:
        return isinstance(e, SecondaryBreach)
    tag = " <span class=sec>secondary</span>"

    summary, cards = "", ""
    poster = ""
    passed = {"base": 0, "joint": 0, "solved": 0}
    for s in built:
        faulted = s.market()
        book = Book(s.portfolio, faulted, s.limits)
        base, joint, solved = check(book, joint=False), check(book), check(book, solver=True, days=[s.day])
        g_base, g_joint, g_solved = sc.grade(s, base), sc.grade(s, joint), sc.grade(s, solved)
        passed["base"] += g_base["passed"]
        passed["joint"] += g_joint["passed"]
        passed["solved"] += g_solved["passed"]
        on_day = lambda rs: [r for r in rs if r.exc.day == s.day]
        t_base, t_joint = repairs(on_day(base)), repairs(on_day(joint))
        d_base, d_joint = dollars(t_base, faulted, s.day), dollars(t_joint, faulted, s.day)
        d_solved = dollars(repairs(on_day(solved)), faulted, s.day)

        def verdict(g):
            cls = "pos" if g["passed"] else "neg"
            return f"<span class={cls}>{'PASS' if g['passed'] else 'FAIL'}</span>"
        is_sec = s.number > 8  # 9-12: the secondary limits
        summary += (f"<tr{' class=secrow' if is_sec else ''}><td><a href='#s{s.number}'>{s.number}. "
                    f"{s.name.replace('_', ' ')}</a>{tag if is_sec else ''}</td>"
                    f"<td>{s.expect_action}</td><td>{verdict(g_base)}</td><td class=n>{len(g_base['traded'])}</td>"
                    f"<td class=n>${d_base:,.0f}</td><td>{verdict(g_joint)}</td><td class=n>{len(g_joint['traded'])}</td>"
                    f"<td class=n>${d_joint:,.0f}</td><td>{verdict(g_solved)}</td><td class=n>{len(g_solved['traded'])}</td>"
                    f"<td class=n>${d_solved:,.0f}</td></tr>")

        # trace: every exception on the day, what each approach did with it
        base_by, solved_by = {}, {}
        for by, rs in ((base_by, base), (solved_by, solved)):
            for r in on_day(rs):
                by.setdefault((type(r.exc).__name__, r.exc.subject), []).append(r)
        rows, seen = "", []
        for r in on_day(joint):
            key = (type(r.exc).__name__, r.exc.subject)
            group = [x for x in on_day(joint) if (type(x.exc).__name__, x.exc.subject) == key]
            if key in seen:
                continue
            seen.append(key)
            measured = "-" if np.isnan(r.exc.limit) else f"{r.exc.value:.4g} vs {r.exc.limit:.4g}"
            if key[0] == "DataFault":
                measured = f"{r.exc.value:.0f} SDs vs {r.exc.limit:.0f}"
            def cell(rs):
                return "<br>".join(f"<b>{x.action.value}</b> {trade_text(x.trades, faulted)}"
                                   f"<div class=why>{x.reason}</div>" for x in rs)
            cause = next((x.cause for x in group if x.cause is not None), None)
            cause_text = f"{type(cause).__name__} {cause.subject}" if cause is not None else ""
            sec = secondary(r.exc)
            rows += (f"<tr{' class=secrow' if sec else ''}><td>{key[0]}{tag if sec else ''}</td><td>{key[1] or '-'}</td><td class=n>{measured}</td>"
                     f"<td>{cell(base_by.get(key, []))}</td><td>{cell(group)}</td><td>{cell(solved_by.get(key, []))}</td>"
                     f"<td>{cause_text}</td></tr>")

        after_base = weights_after(book, s.day, t_base)
        after_joint = weights_after(book, s.day, t_joint)
        inj = injection_chart(s, clean, faulted, book)
        out = outcome_chart(s, book, joint, after_base, after_joint)
        def fault_text(f):
            parts = []
            for k, v in f.items():
                if k in ("fault", "genuine") or v is None or (isinstance(v, list) and not v):
                    continue
                if k == "permno":
                    k, v = "stock", clean.ticker[v]
                parts.append(f"{k} {v:.3g}" if isinstance(v, float) else f"{k} {v}")
            return f"<li><b>{f['fault']}</b> ({'genuine' if f['genuine'] else 'corrupt'}): {', '.join(parts)}</li>"
        faults = "".join(fault_text(f) for f in s.to_dict()["faults"]) or "<li>None: the book breaches as built</li>"
        result_rows = "".join(
            f"<tr><td>{label}</td><td>{verdict(g)}</td><td class=n>{len(g['traded'])}</td><td class=n>${amount:,.0f}</td></tr>"
            for label, g, amount in (("Per-breach baseline", g_base, d_base),
                                      ("S3", g_joint, d_joint), ("S3 + S4", g_solved, d_solved)))
        if s.number == 4:
            excerpt_rows = ""
            for key in seen:
                group = [r for r in on_day(joint) if (type(r.exc).__name__, r.exc.subject) == key]
                exc = group[0].exc
                label = {"SingleNameBreach": "Stock", "SectorBreach": "Sector"}.get(key[0], key[0])
                excerpt_rows += (f"<tr><td>{label}: {exc.subject}</td><td>{exc.value:.1%} / {exc.limit:.1%}</td>"
                                 f"<td>{cell(group)}</td></tr>")
            poster = poster_excerpt(excerpt_rows, result_rows, day_str(s.day, year=True), out or "")
        cards += f"""
<section class="{'scenario-cascade' if s.number == 4 else 'scenario'}">
<h2 id="s{s.number}">{s.number}. {title(s.name.replace('_', ' '))}</h2>
<div class="asof">Graded on {day_str(s.day, year=True)} ; {s.portfolio.name} book ; expected: {s.expect_action}
(max {s.max_trades} positions traded)</div>
<div class="steps"><div><h3>1. Inject (S0)</h3><ul>{faults}</ul></div>
<div><h3>2. Results</h3><table class="grid"><tr><th>Configuration</th><th>Result</th><th class=n>Positions</th><th class=n>Proposed dollars</th></tr>{result_rows}</table>
{('<br>Missing: ' + ', '.join(g_joint['missing'])) if g_joint['missing'] else ''}
{('<br>Left escalated by S3: ' + ', '.join(g_joint['stuck'])) if g_joint['stuck'] else ''}</div></div>
{f'<img src="{inj}" alt="Clean vs faulted data around the graded day">' if inj else ''}
<h3>3. Detect, then handle (S2, S3, S4)</h3>
<div class="scroll"><table class="grid"><tr><th>Exception</th><th>Subject</th><th class=n>Measured</th>
<th>Per-breach baseline</th><th>S3</th><th>S3 + S4</th><th>Linked to</th></tr>{rows}</table></div>
{f'<h3>4. Book after the proposed trades</h3>{out}' if out else ''}
</section>
"""

    # whole-period comparison on the clean books
    book_rows, curves = "", []
    for kind, pf in books.items():
        book = Book(pf, clean)
        base, joint, solved = check(book, joint=False), check(book), check(book, solver=True)
        daily = {}
        for label, rs in (("base", base), ("joint", joint), ("solved", solved)):
            per_day = pd.Series(0.0, index=book.state.nav.index)
            for r in rs:
                if r.action.value == "repair":
                    per_day[r.exc.day] += dollars(r.trades, clean, r.exc.day)
            daily[label] = per_day
        counts = pd.Series([r.action.value for r in joint]).value_counts()
        b, j, sv = daily["base"].sum(), daily["joint"].sum(), daily["solved"].sum()
        left = sum(r.action.value == "escalate" for r in solved)
        n_sec = len({id(r.exc) for r in joint if secondary(r.exc)})
        book_rows += (f"<tr><td>{kind}</td><td class=n>${b / 1e6:,.1f}M</td><td class=n>${j / 1e6:,.1f}M</td>"
                      f"<td class=n>{(1 - j / b) if b else 0:.0%}</td>"
                      + "".join(f"<td class=n>{counts.get(a, 0):,}</td>" for a in ("repair", "net", "covered", "escalate", "freeze"))
                      + f"<td class=n>${sv / 1e6:,.1f}M</td><td class=n>{left:,}</td><td class=n>{n_sec:,}</td></tr>")
        curves.append((kind, daily["base"].cumsum() / 1e6, daily["joint"].cumsum() / 1e6))
    fig = Figure(figsize=(9.6, 2.6))
    axes = fig.subplots(1, len(curves), squeeze=False)[0]
    for ax, (kind, cb, cj) in zip(axes, curves):
        ax.plot(cb.index, cb, color=BASE, lw=2, label="per-breach")
        ax.plot(cj.index, cj, color=JOINT, lw=2, label="S3")
        flat_axes(ax, FuncFormatter(lambda v, _: f"${v:,.0f}M"))
        ax.xaxis.set_major_locator(mdates.YearLocator())
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
        ax.set_title(f"{kind}: cumulative $ proposed", loc="left", fontsize=9, color=INK, fontweight="bold")
    axes[0].legend(frameon=False, fontsize=8, loc="upper left", ncols=2, bbox_to_anchor=(0, -0.14))
    fig.tight_layout()

    n = len(built)
    return f"""<!doctype html>
<html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>{title_text}</title>
<style>{CSS}{SCENARIO_CSS}</style></head>
<body><main id="top">
<div class="crumb">Risk unwind ; evaluation scenarios</div>
<h1>{title_text}</h1>
<table class="grid overview"><tr><th>Configuration</th><th class=n>Scenarios passed</th></tr>
<tr><td>Per-breach baseline</td><td class=n>{passed['base']} / {n}</td></tr>
<tr><td>S3</td><td class=n>{passed['joint']} / {n}</td></tr>
<tr><td>S3 + S4</td><td class=n>{passed['solved']} / {n}</td></tr></table>
<div class="asof">A scenario passes when every expected exception is raised on its day and no more than its max positions are traded.</div>
<nav><a class="on" href="#top">Summary</a><a href="#s1">Scenarios</a><a href="#books">Whole period</a><a href="#cascade-poster">Poster excerpt</a></nav>
{poster}
<div class="scroll"><table class="grid"><tr><th>Scenario</th><th>Expected</th><th>Per-breach</th><th class=n>Pos.</th>
<th class=n>Proposed $</th><th>S3</th><th class=n>Pos.</th><th class=n>Proposed $</th><th>S3 + S4</th><th class=n>Pos.</th>
<th class=n>Proposed $</th></tr>{summary}</table></div>
<div class="foot">Pipeline: S0 injects the fault ; S2 monitors raise typed exceptions ; S3 nets offsetting breaches,
repairs stock then sector then VaR (re-measuring after each), caps trades at one day of volume ; a bad price freezes the day
; S4 runs one LP per day on what S3 escalated (check(book, solver=True)), primary limits first.
Rows marked secondary (gross, net, shortfall, stress, drawdown, cash buffer) are book-level limits solved after the primary ones;
scenarios 9-12 test them and fail when a secondary breach is left escalated.
"Per-breach" handles every exception on its own (check(book, joint=False)).</div>
{cards}
<h2 id="books">Whole Period, Clean Books</h2>
<div class="asof">Every day's proposals summed. Proposals are never applied, so a breach that lasts 30 days is proposed 30 times:
compare the two columns, not the totals to the book size.</div>
<div class="scroll"><table class="grid"><tr><th>Book</th><th class=n>Per-breach $</th><th class=n>S3 $</th><th class=n>Less</th>
<th class=n>Repair</th><th class=n>Net</th><th class=n>Covered</th><th class=n>Escalate</th><th class=n>Freeze</th>
<th class=n>S3 + S4 $</th><th class=n>S3 + S4 escalate</th><th class=n>Secondary breaches</th></tr>{book_rows}</table></div>
<img src="{to_png(fig)}" alt="Cumulative dollars of trades proposed, per-breach vs S3">
</main></body></html>
"""

SCENARIO_CSS = f"""
h3{{font-size:13px;font-weight:700;margin:14px 0 4px}}
.steps{{display:grid;grid-template-columns:1fr 1fr;column-gap:40px}}
@media(max-width:640px){{.steps{{grid-template-columns:1fr}}}}
.steps ul{{margin:0;padding-left:18px}}
.grid td{{vertical-align:top;white-space:normal}}
.why{{color:{MUTED};font-size:11px}}
.sec{{color:{MUTED};font-size:10px;border:1px solid {MUTED};border-radius:3px;padding:0 3px;margin-left:4px}}
.secrow td{{color:{MUTED}}}
a{{color:{INK}}}
"""

# Restrained report styling, with semantic pass/fail colors.
SCENARIO_CSS += """
main{max-width:1180px;padding:24px 24px 40px}
h1,h2,h3{color:#20242a}
h2{border-top:1px solid #cdd3dd;padding-top:10px;margin-top:26px}
.grid th{background:#f4f5f7;color:#4c5562;font-size:11px;font-weight:600;text-transform:none;padding:6px 8px}
.grid td{padding:6px 8px;line-height:1.35}
.grid td+td,.grid th+th{padding-left:8px}
.pos{color:#008a3c;font-weight:700}.neg{color:#c92537;font-weight:700}
.why{font-size:11px;margin-top:2px}
.sec{border:0;padding:0;font-style:italic}
.overview{max-width:520px;margin:12px 0}
.steps{grid-template-columns:minmax(0,1fr) minmax(0,1.5fr);column-gap:24px}
.steps>div{min-width:0}
.poster-example{max-width:860px;margin:22px 0 28px;padding:0;background:#fff}
.poster-example h2{border:0;padding:0;margin:0 0 3px;font-size:19px}
.poster-example .grid{font-size:13px;margin:10px 0;table-layout:auto}
.poster-example .grid th{font-size:11px}
.poster-example .grid td{padding:6px 8px}
.poster-example .why{font-size:12px}
.example-date{margin:0 0 10px;color:#555;font-size:12px}
.example-note{font-size:11px;margin:8px 0 0;color:#555}
.example-charts{display:flex;gap:10px;margin:14px 0 4px;align-items:flex-start}
.example-charts img{width:100%!important;min-width:0;object-fit:contain}
@media(max-width:640px){main{padding:14px 12px}.steps{grid-template-columns:1fr}.poster-example .grid{font-size:12px}}
"""


SCENARIO_CSS += '\n/* Compact the full cascade scenario, including the #s4 screenshot target. */\n.scenario-cascade h2{margin:18px 0 6px;padding-top:8px;font-size:19px}\n.scenario-cascade .asof{margin:0 0 8px;font-size:11px}\n.scenario-cascade h3{font-size:12px;margin:8px 0 4px}\n.scenario-cascade .steps{grid-template-columns:1fr 1.7fr;gap:16px}\n.scenario-cascade .grid{font-size:11px}\n.scenario-cascade .grid td,.scenario-cascade .grid th{padding:4px 6px;line-height:1.25}\n.scenario-cascade .grid th{font-size:10px}\n.scenario-cascade .why{font-size:10px;line-height:1.2}\n.scenario-cascade>img{width:58%;max-width:520px;max-height:175px;height:auto;object-fit:contain;object-position:left top;margin:4px 0 0}\n.scenario-cascade .scroll{margin-bottom:4px}\n'
