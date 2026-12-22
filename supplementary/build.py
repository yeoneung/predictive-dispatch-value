"""Regenerate the numerical companion from the included arrays and tables."""
from pathlib import Path
import json
import shutil
import re
import argparse
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

root = Path(__file__).resolve().parents[1]
ap = argparse.ArgumentParser(description=__doc__)
ap.add_argument("--out", type=Path, default=Path(__file__).resolve().parent)
dest = ap.parse_args().out
dest.mkdir(exist_ok=True, parents=True)


cls = Path(__file__).with_name("elsarticle.cls")
if cls.resolve() != (dest / cls.name).resolve():
    shutil.copyfile(cls, dest / cls.name)


def read(key):
    return pd.read_csv(root / "analysis" / (key + ".csv"))


panels = json.loads((root / "data/panel.json").read_text())
core, extra = panels["core"], panels["extra"]
initial = core + extra
exp = read("extension_months")
industry = exp[exp.case == "index"]
monthly = exp[exp.case == "monthly"]
sites = sorted(industry.site.unique())
paired = read("direct_paired")
ep = paired[paired.panel == "extra"]
checks = read("certificate")
fees = read("fee_by_site")
scr = read("industry_screen")
assert len(set(initial + sites)) == 91 and len(extra) == 35 and len(sites) == 49
assert len(paired) == 698 and len(ep) == 420
assert (
    len(exp) == 9726 and not exp.duplicated(["site", "case", "variant", "month"]).any()
)
assert np.allclose(
    exp.gain, exp.cash + exp.wear_gain + exp.terminal_gain, atol=1e-7, rtol=0
)
assert np.allclose(exp.gain, exp.baseline - exp.cost, atol=1e-7, rtol=0)
labels = ["Flat", "TOU 0.20", "TOU 0.30", "Irish", "DE-LU 2022", "DE-LU 2024"]
cases = ["flat", "tou20", "tou30", "irish", "da2022", "da2024"]
paths = cases[-2:]
colors = ["#16334C", "#006960", "#B7451C", "#718393"]
navy, teal, rust, purple = colors
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 9,
        "axes.spines.right": False,
        "axes.spines.top": False,
        "axes.edgecolor": "#93A5B2",
        "axes.labelcolor": navy,
        "text.color": navy,
        "ytick.color": navy,
        "xtick.color": navy,
        "axes.axisbelow": True,
        "pdf.fonttype": 42,
        "axes.titleweight": "bold",
        "axes.titlesize": 10,
        "lines.linewidth": 1.7,
        "xtick.major.size": 3,
        "ytick.major.size": 3,
        "legend.frameon": False,
        "grid.color": "#DDE6EB",
        "grid.linewidth": 0.6,
    }
)


def fig(h=2.6, cols=1):
    return plt.subplots(1, cols, figsize=(6.45, h), layout="constrained")


def save(f, name):
    f.savefig(dest / (name + ".pdf"), metadata={"CreationDate": None, "ModDate": None})
    plt.close(f)


def clean(x, n=2):
    if isinstance(x, str):
        return x
    assert np.isfinite(x)
    s = f"{abs(x):,.{n}f}"
    return (r"$-$" if x < 0 and round(abs(x), n) > 0 else "") + s


def meter(k):
    return {"industrial1": "Warehouse", "industrial3": "Institute"}.get(
        k, k.replace("MT_", "MT ").replace("IP2016_", "").replace("IP2017_", "")
    )


def interval(a, b, n=1):
    return "[" + clean(a, n) + ", " + clean(b, n) + "]"


tex = []
emit = tex.append
emit(
    r"""\documentclass[preprint,11pt]{elsarticle}
\usepackage[T1]{fontenc}
\usepackage{lmodern,amsmath,amssymb,amsthm,booktabs,graphicx,microtype}
\usepackage[margin=26mm,top=24mm,bottom=25mm]{geometry}
\usepackage[hidelinks]{hyperref}
\usepackage{xurl}
\usepackage{placeins}
\pdfstringdefDisableCommands{\def\corref#1{}}
\journal{Journal of Energy Storage}
\raggedbottom
\renewcommand{\topfraction}{.91}
\renewcommand{\textfraction}{.09}
\renewcommand{\floatpagefraction}{.82}
\setcounter{topnumber}{3}
\setcounter{totalnumber}{4}
\setlength{\emergencystretch}{2em}
\setlength{\bibsep}{3pt}
\renewcommand{\bibfont}{\small}
\hypersetup{pdftitle={Supplementary material for When does predictive battery dispatch pay for itself?},pdfauthor={Yeoneung Kim}}
\renewcommand{\thesection}{S\arabic{section}}
\renewcommand{\thetable}{S\arabic{table}}
\renewcommand{\thefigure}{S\arabic{figure}}
\renewcommand{\theequation}{S\arabic{equation}}
\newcommand{\unit}{EUR per meter-month}
\begin{document}
\begin{frontmatter}
\title{Supplementary material for\\When does predictive battery dispatch pay for itself?\\The roles of tariff timing, load uncertainty and rule calibration}
\author[yonsei]{Yeoneung Kim\corref{cor}}
\ead{yeoneung@yonsei.ac.kr}
\cortext[cor]{Corresponding author.}
\affiliation[yonsei]{organization={Department of Industrial Engineering, Yonsei University},addressline={50 Yonsei-ro, Seodaemun-gu},city={Seoul},postcode={03722},country={Republic of Korea}}
\end{frontmatter}"""
)
sections = [
    "",
    "Data and experimental design",
    "Forecast calibration and serial dependence",
    "Meter-level economics",
    "Battery physics and degradation",
    "Monthly maximum control",
    "External industrial validation",
    "Numerical verification and reproducibility",
]
topics = []


def topic(s, name):
    if topics:
        emit(r"\clearpage")
    if s not in topics:
        emit(r"\section{%s}\label{sec:s%d}" % (sections[s], s))
    topics.append(s)
    if name:
        emit(r"\subsection{%s}" % name)


def src(files):
    emit(
        r"\par\smallskip\noindent{\footnotesize\emph{Source.} "
        + files.replace("_", r"\_")
        + r"\par}"
    )


nt = nf = 0


def table(title, head, rows, fmt=None, breaks=()):
    global nt
    nt += 1
    fmt = fmt or ("l" + "r" * (len(head) - 1))
    scale = (
        r"\footnotesize" if nt in [4, 5, 7, 9, 12, 13, 15, 16, 17, 21] else r"\small"
    )
    pad = 3.5 if len(head) >= 7 else 5
    emit(r"\par")
    emit(r"\begin{table}[!htbp]")
    emit(r"\centering" + scale)
    emit(r"\caption{%s}\label{tab:s%d}" % (title, nt))
    emit(r"\setlength{\tabcolsep}{%spt}" % pad)
    emit(r"\begin{tabular}{%s}\toprule" % fmt)
    emit(" & ".join(head) + r"\\\midrule")
    for i, row in enumerate(rows):
        assert len(head) == len(row), (row, head)
        if i in breaks:
            emit(r"\midrule")
        emit(" & ".join(map(clean, row)) + r"\\")
    emit(r"\bottomrule\end{tabular}")
    emit(r"\end{table}")


def chart(f, name, title):
    global nf
    nf += 1
    save(f, name)
    emit(r"\par")
    emit(r"\begin{figure}[!htbp]\centering")
    emit(r"\includegraphics[width=.98\linewidth]{%s.pdf}" % name)
    emit(r"\caption{%s}\label{fig:s%d}" % (title, nf))
    emit(r"\end{figure}")


groups = [
    ("OPSD", core[:2]),
    ("UCI, first", core[2:]),
    ("UCI, added", extra),
    ("Plants 2016", sites[:20]),
    ("Plants 2017", sites[20:]),
]
stats = {}
for group, ids in groups:
    for k in ids:
        with np.load(root / "data" / (k + ".npz")) as r:
            fit = r["fit_kw"]
            test = r["test_kw"]
            g = np.quantile(fit, 0.9)
            stats[k] = [
                group,
                len(test),
                len(np.unique(r["test_month"])),
                fit.mean(),
                test.mean(),
                0.5 * np.quantile(fit, 0.99),
                g,
                12.79 / (fit[fit > g] - g).mean(),
                100 * np.mean(test > g),
            ]
stats = pd.DataFrame.from_dict(
    stats, orient="index", columns="group n months fit test E G rate freq".split()
)
assert stats.n.sum() == 1317500 and stats.months.sum() == 450
assert np.allclose(stats.loc[checks.site, "rate"], checks.slope)
m = industry[industry.variant == "matched"]
assert np.allclose(stats.loc[m.site, "rate"], m.penalty) and np.allclose(
    stats.loc[m.site, "E"], m.capacity
)
topic(1, "")
emit(
    r"""This supplement follows each comparison from its evaluation window to its cost components. The data contain metered imports and published prices. Battery operation, customer charges and service fees are simulated. The central question is whether a planner improves on a rule selected with the same historical information.

\subsection{Evaluation sample}
Each profile contributes once to Table S1. Replaying a profile under another price schedule or controller adds a paired comparison without adding an observation to the sample."""
)
rows = []
for (name, ids), window in zip(
    groups,
    [
        "Jan--Sep / Jan--May 2017",
        "Apr--Sep 2014",
        "Apr--Sep 2014",
        "Aug--Nov 2016",
        "Aug--Nov 2017",
    ],
):
    g = stats.loc[ids]
    rows.append([name, window, str(len(ids)), str(g.months.sum()), clean(g.n.sum(), 0)])
table(
    "Distinct loads, meter-months and quarter-hour observations.",
    ["Panel", "Evaluation", "Profiles", "Months", "Quarters"],
    rows + [["Total", "", "91", "450", "1,317,500"]],
    fmt="llrrr",
    breaks=[5],
)
emit(
    r"""\par\noindent{\small OPSD denotes Open Power System Data. The two evaluation windows refer to the warehouse and the institute, respectively. UCI denotes the Portuguese ElectricityLoadDiagrams series.}
\subsection{Definition of savings}
For meter $i$ and billing month $m$, define the gain $D_{im}=R_{im}-J_{im}$, where $R$ is the cost of the calibrated rule and $J$ that of the planner. Each includes the modeled bill, throughput wear and the change in credited inventory. A positive entry favors planning. Unless stated otherwise, amounts are in \unit, before a service fee.

Means weight each meter-month equally. A win requires a positive sum over all evaluation months of a meter. A median uses the individual meters' monthly averages. All calculations use unrounded records."""
)
src(
    "data/panel.json, data/industry.json and test timestamps in data/*.npz. File paths below are relative to the replication archive. Tables of results use analysis/ unless otherwise indicated."
)

topic(1, "From metered imports to modeled tariffs")
emit(
    r"""The warehouse and institute fits use August--October and March--September 2016, respectively. November--December 2016 supplies both rule selections. The Portuguese fits use 2012 except the two clock-change dates. Rules use April--September 2013. Industrial fits use January--May of the source year and selection uses June--July.

For each fitting series $L$, set $G=Q_{.90}(L)$, $P=Q_{.99}(L)/4$ and $E=2P$ for a two-hour battery. The matched rate is $12.79/\operatorname{mean}(L-G\mid L>G)$ in EUR/kWh. Thus small crossings can imply high rates. The uniform-rate check uses 0.15 EUR/kWh."""
)
rows = []
for name, ids in groups:
    g = stats.loc[ids]
    rows.append(
        [
            name,
            g.fit.median(),
            g.test.median(),
            g.G.median(),
            interval(g.E.min(), g.E.max(), 2),
            interval(g.rate.min(), g.rate.max(), 3),
        ]
    )
table(
    "Median meter means and thresholds (kW), with ranges of rated energy (kWh) and matched rates (EUR/kWh).",
    ["Panel", "Fit", "Test", "$G$", "$E$ range", "Rate range"],
    rows,
)
f, axes = fig(2.58, 2)
for j, (name, ids) in enumerate([("Initial 42", initial), ("Industrial 49", sites)]):
    g = stats.loc[ids]
    a = axes[j]
    a.scatter(g.E, g.rate, s=23, c=[teal, rust][j], alpha=0.83, linewidths=0)
    a.axhline(0.15, linestyle="--", color=navy, lw=1.05)
    a.set(xscale="log", yscale="log", xlabel="Rated energy (kWh)", ylim=(0.026, 63))
    a.set_title(name, loc="left")
    ticks = [20, 30, 50, 80, 120] if j == 0 else [2, 10, 50, 200, 1000]
    a.set_xticks(ticks, [str(z) for z in ticks])
    a.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    a.grid(axis="y")
axes[0].set_ylabel("Matched rate (EUR/kWh)")
chart(
    f,
    "rates",
    "Each marker is one meter. Both axes use logarithmic scales. The broken line marks the common rate, which removes variation due to the size of fitting-period crossings.",
)
emit(
    r"""\subsubsection*{Selection and price alignment}
The Portuguese pool contains 141 eligible series. The fitting filter requires a 99th percentile of 36--250 kW, finite nonnegative values, at most 10\% zeros and positive monthly totals. The first five and then 35 further meters were drawn without replacement from sorted identifiers, with seeds 20261104 and 20261221.

The DE-LU paths transfer month, day and local hour from 2022 and 2024, add 0.15 EUR/kWh and floor prices at zero. Calibration uses the preceding price year. For same-year German comparisons, hourly wholesale prices align in UTC. Subtracting the fitting mean and adding 0.2213 EUR/kWh sets the reference level. These price transformations do not recover individual contracts."""
)
src(
    "data/SOURCES.md, data/*.npz and certificate.csv. The eligible Portuguese identifiers and input hashes are listed in data/panel.json."
)


topic(2, "Threshold crossings and sustained peaks")
emit(
    r"""For the initial 42 meters, the event is a load above the fitting threshold $G$. At each origin the direct model predicts 16 quarter-hour residuals from lagged residuals. Eight weighted error bins approximate the marginal distribution at each lead. The first diagnostic pools quarters, so longer series contribute more observations."""
)
bins = read("direct_bins").groupby("lo").sum(numeric_only=True)
assert bins.n.sum() == 743416
reliability_gap = 100 * (bins.events - bins.sum_p) / bins.n.replace(0, np.nan)
assert (
    round(reliability_gap.loc[0.6], 1) == -7.5
    and round(reliability_gap.loc[0.05], 1) == 3.9
)
rows = []
for (lo, v), hi in zip(bins.iterrows(), list(bins.index[1:]) + [1]):
    p = 100 * v.sum_p / max(v.n, 1)
    obs = 100 * v.events / max(v.n, 1)
    rows.append(
        [f"{100*lo:g}--{100*hi:g}", clean(v.n, 0), clean(v.events, 0)]
        + ([p, obs, obs - p] if v.n else ["--"] * 3)
    )
table(
    "One-step event probabilities by forecast band. The gap is observed minus predicted, in percentage points. Bands include the lower boundary and the last includes 100\\%.",
    [r"Band (\%)", "Quarters", "Events", r"Pred. (\%)", r"Obs. (\%)", "Gap"],
    rows,
)
emit(
    r"""\par\noindent{\small The 10--20\% band is empty. Even at a predicted zero, 350 crossings occurred. In the 60--80\% band the forecast overstates risk by 7.5 percentage points, which may leave inventory idle. In the 5--10\% band it understates risk by 3.9 points, which may leave too little charge for a peak. The bins alone cannot establish the cost of either error.}
\subsubsection*{Dependence between successive errors}
At horizon $h$, let $A_j$ denote exceedance at every lead through $j$. The frequency of $A_h$ and the expected duration conditional on $A_1$ capture different aspects of persistence. For duration, divide $\sum_{j=1}^h\sum_t\Pr_t(A_j)$ by $\sum_t\Pr_t(A_1)$. Observed durations use indicators in the same windows."""
)
ser = read("serial_scores").groupby("depth").median(numeric_only=True)
rows = []
for h, v in ser.iterrows():
    rows.append(
        [
            str(h),
            v.truth * 100,
            v.iid * 100,
            v.serial * 100,
            clean(v.brier_iid, 5),
            clean(v.brier_serial, 5),
            v.run_obs,
            v.run_iid,
            v.run_serial,
        ]
    )
table(
    "Medians across meters. Frequencies are percentages, Brier scores use the joint event and the final three columns give remaining run lengths in quarters.",
    [
        "$h$",
        "Obs.",
        "Ind.",
        "Serial",
        "Brier ind.",
        "Brier ser.",
        "Obs.",
        "Ind.",
        "Serial",
    ],
    rows,
)
emit(
    r"""\par\noindent{\small Ind. multiplies marginal probabilities. Serial uses adjacent-lead rank transitions with their original margins. The Brier score averages squared probability errors. Each column is summarized separately.}
\subsubsection*{A shift in demand}
Mean load at MT 187 rose from about 7 kW during fitting to 94 kW in evaluation. Every evaluation quarter exceeded its fitting threshold. We retain the series in the point estimates and assess the effect of dropping each meter in turn in Section S3.

The serial model brings the median 16-quarter duration closer to the measured value. The Brier scores for an uninterrupted four-hour event differ by about 0.00001. Section S4 reports the corresponding changes in operating cost."""
)
src(
    "direct_bins.csv, serial_scores.csv, direct_metrics.csv and data/MT_187.npz. Calibration here describes forecast reliability. Rule calibration uses the earlier selection period."
)

topic(3, "Savings at each of the 35 additional meters")
emit(
    r"""Each row averages the same six months of Portuguese demand. The direct distributional planner and the expanded rule face the same matched excess charge. A negative entry means that using the planner costs more. The two rightmost columns reuse the 2014 loads with transferred DE-LU prices."""
)
ft = fees.pivot(index="site", columns="case", values="test")[cases]
fx = ft.loc[extra]
comp = (
    read("comparisons")
    .query("panel=='extra' and method=='ridge8' and reference=='strong'")
    .set_index("case")
    .loc[cases]
)
assert np.allclose(fx.mean(), comp["mean"]) and np.array_equal((fx > 0).sum(), comp.win)
assert np.allclose(
    fx[paths], ep.groupby(["site", "case"]).original.mean().unstack().loc[extra, paths]
)
rows = [[meter(k)] + list(v) for k, v in fx.iterrows()]
rows += [["Mean"] + list(fx.mean()), ["Wins"] + list(map(str, (fx > 0).sum()))]
table(
    "Monthly cost reduction in EUR before service fees. TOU numbers give peak-to-off-peak spreads in EUR/kWh. Irish denotes the three-band energy schedule plus the experimental charge.",
    ["Meter"] + labels,
    rows,
    breaks=[10, 20, 30, 35],
)
emit(
    r"""\par\noindent{\small The mean and win counts reproduce the distributional columns of main Table 1. The rates, storage sizes and rule choices vary by meter. Negative results remain in all aggregates.}"""
)
src("fee_by_site.csv (test) and comparisons.csv (extra, ridge8 versus strong).")

topic(3, "Separating forecast value from bill savings")
ct = read("certainty")
point = ct.groupby("case").gain.mean()
assert np.allclose(ct.groupby("case").ridge.mean().loc[cases], comp["mean"])
emit(
    r"""Point planning uses the direct forecast mean. Distributional planning integrates over the forecast errors. Both use the same price information, daily horizon and expanded rule for comparison. Their difference isolates the effect of replacing the mean with the discrete distribution within this design."""
)
rows = []
for k, l in zip(cases, labels):
    v = comp.loc[k]
    rows.append(
        [
            l,
            point[k],
            v["mean"],
            v["mean"] - point[k],
            v.bill,
            v["mean"] - v.bill,
            v.headroom,
        ]
    )
table(
    "Average reductions in \\unit. Lift is distributional minus point gain. Other combines wear and inventory adjustments. Limit is the perfect-information saving over the same rule.",
    ["Schedule", "Point", "Dist.", "Lift", "Bill", "Other", "Limit"],
    rows,
)
emit(
    r"""\par\noindent{\small For DE-LU 2022 with the excess charge removed, the point and distributional gains both round to 134.80 EUR. Most of that gain is available from scheduling against published prices.}
\subsubsection*{Uncertainty conditional on the observed panel}"""
)
f, a = fig(2.72)
for off, lo, hi, desc, col, sym in [
    (0.14, "lo2", "hi2", "Two-month blocks", teal, "o"),
    (-0.14, "sites_lo", "sites_hi", "Whole meters", rust, "s"),
]:
    mu = comp["mean"].values
    a.errorbar(
        mu,
        np.arange(6)[::-1] + off,
        xerr=[mu - comp[lo], comp[hi] - mu],
        color=col,
        fmt=sym,
        ms=4,
        capsize=3,
        label=desc,
    )
a.set_yticks(np.arange(6)[::-1], labels)
a.axvline(0, color=navy, lw=0.8)
a.set_xlabel("Mean distributional gain (EUR per meter-month)")
a.grid(axis="x")
a.legend(loc="lower center", bbox_to_anchor=(0.5, 0.99), ncol=2)
chart(
    f,
    "uncertainty",
    r"Paired 95\% percentile intervals from 5,000 draws. The two sets of markers share the same mean. Small vertical offsets separate the intervals.",
)
emit(
    r"""The calendar bootstrap samples circular blocks of consecutive months jointly for all meters. The meter bootstrap instead draws complete six-month histories. Both retain each planner--rule pair. Neither extrapolates to a new price year.

Dropping each meter once gives means of 89.5--101.2 EUR in 2022 and 12.1--23.2 EUR in 2024. The 2024 meter interval still crosses zero because resampling permits multiple omissions and repetitions in one draw."""
)
src(
    "certainty.csv, comparisons.csv and experiments/report.py. The one- and three-month intervals appear in main Table C.2."
)

topic(3, "Which meters would recover a service fee?")
emit(
    r"""Let $V_i$ be the mean gain over the rule in the calibration months and $D_i$ its evaluation counterpart. For a monthly fee $f$, the screen activates the planner only if $V_i>f$. With $n=35$, the net gain per eligible meter is
\[
  \frac{1}{n}\sum_i \mathbf{1}\{V_i>f\}(D_i-f).
\]
A meter that retains the rule contributes zero. No evaluation outcomes enter the activation decision. The fee represents a hypothetical control service on an existing battery. The offline file \texttt{Fee\_explorer.html} evaluates alternative fees on these meters and the industrial panel."""
)
policy = read("fee_policy")
val = fees.pivot(index="site", columns="case", values="validation").loc[extra, cases]
rows = []
for k, l in zip(cases, labels):
    z = policy.query("case==@k and fee==50").iloc[0]
    yes = val[k] > 50
    pays = fx[k] > 50
    net = (fx[k] - 50).where(yes, 0)
    assert (
        yes.sum() == z.adopt
        and (yes & pays).sum() == z.wins
        and np.isclose(net.mean(), z.screen)
    )
    rows.append(
        [
            l,
            str(yes.sum()),
            str((yes & pays).sum()),
            str((~yes & pays).sum()),
            str((yes & ~pays).sum()),
            z.always,
            z.screen,
            z.net_per_adopter,
        ]
    )
table(
    "Decisions at 50 EUR per month. Hit means selected and profitable, missed means profitable and passed over, and loss means selected without recovering the fee.",
    ["Schedule", "Chosen", "Hits", "Missed", "Loss", "All", "Screen", "Chosen net"],
    rows,
)
emit(
    r"""\par\noindent{\small All and Screen report net EUR per eligible meter-month. Chosen net divides the screened total only by months with an active service.}"""
)
f, axes = fig(2.85, 2)
for a, k, l in zip(axes, paths, labels[-2:]):
    t = policy[policy.case == k]
    a.plot(t.fee, t.always, ls="--", color=rust, label="All")
    a.plot(t.fee, t.screen, color=teal, label="Screen")
    a.axhline(0, color=navy, lw=0.75)
    a.axvline(50, color=navy, ls=":", lw=1.2)
    a.set(title=l, xlabel="Fee (EUR per month)", ylim=(-200, 110), xlim=(0, 200))
    a.grid(axis="y")
    a.legend(
        loc="lower left",
        frameon=True,
        facecolor="white",
        framealpha=1,
        edgecolor="none",
        fontsize=8.6,
    )
axes[0].set_ylabel("Net EUR per meter-month")
chart(
    f,
    "fees",
    "Net gain over the full panel at 5 EUR fee increments. The vertical line marks the 50 EUR illustration. Screen membership can change at each increment.",
)
emit(
    r"""The screen favors selectivity when the fee exceeds the average gain. In 2022 all four selected meters recover 50 EUR, yet activating every meter earns more. A high success rate among adopters can coexist with many missed opportunities."""
)
src(
    "fee_by_site.csv and fee_policy.csv. The preceding price years for DE-LU 2022 and 2024 are 2021 and 2023, respectively."
)


topic(4, "How battery assumptions change the result")
emit(
    r"""The paired calculation uses one implementation for every variant, including its reference. Both the planner and its benchmark face the revised operating conditions. The expanded rule is recalibrated for each setting. The two DE-LU price paths each cover the same 210 meter-months in the additional panel."""
)
physical = {
    "replicate": "Reference",
    "wear05": "Half wear",
    "wear2": "Double wear",
    "curve": "Rate",
    "stress": "Joint",
    "eta90": "Efficiency 0.90",
    "eta98": "Efficiency 0.98",
    "power": "Power 65\\%",
}
rows = []
for v, l in physical.items():
    row = [l]
    for k in paths:
        g = ep[ep.case == k]
        z = g.groupby("site")[v].mean()
        row.extend([g[v].mean(), (g[v] - g.replicate).mean(), str((z > 0).sum())])
    rows.append(row)
table(
    "Mean gains, paired changes from reference and numbers of meters beating the rule. Monetary columns are in \\unit.",
    ["Setting", "2022", r"$\Delta$ 2022", "Wins", "2024", r"$\Delta$ 2024", "Wins"],
    rows,
    breaks=[1],
)
f, a = fig(2.83)
for off, k, style, col in [(0.13, "da2022", "o", teal), (-0.13, "da2024", "s", rust)]:
    h = ep[ep.case == k]
    x = [(h[v] - h.replicate).mean() for v in list(physical)[1:]]
    y = np.arange(len(x))[::-1] + off
    a.hlines(y, 0, x, color=col, linewidth=1.45)
    a.plot(x, y, style, ms=5, color=col, label="DE-LU " + k[-4:])
a.set_yticks(
    np.arange(7)[::-1], [s.replace(r"\%", "%") for s in list(physical.values())[1:]]
)
a.grid(axis="x")
a.axvline(0, color=navy, lw=1)
a.set_xlabel("Change from paired reference (EUR per meter-month)")
a.legend(loc="lower center", bbox_to_anchor=(0.5, 0.99), ncol=2)
chart(
    f,
    "physics",
    "Effect of a single change in the battery model. Negative differences erode the advantage of direct planning. A loss relative to the rule occurs only when the level in the table falls below zero.",
)
emit(
    r"""\subsubsection*{Cost and power conventions}
The reference uses $w=0.0375$ EUR/kWh of AC throughput, 0.95 efficiency in each direction and an operating range of 10--90\% state of charge. Rate adds $w a_t^2/P$ per hour. Joint also adds $w|a_t|(2z_t/B-1)^2$ per hour, where $z_t/B$ is the fraction of usable inventory. Each efficiency setting applies to both charge and discharge. The power check limits both to 65\% of their original rating at fixed energy capacity."""
)
src(
    "direct_paired.csv (extra). The reference is replicate. Section S7 reconciles this implementation with the one used in main Table 1."
)

topic(4, "Forecast resolution and cycle valuation")
emit(
    r"""Serial couples the lead errors. Nodes doubles the number of direct error bins from eight to sixteen. Tail replaces the linear midnight credit in planning with the mean opening value function from calibration days. Fine doubles the number of inventory subdivisions and halves the action step. Each row changes one element of the paired reference."""
)
dz = read("direct_deltas").query("panel=='extra'")
rows = []
for k in paths:
    for v, l in zip(
        ["serial", "nodes16", "tail", "fine"], ["Serial", "Nodes", "Tail", "Fine"]
    ):
        x = dz[(dz.case == k) & (dz.variant == v)].iloc[0]
        u = ep[ep.case == k]
        assert np.isclose(x["mean"], (u[v] - u.replicate).mean())
        rows.append(
            [
                k[-4:],
                l,
                x["mean"],
                x["median"],
                str(int(x.win)),
                interval(x.lo2, x.hi2, 2),
                interval(x.sites_lo, x.sites_hi, 2),
            ]
        )
table(
    "Change in gain (\\unit) across the 35 added meters. Wins count positive paired changes. Intervals use 95\\% calendar-block or meter resampling.",
    ["Year", "Variant", "Mean", "Median", "Wins", "Two months", "Meters"],
    rows,
    fmt="llrrrrr",
    breaks=[4],
)
emit(
    r"""\par\noindent{\small In 2022 the mean effect of Tail is positive even though only 13 meters improve. Its mean and median differ in sign. In 2024 it improves 28 meters and adds 18.87 EUR on average.}
\subsubsection*{Valuing the same trajectories by rainflow cycles}
For the warehouse and institute we hold the recorded actions fixed and count cycles of fractional depth $d$. Each full cycle costs $c\,0.075E d^b$ EUR, where $E$ is rated energy in kWh. Half cycles receive half weight. We sum gains over the two histories and divide by their combined 14 months."""
)
rain = read("rainflow")
rain = rain[(rain.method == "ridge") & rain.site.isin(core[:2])]
rows = []
for k, l in [("historical", "DE 2017"), ("tou20", "TOU 0.20")]:
    for b in [1, 1.5, 2]:
        row = [l, clean(b, 1)]
        for c in [0.5, 1, 2]:
            w = rain[(rain.case == k) & (rain.beta == b) & (rain.scale == c)]
            assert w.n.sum() == 14
            row.append(w.saving.sum() / w.n.sum())
        rows.append(row)
table(
    "Revalued direct gains over the expanded rule in \\unit. The price label DE 2017 refers to the same-year wholesale index with a matched excess charge.",
    ["Schedule", "Exponent $b$", "$c=0.5$", "$c=1$", "$c=2$"],
    rows,
    breaks=[3],
)
emit(
    r"""The cycle calculation changes the accounting after dispatch. The rate and inventory penalties in Table S8 also enter the decisions. Neither calculation establishes the service life of a physical battery."""
)
src("direct_deltas.csv, direct_paired.csv, rainflow.csv and experiments/aging.py.")

topic(5, "Why short-horizon planning raises monthly peaks")
emit(
    r"""The demand charge is 29.06 EUR/kW on the highest quarter-hour import of a billing month. The energy price is 0.2213 EUR/kWh. Each decision compares immediate actions over at most 16 quarters. Later peaks outside this window have no continuation value in the rollout. Inventory carries forward, and the recorded peak resets at the billing boundary.

At each origin the controller samples 24 fitted error paths. Intact retains the order within each path. Shuffled permutes samples at each lead, preserving that lead's empirical distribution. Mean replaces the stochastic errors by their column averages. All three compete with the expanded rule on 42 meters."""
)
variants = ["paths", "shuffled", "point"]
rows = []
for v, l in zip(variants, ["Intact", "Shuffled", "Mean"]):
    u = monthly[monthly.variant == v]
    g = u.groupby("site").gain.mean()
    assert len(u) == 254 and len(g) == 42
    rows.append(
        [
            l,
            u.cash.mean(),
            u.wear_gain.mean(),
            u.terminal_gain.mean(),
            u.gain.mean(),
            u.peak_gain.mean(),
            str((g > 0).sum()),
        ]
    )
table(
    "Cost components in \\unit. Peak is the change in billed maximum, rule minus planner (kW). Wins count meters with a positive full-history gain.",
    ["Paths", "Bill", "Wear", "Inventory", "Total", "Peak", "Wins"],
    rows,
)
emit(
    r"""\par\noindent{\small Under intact sampling, lower wear offsets only part of the 131.61 EUR increase in the monthly bill. Amounts may differ by a cent when summed after rounding.}"""
)
sm = monthly.groupby(["site", "variant"]).gain.mean().unstack().loc[initial, variants]
mp = (
    monthly[monthly.variant == "paths"]
    .groupby("site")
    .mean(numeric_only=True)
    .loc[initial]
)
f, a = fig(2.98)
for ids, col, sy, lab in [
    (core, navy, "s", "Development"),
    (extra, teal, "o", "Additional"),
]:
    z = mp.loc[ids]
    a.scatter(z.peak_gain, z.gain, color=col, s=31, marker=sy, alpha=0.85, label=lab)
xx = np.array([mp.peak_gain.min() - 0.3, mp.peak_gain.max() + 0.3])
a.plot(xx, 29.06 * xx, color=rust, linestyle="--", label="Demand charge alone")
a.axhline(0, lw=0.8, color=navy)
a.axvline(0, lw=0.8, color=navy)
a.set(xlabel="Peak reduction (kW)", ylabel="Monthly gain (EUR)")
a.grid()
a.legend(loc="lower center", bbox_to_anchor=(0.5, 0.99), ncol=3, fontsize=8.5)
chart(
    f,
    "monthly",
    "Each point averages one meter under intact sampling. The dashed line values only the change in peak. Vertical distance from the line includes energy purchases, wear and inventory credit.",
)
assert (mp.peak_gain < 0).sum() == 40
emit(
    r"""Forty of 42 meters have a higher mean billed peak under intact sampling. A gain can still be positive when the peak rises slightly if other costs fall enough. The same limitation applies to interpretation of a lower bill when wear increases."""
)
src(
    "extension_months.csv (monthly), experiments/monthly_direct.py. The shorter records at the two German meters are weighted by their actual number of months in the aggregate."
)

topic(5, "Monthly results for all 42 meters")
emit(
    r"""The first seven rows are the development meters. The remaining 35 constitute the additional panel. All gain columns compare the given controller with the expanded rule. The final two columns show components for intact paths only."""
)
rows = []
for k in initial:
    rows.append(
        [
            meter(k),
            str(int(stats.loc[k, "months"])),
            *sm.loc[k],
            mp.loc[k, "peak_gain"],
            mp.loc[k, "cash"],
        ]
    )
table(
    "Mean gain (EUR/month), average peak reduction (kW) and bill reduction (EUR/month) at each meter. Negative peak values denote a higher maximum.",
    ["Meter", "Months", "Intact", "Shuffled", "Mean", "Peak", "Bill"],
    rows,
    breaks=[7, 17, 27, 37],
)
emit(
    r"""\par\noindent{\small Four meters win with intact paths, four with shuffled paths and eight with the mean path. Each count uses unrounded costs. Table S11 weights months individually.}"""
)
src(
    "extension_months.csv (monthly). Intact, Shuffled and Mean correspond to paths, shuffled and point."
)


topic(6, "A common rate changes the industrial comparison")
emit(
    r"""Each of 49 plants faces same-year prices. We compare direct planning with the expanded rule under energy alone, a uniform 0.15 EUR/kWh excess charge and a matched charge. Matching divides 12.79 EUR per exceedance hour by the mean kW above $G$ during those hours. Smaller excesses therefore imply higher rates."""
)
cohort_stats = (
    read("extension_summary")
    .query("case=='index' and variant=='matched'")
    .set_index("panel")
)
assert np.allclose(
    cohort_stats.loc[["industry2016", "industry2017"], ["sites_lo", "sites_hi"]]
    .to_numpy()
    .round(1),
    [[-39.1, 119.5], [62.4, 111.5]],
)
groups_matched = industry.query("variant=='matched'").groupby("panel").gain.sum()
assert round(100 * groups_matched.loc["industry2017"] / groups_matched.sum(), 1) == 75.4
ss = (
    read("extension_summary")
    .query("case=='index' and panel=='pooled'")
    .set_index("variant")
)
it = industry.groupby(["site", "variant"]).gain.mean().unstack()
im = scr[scr.variant == "matched"].set_index("site")
assert np.allclose(it.matched, im.loc[it.index, "test"])
assert np.array_equal(im.validation > 50, im.selected)
choices = ["energy", "uniform", "matched"]
rows = []
for k in choices:
    a = ss.loc[k]
    t = industry[industry.variant == k]
    assert np.isclose(it[k].mean(), a["mean"])
    rows.append(
        [
            k.title(),
            t.cash.mean(),
            t.wear_gain.mean(),
            t.terminal_gain.mean(),
            a["mean"],
            a["median"],
            interval(a.sites_lo, a.sites_hi, 2),
        ]
    )
table(
    "Paired reductions in \\unit. The final column is a 95\\% interval from resampling entire meters. Every profile contributes four evaluation months.",
    ["Charge", "Bill", "Wear", "Inventory", "Mean", "Median", "Meter interval"],
    rows,
)
f, a = fig(2.36)
for k, col, style in zip(choices, [navy, teal, rust], ["^", "s", "o"]):
    a.plot(
        range(1, 50),
        np.sort(it[k]),
        marker=style,
        color=col,
        ms=3.3,
        lw=1.3,
        label=k.title(),
    )
a.axhline(50, ls="--", color=purple, lw=1.0, label="Service fee")
a.grid(axis="y")
a.set(xlabel="Rank within each condition", ylabel="Monthly gain (EUR)", xlim=(0, 50))
a.legend(loc="lower center", bbox_to_anchor=(0.5, 0.99), ncol=4, fontsize=8.5)
chart(
    f,
    "industry",
    "Plant-level gains in ascending order. A given rank can identify different plants on the three curves. Tables S15 and S16 retain the original plant identifiers.",
)
rows = []
for k in choices:
    g = scr[scr.variant == k]
    assert np.allclose(g.test, it.loc[g.site, k])
    rows.append(
        [
            k.title(),
            str(g.covered.sum()),
            str(g.selected.sum()),
            str(g.wins.sum()),
            str(g.covered.sum() - g.wins.sum()),
            g.all_net.mean(),
            g.screen_net.mean(),
        ]
    )
table(
    "Activation at 50 EUR/month. Counts show fee coverage, selections, profitable selections and missed profitable opportunities. Net gains average all 49 plants.",
    ["Charge", "Cover", "Chosen", "Hits", "Missed", "All net", "Screen net"],
    rows,
)
emit(
    r"""At the common rate, lower wear offsets a higher bill. Omitting the best plant lowers the mean to 0.29 EUR. At matched rates the 95\% plant intervals are $[-39.1,119.5]$ EUR in 2016 and $[62.4,111.5]$ in 2017. The 2017 plants account for 75.4\% of the aggregate net gain. Plant composition and prices differ across years."""
)
src(
    "extension_months.csv (index), extension_summary.csv and industry_screen.csv. The year-specific rule-selection periods are June--July."
)

for year, n in [("2016", 20), ("2017", 29)]:
    topic(6, "Industrial profiles from " + year)
    ids = [k for k in sites if year in k]
    assert len(ids) == n
    emit(
        r"""The identifier gives the final two digits of the archive key \texttt{IP"""
        + year
        + r"""\_nn}. Rated energy $E$ is in kWh and $\lambda$ is the matched excess rate in EUR/kWh. Energy, Uniform and Matched give evaluation gains under each tariff. Cal.\ reports the matched gain in the two selection months. The last column indicates whether Cal.\ exceeded 50 EUR."""
    )
    rows = []
    for k in ids:
        g = stats.loc[k]
        rows.append(
            [
                meter(k),
                g.E,
                clean(g.rate, 3),
                *it.loc[k, choices],
                im.loc[k, "validation"],
                "Yes" if im.loc[k, "selected"] else "No",
            ]
        )
    rows.append(
        [
            "Mean",
            "--",
            "--",
            *it.loc[ids, choices].mean(),
            im.loc[ids, "validation"].mean(),
            str(int(im.loc[ids, "selected"].sum())) + r" yes",
        ]
    )
    table(
        "Monthly gains in EUR for "
        + str(n)
        + " profiles. The test window is August--November "
        + year
        + ". A positive gain can still fall short of the fee.",
        ["ID", "$E$", r"$\lambda$", "Energy", "Uniform", "Matched", "Cal.", "Select"],
        rows,
        breaks=sorted(set([10, 20, n])),
    )
    if year == "2016":
        emit(
            r"""\subsubsection*{Influential observations}
The common-rate gain reaches 226.61 EUR at profile 11 and falls to $-146.76$ EUR at profile 13. At the matched rate the largest gain occurs at profile 10 and the largest loss at profile 15. A single rate change can therefore alter both the average effect and the identity of the most influential meter.

The energy-only comparison uses the same battery sizes and import prices. All energy-only gains are positive in this cohort, yet even the largest falls short of 4 EUR per month. The matched-rate comparison measures the response to an additional modeled charge."""
        )
    else:
        emit(
            r"""\subsubsection*{Accounting for the missing identifier}
Profile 28 is identical to profile 27 through November. We retain profile 27 and leave the original identifiers unchanged. December is incomplete in the 2017 source and is excluded in both years. Timestamps are treated as local quarter ends. We remove the four nonexistent spring slots and retain both occurrences of the repeated autumn hour.

The source provides demand measurements. It does not establish the customer's actual demand charge, the price paid for energy or the capacity of an installed battery."""
        )
    src(
        "data/industry.json, extension_months.csv and industry_screen.csv. Braeuer (2020), industrial load profiles, doi:10.5281/zenodo.3899018."
    )

topic(7, "Numerical agreement and controller resolution")
emit(
    r"""Under contemporaneous load observation, the critical slope is
$\lambda_c=w+[p(1-\rho)+w]/\rho=0.102959$ EUR/kWh at the reference settings. For the 42 initial profiles we compare the exact gap in Proposition 1 with the cost difference from a perfect-information calculation. This diagnostic uses one complete sequence per meter."""
)
rows = []
for test, l in [(True, r"$\lambda\geq\lambda_c$"), (False, r"$\lambda<\lambda_c$")]:
    g = checks[checks.high == test]
    rows.append(
        [
            l,
            str(len(g)),
            clean(g.slope.min(), 3),
            clean(g.slope.max(), 3),
            g.gap.min(),
            g.gap.max(),
            r"$%.2f\times10^{%d}$"
            % (
                g.oracle_error.abs().max()
                / 10.0 ** np.floor(np.log10(g.oracle_error.abs().max())),
                np.floor(np.log10(g.oracle_error.abs().max())),
            ),
        ]
    )
table(
    "Full-sequence gaps in EUR. Rates are in EUR/kWh. The last column gives the largest absolute discrepancy between the identity and the numerical calculation.",
    ["Regime", "Meters", "Min rate", "Max rate", "Min gap", "Max gap", "Error"],
    rows,
)
emit(
    r"""\par\noindent{\small MT 093 is the sole meter below the critical slope. Its 66.14 EUR gap covers a complete six-month history. Advance commands used in the economic comparisons cannot observe the contemporaneous demand.}
\subsubsection*{Two implementations of daily planning}
The accelerated computation groups continuation terms when no forecast node clips the command. Rounding and the order used to resolve equal candidate values can change downstream actions. The following pairs use the same 35 meters, price paths and rules."""
)
rows = []
for k in paths:
    g = ep[ep.case == k]
    rows.append(
        [
            k[-4:],
            g.original.mean(),
            g.replicate.mean(),
            clean(g.implementation_delta.mean(), 3),
            g.serial.mean(),
            g.serial_delta.mean(),
        ]
    )
table(
    "Reconciliation in \\unit. Change is paired base minus original. Serial lift subtracts the paired base from the serial variant before averaging.",
    ["DE-LU", "Original", "Paired base", "Change", "Serial", "Serial lift"],
    rows,
)
emit(
    r"""\subsubsection*{Execution at finer time resolution}
At the two OPSD meters we hold the quarter-hour request fixed and apply the nonexport limit at each minute. The next inventory uses the energy actually executed. A separate calculation refines the action and inventory grids at quarter-hour resolution."""
)
dev = read("device")
rows = []
for k, l in [
    ("historical", "DE 2017"),
    ("tou20", "TOU 0.20"),
    ("irish", "Irish"),
    ("da2022", "DE-LU 2022"),
]:
    g = dev[dev.case == k]
    x = g.groupby("variant").gain.mean()
    rows.append(
        [
            l,
            x.trace,
            x.device,
            x.device - x.trace,
            x.resolution,
            clean(g[g.variant == "device"].ridge_change.abs().max(), 3),
        ]
    )
table(
    "Mean direct gains over 14 meter-months. Change compares minute feedback with the base. Peak reports the largest absolute monthly planner peak change from minute feedback, in kW.",
    ["Schedule", "Base", "Minute", "Change", "Fine grid", "Peak"],
    rows,
)
emit(
    r"""Minute-level clipping tests the effect of nonexport enforcement. It leaves the decision interval unchanged and does not simulate inverter delay or measurement noise."""
)
src(
    "certificate.csv, direct_paired.csv and device.csv. For the DE 2017 and TOU 0.20 base estimates in Table S19, see Section 4.3 of the main article."
)

topic(7, "Replicating and checking the comparisons")
grid = read("grid_months")
replay = read("replay").query(
    "case=='monthly' and method=='markov' and variant in ['base','fine']"
)
gm = replay.groupby("variant").gain.mean()
assert len(grid) == 44 and np.isclose(gm["base"] - gm.fine, grid.cost_change.mean())
emit(
    r"""The Markov calculation over seven development meters uses an inventory grid and a running-peak grid. The refined calculation doubles the subdivisions of each axis and halves the power increment. Both compare with the same calibrated rule. The four-hour rollout in Section S5 is a separate experiment."""
)
rows = []
for v, l in [("base", r"$17\times41$"), ("fine", r"$33\times81$")]:
    g = replay[replay.variant == v]
    rows.append(
        [l, str(len(g)), g.gain.mean(), g.gain.median(), g.gain.min(), g.gain.max()]
    )
table(
    "Mean, median and extremes across individual development meter-months. Positive values favor the Markov planner. All amounts are in EUR.",
    ["Grid", "Months", "Mean", "Median", "Minimum", "Maximum"],
    rows,
)
emit(
    r"""The median absolute change in monthly cost is """
    + clean(grid.cost_change.abs().median())
    + r""" EUR. The largest is """
    + clean(grid.cost_change.abs().max())
    + r""" EUR. The aggregate ordering survives refinement, while individual months remain sensitive to resolution.
\subsubsection*{Checks from the replication archive}
Use a fresh extraction of the archive and a 64-bit Python 3.11 environment. Run the following commands from the archive root. The last command rebuilds the supplement and fee calculator from stored results.
\begin{small}\begin{verbatim}
python -m pip install -r requirements.txt
python reproduce.py smoke
python reproduce.py check
python supplementary/build.py --out companion
\end{verbatim}\end{small}
The smoke test repeats selected cases. The check verifies inputs, tables and solver outputs. To rerun all controllers, choose a fresh destination and execute
\begin{small}\begin{verbatim}
python reproduce.py full --workers 3 --dest rerun
\end{verbatim}\end{small}
Run \verb|pdflatex supplement.tex| twice in the generated companion folder to typeset the report."""
)
table(
    "Independent tests in the replication code. The error column gives upper bounds on the largest absolute discrepancies in EUR, rounded upward from the reference run.",
    ["Comparison", "Tests", "Error bound", "Program"],
    [
        [
            "Flat-price identity",
            "200",
            r"$1.90\times10^{-11}$",
            r"\texttt{certificate.py}",
        ],
        ["Perfect information", "66", r"$1.50\times10^{-10}$", r"\texttt{checks.py}"],
        ["Monthly decisions", "100", r"$2.85\times10^{-14}$", r"\texttt{checks.py}"],
        [
            "Direct state values",
            "800",
            r"$1.16\times10^{-14}$",
            r"\texttt{extension\_checks.py}",
        ],
    ],
    fmt="lrrl",
)
emit(
    r"""\subsubsection*{Data sources}
OPSD Household Data (2020-04-15) supplies the first German pair. The Portuguese series are from Trindade (2015), doi:10.24432/C58C86. The plant data are from Braeuer (2020), doi:10.5281/zenodo.3899018. OPSD Time Series (2018-06-30) supplies the aligned hourly index and SMARD the DE-LU transfers. The archive records each transformation and the original tariff documents."""
)
src(
    "grid_months.csv, replay.csv, data/SOURCES.md and experiments/. See README.md for the full file map, environment and detailed run instructions."
)
emit(r"\end{document}")
assert set(topics) == set(range(1, 8)) and nt == 21 and nf == 6
document = "\n".join(tex) + "\n"
document = re.sub(
    r"\bTable S(\d+)", lambda m: r"Table~\ref{tab:s" + m[1] + "}", document
)
document = re.sub(
    r"\bSection S([1-7])\b", lambda m: r"Section~\ref{sec:s" + m[1] + "}", document
)
document = document.replace(
    "Tables S15 and S16", r"Tables~\ref{tab:s15} and~\ref{tab:s16}"
)
(dest / "supplement.tex").write_text(document, encoding="utf8")
print(f"Built {len(set(topics))} sections, {nt} tables and {nf} graphics in {dest}")


# Build the self-contained fee explorer from the same two screening panels.
data = {"extra": {}, "index": {}}
for k in cases:
    data["extra"][k] = [[s, val.loc[s, k], fx.loc[s, k]] for s in extra]
    for row in policy[policy.case == k].itertuples():
        chosen = val[k] > row.fee
        net = fx[k] - row.fee
        assert np.isclose(net.where(chosen, 0).mean(), row.screen)
        assert np.isclose(net.mean(), row.always)
        assert chosen.sum() == row.adopt and (chosen & (net > 0)).sum() == row.wins
for k in choices:
    v = scr[scr.variant == k].set_index("site").loc[sites]
    assert np.allclose((v.test - 50).where(v.validation > 50, 0), v.screen_net)
    data["index"][k] = [[s, v.loc[s, "validation"], v.loc[s, "test"]] for s in sites]
template = (Path(__file__).parent / "explorer.template.html").read_text(
    encoding="utf-8"
)
assert template.count("@@DATA@@") == 1
(dest / "Fee_explorer.html").write_text(
    template.replace(
        "@@DATA@@", json.dumps(data, allow_nan=False, separators=(",", ":"))
    ),
    encoding="utf8",
)
