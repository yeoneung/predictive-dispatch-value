"""Draw vector figures and regenerate numerical rows from the checked analysis."""

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import argparse

from design import ROOT, inputs, prices
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D

teal = "#006960"
rust = "#B7451C"
navy = "#16334C"
gray = "#718393"
light = "#DDE6EB"
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 9,
        "axes.titlesize": 10,
        "axes.titleweight": "bold",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#93A5B2",
        "axes.labelcolor": navy,
        "axes.titlecolor": navy,
        "xtick.color": navy,
        "ytick.color": navy,
        "text.color": navy,
        "pdf.fonttype": 42,
        "legend.frameon": False,
        "axes.axisbelow": True,
        "lines.linewidth": 1.7,
        "axes.grid": False,
        "xtick.major.size": 3,
        "ytick.major.size": 3,
    }
)
N = ["flat", "tou20", "tou30", "irish", "da2022", "da2024"]
names = [
    "Flat",
    "Two bands, 0.20",
    "Two bands, 0.30",
    "Irish bands",
    "DE-LU 2022",
    "DE-LU 2024",
]
short = ["Flat", "TOU 0.20", "TOU 0.30", "Irish", "DE-LU 2022", "DE-LU 2024"]


def main(data, res, out):
    out.mkdir(exist_ok=True)

    def save(fig, key):
        fig.savefig(
            out / (key + ".pdf"),
            bbox_inches="tight",
            pad_inches=0.055,
            metadata={"CreationDate": None},
        )
        plt.close(fig)

    def tab(key, rows):
        (out / (key + ".tex")).write_text(
            "\n".join(" & ".join(line) + r" \\" for line in rows) + "\n",
            encoding="utf8",
        )

    read = lambda n: pd.read_csv(data / (n + ".csv"))
    a = read("comparisons").query("panel=='extra' and reference=='strong'")
    mc = a.query("method=='markov'").set_index("case").loc[N]
    rd = a.query("method=='ridge8'").set_index("case").loc[N]
    b = read("certainty").groupby("case").mean(numeric_only=True)
    c = (
        read("contrasts")
        .query("panel=='core' and method=='markov'")
        .pivot(index="case", columns="variant", values="mean")
    )
    d = read("fee_policy")
    fb = read("device").groupby(["case", "variant"]).gain.mean()
    y = np.arange(len(N))[::-1]
    fig, ax = plt.subplots(figsize=(7.15, 2.86))
    ax.grid(axis="x", color=light, lw=0.7)
    ax.axvline(0, color=gray, lw=0.95)
    ax.barh(y, rd.headroom, color=light, height=0.49, label="Perfect information")
    ax.scatter(
        mc["mean"], y - 0.09, color=rust, marker="s", s=21, label="Markov", zorder=4
    )
    ax.errorbar(
        rd["mean"],
        y + 0.09,
        xerr=[rd["mean"] - rd.lo2, rd.hi2 - rd["mean"]],
        fmt="o",
        color=teal,
        markersize=5,
        capsize=3,
        label="Direct distribution",
    )
    for xx, yy in zip(rd.headroom, y):
        ax.text(xx + 4, yy, f"{xx:.0f}", va="center", fontsize=8)
    ax.set_yticks(y, names)
    ax.set_xlim(-70, 390)
    ax.set_ylim(-0.65, 5.65)
    ax.set_xlabel("Saving over the expanded rule (EUR per meter-month)")
    ax.legend(ncol=3, loc="lower center", bbox_to_anchor=(0.5, 1.0), fontsize=8.5)
    save(fig, "fig1")
    fig, axs = plt.subplots(
        1, 2, figsize=(7.4, 2.8), sharey=True, gridspec_kw={"width_ratios": [1, 1.2]}
    )
    for ax in axs:
        ax.axhline(0, color=gray, lw=0.85)
        ax.grid(axis="y", color=light, lw=0.6)
    ax = axs[0]
    x = np.arange(0, 0.31, 0.05)
    ax.plot(
        x,
        c.loc[["flat", "tou05", "tou10", "tou15", "tou20", "tou25", "tou30"], "base"],
        marker="o",
        ms=4,
        color=teal,
    )
    ax.set_xticks([0, 0.1, 0.2, 0.3])
    ax.set_ylim(-85, 205)
    ax.set_ylabel("EUR per meter-month")
    ax.set_xlabel("Daily spread (EUR/kWh)")
    ax.set_title("(a)  Fixed hours, 08–20", loc="left")
    ax = axs[1]
    for i, label in enumerate(["early", "tou20", "late", "split"]):
        val = c.loc[label, "base"]
        ax.bar(i, val, color=teal if val > 0 else rust, width=0.6)
        ax.text(
            i,
            val + np.sign(val) * 6,
            f"{val:.1f}",
            ha="center",
            va="bottom" if val > 0 else "top",
            fontsize=8,
        )
    ax.set_xticks(range(4), ["00–12", "08–20", "12–24", "Split"])
    ax.set_title("(b)  Fixed spread, EUR 0.20/kWh", loc="left")
    ax.set_xlabel("High-price hours (local time)")
    fig.subplots_adjust(wspace=0.11)
    save(fig, "fig2")
    f, v, t, P, G, lam = inputs("industrial1")
    day = pd.to_datetime(t["ns"], utc=True).tz_convert("Europe/Berlin").date
    date = (
        pd.Series(np.maximum(0, t["kw"] - G), index=day).groupby(level=0).sum().idxmax()
    )
    ix = np.where(day == date)[0]
    assert len(ix) == 96
    B = 0.76 * P * 2
    fig, axs = plt.subplots(
        4,
        2,
        figsize=(7.45, 5.35),
        sharex=True,
        sharey="row",
        gridspec_kw={"height_ratios": [0.75, 1.42, 1, 1]},
    )
    for i, (case, desc) in enumerate(
        [
            ("historical", "(a)  German index, 2017"),
            ("tou20", "(b)  Two bands, EUR 0.20/kWh"),
        ]
    ):
        with np.load(res / ("industrial1-" + case + "_trace.npz")) as z:
            a = axs[:, i]
            X = np.arange(97) * 0.25

            def draw(ax, values, color, lstyle="-", lw=1.1):
                ax.step(
                    X,
                    np.r_[values, values[-1]],
                    where="post",
                    color=color,
                    lw=lw,
                    ls=lstyle,
                )

            a[0].set_title(desc, loc="left")
            draw(a[0], prices(t, case)[ix], navy)
            draw(a[1], t["kw"][ix], gray, ":", 1.5)
            a[1].axhline(G, ls="--", color=gray, lw=0.7)
            a[2].axhline(0, color=gray, lw=0.65)
            for method, col, ls in [("rule", rust, "--"), ("ridge", teal, "-")]:
                tr = z[method]
                draw(a[1], tr[ix, 3], col, ls)
                draw(a[2], tr[ix, 1], col, ls)
                a[3].plot(
                    X,
                    10 + 80 * tr[ix[0] - 1 : ix[-1] + 1, 2] / B,
                    color=col,
                    ls=ls,
                    lw=1.2,
                )
            a[3].set_xticks(range(0, 25, 4))
            a[3].set_xlim(0, 24)
            a[3].set_xlabel("Local hour")
            for ax in a:
                ax.grid(color=light, lw=0.6)
    for ax, unit in zip(axs[:, 0], ["EUR/kWh", "Import (kW)", "Power (kW)", "SOC (%)"]):
        ax.set_ylabel(unit)
    handles = [
        Line2D([0], [0], color=color, ls=ls, label=lab)
        for color, ls, lab in [
            (gray, ":", "Original load"),
            (rust, "--", "Expanded rule"),
            (teal, "-", "Direct distribution"),
            (gray, "--", "Threshold"),
        ]
    ]
    fig.legend(
        handles=handles,
        ncol=4,
        loc="upper center",
        bbox_to_anchor=(0.52, 1),
        fontsize=8.3,
    )
    fig.subplots_adjust(top=0.87, wspace=0.085, hspace=0.21)
    save(fig, "fig3")
    fig, axs = plt.subplots(1, 2, figsize=(7.35, 2.7), sharey=True)
    for i, key in enumerate(["da2022", "da2024"]):
        ax = axs[i]
        q = d[d.case == key]
        q = q[q.fee <= 150]
        ax.axhline(0, color=gray, lw=0.8)
        ax.grid(axis="y", color=light, lw=0.6)
        ax.plot(q.fee, q.always, color=rust, ls="--", label="All meters")
        ax.plot(q.fee, q.screen, color=teal, label="Validation screen")
        ax.axvline(50, lw=0.8, color=gray, ls=":")
        ax.set_title(["(a)  DE-LU 2022", "(b)  DE-LU 2024"][i], loc="left")
        ax.set_xlabel("Monthly fee (EUR)")
        ax.set_xlim(0, 150)
    axs[0].set_ylabel("Net EUR per meter-month")
    axs[1].legend(loc="lower left", fontsize=8.2)
    fig.subplots_adjust(wspace=0.12)
    save(fig, "fig4")
    tab(
        "effect",
        [
            [
                short[i],
                f"{mc.loc[n, 'mean']:.2f}",
                f"{b.loc[n, 'gain']:.2f}",
                f"{rd.loc[n, 'mean']:.2f}",
                f"[{rd.loc[n, 'lo2']:.1f}, {rd.loc[n, 'hi2']:.1f}]",
                f"[{rd.loc[n, 'sites_lo']:.1f}, {rd.loc[n, 'sites_hi']:.1f}]",
                str(int(rd.loc[n, "win"])),
                f"{rd.loc[n, 'share']:.2f}",
            ]
            for i, n in enumerate(N)
        ],
    )
    extra = read("extension_summary").set_index(["panel", "case", "variant"])

    def lookup(panel, name, ch):
        return extra.loc[(panel, name, ch)]

    ind_rows = []
    for ch, label in [
        ("energy", "None"),
        ("uniform", "0.15 EUR/kWh"),
        ("matched", "Matched"),
    ]:
        r = lookup("pooled", "index", ch)
        ind_rows.append(
            [label]
            + [
                f"{lookup(panel, 'index', ch)['mean']:.2f}"
                for panel in ("industry2016", "industry2017", "pooled")
            ]
            + [
                f"{r['median']:.2f}",
                str(int(r.win)),
                f"[{r.sites_lo:.1f}, {r.sites_hi:.1f}]",
            ]
        )
    tab("industrial", ind_rows)
    industrial = read("extension_months").query(
        "case == 'index' and variant == 'matched'"
    )
    profiles = industrial.groupby(["panel", "site"])[
        ["capacity", "penalty", "gain"]
    ].mean()
    cohorts = []
    for panel in ("industry2016", "industry2017"):
        g = profiles.loc[panel]
        row = lookup(panel, "index", "matched")
        assert np.isclose(g.gain.mean(), row["mean"]) and len(g) == row.sites
        cohorts.append(
            [
                panel[-4:],
                str(len(g)),
                f"{g.capacity.mean():.0f}",
                f"{g.penalty.mean():.2f}",
                f"{g.gain.mean():.2f}",
                f"[{row.sites_lo:.1f}, {row.sites_hi:.1f}]",
            ]
        )
    assert np.isclose(
        industrial.loc[industrial.panel == "industry2017", "gain"].sum()
        / industrial.gain.sum(),
        0.753617,
        atol=1e-6,
    )
    tab("cohorts", cohorts)
    labels = [
        ("extra", "da2022", "DE-LU 2022"),
        ("extra", "da2024", "DE-LU 2024"),
        ("core", "historical", "DE 2017"),
        ("core", "flat", "Flat"),
        ("core", "tou20", "TOU 0.20"),
        ("core", "tou30", "TOU 0.30"),
        ("core", "irish", "Irish"),
    ]
    for key, cols in [
        ("sensitivity", ["replicate", "serial", "nodes16", "tail", "fine", "power"]),
        ("physics", ["wear05", "wear2", "curve", "stress", "eta90", "eta98"]),
    ]:
        tab(
            key,
            [
                [label] + [f"{lookup(panel, n, ch)['mean']:.2f}" for ch in cols]
                for panel, n, label in labels
            ],
        )
    m = read("serial_scores").query("depth==4").median(numeric_only=True)
    baseline = read("direct_metrics").median(numeric_only=True)
    tab(
        "serial",
        [
            [
                "Direct, serial",
                f"{100 * baseline.prob:.2f}",
                f"{baseline.pred_magnitude:.2f}",
                f"{baseline.brier:.4f}",
                f"{100 * m.serial:.2f}",
                f"{m.brier_serial:.4f}",
                f"{baseline.mae:.2f}",
            ]
        ],
    )
    tab(
        "statistics",
        [
            [short[i]]
            + [
                f"[{r[l]:.1f}, {r[h]:.1f}]"
                for l, h in [
                    ("lo1", "hi1"),
                    ("lo3", "hi3"),
                    ("sites_lo", "sites_hi"),
                    ("low_loo", "high_loo"),
                ]
            ]
            for i, (_, r) in enumerate(rd.iterrows())
        ],
    )
    d = d[d.fee == 50].set_index("case")
    tab(
        "fees",
        [
            [
                short[i],
                str(int(d.loc[n, "adopt"])),
                str(int(d.loc[n, "wins"])),
                f"{d.loc[n, 'always']:.2f}",
                f"{d.loc[n, 'screen']:.2f}",
                f"{d.loc[n, 'net_per_adopter']:.2f}",
            ]
            for i, n in enumerate(N)
        ],
    )
    tab(
        "feedback",
        [
            [label]
            + [f"{fb.loc[(case, v)]:.2f}" for v in ["trace", "device", "resolution"]]
            for label, case in zip(
                ["DE 2017", "TOU 0.20", "Irish", "DE-LU 2022"],
                ["historical", "tou20", "irish", "da2022"],
            )
        ],
    )
    print("Figure day", date)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default="results")
    ap.add_argument("--analysis", default="analysis")
    ap.add_argument("--out", default="manuscript")
    a = ap.parse_args()
    main(ROOT / a.analysis, ROOT / a.input, ROOT / a.out)
