"""Generate manuscript figures (black/gray only, vector PDF + 400 dpi PNG)."""
import pathlib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

ROOT = pathlib.Path(r"D:\trae-workspace\projects\jos-conformal-backfill")
RES = ROOT / "results"
FIG = ROOT / "paper" / "figures"
FIG.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9,
    "axes.labelsize": 9,
    "axes.titlesize": 9,
    "legend.fontsize": 8,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "axes.edgecolor": "black",
    "axes.linewidth": 0.8,
    "lines.linewidth": 1.2,
    "lines.color": "black",
    "text.color": "black",
    "axes.labelcolor": "black",
    "xtick.color": "black",
    "ytick.color": "black",
    "hatch.linewidth": 0.5,
})

SHORT = {
    "SDSC-SP2-1998-4.2-cln": "SP2",
    "SDSC-BLUE-2000-4.2-cln": "BLUE",
    "HPC2N-2002-2.2-cln": "HPC2N",
    "LANL-CM5-1994-4.1-cln": "LANL",
    "DAS2-fs4-2003-1.1-cln": "DAS2",
    "DAS2-fs4-2003-1.1-cln.swf.gz": "DAS2",
    "HPC2N-2002-2.2-cln.swf.gz": "HPC2N",
    "LANL-CM5-1994-4.1-cln.swf.gz": "LANL",
    "SDSC-BLUE-2000-4.2-cln.swf.gz": "BLUE",
    "SDSC-SP2-1998-4.2-cln.swf.gz": "SP2",
}
GRAY = ["0.00", "0.35", "0.55", "0.75", "0.90"]
MARKERS = ["o", "s", "^", "D", "v"]


def save(fig, name):
    fig.savefig(FIG / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(FIG / f"{name}.png", dpi=400, bbox_inches="tight")
    plt.close(fig)
    print("saved", name)


# ---------------- Fig 1: mechanism schematic ----------------
def fig1():
    fig, ax = plt.subplots(figsize=(7.4, 4.0))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 6.6)
    ax.axis("off")

    def box(x, y, w, h, title, body, fill="white", body_size=7.2):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.06,rounding_size=0.12",
                                    linewidth=1.0, edgecolor="black", facecolor=fill))
        ax.text(x + w / 2, y + h - 0.16, title, ha="center", va="top", fontsize=8.4, fontweight="bold")
        ax.text(x + w / 2, y + h - 0.50, body, ha="center", va="top", fontsize=body_size, linespacing=1.35)

    box(3.1, 5.35, 3.8, 1.05, "FIFO queue",
        "head job $H$ blocked ($p_H >$ free)\ncandidates $j = 1,\\dots,k$ behind $H$", fill="0.95")
    box(0.10, 2.15, 3.65, 2.55, "Reservation side",
        "(keeps shadow long)\nrunning jobs $i$: estimate\n"
        "$\\hat{T}_i=\\max(r_i,\\;U_{\\mathrm{cond}}(x_i;\\,\\delta/2))$\n"
        "$t_{\\mathrm{res}}$ computed from $\\hat{T}_i$\n"
        "floor guards underestimation", fill="0.90")
    box(6.25, 2.15, 3.65, 2.55, "Admission side",
        "(risk-controlled)\ncandidate $j$: upper bound $U_{\\mathrm{cond}}(x_j;\\,\\delta_j)$\n"
        "risk budget $\\sum_j \\delta_j \\leq \\delta_{\\mathrm{bf}}$\n"
        "value $v_j=1/\\max(\\hat{T}_j,10)$ (SPT)\n"
        "admit if fits $t_{\\mathrm{res}}$ & certified", fill="0.82")
    box(2.0, 0.25, 6.0, 1.35, "Shadow $[t,\\,t_{\\mathrm{res}})$: ACI feedback",
        "observe overrun $e\\in\\{0,1\\}$ per admitted job (shadow ends)\n"
        "$\\delta_{\\mathrm{bf}} \\leftarrow \\mathrm{clip}\\left(\\delta_{\\mathrm{bf}}-\\gamma(e-\\delta),\\;0.002,\\;0.5\\right)$", fill="0.95")

    def arrow(p1, p2, style="-|>", rad=0.0, ls="-"):
        ax.add_patch(FancyArrowPatch(p1, p2, arrowstyle=style, mutation_scale=11,
                                     linewidth=1.0, color="black", linestyle=ls,
                                     connectionstyle=f"arc3,rad={rad}"))

    arrow((4.2, 5.30), (2.5, 4.75))
    arrow((5.8, 5.30), (7.5, 4.75))
    arrow((3.80, 3.40), (6.20, 3.40))
    arrow((8.05, 2.10), (6.5, 1.62), rad=0.15)
    arrow((3.5, 1.62), (1.95, 2.10), rad=0.15)
    ax.text(5.0, 3.52, "shadow length $t_{\\mathrm{res}}$", ha="center", va="bottom", fontsize=7.5)
    save(fig, "fig1_mechanism")


# ---------------- Fig 2: E0 overestimation structure ----------------
def fig2():
    tr = pd.read_csv(RES / "e0_by_trace.csv")
    bk = pd.read_csv(RES / "e0_by_runtime_bucket.csv")
    order = ["SDSC-SP2-1998-4.2-cln.swf.gz", "SDSC-BLUE-2000-4.2-cln.swf.gz",
             "HPC2N-2002-2.2-cln.swf.gz", "LANL-CM5-1994-4.1-cln.swf.gz",
             "DAS2-fs4-2003-1.1-cln.swf.gz"]
    tr["s"] = tr["trace"].map(SHORT)
    tr = tr.set_index("trace").loc[order].reset_index()
    bk["s"] = bk["trace"].map(SHORT)

    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.9))
    ax = axes[0]
    y = np.arange(len(tr))
    ax.barh(y, tr["ratio_p50"], color="0.55", edgecolor="black", height=0.6)
    ax.set_yticks(y)
    ax.set_yticklabels(tr["s"])
    ax.set_xscale("log")
    ax.set_xlabel("Median requested / actual runtime (log scale)")
    ax.set_title("(a) Per-trace overestimation")
    for i, v in enumerate(tr["ratio_p50"]):
        ax.text(v * 1.12, i, f"{v:.2f}x", va="center", fontsize=7.5)
    ax.set_xlim(0.8, 60)
    ax.axvline(1.0, color="black", linestyle="--", linewidth=0.8)
    ax.invert_yaxis()

    ax = axes[1]
    buckets = ["<=60s", "60-600s", "600-3600s", ">3600s"]
    x = np.arange(len(buckets))
    w = 0.16
    traces = [("SP2", "SDSC-SP2-1998-4.2-cln.swf.gz", "0.00", ""),
              ("BLUE", "SDSC-BLUE-2000-4.2-cln.swf.gz", "0.35", "//"),
              ("HPC2N", "HPC2N-2002-2.2-cln.swf.gz", "0.55", "\\\\"),
              ("LANL", "LANL-CM5-1994-4.1-cln.swf.gz", "0.75", "xx"),
              ("DAS2", "DAS2-fs4-2003-1.1-cln.swf.gz", "0.90", "..")]
    for i, (lab, key, c, h) in enumerate(traces):
        vals = []
        for b in buckets:
            sub = bk[(bk["trace"] == key) & (bk["bucket"] == b)]
            vals.append(float(sub["ratio_p50"].iloc[0]) if len(sub) else np.nan)
        ax.bar(x + (i - 2) * w, vals, width=w, label=lab, color=c, edgecolor="black", hatch=h)
    ax.set_yscale("log")
    ax.axhline(1.0, color="black", linestyle="--", linewidth=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(["<=60s", "60-600s", "600-3600s", ">3600s"], fontsize=7.5)
    ax.set_xlabel("Actual runtime bucket")
    ax.set_ylabel("Median requested / actual (log scale)")
    ax.set_title("(b) Overestimation by runtime bucket")
    ax.legend(ncol=3, frameon=False, loc="upper right", columnspacing=0.8, handletextpad=0.4)
    fig.tight_layout()
    save(fig, "fig2_e0_structure")


# ---------------- Fig 3: delta frontier ----------------
def fig3():
    df = pd.read_csv(RES / "p4_frontier.csv")
    df = df[df["method"] == "s6_spt_max_aci"]
    traces = ["SDSC-SP2-1998-4.2-cln", "LANL-CM5-1994-4.1-cln", "SDSC-BLUE-2000-4.2-cln"]
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.9))
    ax = axes[0]
    for i, t in enumerate(traces):
        sub = df[df["trace"] == t].sort_values("delta")
        ax.plot(sub["delta"], sub["shadow_overrun_rate"], marker=MARKERS[i], color=GRAY[i],
                markerfacecolor="white" if i == 0 else GRAY[i], label=SHORT[t])
    ds = np.array([0.01, 0.02, 0.05, 0.1, 0.2])
    ax.plot(ds, ds, linestyle="--", color="black", linewidth=0.8, label="overrun = $\\delta$")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Risk budget $\\delta$ (log scale)")
    ax.set_ylabel("Realized shadow overrun rate (log scale)")
    ax.set_title("(a) Risk tracking across $\\delta$")
    ax.legend(frameon=False, fontsize=7.2, loc="upper left")

    ax = axes[1]
    for i, t in enumerate(traces):
        sub = df[df["trace"] == t].sort_values("delta")
        ax.plot(sub["delta"], sub["bsld"], marker=MARKERS[i], color=GRAY[i],
                markerfacecolor="white" if i == 0 else GRAY[i], label=SHORT[t])
    ax.set_xscale("log")
    ax.set_xlabel("Risk budget $\\delta$ (log scale)")
    ax.set_ylabel("Bounded slowdown (BSLD)")
    ax.set_title("(b) Efficiency across $\\delta$")
    ax.legend(frameon=False, fontsize=7.2, loc="upper left")
    fig.tight_layout()
    save(fig, "fig3_delta_frontier")


# ---------------- Fig 4: drift trajectories (10 seeds) ----------------
def fig4():
    df = pd.read_csv(RES / "p6_e5_summary.csv")
    panels = [("SDSC-SP2-1998-4.2-cln", "slow_x1.5", "(a) SP2, slowdown x1.5"),
              ("LANL-CM5-1994-4.1-cln", "phase_shift", "(b) LANL, phase shift")]
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.9), sharey=True)
    for ax, (t, sc, title) in zip(axes, panels):
        for i, (m, lab, c, h) in enumerate([("s6_static", "static budget", "0.65", "o"),
                                            ("s6_aci", "ACI budget", "0.00", "s")]):
            sub = df[(df["trace"] == t) & (df["scenario"] == sc) & (df["method"] == m)]
            if len(sub) == 0:
                continue
            blk = [float(sub[f"blk{k}"].iloc[0]) for k in range(4)]
            ax.plot(range(4), blk, marker=h, color=c, linestyle="-" if i == 0 else "--",
                    markerfacecolor="white" if i == 0 else c, label=lab)
        ax.axhline(0.05, color="black", linestyle=":", linewidth=0.9, label="$\\delta=5\\%$")
        ax.set_xticks(range(4))
        ax.set_xticklabels(["Q1", "Q2", "Q3", "Q4"])
        ax.set_xlabel("Chronological block of test window")
        ax.set_title(title)
    axes[0].set_ylabel("Shadow overrun rate")
    axes[0].legend(frameon=False, fontsize=7.5, loc="upper left")
    fig.tight_layout()
    save(fig, "fig4_drift")


# ---------------- Fig 5: dual-role ablation ----------------
def fig5():
    p2 = pd.read_csv(RES / "p2_results.csv")
    p3 = pd.read_csv(RES / "p3_sim_results.csv")
    traces = ["SDSC-SP2-1998-4.2-cln", "SDSC-BLUE-2000-4.2-cln", "LANL-CM5-1994-4.1-cln"]
    methods = [("user", p2, "EASY (user est.)"),
               ("ml", p2, "point prediction"),
               ("ml_buf20", p2, "point pred. + global buffer"),
               ("cond_static", p3, "cond. tightening (static)"),
               ("cond_hybrid", p3, "decoupled (static)"),
               ("oracle", p3, "oracle")]
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.1))
    x = np.arange(len(traces))
    w = 0.13
    for j, (m, df, lab) in enumerate(methods):
        over, bs = [], []
        for t in traces:
            sub = df[(df["trace"] == t) & (df["mode"] == m)]
            over.append(float(sub["shadow_overrun_rate"].iloc[0]) if len(sub) else np.nan)
            bs.append(float(sub["bsld"].iloc[0]) if len(sub) else np.nan)
        hatch = [ "", "//", "..", "\\\\", "xx", "" ][j]
        axes[0].bar(x + (j - 2.5) * w, over, width=w, label=lab, color=GRAY[j % len(GRAY)],
                    edgecolor="black", hatch=hatch)
        axes[1].bar(x + (j - 2.5) * w, bs, width=w, label=lab, color=GRAY[j % len(GRAY)],
                    edgecolor="black", hatch=hatch)
    for ax, title, ylab in [(axes[0], "(a) Shadow overrun rate", "Shadow overrun rate"),
                            (axes[1], "(b) Bounded slowdown", "BSLD")]:
        ax.set_xticks(x)
        ax.set_xticklabels([SHORT[t] for t in traces])
        ax.set_title(title)
        ax.set_ylabel(ylab)
    axes[0].set_yscale("linear")
    axes[0].set_ylim(0, 0.42)
    axes[1].set_yscale("log")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False, fontsize=7.2,
               bbox_to_anchor=(0.5, -0.04), columnspacing=1.0, handletextpad=0.4)
    fig.tight_layout(rect=(0, 0.12, 1, 1))
    save(fig, "fig5_ablation")


# ---------------- Fig 6: per-unit distributions (main traces) ----------------
def fig6():
    d = pd.read_csv(RES / "p5_e3_units.csv")
    main = ["SDSC-SP2-1998-4.2-cln.swf.gz", "SDSC-BLUE-2000-4.2-cln.swf.gz", "LANL-CM5-1994-4.1-cln.swf.gz"]
    d = d[d["trace"].isin(main)]
    methods = [("user", "user"), ("oracle", "oracle"), ("s6_static", "s6 static"),
               ("s6_aci", "CARE-BF"), ("s6_value_aci", "value ACI"),
               ("s6_user_aci", "user-res ACI"), ("hybrid_fcfs", "hybrid FCFS")]
    labels = [m[1] for m in methods]
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.0))
    for ax, col, title, ylab, logy in [
            (axes[0], "bsld", "(a) Per-unit bounded slowdown", "BSLD (log scale)", True),
            (axes[1], "shadow_utilization", "(b) Per-unit shadow utilization", "Shadow utilization", False)]:
        data = [d[d["method"] == m[0]][col].values for m in methods]
        bp = ax.boxplot(data, positions=np.arange(len(data)), widths=0.55, patch_artist=True,
                        showfliers=False, medianprops=dict(color="black", linewidth=1.2))
        for patch in bp["boxes"]:
            patch.set_facecolor("0.92"); patch.set_edgecolor("black"); patch.set_linewidth(0.8)
        rng = np.random.default_rng(0)
        for i, vals in enumerate(data):
            ax.scatter(i + rng.uniform(-0.14, 0.14, len(vals)), vals, s=10, color="black",
                       alpha=0.75, linewidths=0)
        ax.set_xticks(np.arange(len(labels)))
        ax.set_xticklabels(labels, rotation=20, ha="right", fontsize=7.2)
        ax.set_title(title)
        ax.set_ylabel(ylab)
        if logy:
            ax.set_yscale("log")
    fig.tight_layout()
    save(fig, "fig6_units")


# ---------------- Fig 7: load sensitivity ----------------
def fig7():
    d = pd.read_csv(RES / "p7_e6_load.csv")
    traces = ["SDSC-SP2-1998-4.2-cln", "LANL-CM5-1994-4.1-cln", "SDSC-BLUE-2000-4.2-cln"]
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.9))
    for i, t in enumerate(traces):
        for m, ls, mk, fc in [("user", "--", "o", "white"), ("s6_aci", "-", "s", GRAY[i])]:
            sub = d[(d["trace"] == t) & (d["method"] == m)].sort_values("load_factor")
            lab = f"{SHORT[t]} " + ("user" if m == "user" else "CARE-BF")
            axes[0].plot(sub["load_factor"], sub["bsld"], linestyle=ls, marker=mk, color=GRAY[i],
                         markerfacecolor=fc if m == "user" else GRAY[i], label=lab)
            axes[1].plot(sub["load_factor"], sub["shadow_overrun_rate"], linestyle=ls, marker=mk,
                         color=GRAY[i], markerfacecolor=fc if m == "user" else GRAY[i], label=lab)
    axes[0].set_yscale("log")
    axes[0].set_xlabel("Load scaling factor $\\rho$")
    axes[0].set_ylabel("BSLD (log scale)")
    axes[0].set_title("(a) Bounded slowdown vs load")
    axes[0].legend(frameon=False, fontsize=6.3, loc="upper left", ncol=1)
    axes[1].axhline(0.05, color="black", linestyle=":", linewidth=0.9)
    axes[1].set_xlabel("Load scaling factor $\\rho$")
    axes[1].set_ylabel("Shadow overrun rate")
    axes[1].set_title("(b) Shadow overrun vs load")
    axes[1].text(0.72, 0.053, "$\\delta=5\\%$", fontsize=7.5)
    fig.tight_layout()
    save(fig, "fig7_load")


if __name__ == "__main__":
    fig1(); fig2(); fig3(); fig4(); fig5(); fig6(); fig7()
