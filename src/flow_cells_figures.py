"""flow_cells_test figures and summary, from the CSVs written by flow_cells_test.py (any mix of seeds and periods).

  python src/flow_cells_figures.py              # writes analysis/figures/nb33_*.png and prints the summary tables
  python src/flow_cells_figures.py --toy
"""
import argparse, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path
from scipy.stats import spearmanr
from jtalk_core import ROOT

ap = argparse.ArgumentParser(); ap.add_argument("--toy", action="store_true"); ap.add_argument("--k", type=int, default=5, help="k shown in the readout and blind-nudge figures"); a = ap.parse_args()
R = ROOT if not a.toy else Path("toyroot"); IN = R / "analysis/five_cells"; FIG = R / "analysis/figures"; FIG.mkdir(parents=True, exist_ok=True)
rd = lambda p: pd.concat([pd.read_csv(f, dtype={"basin": str}) for f in sorted(IN.glob(p))], ignore_index=True)
P, Rd, N = rd("nb33_patch_*.csv"), rd("nb33_readout_*.csv"), rd("nb33_blind_*.csv")
for df in (P, Rd, N): df["basin"] = df.basin.str.zfill(8)
NAMES = {"06623800": "Encampment R., WY", "09066300": "Middle Cr., CO", "09312600": "White R., UT", "13235000": "SF Payette R., ID", "12178100": "Newhalem Cr., WA"}
BCOL = dict(zip(NAMES, ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4"]))      # default validated categorical slots 1-5
INK, MUTED, GRID = "#222222", "#55637a", "#e3e5e8"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
                     "axes.spines.top": False, "axes.spines.right": False})
P["group"] = P.split.where(~P.split.str.startswith("1990s"), "1990s (never analysed)")
GROUPS = [g for g in ["find basin, find years", "find basin, other years", "other basins", "1990s (never analysed)"] if g in set(P.group)]
TITLES = {"find basin, find years": "Where the cells were found\n(Encampment, WY2009–11)", "find basin, other years": "Same basin,\nother years (2012–14)",
          "other basins": "Other four basins\n(2009–14)", "1990s (never analysed)": "All five basins,\nWY1990–99"}
ks = sorted({int(p.split()[1]) for p in P.part.unique() if p.startswith("top ")})
PARTS = [f"top {k} cells" for k in ks] + ["snow-tracking cells", f"{a.k} random cells"]
LAB = {**{f"top {k} cells": f"top {k}\ncells" for k in ks}, "snow-tracking cells": "cells that\ntrack snow", f"{a.k} random cells": f"{a.k} random\ncells"}
COL = {**{f"top {k} cells": c for k, c in zip(ks, ["#86b6ef", "#3b6fb6", "#1c5cab", "#104281"])}, "snow-tracking cells": "#5a9e6f", f"{a.k} random cells": "#888888"}

# ---- figure 1: recovery, by where it is tested --------------------------------------------------------------------------------------
fig, axs = plt.subplots(1, len(GROUPS), figsize=(3.3 * len(GROUPS) + .6, 4.6), sharey=True); axs = np.atleast_1d(axs); rng = np.random.default_rng(0)
for ax, g in zip(axs, GROUPS):
    D = P[P.group == g]
    for j, part in enumerate(PARTS):
        v = D[D.part == part].recovered.values
        if not len(v): continue
        med = np.median(v); ax.bar(j, med, .7, color=COL[part], zorder=2)
        ax.scatter(j + rng.uniform(-.22, .22, len(v)), np.clip(v, -.4, 1.6), s=7, color=INK, alpha=.35, lw=0, zorder=3)
        ax.text(j, 1.62, f"{med:.0%}", ha="center", va="bottom", fontsize=10, color=INK, fontweight="bold")
    ax.axhline(1, color=MUTED, ls="--", lw=1); ax.axhline(0, color=MUTED, lw=.8)
    ax.set_xticks(range(len(PARTS))); ax.set_xticklabels([LAB[p] for p in PARTS], fontsize=9); ax.set_title(TITLES[g], fontsize=11, color=INK, pad=18)
    ax.yaxis.grid(True, color=GRID, zorder=0); ax.set_ylim(-.45, 1.75)
axs[0].set_ylabel("share of the snowfall effect\non melt flow recovered"); axs[0].yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
axs[-1].text(len(PARTS) - .5, 1.02, "whole state change", ha="right", va="bottom", fontsize=8, color=MUTED)
fig.text(.5, -.02, f"Cells found once (Encampment R., WY2009–11, same model version), then tested elsewhere. Only the chosen cells get the change; all others keep normal values.\n"
         f"Bars: median. Dots: one per basin, year, snowfall change (×0.7 / ×1.3) and model version; clipped to the axis.", ha="center", va="top", fontsize=8.5, color=MUTED)
fig.tight_layout(); fig.savefig(FIG / "nb33_recovery.png", dpi=200, bbox_inches="tight"); plt.close(fig)

# ---- figure 2: readout. daily match to snow, and 1 March vs winter snowfall across years ----------------------------------------------
RO = [f"top {a.k} cells", "all 256 cells", "best snow-tracking cell"]; RCOL = {RO[0]: "#3b6fb6", RO[1]: "#9ec5f4", RO[2]: "#5a9e6f"}
Rd["period_label"] = np.where(Rd.period == "recent", "2009–14", "1990–99")
yr = Rd.groupby(["seed", "period_label", "basin", "readout"]).apply(lambda g: spearmanr(g.mar1, g.winter_snowfall_mm).correlation if g.mar1.notna().sum() > 3 else np.nan, include_groups=False).rename("years_rho").reset_index()
dy = Rd.groupby(["seed", "period_label", "basin", "readout"]).daily_rho_swe.median().abs().rename("daily_rho").reset_index()
fig, axs = plt.subplots(1, 2, figsize=(11.5, 4.4))
for ax, (df, col, ttl) in zip(axs, [(dy, "daily_rho", "Follows snow on the ground, day by day\n(|rank correlation| within each water year)"),
                                    (yr, "years_rho", "1 March value ranks the winters by snowfall\n(rank correlation across water years)")]):
    for j, ro in enumerate(RO):
        for i, b in enumerate(NAMES):
            v = df[(df.readout == ro) & (df.basin == b)][col].dropna().values; x = i + (j - 1) * .26
            if len(v): ax.bar(x, np.median(v), .24, color=RCOL[ro], zorder=2, label=ro if i == 0 else None); ax.scatter(np.full(len(v), x), v, s=9, color=INK, alpha=.5, lw=0, zorder=3)
    ax.set_xticks(range(len(NAMES))); ax.set_xticklabels(["Encampment", "Middle Cr.", "White R.", "SF Payette", "Newhalem"], fontsize=9); ax.set_title(ttl, fontsize=11, color=INK)
    ax.axhline(0, color=MUTED, lw=.8); ax.set_ylim(-1.05, 1.05); ax.yaxis.grid(True, color=GRID, zorder=0)
axs[0].legend(loc="upper center", bbox_to_anchor=(1.1, -.12), ncol=3, frameon=False, fontsize=9.5)
fig.text(.5, -.04, f"Readout = sum over cells of (sensitivity of total April–September flow, from Encampment WY2009–11) × cell state. Bars: median; dots: model versions and periods.\n"
         f"Snow reference: SPIReS where available, a degree-day index otherwise (always in the 1990s).", ha="center", va="top", fontsize=8.5, color=MUTED)
fig.tight_layout(); fig.savefig(FIG / "nb33_readout.png", dpi=200, bbox_inches="tight"); plt.close(fig)

# ---- figure 3: blind nudge against the real snowfall run -----------------------------------------------------------------------------
D = N[N.k == a.k]; fig, ax = plt.subplots(figsize=(5.6, 5.2)); lim = np.nanpercentile(np.abs(np.r_[D.melt_flow_change_mm, D.blind_change_mm]), 99) * 1.08
ax.plot([-lim, lim], [-lim, lim], color=MUTED, ls="--", lw=1, zorder=1); ax.axhline(0, color=GRID, lw=.8); ax.axvline(0, color=GRID, lw=.8)
for b, nm in NAMES.items():
    for per, mk in (("recent", "o"), ("1990s", "^")):
        d = D[(D.basin == b) & (D.period == per)]
        if len(d): ax.scatter(d.melt_flow_change_mm, d.blind_change_mm, s=22, marker=mk, color=BCOL[b], edgecolor="white", lw=.5, zorder=3, label=nm if per == "recent" else None)
ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim); ax.set_aspect("equal")
ax.set_xlabel("melt-season flow change, real snowfall run (mm)"); ax.set_ylabel(f"flow change from nudging only\nthe top {a.k} cells (mm)")
ax.set_title(f"Nudging {a.k} cells from the snowfall amount alone", fontsize=11, color=INK)
ax.legend(frameon=False, fontsize=8.5, loc="upper left"); ax.text(.98, .02, "circles 2009–14, triangles 1990–99\ndashed line: perfect match", transform=ax.transAxes, ha="right", va="bottom", fontsize=8, color=MUTED)
fig.tight_layout(); fig.savefig(FIG / "nb33_blind_nudge.png", dpi=200, bbox_inches="tight"); plt.close(fig)

# ---- summary ------------------------------------------------------------------------------------------------------------------------
print("recovered (median), by where tested:"); print(P[P.part.isin(PARTS + ["whole change"])].groupby(["part", "group"]).recovered.median().unstack("group")[GROUPS].round(2).to_string())
print("\nshare of the snowfall-driven state change inside each part (median):"); print(P[P.part.isin(PARTS)].groupby(["part", "group"]).share_of_change.median().unstack("group")[GROUPS].round(3).to_string())
print("\nreadout, median over basins/seeds/periods: daily |rho| and year-ranking rho"); print(pd.concat([dy.groupby("readout").daily_rho.median(), yr.groupby("readout").years_rho.median()], axis=1).round(2).to_string())
print(f"\nblind nudge (top {a.k}): median ratio to the real change {D.ratio.median():.2f}; rank correlation with the real change {spearmanr(D.melt_flow_change_mm, D.blind_change_mm).correlation:.2f}")
print(f"\nfigures: {FIG}/nb33_recovery.png, nb33_readout.png, nb33_blind_nudge.png")
