"""flow_cells_test talk figures: simpler versions of the flow_cells_test results for slides, in two options each. Prints the numbers quoted in the script.

  python src/flow_cells_talk_figures.py                # five snow basins (CSVs from flow_cells_test.py)
  python src/flow_cells_talk_figures.py --all-snow     # every snow basin (cache from flow_cells_test.py --snow-basins); writes *_allsnow.png
  python src/flow_cells_talk_figures.py --all-snow --tag v2 --ks 20 --rand-k 20 --snow-label 'cells that\ntrack snow\n(median 20 per basin)'
                                                        # the talk version: 20 random cells, snow cells, linear probe, top 20 Jacobian + SVD cells
  python src/flow_cells_talk_figures.py --toy

Figures (analysis/figures/):
  nb33_talk_recovery_A   tested outside where the cells were found, pooled
  nb33_talk_recovery_B   the same bars, where the cells were found vs everywhere else
  nb33_talk_readout_A    one basin, every winter: 1 March value vs winter snowfall, five flow cells vs best snow-tracking cell
  nb33_talk_readout_B    all five basins: how well the 1 March value ranks the winters by snowfall
"""
import argparse, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path
from scipy.stats import spearmanr, rankdata
from jtalk_core import ROOT

ap = argparse.ArgumentParser(); ap.add_argument("--toy", action="store_true"); ap.add_argument("--all-snow", action="store_true")
ap.add_argument("--k", type=int, default=5); ap.add_argument("--k2", type=int, default=10); ap.add_argument("--tag", default="")
ap.add_argument("--ks", type=int, nargs="*", default=None, help="flow-cell sets to show (default: k and k2)")
ap.add_argument("--rand-k", type=int, default=None, help="size of the random-cell set shown (default: k)")
ap.add_argument("--snow-label", default="cells that\ntrack snow\n(|ρ| > 0.8 with SWE)"); ap.add_argument("--basin", default="06623800"); ap.add_argument("--seed", type=int, default=1)
a = ap.parse_args()
R = ROOT if not a.toy else Path("toyroot"); IN = R / "analysis/five_cells"; FIG = R / "analysis/figures"; FIG.mkdir(parents=True, exist_ok=True); SUF = ("_allsnow" if a.all_snow else "") + (f"_{a.tag}" if a.tag else "") + (f"_r{a.rand_k}" if a.rand_k else "") + (("_k" + "-".join(map(str, a.ks))) if a.ks else "")
if a.all_snow:
    parts = [pd.read_pickle(f) for f in sorted((IN / ("all_snow_cache" + (f"_{a.tag}" if a.tag else ""))).glob("nb33_*.pkl"))]
    P = pd.concat([p["patch"] for p in parts], ignore_index=True); Rd = pd.concat([p["readout"] for p in parts], ignore_index=True)
else:
    rd = lambda p: pd.concat([pd.read_csv(f, dtype={"basin": str}) for f in sorted(IN.glob(p))], ignore_index=True)
    P, Rd = rd("nb33_patch_*.csv"), rd("nb33_readout_*.csv")
for df in (P, Rd): df["basin"] = df.basin.astype(str).str.zfill(8)
INK, MUTED, GRID = "#222222", "#55637a", "#e3e5e8"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 12, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": MUTED,
                     "axes.spines.top": False, "axes.spines.right": False})
K, K2 = f"top {a.k} cells", f"top {a.k2} cells"
KS = a.ks or [a.k, a.k2]; RK = a.rand_k or a.k; RND = f"{RK} random cells"; PRB = "linear snow probe"
PARTS = [RND, "snow-tracking cells"] + ([PRB] if (P.part == PRB).any() else []) + [f"top {k} cells" for k in KS]
LAB = {"snow-tracking cells": a.snow_label.replace("\\n", "\n"), RND: f"{RK} random\ncells", PRB: "linear snow probe\n(information shared\nacross all 256 cells)",
       **{f"top {k} cells": f"top {k} cells from\nJacobian + SVD" for k in KS}}
BLUES = ["#86b6ef", "#3b6fb6", "#1c5cab", "#104281", "#0a2d5c"]
COL = {"snow-tracking cells": "#5a9e6f", RND: "#888888", PRB: "#8a5fb0", **{f"top {k} cells": (BLUES[min(i + (1 if len(KS) < 4 else 0), 4)] if len(KS) > 1 else "#1c5cab") for i, k in enumerate(KS)}}
P["tested"] = np.where(P.split == "find basin, find years", "found", "elsewhere")
unit = ["seed", "period", "basin"]                                                      # one dot per basin x period x model version
pct = matplotlib.ticker.PercentFormatter(1.0)


def bars(ax, D, title=None, n_note=True):
    M = D[D.part.isin(PARTS)].groupby(unit + ["part"]).recovered.median().reset_index(); rng = np.random.default_rng(1)
    for j, part in enumerate(PARTS):
        v = M[M.part == part].recovered.values
        if not len(v): continue
        med = np.median(v); ax.bar(j, med, .66, color=COL[part], zorder=2)
        ax.scatter(j + rng.uniform(-.2, .2, len(v)), np.clip(v, -.15, 1.15), s=14 if len(v) < 80 else 5, color=INK, alpha=.45 if len(v) < 80 else .25, lw=0, zorder=3)
        ax.text(j, 1.2, f"{med:.0%}", ha="center", va="bottom", fontsize=15 if len(PARTS) > 5 else 17, fontweight="bold", color=COL[part])
    ax.axhline(1, color=MUTED, ls="--", lw=1); ax.axhline(0, color=MUTED, lw=.8); ax.set_ylim(-.18, 1.35)
    ax.set_xticks(range(len(PARTS))); ax.set_xticklabels([LAB[p] for p in PARTS], fontsize=11 if len(PARTS) > 4 else 12); ax.yaxis.set_major_formatter(pct); ax.yaxis.grid(True, color=GRID, zorder=0)
    ax.text(len(PARTS) - .45, 1.01, "whole state change", ha="right", va="bottom", fontsize=9, color=MUTED)
    if title: ax.set_title(title, fontsize=13, color=INK, pad=34)
    return M


# ---- recovery A: tested outside where the cells were found ----------------------------------------------------------------------------
E = P[P["tested"] == "elsewhere"]
fig, ax = plt.subplots(figsize=(2.3 * len(PARTS) + 1.4, 5.0)); M = bars(ax, E)
ax.set_ylabel("share of the snowfall effect\non melt flow recovered")
nb, ns = E.basin.nunique(), E.seed.nunique(); per = " and ".join(sorted({"2009–14" if p == "recent" else "1990–99" for p in E.period}))
fig.text(.5, -.03, f"Cells found once (Encampment R., WY2009–11), tested in other years and basins: {nb} basins, {per}, {ns} model version{'s' if ns > 1 else ''}.\n"
         f"Only the chosen cells get the change. Bars: median; dots: one per basin, period and model version."
         + ("\nLinear snow probe (ridge regression to snow water equivalent, after Lees et al., 2022): fitted in each basin, its best chance." if PRB in PARTS else ""),
         ha="center", va="top", fontsize=9, color=MUTED)
fig.tight_layout(); fig.savefig(FIG / f"nb33_talk_recovery_A{SUF}.png", dpi=220, bbox_inches="tight"); plt.close(fig)

# ---- recovery B: where found vs everywhere else ---------------------------------------------------------------------------------------
fig, axs = plt.subplots(1, 2, figsize=(4.0 * len(PARTS) + 1.2, 5.0), sharey=True)
bars(axs[0], P[P["tested"] == "found"], "Where the cells were found\n(Encampment R., WY2009–11)"); bars(axs[1], E, f"Everywhere else\n(other years, other basins{', the 1990s' if '1990s' in set(P.period) else ''})")
axs[0].set_ylabel("share of the snowfall effect\non melt flow recovered")
fig.text(.5, -.03, "Only the chosen cells get the change; all others keep normal values. Bars: median; dots: one per basin, period and model version.", ha="center", va="top", fontsize=9, color=MUTED)
fig.tight_layout(); fig.savefig(FIG / f"nb33_talk_recovery_B{SUF}.png", dpi=220, bbox_inches="tight"); plt.close(fig)

# ---- readout A: one basin, every winter ------------------------------------------------------------------------------------------------
z = lambda v: (v - np.nanmean(v)) / (np.nanstd(v) + 1e-12)
D = Rd[(Rd.basin == str(a.basin).zfill(8)) & (Rd.seed == a.seed)].copy()
if len(D):
    fig, axs = plt.subplots(1, 2, figsize=(10.5, 4.6), sharey=False)
    for ax, (ro, col, ttl) in zip(axs, [(K, "#3b6fb6", f"{a.k} cells flow reads"), ("best snow-tracking cell", "#5a9e6f", "Best snow-tracking cell")]):
        d = D[D.readout == ro].copy()
        for per, mk in (("recent", "o"), ("1990s", "^")):
            m = d.period == per
            if m.any():
                ax.scatter(d.loc[m, "winter_snowfall_mm"], z(d.loc[m, "mar1"].values), s=60, marker=mk, color=col, edgecolor="white", lw=.7, zorder=3,
                           label="2009–14" if per == "recent" else "1990–99 (never analysed)")
        x_, y_ = d.winter_snowfall_mm.values, np.concatenate([z(d.loc[d.period == p, "mar1"].values) for p in d.period.unique()]) if len(d) else []
        d = d.assign(zz=np.nan)
        for p in d.period.unique(): d.loc[d.period == p, "zz"] = z(d.loc[d.period == p, "mar1"].values)
        r = spearmanr(d.winter_snowfall_mm, d.zz).correlation
        ax.set_title(f"{ttl}\nranks the winters at ρ = {r:.2f}", fontsize=13, color=INK)
        ax.set_xlabel("winter snowfall before 1 March (mm)"); ax.yaxis.grid(True, color=GRID, zorder=0); ax.set_yticks([])
    axs[0].set_ylabel("value on 1 March\n(standardized within each period)")
    fig.legend(*axs[1].get_legend_handles_labels(), frameon=False, fontsize=10, loc="upper center", bbox_to_anchor=(.5, -.07), ncol=2)
    nm = {"06623800": "Encampment R., WY"}.get(str(a.basin).zfill(8), str(a.basin))
    fig.text(.5, -.14, f"{nm}, model version {a.seed}. Each point is one winter. Flow cells read with the melt-flow sensitivities found in WY2009–11.",
             ha="center", va="top", fontsize=9, color=MUTED)
    fig.tight_layout(); fig.savefig(FIG / f"nb33_talk_readout_A{SUF}.png", dpi=220, bbox_inches="tight"); plt.close(fig)

# ---- readout B: across basins, how well 1 March ranks the winters ----------------------------------------------------------------------
yr = Rd.groupby(["seed", "period", "basin", "readout"]).apply(lambda g: spearmanr(g.mar1, g.winter_snowfall_mm).correlation if g.mar1.notna().sum() > 3 else np.nan,
                                                             include_groups=False).rename("rho").reset_index()
NAMES = {"06623800": "Encampment", "09066300": "Middle Cr.", "09312600": "White R.", "13235000": "SF Payette", "12178100": "Newhalem"}
fig, ax = plt.subplots(figsize=(8.6, 4.6)); RO = [(K, "#3b6fb6", f"{a.k} cells flow reads"), ("best snow-tracking cell", "#5a9e6f", "best snow-tracking cell")]
if a.all_snow:
    for j, (ro, col, lab) in enumerate(RO):
        v = yr[yr.readout == ro].rho.dropna().values; ax.boxplot(v, positions=[j], widths=.5, patch_artist=True, showfliers=False,
                                                                  boxprops=dict(facecolor=col, color=col), medianprops=dict(color="white", lw=2), whiskerprops=dict(color=col), capprops=dict(color=col))
        ax.text(j, 1.08, f"{np.median(v):.2f}", ha="center", fontsize=15, fontweight="bold", color=col)
    ax.set_xticks([0, 1]); ax.set_xticklabels([r[2] for r in RO]); ax.set_title(f"1 March value ranks the winters by snowfall\n({yr.basin.nunique()} snow basins)", fontsize=13, color=INK)
else:
    for j, (ro, col, lab) in enumerate(RO):
        for i, b in enumerate(NAMES):
            v = yr[(yr.readout == ro) & (yr.basin == b)].rho.dropna().values; x = i + (j - .5) * .36
            if len(v): ax.bar(x, np.median(v), .34, color=col, zorder=2, label=lab if i == 0 else None); ax.scatter(np.full(len(v), x), v, s=12, color=INK, alpha=.5, lw=0, zorder=3)
    ax.set_xticks(range(len(NAMES))); ax.set_xticklabels(NAMES.values()); ax.legend(frameon=False, fontsize=10, loc="lower left")
    ax.set_title("1 March value ranks the winters by snowfall", fontsize=13, color=INK)
ax.axhline(0, color=MUTED, lw=.8); ax.set_ylim(-1.05, 1.2); ax.yaxis.grid(True, color=GRID, zorder=0); ax.set_ylabel("rank correlation across winters")
fig.text(.5, -.03, "Bars/boxes: median over model versions and periods (dots). 1 = the larger the snowfall, the larger the value, every winter.", ha="center", va="top", fontsize=9, color=MUTED)
fig.tight_layout(); fig.savefig(FIG / f"nb33_talk_readout_B{SUF}.png", dpi=220, bbox_inches="tight"); plt.close(fig)

# ---- numbers for the script -------------------------------------------------------------------------------------------------------------
print("recovered, median over basin x period x model version:")
if PRB in PARTS: print("  (linear snow probe: fitted in each test basin, its best chance; one direction)")
for w, Dw in (("found", P[P["tested"] == "found"]), ("elsewhere", E)):
    m = Dw[Dw.part.isin(PARTS)].groupby(unit + ["part"]).recovered.median().groupby("part").median()
    print(f"  {w:9s} " + " | ".join(f"{p}: {m.get(p, np.nan):.0%}" for p in PARTS))
m = yr.groupby("readout").rho.median(); print(f"ranking the winters (median rho): {K} {m.get(K, np.nan):.2f} | best snow-tracking cell {m.get('best snow-tracking cell', np.nan):.2f}")
print(f"basins: {P.basin.nunique()} | model versions: {P.seed.nunique()} | periods: {sorted(P.period.unique())}")
print("figures:", ", ".join(sorted(f.name for f in FIG.glob(f"nb33_talk_*{SUF}.png"))))
