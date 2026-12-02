"""flow_cells_test: do the few cells that dominate the read directions carry the snow, outside the basin and years they were found in?

where_snow_patching found three directions of the 1 March cell state that carry the snowfall effect on melt flow, and in Encampment (seed 1) a
handful of cells carry most of their weight. Here those cells are FOUND in one basin and a few years, and TESTED elsewhere:

  1  Find.  Gradients of every April-September day's flow with respect to the 1 March cell state (chained Jacobians), in the find
            basin and find years only. SVD; top 3 read directions. A cell's weight = its share of the sensitivity in those three
            directions (each direction weighted by its singular value squared). Keep the top k cells (k = 3, 5, 10).
  2  Patch. In every test basin and year: scale freezing-day precipitation before 1 March by 0.7 and 1.3 (as where_snow_patching). Put ONLY the
            change in the top-k cells into the unchanged run (all other cells keep their normal value) and see how much of the
            melt-flow change comes back. Compared with: the whole change, the cells that track snow in that basin, and k random cells.
  3  Read.  "Stored melt flow" from the top-k cells only: sum over cells of (gradient of total April-September flow, from the find
            basin) x (cell state). Does it follow snow day by day, and does its 1 March value rank the years by winter snowfall?
            Compared with the same readout from all 256 cells and with the single best snow-tracking cell.
  4  Blind nudge. Without using the snowfall run's state: from the extra snowfall (mm) alone, nudge the top-k cells by the amount
            the find basin says should give that much extra melt flow. How close is the flow change to the real snowfall run?

Unit numbers are only comparable within one seed (all basins share the model). Run each seed separately.
Period "recent" tests WY2009-2014 (find years are in-sample, the rest held out). Period "1990s" tests WY1990-1999, years the
analysis never touched (the model's test period); there is no SPIReS there, so snow is the degree-day index.

  PYTHONPATH=src python src/flow_cells_test.py --seed 1                 # recent years, all five basins
  PYTHONPATH=src python src/flow_cells_test.py --seed 1 --period 1990s
  PYTHONPATH=src python src/flow_cells_test.py --seed 1 --snow-basins --task 0 --n-tasks 20 --ks 5 10 15 20 --probe --tag v2
                                                                        # every snow basin (one cached file per basin), with the linear snow probe
  python src/flow_cells_test.py --toy                                   # small random LSTM, checks the code

Figures: flow_cells_figures.py (five-basin diagnostics) and flow_cells_talk_figures.py (slide versions; --all-snow for every snow basin).
"""
import argparse, numpy as np, pandas as pd
from pathlib import Path
from scipy.stats import rankdata, spearmanr
import jtalk_core
from jtalk_core import Net, ROOT, SNOW, L_WIN, sig

ap = argparse.ArgumentParser()
ap.add_argument("--seed", type=int, default=1)
ap.add_argument("--find-basin", default=SNOW)
ap.add_argument("--find-years", type=int, nargs="*", default=[2009, 2010, 2011])
ap.add_argument("--basins", nargs="*", default=["06623800", "09066300", "09312600", "13235000", "12178100"])
ap.add_argument("--period", choices=["recent", "1990s"], default="recent")
ap.add_argument("--ks", type=int, nargs="*", default=[3, 5, 10])
ap.add_argument("--n-random", type=int, default=5, help="random cell sets per k")
ap.add_argument("--date", default="03-01"); ap.add_argument("--ddf", type=float, default=3.0); ap.add_argument("--group-thresh", type=float, default=.8)
ap.add_argument("--snow-basins", action="store_true", help="test in every snow basin (freezing-day precipitation share above --cold, from the whole_model_memory table); one cached file per basin")
ap.add_argument("--probe", action="store_true", help="also patch along a linear snow probe (ridge, after Lees et al. 2022), fitted in each test basin")
ap.add_argument("--tag", default="", help="suffix for this run's outputs (all-snow mode: its own cache folder)")
ap.add_argument("--cold", type=float, default=.2); ap.add_argument("--task", type=int, default=0); ap.add_argument("--n-tasks", type=int, default=1)
ap.add_argument("--toy", action="store_true"); a = ap.parse_args()
OUT = (ROOT if not a.toy else Path("toyroot")) / "analysis/five_cells"; OUT.mkdir(parents=True, exist_ok=True)
TAG = f"seed{a.seed}_{a.period}" + ("" if a.date == "03-01" else f"_d{a.date}") + (f"_{a.tag}" if a.tag else "")
FACS = (.7, 1.3); rng = np.random.default_rng(a.seed); pd.set_option("display.width", 220)
RECENT = ("01/10/2008", "30/09/2014"); NINETIES = ("01/10/1989", "30/09/1999")
if a.toy: a.basins = a.basins[:2]; a.find_basin = a.basins[0]
CACHE = OUT / ("all_snow_cache" + (f"_{a.tag}" if a.tag else ""))
if a.snow_basins:
    CACHE.mkdir(exist_ok=True)
    if a.toy: allb = ["a0000001", "a0000002", "a0000003"]
    else:
        t = pd.read_csv(ROOT / "analysis/all_basins_memory/nb23_all_basins_memory.csv", dtype={"basin": str}); t["basin"] = t.basin.str.zfill(8)
        allb = sorted(t.loc[t.cold_precip_share > a.cold, "basin"])
    print(f"{len(allb)} snow basins (freezing-day precipitation share above {a.cold}); this task: every {a.n_tasks}th from #{a.task}")
    a.basins = allb[a.task::a.n_tasks]


def load(basin, period):
    jtalk_core.PERIOD = RECENT if period == "recent" else NINETIES           # Net reads the module-level PERIOD when it loads
    net = Net(a.seed, basin, a.toy)
    if a.toy: net.y_center = 3.0
    lo, hi = ("2008-10-01", "2014-09-30") if (period == "recent" or a.toy) else ("1989-10-01", "1999-09-30")
    years = list(range(2009, 2015)) if (period == "recent" or a.toy) else list(range(1990, 2000))
    e = net.ends(lo, hi); P, T = net.precip(), net.temp(); cold = T < 0
    if cold.sum() < 30: cold = T < np.median(T)                                # toy weather has no freezing days
    return dict(net=net, e=e, P=P, T=T, cold=cold, years=years)


def fwd(net, ee, steps, add=None, X=None):
    """Zero-start windows ending at ee. Flow on the last day, and the cell state at step steps[w]; `add` [n, H] is added there."""
    X = net.X if X is None else X; n, H = len(ee), net.H; h = np.zeros((n, H)); c = np.zeros((n, H)); cap = np.zeros((n, H)); ar = np.arange(n)
    for s in range(L_WIN):
        z = X[ee - L_WIN + 1 + s] @ net.W_ih.T + net.b + h @ net.W_hh.T
        i, f, g, o = sig(z[:, :H]), sig(z[:, H:2 * H]), np.tanh(z[:, 2 * H:3 * H]), sig(z[:, 3 * H:])
        c = f * c + i * g; w = ar[steps == s]
        if len(w):
            cap[w] = c[w]
            if add is not None: c[w] = c[w] + add[w]
        h = o * np.tanh(c)
    return net.q(h), cap


def grad_at(net, S, steps):
    """d(last-day flow, mm/d) / d(cell state at step steps[w]) for every window (same as where_snow_patching)."""
    H = net.H; n = S["c"].shape[1]; a_h = np.tile(net.w_head, (n, 1)); a_c = np.zeros((n, H)); G = np.zeros((n, H))
    for k in range(L_WIN):
        s = L_WIN - 1 - k; i, f, g, o, c, cp = (S[x][s] for x in ("i", "f", "g", "o", "c", "cp")); tc = np.tanh(c)
        gc = a_c + a_h * o * (1 - tc ** 2); w = steps == s; G[w] = gc[w]
        if s <= steps.min(): break
        gz = np.concatenate([gc * g * i * (1 - i), gc * cp * f * (1 - f), gc * i * (1 - g ** 2), a_h * tc * o * (1 - o)], 1)
        a_h, a_c = gz @ net.W_hh, gc * f
    return G * net.y_scale


def year_setup(B, y):
    """Melt-season windows of water year y and the index of 1 March in X."""
    net, e = B["net"], B["e"]; d = net.dates[e]; wy = net.wy[e]
    tn = int(np.where(net.dates == pd.Timestamp(f"{y}-{a.date}"))[0][0]); t0 = int(np.where(net.dates == pd.Timestamp(f"{y - 1}-10-01"))[0][0])
    m = (wy == y) & np.isin(d.month, range(4, 10)) & (e > tn); ee = e[m]; steps = L_WIN - 1 - (ee - tn)
    return tn, t0, ee, steps


def snow_ref(B):
    """SPIReS SWE if there is a series for this basin and period, else a degree-day snow index (same as where_snow_patching)."""
    net, P, T, cold = B["net"], B["P"], B["T"], B["cold"]
    swe = np.zeros(len(P))
    for t in range(1, len(P)): swe[t] = max(swe[t - 1] + P[t] * cold[t] - a.ddf * max(T[t], 0), 0)
    ref, name = swe, f"degree-day index (ddf {a.ddf:g})"
    try:
        if a.toy: raise FileNotFoundError
        def pick(df):
            dc = [k for k in df.columns if "date" in k.lower()][0]; sc = [k for k in df.columns if "swe" in k.lower()][0]
            return sc, pd.Series(df[sc].values, index=pd.to_datetime(df[dc]))
        f_ = ROOT / f"analysis/spires/spires_{net.basin}.csv"
        if f_.exists(): sc, ser = pick(pd.read_csv(f_))
        else:
            parts = []
            for g_ in sorted((ROOT / "analysis/spires/all").glob("spires_WY*.csv")):
                df = pd.read_csv(g_, dtype=str); bc = [k for k in df.columns if any(w in k.lower() for w in ("basin", "gauge", "gage", "site"))][0]
                df = df[df[bc].str.zfill(8) == net.basin]
                if len(df): sc, s1 = pick(df); parts.append(s1.astype(float))
            ser = pd.concat(parts).sort_index()
        ser = ser[~ser.index.duplicated()].astype(float).reindex(net.dates).values
        if np.isfinite(ser[B["e"]]).sum() > 500: ref, name = ser, f"SPIReS {sc}"
    except Exception: pass
    return ref, name


def rho_cells(C, y):
    rc = rankdata(C, axis=0); ry = rankdata(y); rc = (rc - rc.mean(0)) / (rc.std(0) + 1e-12); ry = (ry - ry.mean()) / (ry.std() + 1e-12)
    return (rc * ry[:, None]).mean(0)


# ---- 1: find the cells in the find basin and find years ---------------------------------------------------------------------------
F = load(a.find_basin, "recent"); net = F["net"]; H = net.H
find_years = a.find_years if not a.toy else [2009, 2010]
cF = net.run_windows(F["e"])[1]; sdF = cF.std(0) + 1e-9
Gs, Gtot, kap = [], [], []
for y in find_years:
    tn, t0, ee, steps = year_setup(F, y)
    _, _, S = net.run_windows(ee, keep=True); G = grad_at(net, S, steps); del S
    Gs.append(G * sdF); Gtot.append(G.sum(0))                                         # per-sd rows for the SVD; raw sum for the readout
    q0, _ = fwd(net, ee, steps)
    rows = np.arange(t0, tn + 1); rows = rows[F["cold"][rows]]; dPs = F["P"][rows].sum()
    for fac in FACS:
        X1 = net.X.copy(); X1[rows, net.p_idx] = (F["P"][rows] * fac - net.p_center) / net.p_scale
        q1, _ = fwd(net, ee, steps, X=X1); kap.append((q1.sum() - q0.sum()) / ((fac - 1) * dPs + 1e-9))
G = np.concatenate(Gs); _, s_, V = np.linalg.svd(G, full_matrices=False); en = s_ ** 2 / (s_ ** 2).sum()
wcell = (s_[:3, None] ** 2 * V[:3] ** 2).sum(0); wcell /= wcell.sum()                 # each cell's share of the top-3 sensitivity
order = np.argsort(-wcell); gtot = np.mean(Gtot, 0)                                    # gtot: mm of Apr-Sep flow per unit of each cell
kappa = float(np.median(kap))                                                          # mm of Apr-Sep flow per mm of extra winter snowfall
print(f"[find] basin {a.find_basin}, seed {a.seed}, WY{find_years}: top 3 read directions carry {en[:3].sum():.0%} of the sensitivity")
print("[find] top cells and their share of it: " + ", ".join(f"{u} ({wcell[u]:.0%})" for u in order[:10]))
print(f"[find] {kappa:.2f} mm of melt-season flow per mm of extra winter snowfall (find basin, find years)")
pd.DataFrame(dict(unit=order, share=wcell[order], rank=np.arange(1, H + 1), gtot=gtot[order])).to_csv(OUT / f"nb33_cells_{TAG}.csv", index=False)

# ---- 2-4: test in every basin and year ------------------------------------------------------------------------------------------
pat, rd, nud = [], [], []
for b in a.basins:
    cf = CACHE / f"nb33_{TAG}_{b}.pkl"
    if a.snow_basins and cf.exists(): print(b, "cached"); continue
    n0 = (len(pat), len(rd), len(nud))
    try:
        B = F if (b == a.find_basin and a.period == "recent") else load(b, a.period)
    except Exception as ex:
        print(f"FAILED to load basin {b}: {ex}"); continue
    nb = B["net"]; e = B["e"]
    wyb = nb.wy[e]; ref, refname = snow_ref(B); y_ref = ref[e]; ok = np.isfinite(y_ref)
    cT = nb.run_windows(e)[1]; mu, sd = cT.mean(0), cT.std(0) + 1e-9
    # cells that track snow in THIS basin (as where_snow_patching): |rank r| > threshold in both the biggest and smallest snow year, same sign
    pk = {y: np.nanmax(y_ref[wyb == y]) for y in B["years"] if ok[wyb == y].sum() > 100}
    if len(pk) >= 2:
        big, small = max(pk, key=pk.get), min(pk, key=pk.get)
        R2 = np.array([rho_cells(cT[(wyb == y) & ok], y_ref[(wyb == y) & ok]) for y in (big, small)])
        strength = np.where(np.sign(R2[0]) == np.sign(R2[1]), np.abs(R2).min(0), 0)
    else: strength = np.zeros(H)                                                     # no usable snow years: no snow-tracking cells
    GROUP = np.where(strength > a.group_thresh)[0]; best = int(np.argmax(strength))
    wn = None
    if a.probe:                                                                        # linear snow probe in THIS basin (its best chance), as where_snow_patching
        Z = (cT - mu) / sd; yrs_ = [y for y in B["years"] if ok[wyb == y].sum() > 100]
        def ridge(Zt, yt, lam): Zc = Zt - Zt.mean(0); return np.linalg.solve(Zc.T @ Zc + lam * len(Zt) * np.eye(H), Zc.T @ (yt - yt.mean()))
        if len(yrs_) >= 3:
            bestl = None
            for lam in (1e-4, 1e-3, 1e-2, 1e-1, 1.0):
                pred = np.full(len(e), np.nan)
                for y in yrs_:
                    tr = ok & (wyb != y); w_ = ridge(Z[tr], y_ref[tr], lam); te = (wyb == y) & ok
                    pred[te] = (Z[te] - Z[tr].mean(0)) @ w_ + y_ref[tr].mean()
                mm = np.isfinite(pred); r2 = 1 - ((y_ref[mm] - pred[mm]) ** 2).sum() / ((y_ref[mm] - y_ref[mm].mean()) ** 2).sum()
                if bestl is None or r2 > bestl[0]: bestl = (r2, lam)
            wP = ridge(Z[ok], y_ref[ok], bestl[1]); wn = wP / np.linalg.norm(wP); print(f"  probe: held-out R2 {bestl[0]:.2f}")
    sets = {f"top {k} cells": order[:k] for k in a.ks}
    if len(GROUP): sets[f"snow-tracking cells"] = GROUP
    for k in a.ks:
        for j in range(a.n_random): sets[f"{k} random cells #{j + 1}"] = rng.choice(H, k, replace=False)
    print(f"\n[test] basin {b} ({a.period}) | snow ref: {refname} | {len(GROUP)} snow-tracking cells, best unit {best} | "
          f"top-5 cells that also track snow here: {sorted(int(u) for u in set(order[:5]) & set(GROUP)) or 'none'}")
    for y in B["years"]:
        tn, t0, ee, steps = year_setup(B, y); q0, c0 = fwd(nb, ee, steps)
        rows = np.arange(t0, tn + 1); rows = rows[B["cold"][rows]]; dPs = B["P"][rows].sum()
        if a.period == "recent" and b == a.find_basin: split = "find basin, find years" if y in find_years else "find basin, other years"
        else: split = "other basins" if a.period == "recent" else ("1990s, find basin" if b == a.find_basin else "1990s, other basins")
        for fac in FACS:
            X1 = nb.X.copy(); X1[rows, nb.p_idx] = (B["P"][rows] * fac - nb.p_center) / nb.p_scale
            q1, c1 = fwd(nb, ee, steps, X=X1); dQ = q1.sum() - q0.sum(); dc = c1 - c0
            base = dict(seed=a.seed, period=a.period, basin=b, wy=y, factor=fac, split=split, melt_flow_change_mm=dQ, melt_flow_change_rel=dQ / q0.sum())
            if abs(dQ) < 1e-6: continue
            qa, _ = fwd(nb, ee, steps, add=dc); pat.append(dict(base, part="whole change", recovered=(qa.sum() - q0.sum()) / dQ, share_of_change=1.0))
            if wn is not None:
                add = np.outer((dc / sd) @ wn, wn) * sd; qp, _ = fwd(nb, ee, steps, add=add)
                pat.append(dict(base, part="linear snow probe", recovered=(qp.sum() - q0.sum()) / dQ, share_of_change=float(((add / sd) ** 2).sum() / ((dc / sd) ** 2).sum())))
            for name, idx in sets.items():
                m = np.zeros(H); m[idx] = 1; qp, _ = fwd(nb, ee, steps, add=dc * m)
                pat.append(dict(base, part=name.split(" #")[0], recovered=(qp.sum() - q0.sum()) / dQ,
                                share_of_change=float((((dc * m) / sd) ** 2).sum() / ((dc / sd) ** 2).sum())))
            # 4: blind nudge. Target = kappa x extra snowfall; cells moved along the find-basin melt gradient, restricted to the top k
            target = kappa * (fac - 1) * dPs
            for k in a.ks:
                u = np.zeros(H); u[order[:k]] = gtot[order[:k]]
                add = np.tile(target * u / (u @ u + 1e-30), (len(ee), 1)); qb, _ = fwd(nb, ee, steps, add=add)
                nud.append(dict(base, k=k, target_mm=target, blind_change_mm=qb.sum() - q0.sum(), ratio=(qb.sum() - q0.sum()) / dQ))
        # 3: readout on every day of this year, and on 1 March
        wm = wyb == y
        for k in a.ks + [H]:
            idx = order[:k]; r = cT[wm][:, idx] @ gtot[idx]; mm_ = ok[wm]
            rho = spearmanr(r[mm_], y_ref[wm][mm_]).correlation if mm_.sum() > 50 else np.nan
            i1 = np.where(e == tn)[0]
            rd.append(dict(seed=a.seed, period=a.period, basin=b, wy=y, readout=("all 256 cells" if k == H else f"top {k} cells"), daily_rho_swe=rho,
                           mar1=float(cT[i1[0], idx] @ gtot[idx]) if len(i1) else np.nan, winter_snowfall_mm=dPs,
                           swe_mar1=float(ref[tn]) if np.isfinite(ref[tn]) else np.nan, snow_ref=refname))
        r = cT[wm][:, best]; mm_ = ok[wm]; i1 = np.where(e == tn)[0]
        rd.append(dict(seed=a.seed, period=a.period, basin=b, wy=y, readout="best snow-tracking cell", daily_rho_swe=spearmanr(r[mm_], y_ref[wm][mm_]).correlation if mm_.sum() > 50 else np.nan,
                       mar1=float(cT[i1[0], best]) if len(i1) else np.nan, winter_snowfall_mm=dPs, swe_mar1=float(ref[tn]) if np.isfinite(ref[tn]) else np.nan, snow_ref=refname))
    if a.snow_basins: pd.to_pickle(dict(patch=pd.DataFrame(pat[n0[0]:]), readout=pd.DataFrame(rd[n0[1]:]), blind=pd.DataFrame(nud[n0[2]:])), cf)
    if b != a.find_basin or a.period != "recent": del B

Pd, Rd, Nd = pd.DataFrame(pat), pd.DataFrame(rd), pd.DataFrame(nud)
if a.snow_basins:
    print(f"done: {len(a.basins)} basins in this task, cached in {CACHE}. Combine with: python src/flow_cells_talk_figures.py --all-snow"); raise SystemExit
Pd.to_csv(OUT / f"nb33_patch_{TAG}.csv", index=False); Rd.to_csv(OUT / f"nb33_readout_{TAG}.csv", index=False); Nd.to_csv(OUT / f"nb33_blind_{TAG}.csv", index=False)

print("\n== 2: share of the snowfall effect on melt flow recovered (median over years and both snowfall factors) ==")
print(Pd.groupby(["split", "part"], sort=False).recovered.median().unstack("split").round(2).to_string())
print("\n== 2b: share of the snowfall-driven state change that sits in each part (median) ==")
print(Pd.groupby(["split", "part"], sort=False).share_of_change.median().unstack("split").round(3).to_string())
yr = Rd.groupby(["basin", "readout"], sort=False).apply(lambda g: spearmanr(g.mar1, g.winter_snowfall_mm).correlation if g.mar1.notna().sum() > 3 else np.nan, include_groups=False)
print("\n== 3: readout. Daily rank correlation with snow (median over years) | 1 March value vs winter snowfall, rank correlation across years ==")
print(pd.concat([Rd.groupby(["basin", "readout"], sort=False).daily_rho_swe.median().rename("daily_rho"), yr.rename("years_rho")], axis=1).round(2).to_string())
print("\n== 4: blind nudge of the top-k cells, as a share of the real snowfall run's melt-flow change (median; 1 = perfect) ==")
print(Nd.groupby(["split", "k"]).ratio.median().unstack("k").round(2).to_string())
rec = Pd.groupby("part").recovered.median()
print(f"\nANSWER seed {a.seed} {a.period}: top 5 cells recover {rec.get('top 5 cells', np.nan):.0%} (5 random cells {rec.get('5 random cells', np.nan):.0%}, "
      f"snow-tracking cells {rec.get('snow-tracking cells', np.nan):.0%}, whole change {rec.get('whole change', np.nan):.0%}); "
      f"blind nudge of the top 5 gives {Nd[Nd.k == 5].ratio.median():.2f} of the real change.")
