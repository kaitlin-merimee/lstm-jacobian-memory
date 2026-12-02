"""Check the memory_per_cell memory files for damage. Two copies of the same run writing one file at the same time leave broken rows.

A file is bad if any row has a different basin or model version than its file name, a missing start day or water year, or if any
(water year, start day) has fewer rows than the others. Prints the bad files and the array indices to rerun with memory_per_cell_all_snow.slurm.

  PYTHONPATH=src python src/memory_per_cell_check.py            # report only
  PYTHONPATH=src python src/memory_per_cell_check.py --delete   # also delete the bad files, so the rerun redoes them
"""
import argparse, re, pandas as pd
from jtalk_core import ROOT

ap = argparse.ArgumentParser(); ap.add_argument("--delete", action="store_true"); a = ap.parse_args()
D = ROOT / "analysis/cell_memory"
t = pd.read_csv(ROOT / "analysis/all_basins_memory/nb23_all_basins_memory.csv", dtype={"basin": str}); t["basin"] = t.basin.str.zfill(8)
snow = sorted(t.loc[t.cold_precip_share > .2, "basin"])
bad = []
for f in sorted(D.glob("nb32_memory_*_seed?.csv")):
    m = re.match(r"nb32_memory_(\d+)_seed(\d)\.csv", f.name); b, s = m.group(1).zfill(8), int(m.group(2)); why = []
    try:
        A = pd.read_csv(f, dtype={"basin": str, "start": str})
        if A.start.isna().any() or A.wy.isna().any(): why.append("rows with no start day or year")
        if (A.basin.astype(str).str.zfill(8) != b).any(): why.append("rows from another basin")
        if (pd.to_numeric(A.seed, errors="coerce") != s).any(): why.append("rows from another model version")
        n = A.dropna(subset=["start", "wy"]).groupby(["wy", "start"]).size()
        if len(n) and n.min() != n.max(): why.append(f"uneven rows per start day ({n.min()} to {n.max()})")
    except Exception as ex: why.append(f"unreadable ({ex.__class__.__name__})")
    if why: bad.append((f, b, s, "; ".join(why)))
print(f"checked {len(list(D.glob('nb32_memory_*_seed?.csv')))} files, {len(bad)} bad")
for f, b, s, w in bad: print(f"  {f.name}: {w}")
for s in (1, 2, 3):
    idx = sorted({snow.index(b) for f, b, s_, _ in bad if s_ == s and b in snow})
    if idx: print(f"rerun model version {s}:  sbatch --array={','.join(map(str, idx))}" + (f" --export=ALL,SEEDS={s}" if s != 1 else "") + " slurm/memory_per_cell_all_snow.slurm")
if a.delete:
    for f, *_ in bad: f.unlink(); print("deleted", f.name)
