"""fig_lstm_wiring: what goes into each unit's cell state today, for a toy LSTM with three units.

Today's weather and the basin attributes feed every cell (thin grey); every unit's hidden state from yesterday also feeds
every cell (blue: the full left half of the Jacobian); a cell state from yesterday feeds only its own cell (orange: the
diagonal right half). Same look as the earlier gate figure, without the gates.

  python src/lstm_wiring_figure.py                    # writes analysis/figures/lstm_wiring.png
  python src/lstm_wiring_figure.py --inputs real     # the trained model's 5 Daymet inputs + its 27 basin attributes (one node)
  python src/lstm_wiring_figure.py --out my.png
"""
import argparse
from pathlib import Path
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt

ap = argparse.ArgumentParser(); ap.add_argument("--out", default=None)
ap.add_argument("--inputs", choices=["toy", "real"], default="toy", help="real: the 5 Daymet inputs of the trained model + one node for its 27 basin attributes")
a = ap.parse_args()
NAVY, GREYTXT, LINE, BLUE, PURPLE = "#1b2a41", "#6b7280", "#d8d6cf", "#2a78d6", "#eb6834"
plt.rcParams.update({"font.size": 16, "font.family": "DejaVu Sans"})
fig, ax = plt.subplots(figsize=(7.0, 8.0 if a.inputs == "toy" else 9.0)); ax.axis("off")

sub = "₁₂₃"
INPUTS = ["prcp", "tmax", "aridity", "frac_snow"] if a.inputs == "toy" else ["precipitation (today)", "solar radiation (today)", "max temperature (today)", "min temperature (today)", "vapor pressure (today)", "27 basin attributes"]
NI = len(INPUTS)
left = [(n, "input") for n in INPUTS] + [(f"h{sub[i]} (yesterday)", "h") for i in range(3)] + [(f"c{sub[i]} (yesterday)", "c") for i in range(3)]
top = 5.5 + NI
YL = {k: top - k for k in range(len(left))}; YL.update({k: YL[k] - 0.35 for k in range(NI + 3, NI + 6)})   # small gap before the cells
mid = (YL[NI] + YL[NI + 2]) / 2; YR = [mid + 1.8, mid, mid - 1.8]                                                                                       # today's cells
XL, XR = 0.0, 1.0

for k, (name, kind) in enumerate(left):                                       # lines first
    for j, yr in enumerate(YR):
        if kind == "input": ax.plot([XL, XR], [YL[k], yr], color=LINE, lw=1.1, zorder=1)
        elif kind == "h":   ax.plot([XL, XR], [YL[k], yr], color=BLUE, lw=2.6, zorder=3, solid_capstyle="round")
        elif kind == "c" and k - NI - 3 == j: ax.plot([XL, XR], [YL[k], yr], color=PURPLE, lw=2.6, zorder=2, solid_capstyle="round")

for k, (name, kind) in enumerate(left):
    col = {"input": NAVY, "h": BLUE, "c": PURPLE}[kind]
    ax.scatter([XL], [YL[k]], s=95, color=col, zorder=5)
    ax.text(XL - 0.05, YL[k], name, ha="right", va="center", color=NAVY if kind == "input" else col)
for j, yr in enumerate(YR):
    ax.scatter([XR], [yr], s=170, marker="s", color=PURPLE, zorder=5)
    ax.text(XR + 0.08, yr, f"c{sub[j]} (today)", ha="left", va="center", color=NAVY)

for i, (col, lw, txt) in enumerate(((BLUE, 2.6, "yesterday's hidden states feed every cell"),
                                    (PURPLE, 2.6, "a cell feeds only its own unit"),
                                    (LINE, 1.6, "weather and basin attributes feed every cell"))):
    y = -0.75 - 0.55 * i; ax.plot([-0.62, -0.42], [y, y], color=col, lw=lw + 0.6, solid_capstyle="round")
    ax.text(-0.36, y, txt, va="center", fontsize=13.5, color=NAVY)
ax.set_xlim(-0.75, 1.5); ax.set_ylim(-2.15, top + 0.4)
out = Path(a.out) if a.out else Path("analysis/figures/lstm_wiring" + ("" if a.inputs == "toy" else "_real") + ".png"); out.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(out, dpi=220, bbox_inches="tight", facecolor="white"); print("wrote", out)
