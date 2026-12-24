"""Fig. 3 of the paper (Fig. 1 of the Results and Discussion report): candidate sets on MixedWM38. (a) How big the
sets get as the coverage target rises; (b) how often the per-label sets contain a label vector that never occurs.
Solid lines: our sets of whole combinations; dotted: per-label sets with the same guarantee, impossible vectors
removed; dashed: per-label sets as they come (analysis/out/sets_table.csv)."""
import os

import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

import ieee_style as st

st.setup()
plt = st.plt
d = pd.read_csv(os.path.join(st.DATA, "sets_table.csv"))
targets = ["99.0%", "99.5%", "99.8%"]
models = [("Final, 8 turned", "Proposed: rotation/flip, 8 views", st.COLORS["final"]),
          ("Radius channel, one view", "Proposed: + radius channel", st.COLORS["radius"]),
          ("Plain ResNet-18, one view", "Plain ResNet-18", st.COLORS["plain"]),
          ("RDP-Net, one view", "RDP-Net [authors' code]", st.COLORS["rdpnet"])]


def column(model, col):
    rows = d[d.Model == model].set_index("Target")
    return rows.loc[targets, col].to_numpy(float)


fig, axes = plt.subplots(1, 2, figsize=(st.TWO_COLUMNS, 1.9))
x = np.arange(len(targets))
a, b = axes
for model, name, color in models:
    a.plot(x, column(model, "Mean set size"), color=color, marker="o", label=name)
    a.plot(x, column(model, "Per-label, impossible removed: set size"), color=color, marker="s", markersize=3.2,
           markerfacecolor="white", linestyle=(0, (1, 1.2)))
    b.plot(x, column(model, "Per-label: impossible inside (%)"), color=color, marker="o", markerfacecolor="white",
           linestyle=(0, (3, 1.5)))
b.axhline(0, color=st.INK2, linewidth=1.4)
b.text(-0.2, 92, "Sets of combinations: 0% at every target", ha="left", va="top", fontsize=7, color=st.INK2)

a.set_yscale("log")
a.set_yticks([1, 2, 5, 10], ["1", "2", "5", "10"])
a.minorticks_off()
a.set_ylim(0.9, 12)
b.set_ylim(-3, 100)
for ax in axes:
    ax.set_xticks(x, ["99%", "99.5%", "99.8%"])
    ax.set_xlim(-0.25, 2.25)
    ax.set_xlabel("Coverage target")
    st.y_grid(ax)
st.panel(a, "a", "Mean size of the candidate sets")
st.panel(b, "b", "Per-label sets holding an impossible label vector (%)")

models_key = [Line2D([], [], color=c, marker="o", label=n) for _, n, c in models]
style_key = [Line2D([], [], color=st.INK2, marker="o", label="Sets of combinations"),
             Line2D([], [], color=st.INK2, marker="s", markersize=3.2, markerfacecolor="white",
                    linestyle=(0, (1, 1.2)), label="Per-label, impossible removed"),
             Line2D([], [], color=st.INK2, marker="o", markerfacecolor="white", linestyle=(0, (3, 1.5)),
                    label="Per-label, as they come")]
fig.legend(handles=models_key + style_key, loc="upper center", bbox_to_anchor=(0.5, 1.0), ncol=4,
           handlelength=2.2, columnspacing=1.0)
fig.subplots_adjust(left=0.05, right=0.995, top=0.70, bottom=0.2, wspace=0.18)
st.save(fig, "fig_sets")
