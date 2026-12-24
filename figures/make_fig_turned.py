"""Supplementary Fig. S1: accuracy on the 8 turned versions of the MixedWM38 test maps
(analysis/out/turned_table.csv)."""
import os

import numpy as np
import pandas as pd

import ieee_style as st

st.setup()
plt = st.plt
table = pd.read_csv(os.path.join(st.DATA, "turned_table.csv")).set_index("Model")
turns = ["as is", "90°", "180°", "270°", "flipped", "flipped + 90°", "flipped + 180°", "flipped + 270°"]
labels = ["As is", "90°", "180°", "270°", "Flipped", "Flipped\n+ 90°", "Flipped\n+ 180°", "Flipped\n+ 270°"]
series = [("Final: rotation/flip training", "Proposed: rotation/flip training", st.COLORS["final"]),
          ("Radius channel", "Proposed: + radius channel", st.COLORS["radius"]),
          ("Plain ResNet-18", "Plain ResNet-18", st.COLORS["plain"]),
          ("RDP-Net", "RDP-Net [authors' code]", st.COLORS["rdpnet"])]

fig, ax = plt.subplots(figsize=(st.TWO_COLUMNS, 1.85))
x = np.arange(len(turns))
slot = 0.8 / len(series)
for i, (row, name, color) in enumerate(series):
    values = table.loc[row, turns].to_numpy(float)
    pos = x - 0.4 + slot * (i + 0.5)
    ax.bar(pos, values, width=slot, color=color, edgecolor="white", linewidth=0.5, label=name)
    if row in ("Plain ResNet-18", "RDP-Net"):  # label the baselines' worst turn
        k = turns.index("180°")
        ax.text(pos[k], values[k] + 1.5, f"{values[k]:.0f}", ha="center", va="bottom", fontsize=7)
ax.set_xticks(x, labels)
ax.tick_params(axis="x", length=0)
ax.set_ylim(0, 100)
ax.set_yticks([0, 25, 50, 75, 100])
ax.set_ylabel("Accuracy (%)")
st.y_grid(ax)
ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=4, handlelength=1.0, handleheight=0.9,
          columnspacing=1.6)
fig.subplots_adjust(left=0.07, right=0.995, top=0.86, bottom=0.2)
st.save(fig, "fig_turned")
