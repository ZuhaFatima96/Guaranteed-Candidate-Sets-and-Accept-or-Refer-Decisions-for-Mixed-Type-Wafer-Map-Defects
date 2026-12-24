"""Supplementary Fig. S2: six real WM-811K test maps with the final model's candidate set (99% target) and its
accept-or-refer decision (error <= 1% with 95% confidence), from analysis/out/example_maps.npz and .json (written
by analysis/step13_examples.py)."""
import json
import os

import numpy as np
from matplotlib.patches import FancyBboxPatch

import ieee_style as st

st.setup()
plt = st.plt
maps = np.load(os.path.join(st.DATA, "example_maps.npz"))["maps"]
examples = json.load(open(os.path.join(st.DATA, "example_maps.json")))["examples"]

W, H = st.TWO_COLUMNS, 2.4
fig = plt.figure(figsize=(W, H))
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, W)
ax.set_ylim(0, H)
ax.axis("off")

col_w = W / len(examples)
map_size, map_top = 0.92, H - 0.5
groups = [(0, 3, "Accepted automatically", st.GREEN), (3, 5, "Referred to an engineer", st.BLUE),
          (5, 6, "Accepted: an escape", st.NAVY)]
for first, last, title, color in groups:  # a coloured line and a title over each group of maps
    x0, x1 = first * col_w + 0.08, last * col_w - 0.08
    ax.plot([x0, x1], [H - 0.2, H - 0.2], color=color, linewidth=1.6, solid_capstyle="butt")
    ax.text((x0 + x1) / 2, H - 0.17, title, ha="center", va="bottom", fontsize=7.5, fontweight="bold")


def badge(xc, y, text, color, text_color):
    w, h = 0.62, 0.17
    ax.add_patch(FancyBboxPatch((xc - w / 2, y - h / 2), w, h, boxstyle="round,pad=0,rounding_size=0.05",
                                facecolor=color, edgecolor="none"))
    ax.text(xc, y, text, ha="center", va="center", fontsize=7, fontweight="bold", color=text_color)


def probability(p):
    return ">0.999" if p > 0.9995 else f"{p:.3f}"


for k, (m, ex) in enumerate(zip(maps, examples)):
    xc = (k + 0.5) * col_w
    ax.text(xc, map_top + 0.04, f"True: {ex['true']}", ha="center", va="bottom", fontsize=7.5)
    ax.imshow(m, cmap=st.WAFER, vmin=0, vmax=2, interpolation="none",
              extent=(xc - map_size / 2, xc + map_size / 2, map_top - map_size, map_top))
    y = map_top - map_size - 0.15
    if ex["accepted"]:
        badge(xc, y, "Accept", st.GREEN, "white")
    else:
        badge(xc, y, "Refer", st.BLUE, "white")
    for j, (member, p) in enumerate(ex["set"]):  # the candidate set, most likely first; the true class in bold
        weight = "bold" if member == ex["true"] else "normal"
        ax.text(xc - 0.45, y - 0.17 - 0.12 * j, member, ha="left", va="center", fontsize=7, fontweight=weight)
        ax.text(xc + 0.45, y - 0.17 - 0.12 * j, probability(p), ha="right", va="center", fontsize=7,
                fontweight=weight)
st.save(fig, "fig_examples")
