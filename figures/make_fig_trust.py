"""Fig. 4 of the paper (Fig. 2 of the Results and Discussion report): which wafers can be trusted.
(a) Error among the most confident MixedWM38 test maps as more of them are accepted (analysis/out/risk_coverage.csv,
    written by analysis/fig_data.py). A curve that stays low for longer lets the guaranteed rule accept more wafers.
(b) Accuracy against the share of wafers the guaranteed rule accepts at an error of at most 1%
    (analysis/out/table3.csv).
(c) Defect wafers accepted as normal (escapes), under the guaranteed rule and a fixed cut-off of 0.99
    (analysis/out/table3.csv; log scale)."""
import os

import numpy as np
import pandas as pd

import ieee_style as st

st.setup()
plt = st.plt
rc = pd.read_csv(os.path.join(st.DATA, "risk_coverage.csv"))
t3 = pd.read_csv(os.path.join(st.DATA, "table3.csv"))

fig = plt.figure(figsize=(st.TWO_COLUMNS, 2.05))
gs = fig.add_gridspec(1, 3, width_ratios=[1.12, 1.0, 1.08], left=0.065, right=0.985, bottom=0.2, top=0.86, wspace=0.42)
ax_a, ax_b, ax_c = (fig.add_subplot(gs[0, i]) for i in range(3))

# (a) error against share accepted
curves = [("Final, 8 views", "Proposed (final)", st.GREEN), ("Plain ResNet-18", "Plain ResNet-18", st.BLUE),
          ("38-class softmax, 8 views", "38-class softmax", st.SEAGREEN), ("RDP-Net", "RDP-Net", st.NAVY)]
for model, label, color in curves:
    d = rc[(rc.data == "MixedWM38") & (rc.model == model) & (rc.share >= 10)]
    ax_a.plot(d.share, d.error, color=color, linewidth=1.5, label=label, zorder=3)
ax_a.axhline(1.0, color=st.INK2, linewidth=0.7, linestyle=(0, (4, 3)), zorder=1)
ax_a.text(12, 1.04, "1% target", fontsize=st.SIZE - 1, color=st.INK2, va="bottom")
ax_a.set_xlim(10, 100)
ax_a.set_ylim(0, 2.3)
ax_a.set_xlabel("Most confident wafers accepted (%)")
ax_a.set_ylabel("Error among them (%)")
ax_a.legend(loc="upper left", handlelength=1.4, borderaxespad=0.1, fontsize=st.SIZE - 1, labelspacing=0.25)
st.y_grid(ax_a)
st.panel(ax_a, "a", "Error as more wafers are accepted")

# (b) accuracy against accepted share at a guaranteed error of at most 1%
mixed = t3[(t3.setting == "MixedWM38")]
places = {"Final, 8 turned": ("Proposed (final)", 98.48, 98.0, "right"),
          "38-class softmax, 8 views": ("38-class softmax", 98.21, 79.0, "center"),
          "ConvNeXt-Tiny, 8 views": ("ConvNeXt-Tiny", 97.9, 89.5, "center"),
          "RDP-Net + rotations, 8 views": ("RDP-Net + rot.", 98.08, 60.3, "left"),
          "Plain ResNet-18, one view": ("Plain ResNet-18", 97.84, 43.8, "left"),
          "RDP-Net, one view": ("RDP-Net", 97.82, 19.4, "left")}
for _, r in mixed.iterrows():
    label, x, y, side = places[r.model]
    ours = r.model.startswith("Final")
    ax_b.scatter(r.accuracy, r["accepted 1%"], s=34 if ours else 26, color=st.GREEN if ours else st.BLUE, zorder=3,
                 edgecolor="white", linewidth=0.8)
    ax_b.text(x, y, label, fontsize=st.SIZE - 1, ha=side, va="center", zorder=4)
ax_b.set_xlim(97.7, 98.62)
ax_b.set_ylim(0, 100)
ax_b.set_xlabel("Accuracy (%)")
ax_b.set_ylabel("Accepted at error \u2264 1% (%)")
st.y_grid(ax_b)
st.panel(ax_b, "b", "Accuracy is a poor guide")

# (c) escapes: defect wafers accepted as normal
groups = [("Proposed, WM-811K", t3[(t3.setting == "WM-811K") & t3.model.str.startswith("Final") & (t3.normal_maps == "as tested")]),
          ("Plain, WM-811K", t3[(t3.setting == "WM-811K") & t3.model.str.startswith("Plain") & (t3.normal_maps == "as tested")]),
          ("MixedWM38 model\non WM-811K", t3[t3.model == "Final, 8 turned, calibrated on MixedWM38"])]
y = np.arange(len(groups))[::-1]
for (name, r), yy in zip(groups, y):
    r = r.iloc[0]
    for value, dy, color in [(r["escapes 1%"], 0.17, st.GREEN), (r["escapes cut-off 0.99"], -0.17, st.BLUE)]:
        ax_c.barh(yy + dy, value, height=0.3, color=color, left=0.01, zorder=3)
        ax_c.text(value * 1.15, yy + dy, f"{value:.2f}" if value < 10 else f"{value:.0f}", fontsize=st.SIZE - 1,
                  va="center", ha="left")
ax_c.set_xscale("log")
ax_c.set_xlim(0.01, 300)
ax_c.set_yticks(y)
ax_c.set_yticklabels([g[0] for g in groups], fontsize=st.SIZE - 1)
ax_c.tick_params(axis="y", length=0)
ax_c.set_xlabel("Defect wafers accepted as normal (%)")
from matplotlib.patches import Patch  # noqa: E402
ax_c.legend(handles=[Patch(color=st.GREEN, label="guaranteed rule, 1%"), Patch(color=st.BLUE, label="cut-off 0.99")],
            loc="upper right", fontsize=st.SIZE - 1, handlelength=1.0, borderaxespad=0.1, labelspacing=0.25)
ax_c.grid(axis="x", color=st.GRID, linewidth=0.5, zorder=0)
ax_c.set_axisbelow(True)
st.panel(ax_c, "c", "Escapes (log scale)")
st.save(fig, "fig_trust")
