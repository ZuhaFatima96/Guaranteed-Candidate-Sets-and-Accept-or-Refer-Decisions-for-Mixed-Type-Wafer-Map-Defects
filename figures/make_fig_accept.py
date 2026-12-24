"""Supplementary Fig. S3: a fixed confidence cut-off (0.99) against the guaranteed accept rule (error <= 1% with
95% confidence). a: wafers accepted. b: error among them (analysis/out/fixed_cutoff_vs_guarantee.csv)."""
import os

import numpy as np
import pandas as pd

import ieee_style as st

st.setup()
plt = st.plt
d = pd.read_csv(os.path.join(st.DATA, "fixed_cutoff_vs_guarantee.csv"))
groups = [("MixedWM38", "Final, 8 turned", "Proposed"), ("MixedWM38", "Plain ResNet-18, one view", "Plain\nResNet-18"),
          ("MixedWM38", "RDP-Net, one view", "RDP-Net"), ("WM-811K", "Final, 8 turned", "Proposed"),
          ("WM-811K", "Plain ResNet-18, one view", "Plain\nResNet-18")]
rules = [("confidence >= 0.99", "Fixed cut-off: confidence ≥ 0.99", st.COLORS["fixed"]),
         ("guaranteed error <= 1%", "Guaranteed rule: error ≤ 1% with 95% confidence", st.COLORS["guaranteed"])]


def value(setting, model, rule, col):
    return float(d[(d.setting == setting) & (d.model == model) & (d.rule == rule)][col].iloc[0])


fig, axes = plt.subplots(1, 2, figsize=(st.TWO_COLUMNS, 2.0))
x = np.arange(len(groups))
for ax, col, letter, title in [(axes[0], "accepted", "a", "Wafers accepted (%)"),
                               (axes[1], "error", "b", "Error among accepted wafers (%)")]:
    for i, (rule, name, color) in enumerate(rules):
        values = [value(s, m, rule, col) for s, m, _ in groups]
        pos = x - 0.2 + 0.4 * i
        ax.bar(pos, values, width=0.4, color=color, edgecolor="white", linewidth=0.5, label=name)
        if col == "error" and rule == "confidence >= 0.99":  # label where the fixed cut-off overshoots 1%
            for p, v in zip(pos, values):
                if v > 1:
                    ax.text(p, v + 0.06, f"{v:.1f}", ha="center", va="bottom", fontsize=7)
    if col == "error":
        ax.axhline(1, color=st.INK2, linewidth=0.8, linestyle=(0, (3, 2)), zorder=3)
        ax.text(-0.45, 1.06, "1% target", ha="left", va="bottom", fontsize=7, color=st.INK2)
        ax.set_ylim(0, 4.4)
    else:
        ax.set_ylim(0, 100)
    st.panel(ax, letter, title)
    ax.set_xticks(x, [g[2] for g in groups], fontsize=7.5)
    ax.tick_params(axis="x", length=0)
    ax.axvline(2.5, color=st.GRID, linewidth=0.8, zorder=1)  # MixedWM38 | WM-811K
    for centre, name in [(1, "MixedWM38"), (3.5, "WM-811K")]:
        ax.text(centre, -0.25, name, transform=ax.get_xaxis_transform(), ha="center", va="top", fontweight="bold")
    st.y_grid(ax)
handles, names = axes[0].get_legend_handles_labels()
fig.legend(handles, names, loc="upper center", bbox_to_anchor=(0.5, 1.0), ncol=2, handlelength=1.0,
           handleheight=0.9, columnspacing=1.8)
fig.subplots_adjust(left=0.05, right=0.995, top=0.8, bottom=0.24, wspace=0.16)
st.save(fig, "fig_accept")
