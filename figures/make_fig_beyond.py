"""Fig. 5 of the paper (Fig. 3 of the Results and Discussion report): beyond the training data.
(a) Combinations never seen in training: share of wafers the guaranteed rule accepts at an error of at most 1%,
    with the usual confidence kappa and with u, the probability before normalizing (analysis/out/unseen_*.csv).
(b) and (c) The MixedWM38 model fine-tuned on a few labelled WM-811K maps against the same network trained from
    scratch on them (analysis/out/finetune_v2.csv, seeds 3 and 4, best epoch): accuracy, and wafers accepted at an
    error of at most 5%. The diamond is our final model trained on all 29,260 WM-811K training maps (three seeds)."""
import os
from decimal import ROUND_HALF_UP, Decimal

import numpy as np
import pandas as pd
from matplotlib.patches import Patch

import ieee_style as st

st.setup()
plt = st.plt
by = pd.read_csv(os.path.join(st.DATA, "unseen_by_combination.csv"))
un = pd.read_csv(os.path.join(st.DATA, "unseen_combinations.csv"), index_col=0)["mean"]
ft = pd.read_csv(os.path.join(st.DATA, "finetune_v2.csv"))
acc = pd.read_csv(os.path.join(st.DATA, "accuracy_by_run.csv"))
seeds = pd.read_csv(os.path.join(st.DATA, "accept_by_seed.csv"))

fig = plt.figure(figsize=(st.TWO_COLUMNS, 2.15))
gs = fig.add_gridspec(1, 3, width_ratios=[1.3, 1.0, 1.0], left=0.13, right=0.985, bottom=0.21, top=0.86, wspace=0.36)
ax_a, ax_b, ax_c = (fig.add_subplot(gs[0, i]) for i in range(3))

# (a) combinations never seen in training
rows = [("Seen combinations", un["seen_accepted"], un["seen_accepted_u"]),
        ("All four unseen", un["unseen_accepted"], un["unseen_accepted_u"])]
names = {"Center+Edge-Loc+Loc+Scratch": "Center + Edge-Loc\n+ Loc + Scratch", "Center+Loc+Scratch": "Center + Loc\n+ Scratch",
         "Donut+Edge-Loc+Scratch": "Donut + Edge-Loc\n+ Scratch", "Edge-Loc+Loc": "Edge-Loc + Loc"}
rows += [(names[r.combination], r.accepted_kappa, r.accepted_u) for r in by.itertuples()]
y = np.array([7.3, 6.1, 4.6, 3.3, 2.0, 0.7])  # the totals on top, then the four combinations with room for two-line names
for (name, k, u), yy in zip(rows, y):
    for value, dy, color in [(k, 0.18, st.BLUE), (u, -0.18, st.GREEN)]:
        ax_a.barh(yy + dy, value, height=0.32, color=color, zorder=3)
        shown = Decimal(str(value)).quantize(Decimal("0.1"), rounding=ROUND_HALF_UP)  # as in the text: 63.15 -> 63.2
        ax_a.text(value + 1.5, yy + dy, f"{shown}", fontsize=st.SIZE - 1.5, va="center", ha="left")
ax_a.set_yticks(y)
ax_a.set_yticklabels([r[0] for r in rows], fontsize=st.SIZE - 1)
ax_a.tick_params(axis="y", length=0)
ax_a.set_xlim(0, 128)
ax_a.set_xticks([0, 25, 50, 75, 100])
ax_a.set_xlabel("Accepted at error \u2264 1% (%)")
ax_a.legend(handles=[Patch(color=st.BLUE, label="on $\\kappa$"), Patch(color=st.GREEN, label="on $u$")],
            loc="center right", bbox_to_anchor=(1.0, 0.42), fontsize=st.SIZE - 1, handlelength=1.0, borderaxespad=0.1)
ax_a.grid(axis="x", color=st.GRID, linewidth=0.5, zorder=0)
ax_a.set_axisbelow(True)
st.panel(ax_a, "a", "Combinations never seen in training")

# (b) and (c) a few labelled real maps
best = ft[ft.epoch == "best"]
full_acc = acc[(acc.setting == "WM-811K") & acc.model.str.startswith("Final")].acc.mean()
full_acc5 = seeds[(seeds.setting == "WM-811K") & seeds.model.str.startswith("Final")
                  & (seeds.rule == "guaranteed error <= 5%")].accepted.mean()
for ax, column, full, label in [(ax_b, "acc", full_acc, "Accuracy (%)"),
                                (ax_c, "accepted", full_acc5, "Accepted at error \u2264 5% (%)")]:
    for kind, name, color, marker in [("finetune_lr1e-3", "fine-tuned", st.GREEN, "o"),
                                      ("scratch", "from scratch", st.BLUE, "s")]:
        d = best[best.kind == kind].sort_values("n")
        ax.plot(d.n, d[column], color=color, marker=marker, markersize=4, label=name, zorder=3)
    ax.scatter([29260], [full], marker="D", s=24, color=st.SEAGREEN, zorder=3, label="proposed, all maps")
    ax.set_xscale("log")
    ax.set_xlim(60, 60000)
    ax.set_xticks([100, 500, 2000, 29260])
    ax.set_xticklabels(["100", "500", "2k", "29k"])
    ax.set_xlabel("Labelled WM-811K maps")
    ax.set_ylabel(label)
    st.y_grid(ax)
ax_b.axhline(34.0, color=st.INK2, linewidth=0.7, linestyle=(0, (4, 3)), zorder=1)
ax_b.text(70, 36, "no real maps: 34%", fontsize=st.SIZE - 1.5, color=st.INK2, va="bottom")
ax_b.set_ylim(25, 100)
ax_c.set_ylim(0, 100)
ax_c.legend(loc="lower right", fontsize=st.SIZE - 1.5, handlelength=1.3, borderaxespad=0.1, labelspacing=0.2)
st.panel(ax_b, "b", "Few real maps: accuracy")
st.panel(ax_c, "c", "Few real maps: accepted")
st.save(fig, "fig_beyond")
