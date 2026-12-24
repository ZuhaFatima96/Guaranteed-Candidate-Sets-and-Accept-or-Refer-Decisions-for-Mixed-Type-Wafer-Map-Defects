"""WM-811K step 2: candidate sets and accept-or-refer on random halves of the test maps, 200 per seed, over the 9
label sets. Writes out/wm811k_sets.csv and out/wm811k_accept_refer.csv."""
import os

import numpy as np
import pandas as pd
from scipy.special import softmax

from common import OUT, comb_scores, cutoff, which
from step5_sets import per_label_sets
from step6_accept import choose_threshold
from wm1_tables import WM

ALPHAS = [0.05, 0.01, 0.005]
TARGETS = [0.01, 0.02, 0.05]
REPEATS = 200
MODELS = [("Final, 8 turned", "aug", "probs_tta.npz"), ("Radius channel, one view", "radius", "probs.npz"),
          ("Plain ResNet-18, one view", "base", "probs.npz")]

raw = np.load(os.path.join(WM, "labels_and_split.npz"))
V = np.unique(raw["arr_1"][raw["split"] == 0], axis=0).astype(np.float32)
DEFECTS = ["Center", "Donut", "Edge-Loc", "Edge-Ring", "Loc", "Near-full", "Scratch", "Random"]
NAMES9 = ["+".join(d for d, on in zip(DEFECTS, v) if on) or "none" for v in V]

rng = np.random.default_rng(2027)
set_rows, accept_rows, per_class = [], [], {}
for model, cfg, file in MODELS:
    for seed in [0, 1, 2]:
        z = np.load(os.path.join(WM, "runs", f"{cfg}_s{seed}", file))
        probs, labels = z["probs"], z["labels"]
        true = which(labels, V)
        P = softmax(comb_scores(probs, V, dtype=np.float64), axis=1)
        top, conf = P.argmax(1), P.max(1)
        wrong = top != true
        for rep in range(REPEATS):
            order = rng.permutation(len(P))
            cal, test = order[: len(P) // 2], order[len(P) // 2:]
            rows_t = np.arange(len(test))
            for alpha in ALPHAS:
                q = cutoff(1 - P[cal, true[cal]], alpha)
                sets = P[test] >= 1 - q
                sets[rows_t, top[test]] = True
                covered = sets[rows_t, true[test]]
                size = sets.sum(1)
                yes, no = per_label_sets(probs[cal], labels[cal], probs[test], alpha)
                size8 = (yes.astype(int) + no).prod(1)
                real8 = np.where(V[None] == 1, yes[:, None], no[:, None]).all(-1).sum(1)
                set_rows.append(dict(model=model, seed=seed, alpha=alpha, covered=100 * covered.mean(),
                                     size=size.mean(), one_answer=100 * (size == 1).mean(),
                                     label_covered=100 * np.where(labels[test] == 1, yes, no).all(1).mean(),
                                     label_size=size8.mean(), label_impossible=100 * (size8 > real8).mean()))
                c = per_class.setdefault((model, alpha), [np.zeros(9), np.zeros(9)])
                np.add.at(c[0], true[test], covered)
                np.add.at(c[1], true[test], 1)
            for r in TARGETS:
                t = choose_threshold(conf[cal], wrong[cal], r)
                accepted = conf[test] >= t
                accept_rows.append(dict(model=model, seed=seed, target=r, accepted=100 * accepted.mean(),
                                        error=100 * wrong[test][accepted].mean() if accepted.any() else np.nan))

pd.set_option("display.width", 250)
s = pd.DataFrame(set_rows).groupby(["model", "alpha", "seed"]).mean().groupby(["model", "alpha"]).mean()
table = []
for alpha in ALPHAS:
    for model, _, _ in MODELS:
        x = s.loc[(model, alpha)]
        cov, tot = per_class[(model, alpha)]
        worst = int(np.argmin(cov / tot))
        table.append({"Target": f"{100 * (1 - alpha):.1f}%", "Model": model, "Covered (%)": f"{x.covered:.2f}",
                      "Mean set size": f"{x['size']:.2f}", "One answer (%)": f"{x.one_answer:.1f}",
                      "Lowest class coverage (%)": f"{100 * cov[worst] / tot[worst]:.1f} ({NAMES9[worst]})",
                      "Per-label: covered (%)": f"{x.label_covered:.2f}", "Per-label: set size": f"{x.label_size:.2f}",
                      "Per-label: impossible inside (%)": f"{x.label_impossible:.1f}"})
table = pd.DataFrame(table)
table.to_csv(os.path.join(OUT, "wm811k_sets.csv"), index=False)
print("candidate sets on WM-811K (calibrated on random halves of the test maps):")
print(table.to_string(index=False))

a = pd.DataFrame(accept_rows)
a["above"] = a.error > 100 * a.target
per_seed = a.groupby(["model", "target", "seed"]).agg(accepted=("accepted", "mean"), error=("error", "mean"),
                                                      above=("above", "mean"))
m = per_seed.groupby(["model", "target"]).agg(["mean", "std"])
table = []
for r in TARGETS:
    for model, _, _ in MODELS:
        x = m.loc[(model, r)]
        table.append({"Guaranteed error at most": f"{100 * r:.0f}%", "Model": model,
                      "Accepted (%)": f"{x[('accepted', 'mean')]:.1f} ± {x[('accepted', 'std')]:.1f}",
                      "Error among accepted (%)": f"{x[('error', 'mean')]:.2f}",
                      "Halves where checked error > target (%)": f"{100 * x[('above', 'mean')]:.1f}"})
table = pd.DataFrame(table)
table.to_csv(os.path.join(OUT, "wm811k_accept_refer.csv"), index=False)
print("\naccept or refer on WM-811K (95% confidence):")
print(table.to_string(index=False))
