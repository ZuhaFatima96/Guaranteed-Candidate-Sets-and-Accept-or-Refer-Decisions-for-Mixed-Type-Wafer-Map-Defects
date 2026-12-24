"""Step 9: coverage per class with one shared cut-off against one cut-off per class (Mondrian conformal), on random
halves of the test maps, for the final model on both datasets. Writes out/per_class_coverage.csv."""
import os

import numpy as np
import pandas as pd
from scipy.special import softmax

from common import NEW, OUT, comb_scores, cutoff, run_folders, which
from wm1_tables import WM

REPEATS = 200
rng = np.random.default_rng(2030)


def final_models():
    mixed = [np.load(os.path.join(d, "probs_tta.npz")) for name, seed, d in run_folders() if name == "aug"]
    wm = [np.load(os.path.join(WM, "runs", f"aug_s{s}", "probs_tta.npz")) for s in [0, 1, 2]]
    return [("MixedWM38", mixed), ("WM-811K", wm)]


rows = []
for dataset, runs in final_models():
    labels = runs[0]["labels"]
    V = np.unique(labels, axis=0).astype(np.float32)
    true = which(labels, V)
    classes = np.arange(len(V))
    for alpha in [0.05, 0.01, 0.005]:
        for scheme in ["one shared cut-off", "one cut-off per class"]:
            covered_sum, count, sizes, infeasible = np.zeros(len(V)), np.zeros(len(V)), [], []
            for z in runs:
                P = softmax(comb_scores(z["probs"], V, dtype=np.float64), axis=1)
                top = P.argmax(1)
                for _ in range(REPEATS):
                    order = rng.permutation(len(P))
                    cal, test = order[: len(P) // 2], order[len(P) // 2:]
                    score = 1 - P[cal, true[cal]]
                    if scheme == "one shared cut-off":
                        q = np.full(len(V), cutoff(score, alpha))
                    else:  # own cut-off per class (infinite if it has too few calibration maps)
                        q = np.array([cutoff(score[true[cal] == c], alpha) for c in classes])
                    sets = P[test] >= 1 - q[None, :]
                    sets[np.arange(len(test)), top[test]] = True
                    covered = sets[np.arange(len(test)), true[test]]
                    np.add.at(covered_sum, true[test], covered)
                    np.add.at(count, true[test], 1)
                    sizes.append(sets.sum(1).mean())
                    infeasible.append(np.isinf(q).sum())
            per_class = 100 * covered_sum / count
            target = 100 * (1 - alpha)
            rows.append({"Data": dataset, "Target": f"{target:g}%", "Calibration": scheme,
                         "Covered, all maps (%)": round(100 * (covered_sum.sum() / count.sum()), 2),
                         "Lowest class (%)": round(per_class.min(), 1),
                         "Classes below target": f"{(per_class < target - 1e-9).sum()} of {len(V)}",
                         "Mean set size": round(float(np.mean(sizes)), 2),
                         "Classes with too few maps to calibrate": round(float(np.mean(infeasible)), 1)})

table = pd.DataFrame(rows)
table.to_csv(os.path.join(OUT, "per_class_coverage.csv"), index=False)
pd.set_option("display.width", 250)
print(table.to_string(index=False))
