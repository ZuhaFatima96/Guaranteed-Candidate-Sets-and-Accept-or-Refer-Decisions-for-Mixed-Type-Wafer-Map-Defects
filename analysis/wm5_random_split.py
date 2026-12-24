"""WM-811K split by lot against a random split: accuracy (three seeds) and test maps copied in training, as is
and after turning. Writes out/random_vs_lot_split.csv."""
import os

import numpy as np
import pandas as pd
from scipy.stats import ttest_ind

from common import OUT, RESULTS, WM, predict_sets
from wm1_tables import scores

RANDOM = os.path.join(RESULTS, "wm811k_random")
data = np.load(os.path.join(WM, "labels_and_split.npz"))
V = np.unique(data["arr_1"][data["split"] == 0], axis=0).astype(np.float32)  # the 9 label sets of WM-811K


def ms(x):
    return f"{np.mean(x):.2f} ± {np.std(x, ddof=1):.2f}"


rows, best = [], {}
for split, folder, copies in [("Lot-based (ours)", os.path.join(WM, "runs", "aug_s{}"), WM),
                              ("Random map by map", os.path.join(RANDOM, "runs", "random_aug_s{}"), RANDOM)]:
    res = {"thr": [], "dec": [], "tta": [], "plain": []}
    for seed in [0, 1, 2]:
        one = np.load(os.path.join(folder.format(seed), "probs.npz"))
        eight = np.load(os.path.join(folder.format(seed), "probs_tta.npz"))
        labels = one["labels"]
        res["thr"].append(scores(predict_sets(one["probs"], V, False), labels, V)["acc"])
        res["dec"].append(scores(predict_sets(one["probs"], V, True), labels, V)["acc"])
        tta = scores(predict_sets(eight["probs"], V, True), labels, V)
        res["tta"].append(tta["acc"])
        res["plain"].append(tta["plain"])
    exact = np.load(os.path.join(copies, "test_copies.npy"))
    turned = np.load(os.path.join(copies, "test_copies_turned.npy"))
    best[split] = res["tta"]
    rows.append({"Split": split, "Seeds": 3, "Accuracy 0.5 threshold (%)": ms(res["thr"]),
                 "Accuracy one view + decoding (%)": ms(res["dec"]),
                 "Accuracy 8 views + decoding (%)": ms(res["tta"]), "Plain accuracy 8 views (%)": ms(res["plain"]),
                 "Test maps": len(labels),
                 "Test maps with an exact copy in training": f"{exact.sum()} ({100 * exact.mean():.2f}%)",
                 "Test maps with a copy after turning": f"{turned.sum()} ({100 * turned.mean():.2f}%)"})
table = pd.DataFrame(rows)
table.to_csv(os.path.join(OUT, "random_vs_lot_split.csv"), index=False)
print(table.to_string(index=False))
p = ttest_ind(best["Random map by map"], best["Lot-based (ours)"], equal_var=False).pvalue
print(f"\nWelch t-test, 8 views + decoding, random vs lot-based: p = {p:.2f}")
