"""WM-811K step 4: fine-tuning the MixedWM38 final model on 100, 500 or 2,000 WM-811K maps against training from
scratch (seeds 3, 4), with sets and the accept rule on random halves. Writes out/finetune.csv."""
import os

import numpy as np
import pandas as pd
from scipy.special import softmax

from common import OUT, RESULTS, comb_scores, cutoff, predict_sets, which
from step6_accept import choose_threshold
from wm1_tables import WM, scores

FT = os.path.join(RESULTS, "finetune")
raw = np.load(os.path.join(WM, "labels_and_split.npz"))
V = np.unique(raw["arr_1"][raw["split"] == 0], axis=0).astype(np.float32)
rng = np.random.default_rng(2031)

rows = []
for n in [100, 500, 2000]:
    for kind in ["finetune", "scratch"]:
        for seed in [3, 4]:
            d = os.path.join(FT, "runs", f"{kind}{n}_s{seed}")
            z = np.load(os.path.join(d, "probs_tta.npz"))
            probs, labels = z["probs"], z["labels"]
            s = scores(predict_sets(probs, V, True), labels, V)
            log = pd.read_csv(os.path.join(d, "log.csv"))
            P = softmax(comb_scores(probs, V, dtype=np.float64), axis=1)
            true, top = which(labels, V), P.argmax(1)
            conf, wrong = P.max(1), P.argmax(1) != true
            reps = []
            for _ in range(200):
                order = rng.permutation(len(P))
                cal, test = order[: len(P) // 2], order[len(P) // 2:]
                rep = {}
                for alpha in [0.05, 0.01]:
                    sets = P[test] >= 1 - cutoff(1 - P[cal, true[cal]], alpha)
                    sets[np.arange(len(test)), top[test]] = True
                    rep[f"covered_{alpha}"] = 100 * sets[np.arange(len(test)), true[test]].mean()
                    rep[f"size_{alpha}"] = sets.sum(1).mean()
                for r in [0.01, 0.05]:
                    rep[f"accepted_{r}"] = 100 * (conf[test] >= choose_threshold(conf[cal], wrong[cal], r)).mean()
                reps.append(rep)
            rows.append(dict(n=n, kind=kind, seed=seed, acc=s["acc"], plain=s["plain"],
                             best_val_epoch=int(log.val_acc.idxmax()) + 1, **pd.DataFrame(reps).mean().to_dict()))

d = pd.DataFrame(rows)
d.to_csv(os.path.join(OUT, "finetune_all_runs.csv"), index=False)
m = d.groupby(["n", "kind"]).mean(numeric_only=True).drop(columns="seed").round(2)
m.to_csv(os.path.join(OUT, "finetune.csv"))
pd.set_option("display.width", 250)
print(m.to_string())
print("\nper seed (accuracy, 8 views + decoding):")
print(d.pivot_table(index=["n", "kind"], columns="seed", values="acc").round(2).to_string())
