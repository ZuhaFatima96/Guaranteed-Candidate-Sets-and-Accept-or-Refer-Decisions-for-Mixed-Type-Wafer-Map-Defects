"""Step 11: how honest the confidence is: expected calibration error (15 bins) of the top probability, and the
share of wrong maps among those at >= 99% confidence. Writes out/calibration.csv."""
import os

import numpy as np
import pandas as pd
from scipy.special import softmax

from common import NEW, OUT, comb_scores, rdpnet_runs, run_folders, which
from wm1_tables import WM


def ece(conf, correct, bins=15):
    edges = np.linspace(0, 1, bins + 1)
    which_bin = np.clip(np.digitize(conf, edges[1:-1]), 0, bins - 1)
    gap = 0.0
    for b in range(bins):
        m = which_bin == b
        if m.any():
            gap += m.mean() * abs(correct[m].mean() - conf[m].mean())
    return 100 * gap


def measure(probs, labels):
    V = np.unique(labels, axis=0).astype(np.float32)
    P = softmax(comb_scores(probs, V, dtype=np.float64), axis=1)
    conf, correct = P.max(1), P.argmax(1) == which(labels, V)
    return dict(ece=ece(conf, correct), confident_wrong=100 * np.mean((conf >= 0.99) & ~correct),
                mean_conf=100 * conf.mean(), acc=100 * correct.mean())


rows = []
mixed = {name: [] for name in ["aug1", "aug8", "base"]}
for name, seed, d in run_folders():
    if name == "aug":
        mixed["aug1"].append(np.load(os.path.join(d, "probs.npz")))
        mixed["aug8"].append(np.load(os.path.join(d, "probs_tta.npz")))
    elif name == "base":
        mixed["base"].append(np.load(os.path.join(d, "probs.npz")))
labels_m = mixed["aug8"][0]["labels"]
sets = {"MixedWM38": [("Final, one view", [z["probs"] for z in mixed["aug1"]]),
                      ("Final, 8 turned", [z["probs"] for z in mixed["aug8"]]),
                      ("Plain ResNet-18, one view", [z["probs"] for z in mixed["base"]]),
                      ("RDP-Net, one view", [turned[0] for _, turned, _ in rdpnet_runs()]),
                      ("Ensemble of 5 final models", [np.mean([z["probs"] for z in mixed["aug8"]], axis=0)])],
        "WM-811K": [("Final, one view", [np.load(os.path.join(WM, "runs", f"aug_s{s}", "probs.npz"))["probs"] for s in [0, 1, 2]]),
                    ("Final, 8 turned", [np.load(os.path.join(WM, "runs", f"aug_s{s}", "probs_tta.npz"))["probs"] for s in [0, 1, 2]]),
                    ("Plain ResNet-18, one view", [np.load(os.path.join(WM, "runs", f"base_s{s}", "probs.npz"))["probs"] for s in [0, 1, 2]]),
                    ("Ensemble of 3 final models", [np.mean([np.load(os.path.join(WM, "runs", f"aug_s{s}", "probs_tta.npz"))["probs"] for s in [0, 1, 2]], axis=0)])]}
labels = {"MixedWM38": labels_m, "WM-811K": np.load(os.path.join(WM, "runs", "aug_s0", "probs.npz"))["labels"]}

for dataset, models in sets.items():
    for model, runs in models:
        m = pd.DataFrame([measure(p, labels[dataset]) for p in runs])
        sd = lambda c: f" ± {m[c].std(ddof=1):.2f}" if len(m) > 1 else ""
        rows.append({"Data": dataset, "Model": model, "Runs": len(m),
                     "Calibration error, ECE (%)": f"{m.ece.mean():.2f}{sd('ece')}",
                     "Wrong while >= 99% sure (% of maps)": f"{m.confident_wrong.mean():.2f}{sd('confident_wrong')}",
                     "Mean confidence (%)": f"{m.mean_conf.mean():.2f}", "Accuracy, all maps (%)": f"{m.acc.mean():.2f}"})

table = pd.DataFrame(rows)
table.to_csv(os.path.join(OUT, "calibration.csv"), index=False)
pd.set_option("display.width", 250)
print(table.to_string(index=False))
