"""Error among the most confident 1-100% of test maps (ranked by kappa), mean over seeds, for Fig. 4a.
Writes out/risk_coverage.csv."""
import os

import numpy as np
import pandas as pd
from scipy.special import softmax

from common import NEW, OUT, comb_scores, rdpnet_runs, run_folders, which
from extra_common import extra_models
from wm1_tables import WM

SHARES = np.arange(1, 101)  # % of test maps accepted, most confident first


def curve(P, true):
    conf, wrong = P.max(1), P.argmax(1) != true
    ranked = wrong[np.argsort(-conf, kind="stable")]
    return [100 * ranked[: int(len(P) * s / 100)].mean() for s in SHARES]


rows = []
labels = np.load(os.path.join(NEW, "runs", "aug_s3", "probs.npz"))["labels"]
V = np.unique(labels, axis=0).astype(np.float32)
true = which(labels, V)
P_of = lambda probs: softmax(comb_scores(probs, V, dtype=np.float64), axis=1)  # noqa: E731
models = {"Final, 8 views": [], "Plain ResNet-18": [], "RDP-Net": []}
for name, seed, d in run_folders():
    if name == "aug":
        models["Final, 8 views"].append(P_of(np.load(os.path.join(d, "probs_tta.npz"))["probs"]))
    elif name == "base":
        models["Plain ResNet-18"].append(P_of(np.load(os.path.join(d, "probs.npz"))["probs"]))
for seed, turned, _ in rdpnet_runs():
    models["RDP-Net"].append(P_of(turned[0]))
for model, runs in extra_models(V).items():
    if "8 views" in model:  # models read with 8 views
        models[model] = [P for _, P, _ in runs]
for model, runs in models.items():
    mean = np.mean([curve(P, true) for P in runs], axis=0)
    rows += [dict(data="MixedWM38", model=model, share=s, error=e) for s, e in zip(SHARES, mean)]

wm_labels = np.load(os.path.join(WM, "runs", "aug_s0", "probs.npz"))["labels"]
Vw = np.unique(wm_labels, axis=0).astype(np.float32)
true_w = which(wm_labels, Vw)
for model, cfg, file in [("Final, 8 views", "aug", "probs_tta.npz"), ("Plain ResNet-18", "base", "probs.npz")]:
    runs = [softmax(comb_scores(np.load(os.path.join(WM, "runs", f"{cfg}_s{seed}", file))["probs"], Vw,
                                dtype=np.float64), axis=1) for seed in [0, 1, 2]]
    mean = np.mean([curve(P, true_w) for P in runs], axis=0)
    rows += [dict(data="WM-811K", model=model, share=s, error=e) for s, e in zip(SHARES, mean)]

table = pd.DataFrame(rows)
table.round(4).to_csv(os.path.join(OUT, "risk_coverage.csv"), index=False)
print(table[table.share.isin([50, 90])].round(3).to_string(index=False))
