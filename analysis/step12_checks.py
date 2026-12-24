"""Step 12: checks on the main results. A: how often the error on the checking half exceeds the target. B: error
among the most confident 50% and 90% of maps. C: macro F1 after decoding. Writes out/guarantee_check.csv,
out/error_among_most_confident.csv and out/macro_f1.csv."""
import os

import numpy as np
import pandas as pd
from scipy.special import softmax
from sklearn.metrics import f1_score

from common import NEW, OUT, comb_scores, rdpnet_runs, run_folders, which
from step6_accept import choose_threshold
from wm1_tables import WM

REPEATS = 200
TARGETS = [0.005, 0.01, 0.02]
rng = np.random.default_rng(2033)


def mixed_models():
    """MixedWM38 test probabilities for each model and seed, and the labels (same files as step 7)."""
    out = {"Final, 8 views": [], "Plain ResNet-18": [], "RDP-Net": []}
    for name, seed, d in run_folders():
        if name == "aug":
            out["Final, 8 views"].append((seed, np.load(os.path.join(d, "probs_tta.npz"))["probs"]))
        elif name == "base":
            out["Plain ResNet-18"].append((seed, np.load(os.path.join(d, "probs.npz"))["probs"]))
    for seed, turned, _ in rdpnet_runs():
        out["RDP-Net"].append((seed, turned[0]))
    labels = np.load(os.path.join(NEW, "runs", "aug_s3", "probs.npz"))["labels"]
    return out, labels


def wm_models():
    out = {"Final, 8 views": [], "Plain ResNet-18": [], "Radius, 1 view": []}  # radius last: same halves as before
    for seed in [0, 1, 2]:
        out["Final, 8 views"].append((seed, np.load(os.path.join(WM, "runs", f"aug_s{seed}", "probs_tta.npz"))["probs"]))
        out["Plain ResNet-18"].append((seed, np.load(os.path.join(WM, "runs", f"base_s{seed}", "probs.npz"))["probs"]))
        out["Radius, 1 view"].append((seed, np.load(os.path.join(WM, "runs", f"radius_s{seed}", "probs.npz"))["probs"]))
    labels = np.load(os.path.join(WM, "runs", "aug_s0", "probs.npz"))["labels"]
    return out, labels


check_rows, rank_rows, f1_rows = [], [], []
for dataset, (models, labels) in [("MixedWM38", mixed_models()), ("WM-811K", wm_models())]:
    V = np.unique(labels, axis=0).astype(np.float32)
    true = which(labels, V)
    for model, runs in models.items():
        for seed, probs in runs:
            P = softmax(comb_scores(probs, V, dtype=np.float64), axis=1)
            conf, top = P.max(1), P.argmax(1)
            wrong = top != true

            # A. is the error on the checking half above the target?
            for _ in range(REPEATS):
                order = rng.permutation(len(P))
                cal, test = order[: len(P) // 2], order[len(P) // 2:]
                for r in TARGETS:
                    accepted = conf[test] >= choose_threshold(conf[cal], wrong[cal], r)
                    error = wrong[test][accepted].mean() if accepted.any() else np.nan
                    check_rows.append(dict(data=dataset, model=model, seed=seed, target=100 * r,
                                           accepted=100 * accepted.mean(), error=100 * error,
                                           any_accepted=bool(accepted.any()),
                                           above_target=bool(accepted.any() and error > r)))  # none accepted: no error

            # B. error among the most confident 50% and 90% (all test maps)
            ranked = wrong[np.argsort(-conf, kind="stable")]
            row = dict(data=dataset, model=model, seed=seed)
            for share in [50, 90]:
                row[f"error among most confident {share}%"] = 100 * ranked[: int(len(P) * share / 100)].mean()
            rank_rows.append(row)

            # C. macro F1 of the decoded answers
            f1_rows.append(dict(data=dataset, model=model, seed=seed,
                                macro_f1=100 * f1_score(true, top, labels=range(len(V)), average="macro",
                                                        zero_division=0)))

pd.set_option("display.width", 250)
check = pd.DataFrame(check_rows)
summary = check.groupby(["data", "model", "target"], sort=False).agg(
    halves=("above_target", "count"), halves_accepting=("any_accepted", "sum"),
    above_target_pct=("above_target", lambda s: 100 * s.mean()),
    accepted=("accepted", "mean"), error=("error", "mean")).round(2)
summary.to_csv(os.path.join(OUT, "guarantee_check.csv"))
print("A. guaranteed rule: share of random halves whose checking half has an error above the target")
print(summary.to_string())

rank = pd.DataFrame(rank_rows).groupby(["data", "model"], sort=False).mean(numeric_only=True).drop(columns="seed")
rank.round(3).to_csv(os.path.join(OUT, "error_among_most_confident.csv"))
print("\nB. error (%) among the most confident test maps")
print(rank.round(3).to_string())

f1 = pd.DataFrame(f1_rows).groupby(["data", "model"], sort=False).macro_f1.agg(["mean", "std", "count"]).round(2)
f1.to_csv(os.path.join(OUT, "macro_f1.csv"))
print("\nC. macro F1 (%) over the combinations, decoded")
print(f1.to_string())
