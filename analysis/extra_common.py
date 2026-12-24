"""Shared helpers for extra1 to extra3 (runs from the notebooks matched_baselines, unseen_combinations_convnext
and wm811k_extra_checks)."""
import os

import numpy as np
from scipy.special import softmax
from sklearn.metrics import f1_score

from common import MATCHED, OUT, UNSEEN, comb_scores, cutoff, which
from step6_accept import choose_threshold


def combination_probs(path_or_probs, V):
    """Probability of each combination in V per map, from 8 defect probabilities or a softmax model's .npz."""
    if isinstance(path_or_probs, str):
        z = np.load(path_or_probs)
        if "head" in z and str(z["head"]) == "softmax":
            columns = which(z["valid_sets"].astype(np.float32), V)  # position of each output in V
            assert (columns >= 0).all() and len(set(columns)) == len(V)
            P = np.zeros((len(z["probs"]), len(V)))
            P[:, columns] = z["probs"]
            return P
        path_or_probs = z["probs"]
    return softmax(comb_scores(path_or_probs, V, dtype=np.float64), axis=1)


def extra_models(V):
    """The matched baselines and ConvNeXt-Tiny as {model: [(seed, P, key), ...]}, each with its own random halves."""
    A, B = MATCHED, UNSEEN
    out = {"RDP-Net + rotations, 8 views": [], "38-class softmax, 8 views": [], "ConvNeXt-Tiny, 8 views": [],
           "RDP-Net + rotations, 1 view": []}
    for seed in [3, 4, 5]:
        turns = np.load(os.path.join(A, "turned", f"rdpnet_d4_s{seed}.npy"))
        out["RDP-Net + rotations, 8 views"].append((seed, combination_probs(turns.mean(0), V), "rdpnet_rot8"))
        out["RDP-Net + rotations, 1 view"].append((seed, combination_probs(turns[0], V), "rdpnet_rot1"))
    for seed in [3529, 1, 2]:
        out["38-class softmax, 8 views"].append(
            (seed, combination_probs(os.path.join(A, "runs", f"softmax_s{seed}", "probs_tta.npz"), V), "softmax8"))
        out["ConvNeXt-Tiny, 8 views"].append(
            (seed, combination_probs(os.path.join(B, "runs", f"convnext_s{seed}", "probs_tta.npz"), V), "convnext8"))
    return out


def accuracy_scores(P, true, n_classes):
    """Accuracy averaged over the classes, plain accuracy and macro F1 (%), for the top combination."""
    guess = P.argmax(1)
    per_class = [np.mean(guess[true == c] == c) for c in range(n_classes) if (true == c).any()]
    return dict(acc=100 * np.mean(per_class), plain=100 * np.mean(guess == true),
                macro_f1=100 * f1_score(true, guess, labels=np.unique(true), average="macro"))


def halves(P, true, rng, alpha, r, repeats=200, groups=None):
    """Sets at target 1 - alpha and the accept rule at error <= r, calibrated on one random half and checked on the
    other, `repeats` times (whole groups per half if groups are given). Returns the mean covered, size,
    one-answer share, accepted share and error (%)."""
    top, wrong = P.argmax(1), P.argmax(1) != true
    conf = P.max(1)
    out = []
    for _ in range(repeats):
        if groups is None:
            order = rng.permutation(len(P))
            cal, test = order[: len(P) // 2], order[len(P) // 2:]
        else:
            ids = np.unique(groups)
            in_cal = np.isin(groups, rng.permutation(ids)[: len(ids) // 2])
            cal, test = np.flatnonzero(in_cal), np.flatnonzero(~in_cal)
        rows = np.arange(len(test))
        sets = P[test] >= 1 - cutoff(1 - P[cal, true[cal]], alpha)
        sets[rows, top[test]] = True
        accepted = conf[test] >= choose_threshold(conf[cal], wrong[cal], r)
        out.append([100 * sets[rows, true[test]].mean(), sets.sum(1).mean(), 100 * (sets.sum(1) == 1).mean(),
                    100 * accepted.mean(), 100 * wrong[test][accepted].mean() if accepted.any() else np.nan])
    columns = np.array(out, dtype=float).T
    m = [np.nanmean(c) if np.isfinite(c).any() else np.nan for c in columns]  # nan if nothing was ever accepted
    return dict(covered=m[0], size=m[1], one_answer=m[2], accepted=m[3], error=m[4])


def mean_sd(values):
    values = np.asarray(values, dtype=float)
    return f"{values.mean():.2f} ± {values.std(ddof=1):.2f}" if len(values) > 1 else f"{values.mean():.2f}"


def table3(model, seed, target="1%"):
    """Accepted share and error (%) at <= 1% for one run, as in Table III (run step7_baselines.py first)."""
    import pandas as pd
    d = pd.read_csv(os.path.join(OUT, "accept_by_seed.csv"))
    row = d[(d.setting == "MixedWM38") & (d.model == model) & (d.seed == seed) & (d.rule == f"guaranteed error <= {target}")]
    assert len(row) == 1, f"run step7_baselines.py first ({model}, seed {seed})"
    return float(row.accepted.iloc[0]), float(row.error.iloc[0])
