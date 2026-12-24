"""Step 6: accept or refer with a guaranteed error rate.

A wafer is accepted when its top probability is >= t, chosen on one half of the test maps so that the error
among accepted wafers is <= r with 95% confidence (Learn then Test: fixed-sequence testing over a grid of 601
thresholds, 13 walks with Clopper-Pearson bounds at 0.05/13). The other half checks it, 200 times per seed.
choose_threshold_sgr is the earlier binary search (SGR), kept for comparison. Writes out/accept_refer.csv.
"""
import os

import numpy as np
import pandas as pd
from scipy.special import softmax
from scipy.stats import beta

from common import OUT, comb_scores, which
from step5_sets import model_probs

DELTA = 0.05  # 95% confidence
TARGETS = [0.002, 0.005, 0.01]
REPEATS = 200


GRID = 1 - 10.0 ** (-np.arange(601) / 100)  # the candidate thresholds, fixed before seeing any data
STARTS = list(range(600, -1, -50))  # 13 walk starts, two per decade of 1 - t


def upper_bounds(conf, wrong, level):
    """Clopper-Pearson upper bound (confidence 1 - level) on the error among maps with conf >= t, for every t."""
    order = np.argsort(-conf)
    n = np.searchsorted(-conf[order], -GRID, side="right")  # maps with conf >= t
    k = np.concatenate([[0], np.cumsum(wrong[order])])[n]  # the wrong ones among them
    return np.where(k < n, beta.ppf(1 - level, k + 1, np.maximum(n - k, 1)), 1.0)


def choose_threshold(conf, wrong, r, starts=STARTS):
    """Learn then Test: from each start, walk from strict to loose thresholds while the bound is below r. Returns the
    loosest threshold that passed, or infinity (accept nothing)."""
    bounds = upper_bounds(conf, wrong, DELTA / len(starts))
    passed = []
    for start in starts:
        for i in range(start, -1, -1):
            if bounds[i] >= r:
                break
            passed.append(GRID[i])
    return min(passed) if passed else np.inf


def maps_needed(r, errors=0):
    """Fewest accepted calibration maps, with this many errors among them, whose bound at 0.05/13 falls below r."""
    n = errors + 1
    while beta.ppf(1 - DELTA / len(STARTS), errors + 1, n - errors) >= r:
        n += 1
    return n


def choose_threshold_sgr(conf, wrong, r):
    """The earlier rule: binary search of selection with guaranteed risk (12 tests at 0.05/12). Infinity if none passes."""
    sorted_conf = np.sort(conf)
    steps = int(np.ceil(np.log2(len(conf))))
    low, high = 0, len(conf) - 1
    chosen = np.inf
    for _ in range(steps):
        z = int(np.ceil((low + high) / 2))
        t = sorted_conf[z]
        accepted = conf >= t
        n, k = accepted.sum(), wrong[accepted].sum()
        bound = beta.ppf(1 - DELTA / steps, k + 1, n - k) if k < n else 1.0  # upper bound on the error rate
        if bound < r:
            chosen, high = t, z  # passed: try a looser threshold
        else:
            low = z  # failed: try a stricter one
    return chosen


def main():
    models = model_probs()
    labels0 = models[0][3]
    V = np.unique(labels0, axis=0).astype(np.float32)
    true = which(labels0, V)
    rng = np.random.default_rng(7)
    rows = []
    for model, seed, probs, labels in models:
        P = softmax(comb_scores(probs, V, dtype=np.float64), axis=1)
        conf, wrong = P.max(1), P.argmax(1) != true
        for rep in range(REPEATS):
            order = rng.permutation(len(P))
            cal, test = order[: len(P) // 2], order[len(P) // 2:]
            for r in TARGETS:
                t = choose_threshold(conf[cal], wrong[cal], r)
                accepted = conf[test] >= t
                rows.append(dict(model=model, seed=seed, repeat=rep, target=r, threshold=t,
                                 accepted=100 * accepted.mean(),
                                 error_accepted=100 * wrong[test][accepted].mean() if accepted.any() else np.nan))

    d = pd.DataFrame(rows)
    d.to_csv(os.path.join(OUT, "accept_refer_all_repeats.csv"), index=False)
    d["above_target"] = d.error_accepted > 100 * d.target
    per_seed = d.groupby(["model", "target", "seed"]).agg(accepted=("accepted", "mean"),
                                                          error=("error_accepted", "mean"),
                                                          above=("above_target", "mean"))
    s = per_seed.groupby(["model", "target"]).agg(["mean", "std"])
    order = ["Final, 8 turned", "Radius channel, one view", "Plain ResNet-18, one view", "RDP-Net, one view"]
    table = []
    for r in TARGETS:
        for model in order:
            x = s.loc[(model, r)]
            table.append({"Guaranteed error at most": f"{100 * r:.1f}%", "Model": model,
                          "Accepted (%)": f"{x[('accepted', 'mean')]:.1f} ± {x[('accepted', 'std')]:.1f}",
                          "Error among accepted (%)": f"{x[('error', 'mean')]:.2f}",
                          "Halves where checked error > target (%)": f"{100 * x[('above', 'mean')]:.1f}"})
    table = pd.DataFrame(table)
    table.to_csv(os.path.join(OUT, "accept_refer.csv"), index=False)
    pd.set_option("display.width", 250)
    print(table.to_string(index=False))
    print("\n(± is the sd over seeds of each seed's mean over 200 random halves)")
    for r in TARGETS:
        print(f"certifying {100 * r:.1f}% needs at least {maps_needed(r)} accepted calibration maps with no error "
              f"({maps_needed(r, 1)} with one)")


if __name__ == "__main__":
    main()
