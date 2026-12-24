#!/usr/bin/env python3
"""Candidate sets with a coverage guarantee, and accept-or-refer decisions, over the real label combinations.

Sets keep every combination with probability >= 1 - q (split conformal). A wafer is accepted when its top
probability is >= t, the loosest threshold with error <= r among accepted maps at 95% confidence (Learn then
Test). Both are set on a random half of the test maps and checked on the other half, 200 times by default.

python evaluate.py --data Wafer_Map_Datasets.npz --ckpt runs/x/best.pt --decode --tta --save-probs runs/x/probs_tta.npz
python conformal.py --probs runs/x/probs_tta.npz
"""
import argparse

import numpy as np
import torch
from scipy.stats import beta

from evaluate import combination_scores


def load(path):
    """Probability of each real combination per map, the index of the true one, and the raw outputs."""
    d = np.load(path)
    labels = d["labels"]
    valid_sets = d["valid_sets"] if "valid_sets" in d else np.unique(labels, axis=0)
    if "head" in d and str(d["head"]) == "softmax":
        set_probs = d["probs"]  # softmax head: already one probability per combination
    else:
        count = torch.from_numpy(d["count_probs"]).double() if "count_probs" in d else None
        scores = combination_scores(torch.from_numpy(d["probs"]).double(), torch.from_numpy(valid_sets).double(), count)
        set_probs = torch.softmax(scores, dim=1).numpy()  # (maps, 38), rows sum to 1
    match = (labels[:, None, :] == valid_sets[None]).all(-1)
    assert match.any(1).all(), "some test maps have a combination the model never saw in training"
    return set_probs, match.argmax(1), d["probs"], labels, valid_sets


def cutoff(scores, alpha):
    """Conformal cut-off: the k-th smallest calibration score, k = ceil((n + 1)(1 - alpha)); infinite if k > n."""
    k = int(np.ceil((len(scores) + 1) * (1 - alpha)))
    return np.sort(scores)[k - 1] if k <= len(scores) else np.inf


GRID = 1 - 10.0 ** (-np.arange(601) / 100)  # fixed in advance: 100 thresholds per decade of 1 - t
STARTS = list(range(600, -1, -50))  # 13 starts, two per decade


def upper_bounds(conf, wrong, level):
    """Clopper-Pearson upper bound (confidence 1 - level) on the error among maps with conf >= t, for every t."""
    order = np.argsort(-conf)
    n = np.searchsorted(-conf[order], -GRID, side="right")  # maps with conf >= t
    k = np.concatenate([[0], np.cumsum(wrong[order])])[n]  # the wrong ones among them
    return np.where(k < n, beta.ppf(1 - level, k + 1, np.maximum(n - k, 1)), 1.0)


def choose_threshold(conf, wrong, r, delta=0.05):
    """Loosest threshold whose error among accepted maps is <= r at confidence 1 - delta (Learn then Test).
    Each of the 13 walks goes from strict to loose and stops at its first failure, at confidence 1 - delta/13.
    Returns infinity (accept nothing) if no threshold passes."""
    bounds = upper_bounds(conf, wrong, delta / len(STARTS))
    passed = []
    for start in STARTS:
        for i in range(start, -1, -1):
            if bounds[i] >= r:
                break
            passed.append(GRID[i])
    return min(passed) if passed else np.inf


def per_label_sets(cal_probs, cal_labels, test_probs, alpha):
    """Per-label sets: 8 yes/no questions with one shared cut-off. Returns the possible yes and no answers."""
    p_true = np.where(cal_labels == 1, cal_probs, 1 - cal_probs)
    q8 = cutoff((1 - p_true).max(1), alpha)
    yes = (1 - test_probs <= q8) | (test_probs >= 0.5)  # the usual 0.5 answer is always kept
    no = (test_probs <= q8) | (test_probs < 0.5)
    return yes, no


def main():
    p = argparse.ArgumentParser(description="Candidate sets and accept-or-refer decisions, calibrated on test halves")
    p.add_argument("--probs", required=True, help="Test probabilities (.npz from evaluate.py --save-probs)")
    p.add_argument("--repeats", type=int, default=200, help="How many random halves")
    p.add_argument("--seed", type=int, default=2026)
    args = p.parse_args()

    set_probs, true, probs, labels, valid_sets = load(args.probs)
    top, conf = set_probs.argmax(1), set_probs.max(1)
    wrong = top != true
    sigmoid = probs.shape[1] == 8  # per-label sets need the 8 defect probabilities
    print(f"{len(set_probs)} test maps, {len(valid_sets)} combinations | accuracy {100 * (1 - wrong.mean()):.2f}%"
          f" (plain, over all maps) | {args.repeats} random halves")

    rng = np.random.default_rng(args.seed)
    sets_rows, accept_rows = [], []
    for _ in range(args.repeats):
        order = rng.permutation(len(set_probs))
        cal, test = order[: len(order) // 2], order[len(order) // 2:]
        rows = np.arange(len(test))
        for alpha in [0.01, 0.005, 0.002]:
            q = cutoff(1 - set_probs[cal, true[cal]], alpha)
            sets = set_probs[test] >= 1 - q
            sets[rows, top[test]] = True  # the top answer is always kept, so no set is empty
            row = [alpha, sets[rows, true[test]].mean(), sets.sum(1).mean(), (sets.sum(1) == 1).mean()]
            if sigmoid:
                yes, no = per_label_sets(probs[cal], labels[cal], probs[test], alpha)
                covered8 = np.where(labels[test] == 1, yes, no).all(1)
                size8 = (yes.astype(int) + no).prod(1)  # combinations in the per-label set
                real8 = np.where(valid_sets[None] == 1, yes[:, None], no[:, None]).all(-1).sum(1)  # how many are real
                row += [covered8.mean(), size8.mean(), real8.mean()]
            sets_rows.append(row)
        for r in [0.002, 0.005, 0.01]:
            t = choose_threshold(conf[cal], wrong[cal], r)
            accepted = conf[test] >= t
            accept_rows.append([r, accepted.mean(), wrong[test][accepted].mean() if accepted.any() else np.nan])

    print("\nCandidate sets         |  ours (combinations)              |  per label (8 yes/no questions)")
    print("  target  |  covered  set size  one answer |  covered  set size  real combinations only")
    sets_rows = np.array(sets_rows)
    for alpha in [0.01, 0.005, 0.002]:
        m = np.nanmean(sets_rows[sets_rows[:, 0] == alpha], axis=0)
        line = f"  {100 * (1 - alpha):5.1f}%  | {100 * m[1]:7.2f}%  {m[2]:8.2f}  {100 * m[3]:9.1f}% |"
        if sigmoid:
            line += f" {100 * m[4]:7.2f}%  {m[5]:8.2f}  {m[6]:10.2f}"
        print(line)

    print("\nAccept or refer (95% confidence)")
    print("  error at most |  accepted  error among accepted")
    accept_rows = np.array(accept_rows)
    for r in [0.002, 0.005, 0.01]:
        m = accept_rows[accept_rows[:, 0] == r]
        error = f"{100 * np.nanmean(m[:, 2]):9.2f}%" if np.isfinite(m[:, 2]).any() else "        -  (nothing accepted)"
        print(f"  {100 * r:12.1f}% | {100 * m[:, 1].mean():7.1f}%  {error}")


if __name__ == "__main__":
    main()
