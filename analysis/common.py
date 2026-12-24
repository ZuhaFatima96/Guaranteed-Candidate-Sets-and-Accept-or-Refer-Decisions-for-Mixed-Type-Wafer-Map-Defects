"""Shared helpers for the analysis: the rules of evaluate.py and conformal.py in numpy, and where each run's files are."""
import glob
import math
import os

import numpy as np
import pandas as pd
from scipy.special import softmax

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(HERE, "..", "results")  # the results zip from the GitHub release, unzipped here
OLD = [os.path.join(RESULTS, "mixedwm38", "part1"),  # seeds 3529, 1, 2: plain, final, radius, set-loss runs
       os.path.join(RESULTS, "mixedwm38", "part2")]  # seeds 3529, 1, 2: count head, queries, stride 1
NEW = os.path.join(RESULTS, "mixedwm38", "part3")  # seeds 3 and 4, RDP-Net, turned wafers, copied maps
WM = os.path.join(RESULTS, "wm811k")  # WM-811K runs and MixedWM38 models on WM-811K
OUT = os.path.join(HERE, "out")  # tables go here; compare with results/tables
os.makedirs(OUT, exist_ok=True)
MATCHED = os.path.join(RESULTS, "matched_baselines")  # softmax, RDP-Net with rotations, RDP-Net seed 5
UNSEEN = os.path.join(RESULTS, "unseen_combinations_convnext")  # final model without 4 combinations, ConvNeXt-Tiny
WM_EXTRA = os.path.join(RESULTS, "wm811k_extra_checks")  # WM-811K lots, 9-class softmax, resizing, fine-tuning
SOFTMAX_UNSEEN = os.path.join(RESULTS, "softmax_unseen_combinations")  # softmax without the same 4 combinations
# each folder holds what the notebook of the same name saved
GROUPS = ["normal", "single", "mix2", "mix3", "mix4"]


def which(y, V):
    """Index of each map's combination in V, or -1 if it is not a real one."""
    m = (y[:, None, :] == V[None]).all(-1)
    return np.where(m.any(1), m.argmax(1), -1)


def comb_scores(probs, V, counts=None, dtype=np.float32):
    p = np.clip(probs.astype(dtype), 1e-6, 1 - 1e-6)
    s = np.log(p) @ V.T.astype(dtype) + np.log(1 - p) @ (1 - V).T.astype(dtype)
    if counts is not None and counts.shape[1] > 0:
        s = s + np.log(np.clip(counts.astype(dtype), 1e-6, None))[:, V.sum(1).astype(int)]
    return s


def predict_sets(probs, V, decode, counts=None):
    if decode:
        return V[comb_scores(probs, V, counts).argmax(1)]
    return (probs >= 0.5).astype(np.float32)


def scores(pred, labels, V):
    """Accuracy over the combinations, plain accuracy, impossible outputs and accuracy by number of defects."""
    true, guess = which(labels, V), which(pred, V)
    per = np.array([np.mean(guess[true == c] == c) for c in range(len(V))])
    out = dict(acc=100 * per.mean(), plain=100 * np.mean(guess == true), impossible=int((guess == -1).sum()))
    for k, g in enumerate(GROUPS):
        out[g] = 100 * per[V.sum(1) == k].mean()
    return out


def cutoff(s, a):
    k = int(math.ceil((len(s) + 1) * (1 - a)))
    return np.sort(s)[k - 1] if k <= len(s) else np.inf


def run_folders():
    """(config, seed, folder) for every run, old and new."""
    out = []
    for root in OLD + [NEW]:
        for d in sorted(glob.glob(os.path.join(root, "runs", "*_s*"))):
            name, seed = os.path.basename(d).rsplit("_s", 1)
            out.append((name, int(seed), d))
    return out


def rdpnet_runs():
    """(seed, turned-wafer probabilities, log path) for the RDP-Net runs with saved probabilities (seeds 3, 4, 5).
    Turn 0 = the maps as they are."""
    out = []
    for seed, folder in [(3, NEW), (4, NEW), (5, MATCHED)]:
        path = os.path.join(folder, "turned", f"rdpnet_s{seed}.npy")
        if os.path.exists(path):
            out.append((seed, np.load(path), os.path.join(folder, "runs", f"rdpnet_s{seed}", "log.csv")))
    return out


def halves_rng(key, seed):
    """Random halves for runs added later, the same in every script, so Table III and the supplement agree."""
    return np.random.default_rng([2031, sum(map(ord, key)), seed])
