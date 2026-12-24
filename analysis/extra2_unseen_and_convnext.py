"""Extra 2 on MixedWM38: combinations never seen in training, and ConvNeXt-Tiny as a second network.

The final model trained without 4 combinations (their maps stay in the test set) is calibrated on a random half
of the seen test maps and checked on the other half and on every unseen map, 200 times, accepting on kappa or
on u (the unnormalized top probability). The softmax trained without the same combinations gets the same test.
ConvNeXt-Tiny is trained and read like the final model. Writes out/unseen_*.csv and out/convnext.csv.
"""
import os

import numpy as np
import pandas as pd
from scipy.special import softmax

from common import OUT, SOFTMAX_UNSEEN, UNSEEN, comb_scores, cutoff, which
from extra_common import accuracy_scores, combination_probs, halves, mean_sd, table3
from step5_sets import model_probs
from step6_accept import choose_threshold

DEFECTS = ["Center", "Donut", "Edge-Loc", "Edge-Ring", "Loc", "Near-full", "Scratch", "Random"]
SEEDS = [3529, 1, 2]
REPEATS = 200


def name_of(v):
    return "+".join(d for d, on in zip(DEFECTS, v) if on) or "Normal"


def unseen(rng):
    rows, by_combo = [], []
    for seed in SEEDS:
        z = np.load(os.path.join(UNSEEN, "runs", f"heldout_s{seed}", "probs_tta.npz"))
        probs, labels, V = z["probs"], z["labels"].astype(np.float32), z["valid_sets"].astype(np.float32)
        true = which(labels, V)  # -1 for the unseen combinations
        seen, new = np.flatnonzero(true >= 0), np.flatnonzero(true < 0)
        scores = comb_scores(probs, V, dtype=np.float64)
        P = softmax(scores, axis=1)
        top, kappa, u = P.argmax(1), P.max(1), np.exp(scores.max(1))
        wrong = top != true  # always True for unseen maps
        answer = V[top]
        threshold_exact = ((probs >= 0.5) == (labels == 1)).all(1)
        row = dict(seed=seed, unseen_maps=len(new), **{f"seen_{k}": v for k, v in accuracy_scores(P[seen], true[seen], len(V)).items()},
                   unseen_answer_subset=100 * ((answer[new] <= labels[new]).all(1)).mean(),  # misses defects, adds none
                   threshold_exact_seen=100 * threshold_exact[seen].mean(), threshold_exact_unseen=100 * threshold_exact[new].mean())
        out = {k: [] for k in ["seen_accepted", "seen_error", "unseen_accepted", "seen_accepted_u", "seen_error_u",
                               "unseen_accepted_u", "seen_covered", "unseen_one_answer", "unseen_size"]}
        accepted_new = np.zeros(len(new))
        accepted_new_u = np.zeros(len(new))
        for _ in range(REPEATS):
            order = rng.permutation(seen)
            cal, test = order[: len(order) // 2], order[len(order) // 2:]
            for conf, tag in [(kappa, ""), (u, "_u")]:
                t = choose_threshold(conf[cal], wrong[cal], 0.01)
                a = conf[test] >= t
                out["seen_accepted" + tag].append(100 * a.mean())
                out["seen_error" + tag].append(100 * wrong[test][a].mean() if a.any() else np.nan)
                out["unseen_accepted" + tag].append(100 * (conf[new] >= t).mean())
                if tag == "":
                    accepted_new += conf[new] >= t
                else:
                    accepted_new_u += conf[new] >= t
            q = cutoff(1 - P[cal, true[cal]], 0.005)
            sets = P >= 1 - q
            sets[np.arange(len(P)), top] = True
            out["seen_covered"].append(100 * sets[test, true[test]].mean())
            out["unseen_one_answer"].append(100 * (sets[new].sum(1) == 1).mean())
            out["unseen_size"].append(sets[new].sum(1).mean())
        row.update({k: np.nanmean(v) for k, v in out.items()})
        rows.append(row)
        for combo in np.unique(labels[new], axis=0):
            m = (labels[new] == combo).all(1)
            by_combo.append(dict(seed=seed, combination=name_of(combo), maps=int(m.sum()),
                                 accepted_kappa=100 * (accepted_new[m] / REPEATS).mean(),
                                 accepted_u=100 * (accepted_new_u[m] / REPEATS).mean(),
                                 answer_subset=100 * (answer[new][m] <= combo).all(1).mean(),
                                 threshold_exact=100 * threshold_exact[new][m].mean()))
    return pd.DataFrame(rows), pd.DataFrame(by_combo)


def unseen_softmax(rng):
    """The softmax trained without the same four combinations: only its top probability can decide (no u)."""
    rows, by_combo = [], []
    for seed in SEEDS:
        z = np.load(os.path.join(SOFTMAX_UNSEEN, "runs", f"softmax_heldout_s{seed}", "probs_tta.npz"))
        P, labels, V = z["probs"], z["labels"].astype(np.float32), z["valid_sets"].astype(np.float32)
        true = which(labels, V)
        seen, new = np.flatnonzero(true >= 0), np.flatnonzero(true < 0)
        top, conf = P.argmax(1), P.max(1)
        wrong = top != true
        row = dict(seed=seed, **{f"seen_{k}": v for k, v in accuracy_scores(P[seen], true[seen], len(V)).items()},
                   unseen_answer_subset=100 * ((V[top[new]] <= labels[new]).all(1)).mean())
        out = {k: [] for k in ["seen_accepted", "seen_error", "unseen_accepted", "seen_covered", "unseen_one_answer", "unseen_size"]}
        accepted_new = np.zeros(len(new))
        for _ in range(REPEATS):
            order = rng.permutation(seen)
            cal, test = order[: len(order) // 2], order[len(order) // 2:]
            t = choose_threshold(conf[cal], wrong[cal], 0.01)
            a = conf[test] >= t
            out["seen_accepted"].append(100 * a.mean())
            out["seen_error"].append(100 * wrong[test][a].mean() if a.any() else np.nan)
            out["unseen_accepted"].append(100 * (conf[new] >= t).mean())
            accepted_new += conf[new] >= t
            sets = P >= 1 - cutoff(1 - P[cal, true[cal]], 0.005)
            sets[np.arange(len(P)), top] = True
            out["seen_covered"].append(100 * sets[test, true[test]].mean())
            out["unseen_one_answer"].append(100 * (sets[new].sum(1) == 1).mean())
            out["unseen_size"].append(sets[new].sum(1).mean())
        row.update({k: np.nanmean(v) for k, v in out.items()})
        rows.append(row)
        for combo in np.unique(labels[new], axis=0):
            m = (labels[new] == combo).all(1)
            by_combo.append(dict(seed=seed, combination=name_of(combo), accepted_softmax=100 * (accepted_new[m] / REPEATS).mean()))
    return pd.DataFrame(rows), pd.DataFrame(by_combo)


def convnext(rng):
    labels = model_probs()[0][3]
    V = np.unique(labels, axis=0).astype(np.float32)
    true = which(labels, V)
    final = {seed: probs for model, seed, probs, _ in model_probs() if model == "Final, 8 turned"}
    rows = []
    folder = os.path.join(UNSEEN, "runs")
    for model, seed, P, key in [("Ours: final (ResNet-18), 8 views", s, combination_probs(final[s], V), "Final, 8 turned") for s in SEEDS] + \
                               [("ConvNeXt-Tiny, 8 views", s, combination_probs(os.path.join(folder, f"convnext_s{s}", "probs_tta.npz"), V), "ConvNeXt-Tiny, 8 views") for s in SEEDS] + \
                               [("ConvNeXt-Tiny, 1 view", s, combination_probs(os.path.join(folder, f"convnext_s{s}", "probs.npz"), V), None) for s in SEEDS]:
        row = dict(model=model, seed=seed, **accuracy_scores(P, true, len(V)), **halves(P, true, rng, 0.005, 0.01))
        if key:  # accept at <= 1%, from step 7 (Table III)
            row["accepted"], row["error"] = table3(key, seed)
        rows.append(row)
    d = pd.DataFrame(rows)
    return pd.DataFrame([{"Model": m, "Accuracy (%)": mean_sd(g.acc), "Plain accuracy (%)": mean_sd(g.plain),
                          "Macro F1 (%)": mean_sd(g.macro_f1), "Covered at 99.5% (%)": f"{g.covered.mean():.2f}",
                          "Set size at 99.5%": f"{g['size'].mean():.2f}", "One answer (%)": f"{g.one_answer.mean():.1f}",
                          "Accepted at <= 1% (%)": mean_sd(g.accepted), "Error among accepted (%)": f"{g.error.mean():.2f}"}
                         for m, g in d.groupby("model", sort=False)])


if __name__ == "__main__":
    pd.set_option("display.width", 250)
    rng = np.random.default_rng(102)
    runs, by_combo = unseen(rng)
    summary = runs.drop(columns="seed").agg(["mean", "std"]).T.round(2)
    summary.to_csv(os.path.join(OUT, "unseen_combinations.csv"))
    print("Final model trained without 4 combinations (mean and sd over seeds):")
    print(summary.to_string())
    if os.path.exists(SOFTMAX_UNSEEN):  # softmax without the same combinations
        soft, soft_combo = unseen_softmax(rng)
        soft_summary = soft.drop(columns="seed").agg(["mean", "std"]).T.round(2)
        soft_summary.to_csv(os.path.join(OUT, "unseen_softmax.csv"))
        print("38-class softmax trained without the same 4 combinations:")
        print(soft_summary.to_string())
        by_combo = by_combo.merge(soft_combo, on=["seed", "combination"])
    combos = by_combo.groupby("combination").mean(numeric_only=True).drop(columns="seed").round(1)
    combos.to_csv(os.path.join(OUT, "unseen_by_combination.csv"))
    print("\nBy unseen combination (accepted = silently wrong, %):")
    print(combos.to_string())
    table = convnext(rng)
    table.to_csv(os.path.join(OUT, "convnext.csv"), index=False)
    print("\nSecond network:")
    print(table.to_string(index=False))
