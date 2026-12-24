"""Step 14: other set rules (APS, RAPS, filtered per-label sets) and other ways to choose the accept threshold (one
start per decade, every threshold a start, SGR, other confidence scores, temperature-scaled RDP-Net), on the
same random halves as steps 5 and 6; the threshold searches also on the extra models. Writes
out/set_variants.csv and out/rule_variants.csv."""
import os

import numpy as np
import pandas as pd
from scipy.special import expit, logit, softmax

from common import OUT, comb_scores, cutoff, halves_rng, which
from extra_common import extra_models
from step5_sets import model_probs, per_label_sets
from step6_accept import choose_threshold, choose_threshold_sgr

REPEATS = 200
ALPHA = 0.005  # sets: 99.5% target
R = 0.01  # accept: error at most 1%
MODELS = ["Final, 8 turned", "Plain ResNet-18, one view", "RDP-Net, one view"]


def one_start_per_decade(conf, wrong, r):
    return choose_threshold(conf, wrong, r, starts=list(range(600, -1, -100)))


def every_threshold_a_start(conf, wrong, r):  # = Bonferroni over the whole grid
    return choose_threshold(conf, wrong, r, starts=list(range(600, -1, -1)))


SEARCHES = {"Ours on kappa": choose_threshold, "One start per decade, on kappa": one_start_per_decade,
            "Every threshold a start (Bonferroni), on kappa": every_threshold_a_start,
            "SGR bisection on kappa": choose_threshold_sgr}


def mass_scores(P, penalty=0.0):
    """APS score of each combination: the probability mass ranked at or above it (+ penalty per rank for RAPS)."""
    order = np.argsort(-P, axis=1)
    ranked = np.take_along_axis(P, order, axis=1)
    mass = np.cumsum(ranked, axis=1) + penalty * np.arange(P.shape[1])[None]
    scores = np.empty_like(P)
    np.put_along_axis(scores, order, mass, axis=1)
    return scores


def main():
    models = model_probs()
    labels0 = models[0][3]
    V = np.unique(labels0, axis=0).astype(np.float32)
    true = which(labels0, V)
    # same halves as steps 5 and 6, so the main rule matches the paper's tables
    rng_sets, rng_rules = np.random.default_rng(2026), np.random.default_rng(7)
    set_rows, rule_rows = [], []
    for model, seed, probs, labels in models:
        keep = model in MODELS  # other models still draw halves, to keep the random sequence
        P = softmax(comb_scores(probs, V, dtype=np.float64), axis=1)
        top, wrong = P.argmax(1), P.argmax(1) != true
        sorted_P = np.sort(P, axis=1)
        confidences = {"Ours on kappa": P.max(1),
                       "Ours on u": np.exp(comb_scores(probs, V, dtype=np.float64).max(1)),
                       "Ours on margin": sorted_P[:, -1] - sorted_P[:, -2],
                       "Ours on exp(-entropy)": np.exp((P * np.log(np.clip(P, 1e-12, None))).sum(1))}
        aps, raps = mass_scores(P), mass_scores(P, penalty=0.01)
        tempered = {}
        if model.startswith("RDP-Net"):
            for T in [0.5, 2.0, 4.0]:
                Pt = softmax(comb_scores(expit(logit(np.clip(probs.astype(np.float64), 1e-6, 1 - 1e-6)) / T), V,
                                         dtype=np.float64), axis=1)
                tempered[f"Ours on kappa, T = {T:g}"] = (Pt.max(1), Pt.argmax(1) != true)
        for r in range(REPEATS):  # sets
            order = rng_sets.permutation(len(P))
            if not keep:
                continue
            cal, test = order[: len(P) // 2], order[len(P) // 2:]
            rows = np.arange(len(test))
            sets = {"Ours (probability >= 1 - q)": P[test] >= 1 - cutoff(1 - P[cal, true[cal]], ALPHA)}
            for name, s in [("APS", aps), ("RAPS (penalty 0.01)", raps)]:
                sets[name] = s[test] <= cutoff(s[cal, true[cal]], ALPHA)
            for name, s in sets.items():
                s[rows, top[test]] = True  # the top answer is always kept
                set_rows.append(dict(model=model, seed=seed, rule=name, covered=100 * s[rows, true[test]].mean(),
                                     size=s.sum(1).mean(), one_answer=100 * (s.sum(1) == 1).mean()))
            yes, no = per_label_sets(probs[cal], labels[cal], probs[test], ALPHA)
            inside = np.where(V[None] == 1, yes[:, None], no[:, None]).all(-1)  # real combinations the set allows
            set_rows.append(dict(model=model, seed=seed, rule="Per label, impossible ones removed",
                                 covered=100 * inside[rows, true[test]].mean(), size=inside.sum(1).mean(),
                                 one_answer=100 * (inside.sum(1) == 1).mean()))
        rules = {name: (conf, wrong, choose_threshold) for name, conf in confidences.items()}
        rules.update({name: (P.max(1), wrong, search) for name, search in SEARCHES.items() if name != "Ours on kappa"})
        rules.update({name: (conf, w, choose_threshold) for name, (conf, w) in tempered.items()})
        for r in range(REPEATS):  # accept or refer
            order = rng_rules.permutation(len(P))
            if not keep:
                continue
            cal, test = order[: len(P) // 2], order[len(P) // 2:]
            for name, (conf, w, choose) in rules.items():
                accepted = conf[test] >= choose(conf[cal], w[cal], R)
                rule_rows.append(dict(model=model, seed=seed, rule=name, accepted=100 * accepted.mean(),
                                      error=100 * w[test][accepted].mean() if accepted.any() else np.nan))

    for model, runs in extra_models(V).items():  # the four searches on the extra models
        for seed, P, key in runs:
            conf, wrong, rng = P.max(1), P.argmax(1) != true, halves_rng(key, seed)
            for r in range(REPEATS):
                order = rng.permutation(len(P))
                cal, test = order[: len(P) // 2], order[len(P) // 2:]
                for name, search in SEARCHES.items():
                    accepted = conf[test] >= search(conf[cal], wrong[cal], R)
                    rule_rows.append(dict(model=model, seed=seed, rule=name, accepted=100 * accepted.mean(),
                                          error=100 * wrong[test][accepted].mean() if accepted.any() else np.nan))

    for rows, name, cols in [(set_rows, "set_variants", ["covered", "size", "one_answer"]),
                             (rule_rows, "rule_variants", ["accepted", "error"])]:
        d = pd.DataFrame(rows)
        per_seed = d.groupby(["model", "rule", "seed"])[cols].mean()
        table = per_seed.groupby(["model", "rule"]).mean().round(2).reset_index()
        table.to_csv(os.path.join(OUT, f"{name}.csv"), index=False)
        print(table.to_string(index=False), "\n")


if __name__ == "__main__":
    main()
