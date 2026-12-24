"""Step 15: McNemar's exact tests against the final model, escapes by defect type, and WM-811K at its natural
share of normal maps (none maps counted 10 times). Writes out/mcnemar.csv, out/escapes_*.csv and
out/natural_prevalence.csv."""
import os

import numpy as np
import pandas as pd
from scipy.special import softmax
from scipy.stats import binomtest

from common import OUT, WM, comb_scores, which
from step5_sets import model_probs
from step6_accept import choose_threshold

DEFECTS = ["Center", "Donut", "Edge-Loc", "Edge-Ring", "Loc", "Near-full", "Scratch", "Random"]
REPEATS = 200
R = 0.01


def mcnemar(models, true, V):
    final = {seed: probs for model, seed, probs, _ in models if model == "Final, 8 turned"}
    rows = []
    for model, seed, probs, _ in models:
        if model == "Final, 8 turned" or seed not in final:
            continue
        ours = comb_scores(final[seed], V).argmax(1) == true
        other = comb_scores(probs, V).argmax(1) == true
        b, c = int((ours & ~other).sum()), int((~ours & other).sum())
        rows.append(dict(other_model=model, seed=seed, final_right_only=b, other_right_only=c,
                         p_value=binomtest(b, b + c, 0.5).pvalue if b + c else 1.0))
    return pd.DataFrame(rows)


def accepted_halves(P, true, rng):
    """For each random half: the test maps and which of them the accept rule (calibrated on the other half) accepts."""
    conf, wrong = P.max(1), P.argmax(1) != true
    for _ in range(REPEATS):
        order = rng.permutation(len(P))
        cal, test = order[: len(P) // 2], order[len(P) // 2:]
        yield test, conf[test] >= choose_threshold(conf[cal], wrong[cal], R)


def main():
    models = model_probs()
    labels = models[0][3]
    V = np.unique(labels, axis=0).astype(np.float32)
    true = which(labels, V)

    table = mcnemar(models, true, V)
    table.to_csv(os.path.join(OUT, "mcnemar.csv"), index=False)
    print("1. McNemar, final model against the others (same seed):")
    print(table.to_string(index=False))

    rng = np.random.default_rng(15)
    rows = []
    for model, seed, probs, _ in models:
        if model != "Final, 8 turned":
            continue
        P = softmax(comb_scores(probs, V, dtype=np.float64), axis=1)
        answer = V[P.argmax(1)]
        for test, accepted in accepted_halves(P, true, rng):
            for k, defect in enumerate(DEFECTS):
                has = labels[test, k] == 1
                missed = accepted & has & (answer[test, k] == 0)
                rows.append(dict(seed=seed, defect=defect, missed_of_accepted=100 * missed.sum() / max(1, (accepted & has).sum()),
                                 missed_of_all=100 * missed.sum() / has.sum()))
    esc = pd.DataFrame(rows).groupby("defect")[["missed_of_accepted", "missed_of_all"]].mean().round(3)
    esc.to_csv(os.path.join(OUT, "escapes_mixedwm38.csv"))
    print("\n2a. MixedWM38, final model: accepted wafers whose answer misses a defect they have (%)")
    print(esc.to_string())

    raw = np.load(os.path.join(WM, "labels_and_split.npz"))
    Vw = np.unique(raw["arr_1"][raw["split"] == 0], axis=0).astype(np.float32)
    names = ["+".join(d for d, on in zip(DEFECTS, v) if on) or "None" for v in Vw]
    none = names.index("None")
    esc_rows, prev_rows = [], []
    for seed in [0, 1, 2]:
        z = np.load(os.path.join(WM, "runs", f"aug_s{seed}", "probs_tta.npz"))
        truew = which(z["labels"].astype(np.float32), Vw)
        P = softmax(comb_scores(z["probs"], Vw, dtype=np.float64), axis=1)
        top = P.argmax(1)
        for test, accepted in accepted_halves(P, truew, rng):
            t, a, wrong = truew[test], accepted, top[test] != truew[test]
            for c, name in enumerate(names):
                if c != none:
                    esc_rows.append(dict(seed=seed, defect=name, accepted_as_none=100 * (a & (t == c) & (top[test] == none)).sum() / (t == c).sum()))
            weight = np.where(t == none, 10.0, 1.0)  # "none" maps 10 times as common, as in the fab
            prev_rows.append(dict(seed=seed, accepted=100 * a.mean(), error=100 * wrong[a].mean(),
                                  accepted_natural=100 * (weight * a).sum() / weight.sum(),
                                  error_natural=100 * (weight * (a & wrong)).sum() / (weight * a).sum(),
                                  none_share_natural=100 * (weight * (t == none)).sum() / weight.sum()))
    esc_w = pd.DataFrame(esc_rows).groupby("defect")["accepted_as_none"].mean().round(3)
    esc_w.to_csv(os.path.join(OUT, "escapes_wm811k.csv"))
    print("\n2b. WM-811K, final model: share of each defect type's wafers accepted as None (%)")
    print(esc_w.to_string())
    prev = pd.DataFrame(prev_rows).groupby("seed").mean().agg(["mean", "std"]).round(2)
    prev.to_csv(os.path.join(OUT, "natural_prevalence.csv"))
    print("\n3. WM-811K, final model, accept at <= 1%: as tested, and with 'none' maps counted 10 times")
    print(prev.to_string())


if __name__ == "__main__":
    main()
