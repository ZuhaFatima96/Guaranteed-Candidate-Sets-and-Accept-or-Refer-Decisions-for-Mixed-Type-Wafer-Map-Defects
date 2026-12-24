"""Step 5: candidate sets, calibrated on one random half of the test maps and checked on the other, 200 times per
seed. Writes out/sets_table.csv, out/sets_by_group.csv and out/sets_per_combination.csv."""
import os

import numpy as np
import pandas as pd
from scipy.special import softmax

from common import NEW, OUT, comb_scores, cutoff, rdpnet_runs, run_folders, which

DEFECTS = ["Center", "Donut", "Edge-Loc", "Edge-Ring", "Loc", "Near-full", "Scratch", "Random"]
ALPHAS = [0.01, 0.005, 0.002]  # lower targets give single answers only
REPEATS = 200


def model_probs():
    """(model, seed, defect probabilities, labels) for the compared models."""
    out = []
    for name, seed, d in run_folders():
        if name == "aug":
            z = np.load(os.path.join(d, "probs_tta.npz"))
            out.append(("Final, 8 turned", seed, z["probs"], z["labels"]))
        elif name == "radius":
            z = np.load(os.path.join(d, "probs.npz"))
            out.append(("Radius channel, one view", seed, z["probs"], z["labels"]))
        elif name == "base":
            z = np.load(os.path.join(d, "probs.npz"))
            out.append(("Plain ResNet-18, one view", seed, z["probs"], z["labels"]))
    labels = out[0][3]
    for seed, turned, _ in rdpnet_runs():
        out.append(("RDP-Net, one view", seed, turned[0], labels))
    return out


def per_label_sets(cal_p, cal_y, test_p, alpha):
    """Per-label sets: 8 yes/no questions with one shared cut-off, as in conformal.py."""
    p_true = np.where(cal_y == 1, cal_p, 1 - cal_p)
    q8 = cutoff((1 - p_true).max(1), alpha)
    yes = (1 - test_p <= q8) | (test_p >= 0.5)
    no = (test_p <= q8) | (test_p < 0.5)
    return yes, no


def main():
    labels0 = model_probs()[0][3]
    V = np.unique(labels0, axis=0).astype(np.float32)
    true = which(labels0, V)
    n_defects = V.sum(1).astype(int)
    # set members one defect away from the top answer
    one_apart = (np.abs(V[:, None, :] - V[None, :, :]).sum(-1) == 1)

    rows, group_rows = [], []
    per_combo = {}  # (model, alpha) -> per-combination counts
    rng = np.random.default_rng(2026)
    for model, seed, probs, labels in model_probs():
        assert (labels == labels0).all()
        P = softmax(comb_scores(probs, V, dtype=np.float64), axis=1)  # probabilities of the 38 combinations
        top = P.argmax(1)
        for r in range(REPEATS):
            order = rng.permutation(len(P))
            cal, test = order[: len(P) // 2], order[len(P) // 2:]
            rows_t = np.arange(len(test))
            for alpha in ALPHAS:
                q = cutoff(1 - P[cal, true[cal]], alpha)
                sets = P[test] >= 1 - q
                sets[rows_t, top[test]] = True  # the top answer is always kept, so no set is empty
                covered = sets[rows_t, true[test]]
                size = sets.sum(1)
                single = size == 1
                many = ~single
                # multi-answer sets: are all others one defect away from the top?
                near = (~sets | one_apart[top[test]] | (np.arange(38)[None] == top[test][:, None])).all(1)
                yes, no = per_label_sets(probs[cal], labels[cal], probs[test], alpha)
                size8 = (yes.astype(int) + no).prod(1)
                real8 = np.where(V[None] == 1, yes[:, None], no[:, None]).all(-1).sum(1)
                rows.append(dict(model=model, seed=seed, repeat=r, alpha=alpha,
                                 covered=100 * covered.mean(), size=size.mean(), one_answer=100 * single.mean(),
                                 error_one_answer=100 * (top[test][single] != true[test][single]).mean() if single.any() else np.nan,
                                 one_defect_apart=100 * near[many].mean() if many.any() else np.nan,
                                 label_covered=100 * np.where(labels[test] == 1, yes, no).all(1).mean(),
                                 label_size=size8.mean(), label_impossible=100 * (size8 > real8).mean(),
                                 label_real_size=real8.mean(), label_real_one_answer=100 * (real8 == 1).mean()))
                for k in range(5):
                    m = n_defects[true[test]] == k
                    group_rows.append(dict(model=model, alpha=alpha, defects=k, covered=100 * covered[m].mean(),
                                           size=size[m].mean(), one_answer=100 * single[m].mean()))
                c = per_combo.setdefault((model, alpha), [np.zeros(38), np.zeros(38)])
                np.add.at(c[0], true[test], covered)
                np.add.at(c[1], true[test], 1)

    all_rows = pd.DataFrame(rows)
    all_rows.to_csv(os.path.join(OUT, "sets_all_repeats.csv"), index=False)
    # mean over halves per seed, then mean and sd over seeds
    per_seed = all_rows.groupby(["model", "alpha", "seed"]).mean(numeric_only=True).drop(columns="repeat")
    summary = per_seed.groupby(["model", "alpha"]).agg(["mean", "std"])
    order = ["Final, 8 turned", "Radius channel, one view", "Plain ResNet-18, one view", "RDP-Net, one view"]
    table = []
    for alpha in ALPHAS:
        for model in order:
            s = summary.loc[(model, alpha)]
            table.append({"Target": f"{100 * (1 - alpha):.1f}%", "Model": model,
                          "Covered (%)": f"{s[('covered', 'mean')]:.2f}",
                          "Mean set size": f"{s[('size', 'mean')]:.2f}",
                          "One answer (%)": f"{s[('one_answer', 'mean')]:.1f}",
                          "Error when one answer (%)": f"{s[('error_one_answer', 'mean')]:.2f}",
                          "Others one defect apart (%)": f"{s[('one_defect_apart', 'mean')]:.1f}",
                          "Per-label: covered (%)": f"{s[('label_covered', 'mean')]:.2f}",
                          "Per-label: set size": f"{s[('label_size', 'mean')]:.2f}",
                          "Per-label: impossible inside (%)": f"{s[('label_impossible', 'mean')]:.1f}",
                          "Per-label, impossible removed: set size": f"{s[('label_real_size', 'mean')]:.2f}",
                          "Per-label, impossible removed: one answer (%)": f"{s[('label_real_one_answer', 'mean')]:.1f}"})
    table = pd.DataFrame(table)
    table.to_csv(os.path.join(OUT, "sets_table.csv"), index=False)
    pd.set_option("display.width", 250)
    print(table.to_string(index=False))

    groups = pd.DataFrame(group_rows).groupby(["model", "alpha", "defects"]).mean().round(2)
    groups.to_csv(os.path.join(OUT, "sets_by_group.csv"))
    print("\nfinal model, by number of defects (target 99.5%):")
    print(groups.loc[("Final, 8 turned", 0.005)].to_string())

    combo_rows = []
    for (model, alpha), (cov, tot) in per_combo.items():
        for c in range(38):
            name = "+".join(d for d, on in zip(DEFECTS, V[c]) if on) or "Normal"
            combo_rows.append(dict(model=model, alpha=alpha, combination=name, covered=100 * cov[c] / tot[c]))
    combos = pd.DataFrame(combo_rows)
    combos.to_csv(os.path.join(OUT, "sets_per_combination.csv"), index=False)
    for alpha in [0.01, 0.005]:
        c = combos[(combos.model == "Final, 8 turned") & (combos.alpha == alpha)].sort_values("covered")
        print(f"\nfinal model, target {100 * (1 - alpha):.1f}%: combinations below target: "
              f"{(c.covered < 100 * (1 - alpha)).sum()} of 38; lowest three:")
        print(c.head(3)[["combination", "covered"]].round(2).to_string(index=False))


if __name__ == "__main__":
    main()
