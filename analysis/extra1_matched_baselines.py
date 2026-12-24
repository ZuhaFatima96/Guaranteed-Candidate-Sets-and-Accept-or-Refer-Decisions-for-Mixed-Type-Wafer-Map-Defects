"""Extra 1: matched baselines on MixedWM38 (38-class softmax, RDP-Net, RDP-Net trained with rotations) next to
the final model: accuracy, 99.5% sets, and accept at <= 1% from step 7 (run it first). Writes
out/matched_baselines*.csv, out/table1_new_rows.csv and out/mcnemar_softmax.csv, and prints the Welch tests of
Table I against the final model."""
import os

import numpy as np
import pandas as pd
from scipy.stats import ttest_ind

from common import MATCHED, OUT, rdpnet_runs, which
from extra_common import accuracy_scores, combination_probs, halves, mean_sd, table3
from step5_sets import model_probs


def runs():
    """(model, seed, P, name in step 7) for every run; P = probabilities of the 38 combinations."""
    out = []
    for model, seed, probs, labels in model_probs():
        if model == "Final, 8 turned":
            out.append(("Ours: final, 8 views", seed, combination_probs(probs, V), "Final, 8 turned"))
    for seed in [3529, 1, 2]:
        out.append(("38-class softmax, 8 views", seed, combination_probs(
            os.path.join(MATCHED, "runs", f"softmax_s{seed}", "probs_tta.npz"), V), "38-class softmax, 8 views"))
    for seed, turns, _ in rdpnet_runs():
        out.append(("RDP-Net, 1 view", seed, combination_probs(turns[0], V), "RDP-Net, one view"))
    for seed in [3, 4, 5]:
        turns = np.load(os.path.join(MATCHED, "turned", f"rdpnet_d4_s{seed}.npy"))
        out.append(("RDP-Net + rotation training, 1 view", seed, combination_probs(turns[0], V), "RDP-Net + rotations, 1 view"))
        out.append(("RDP-Net + rotation training, 8 views", seed, combination_probs(turns.mean(0), V), "RDP-Net + rotations, 8 views"))
    return out


labels = model_probs()[0][3]
V = np.unique(labels, axis=0).astype(np.float32)
true = which(labels, V)

def table1_rows():
    """The new models in the layout of Table I (0.5 threshold, decoding, 8 views + decoding), mean ± sd over seeds."""
    from common import predict_sets, scores
    rows = {"38-class softmax": {"0.5 threshold": [], "+ decoding": [], "8 views + decoding": []},
            "RDP-Net + rotation training": {"0.5 threshold": [], "+ decoding": [], "8 views + decoding": []}}
    for seed in [3529, 1, 2]:
        for rule, file in [("+ decoding", "probs.npz"), ("8 views + decoding", "probs_tta.npz")]:
            P = combination_probs(os.path.join(MATCHED, "runs", f"softmax_s{seed}", file), V)
            rows["38-class softmax"][rule].append(scores(V[P.argmax(1)], labels, V)["acc"])
    by_turn = []  # RDP-Net + rotations, one view, on each turn
    for seed in [3, 4, 5]:
        turns = np.load(os.path.join(MATCHED, "turned", f"rdpnet_d4_s{seed}.npy"))
        for rule, probs, decode in [("0.5 threshold", turns[0], False), ("+ decoding", turns[0], True),
                                    ("8 views + decoding", turns.mean(0), True)]:
            rows["RDP-Net + rotation training"][rule].append(scores(predict_sets(probs, V, decode), labels, V)["acc"])
        by_turn.append([scores(predict_sets(view, V, True), labels, V)["acc"] for view in turns])
    table = pd.DataFrame([{"Model": m, **{rule: mean_sd(v) if v else "n/a" for rule, v in r.items()}} for m, r in rows.items()])
    # worst turn as in step 3: mean over seeds per turn, then the lowest
    table["Worst turn"] = ["n/a", f"{np.mean(by_turn, axis=0).min():.2f}"]
    return table



def mcnemar_softmax(all_runs):
    """McNemar's exact test, map by map: final model against the softmax with the same seed."""
    from scipy.stats import binomtest
    P = {(model, seed): p for model, seed, p, _ in all_runs}
    rows = []
    for seed in [3529, 1, 2]:
        ours = P[("Ours: final, 8 views", seed)].argmax(1) == true
        other = P[("38-class softmax, 8 views", seed)].argmax(1) == true
        b, c = int((ours & ~other).sum()), int((~ours & other).sum())
        rows.append(dict(seed=seed, only_ours_right=b, only_softmax_right=c, p_value=binomtest(b, b + c).pvalue))
    return pd.DataFrame(rows)


if __name__ == "__main__":
    rng = np.random.default_rng(101)
    rows = []
    all_runs = runs()
    for model, seed, P, name in all_runs:
        row = dict(model=model, seed=seed, **accuracy_scores(P, true, len(V)))
        h = halves(P, true, rng, alpha=0.005, r=0.01)  # sets at 99.5%
        accepted, error = table3(name, seed)  # accept at <= 1%, from step 7 (Table III)
        row.update({"covered_99.5": h["covered"], "size_99.5": h["size"], "one_answer_99.5": h["one_answer"],
                    "accepted_1pct": accepted, "error_1pct": error})
        rows.append(row)
        print(f"{model:40s} seed {seed:4d}: acc {row['acc']:.2f}, accepted at 1% {row['accepted_1pct']:.1f}")
    d = pd.DataFrame(rows)
    d.to_csv(os.path.join(OUT, "matched_baselines_runs.csv"), index=False)
    ours = d[d.model == "Ours: final, 8 views"].acc
    for other in ["RDP-Net + rotation training, 8 views", "38-class softmax, 8 views"]:
        p = ttest_ind(ours, d[d.model == other].acc, equal_var=False).pvalue
        print(f"Welch p, final model against {other}: {p:.2f}")
    table = []
    for model, g in d.groupby("model", sort=False):
        table.append({"Model": model, "Seeds": len(g), "Accuracy (%)": mean_sd(g.acc), "Plain accuracy (%)": mean_sd(g.plain),
                      "Macro F1 (%)": mean_sd(g.macro_f1), "Covered at 99.5% (%)": f"{g['covered_99.5'].mean():.2f}",
                      "Set size at 99.5%": f"{g['size_99.5'].mean():.2f}",
                      "One answer at 99.5% (%)": f"{g['one_answer_99.5'].mean():.1f}",
                      "Accepted at <= 1% (%)": mean_sd(g.accepted_1pct), "Error among accepted (%)": f"{g.error_1pct.mean():.2f}"})
    table = pd.DataFrame(table)
    table.to_csv(os.path.join(OUT, "matched_baselines.csv"), index=False)
    pd.set_option("display.width", 250)
    print(table.to_string(index=False))

    extra = table1_rows()
    extra.to_csv(os.path.join(OUT, "table1_new_rows.csv"), index=False)
    print("\nRows for Table I (accuracy over the 38 combinations, %):")
    print(extra.to_string(index=False))
    pairs = mcnemar_softmax(all_runs)
    pairs.to_csv(os.path.join(OUT, "mcnemar_softmax.csv"), index=False)
    print("\nOur final model against the 38-class softmax, map by map (McNemar):")
    print(pairs.to_string(index=False))
