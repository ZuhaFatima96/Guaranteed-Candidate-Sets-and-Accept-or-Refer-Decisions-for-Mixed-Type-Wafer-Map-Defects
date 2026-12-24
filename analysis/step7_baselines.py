"""Step 7: fixed confidence cut-offs (0.9, 0.99) against the guaranteed rule on the same random halves, with
escapes (defect wafers accepted as normal) and WM-811K at the fab's share of normal maps; and deep ensembles.
Writes out/fixed_cutoff_vs_guarantee.csv, out/accept_by_seed.csv, out/accuracy_by_run.csv and out/ensembles.csv."""
import os

import numpy as np
import pandas as pd
from scipy.special import softmax

from common import NEW, OUT, comb_scores, cutoff, halves_rng, rdpnet_runs, run_folders, which
from step6_accept import choose_threshold
from extra_common import accuracy_scores, extra_models
from wm1_tables import WM, scores

CUTOFFS = [0.9, 0.99]
REPEATS = 200
rng = np.random.default_rng(2029)


def mixed_models():
    """MixedWM38 test probabilities: {model: [(seed, probs), ...]}, and the labels."""
    out = {"Final, 8 turned": [], "Plain ResNet-18, one view": [], "RDP-Net, one view": []}
    for name, seed, d in run_folders():
        if name == "aug":
            out["Final, 8 turned"].append((seed, np.load(os.path.join(d, "probs_tta.npz"))["probs"]))
        elif name == "base":
            out["Plain ResNet-18, one view"].append((seed, np.load(os.path.join(d, "probs.npz"))["probs"]))
    for seed, turned, _ in rdpnet_runs():
        out["RDP-Net, one view"].append((seed, turned[0]))
    labels = np.load(os.path.join(NEW, "runs", "aug_s3", "probs.npz"))["labels"]
    return out, labels


def wm_models():
    out = {"Final, 8 turned": [], "Plain ResNet-18, one view": [], "Radius channel, one view": []}  # radius last: same random halves as before
    for seed in [0, 1, 2]:
        out["Final, 8 turned"].append((seed, np.load(os.path.join(WM, "runs", f"aug_s{seed}", "probs_tta.npz"))["probs"]))
        out["Plain ResNet-18, one view"].append((seed, np.load(os.path.join(WM, "runs", f"base_s{seed}", "probs.npz"))["probs"]))
        out["Radius channel, one view"].append((seed, np.load(os.path.join(WM, "runs", f"radius_s{seed}", "probs.npz"))["probs"]))
    labels = np.load(os.path.join(WM, "runs", "aug_s0", "probs.npz"))["labels"]
    return out, labels


def accept_rules(P, true, none, generator=None, natural=None):
    """Fixed cut-offs and the guaranteed rule on 200 random halves. natural: map weights at the fab's share of normal maps."""
    conf, wrong = P.max(1), P.argmax(1) != true
    escape = (P.argmax(1) == none) & (true != none)  # a defect wafer called normal
    rows = []
    for _ in range(REPEATS):
        order = (generator or rng).permutation(len(P))
        cal, test = order[: len(P) // 2], order[len(P) // 2:]
        rules = {f"confidence >= {c}": c for c in CUTOFFS}
        for r in [0.002, 0.005, 0.01, 0.02, 0.05]:  # guaranteed rule at several targets, same halves
            rules[f"guaranteed error <= {100 * r:g}%"] = choose_threshold(conf[cal], wrong[cal], r)
        for rule, t in rules.items():
            accepted = conf[test] >= t
            row = dict(rule=rule, accepted=100 * accepted.mean(),
                       error=100 * wrong[test][accepted].mean() if accepted.any() else np.nan,
                       escapes=100 * (accepted & escape[test]).sum() / (true[test] != none).sum())
            if natural is not None:
                w = natural[test]
                row["accepted_natural"] = 100 * (w * accepted).sum() / w.sum()
                row["error_natural"] = (100 * (w * (accepted & wrong[test])).sum() / (w * accepted).sum()
                                        if accepted.any() else np.nan)
            rows.append(row)
    return rows


def sets_and_accept(P, true, alpha):
    """Candidate sets at 1 - alpha and the guaranteed accept rule, on 200 random halves (for the ensembles)."""
    conf, wrong, top = P.max(1), P.argmax(1) != true, P.argmax(1)
    rows = []
    for _ in range(REPEATS):
        order = rng.permutation(len(P))
        cal, test = order[: len(P) // 2], order[len(P) // 2:]
        sets = P[test] >= 1 - cutoff(1 - P[cal, true[cal]], alpha)
        sets[np.arange(len(test)), top[test]] = True
        row = dict(covered=100 * sets[np.arange(len(test)), true[test]].mean(), size=sets.sum(1).mean(),
                   one_answer=100 * (sets.sum(1) == 1).mean())
        for r in [0.01, 0.005]:
            accepted = conf[test] >= choose_threshold(conf[cal], wrong[cal], r)
            row[f"accepted at <= {100 * r:g}%"] = 100 * accepted.mean()
        rows.append(row)
    return pd.DataFrame(rows).mean()


cut_rows, ens_rows, acc_rows = [], [], []
for dataset, (models, labels), alpha in [("MixedWM38", mixed_models(), 0.005), ("WM-811K", wm_models(), 0.01)]:
    V = np.unique(labels, axis=0).astype(np.float32)
    true = which(labels, V)
    none = int(np.flatnonzero(V.sum(1) == 0)[0])
    natural = np.where(true == none, 10.0, 1.0) if dataset == "WM-811K" else None
    for model, runs in models.items():
        for seed, probs in runs:
            P = softmax(comb_scores(probs, V, dtype=np.float64), axis=1)
            acc_rows.append(dict(setting=dataset, model=model, seed=seed, **accuracy_scores(P, true, len(V))))
            # RDP-Net seed 5 was added later; its own halves keep the other numbers unchanged
            generator = np.random.default_rng(2030) if (model, seed) == ("RDP-Net, one view", 5) else None
            for r in accept_rules(P, true, none, generator, natural):
                cut_rows.append(dict(setting=dataset, model=model, seed=seed, **r))
        # B. deep ensemble of this model's seeds
        if len(runs) >= 3 and not model.startswith("RDP-Net"):
            singles = [scores(V[softmax(comb_scores(p, V, dtype=np.float64), 1).argmax(1)], labels, V) for _, p in runs]
            mean_probs = np.mean([p for _, p in runs], axis=0)
            Pe = softmax(comb_scores(mean_probs, V, dtype=np.float64), axis=1)
            ens = scores(V[Pe.argmax(1)], labels, V)
            Ps = softmax(comb_scores(runs[0][1], V, dtype=np.float64), axis=1)
            for kind, acc, plain, extra in [
                (f"one model (mean of {len(runs)} seeds)", np.mean([s["acc"] for s in singles]),
                 np.mean([s["plain"] for s in singles]),
                 pd.concat([sets_and_accept(softmax(comb_scores(p, V, dtype=np.float64), 1), true, alpha)
                            for _, p in runs], axis=1).mean(axis=1)),
                (f"ensemble of {len(runs)} seeds", ens["acc"], ens["plain"], sets_and_accept(Pe, true, alpha))]:
                ens_rows.append({"Data": dataset, "Model": model, "Kind": kind, "Accuracy (%)": round(acc, 2),
                                 "Plain accuracy (%)": round(plain, 2),
                                 f"Set size at {100 * (1 - alpha):g}%": round(extra["size"], 2),
                                 "Covered (%)": round(extra["covered"], 2),
                                 "One answer (%)": round(extra["one_answer"], 1),
                                 "Accepted at <=1% (%)": round(extra["accepted at <= 1%"], 1),
                                 "Accepted at <=0.5% (%)": round(extra["accepted at <= 0.5%"], 1)})

    if dataset == "MixedWM38":  # extra models (own halves, no ensembles)
        for model, runs in extra_models(V).items():
            for seed, P, key in runs:
                acc_rows.append(dict(setting=dataset, model=model, seed=seed, **accuracy_scores(P, true, len(V))))
                for r in accept_rules(P, true, none, halves_rng(key, seed)):
                    cut_rows.append(dict(setting=dataset, model=model, seed=seed, **r))

# shift: MixedWM38 models on WM-811K, fixed cut-offs (guaranteed rule in shift_accept_refer.csv)
mixed_labels = np.load(os.path.join(NEW, "runs", "aug_s3", "probs.npz"))["labels"]
V38 = np.unique(mixed_labels, axis=0).astype(np.float32)
none38 = int(np.flatnonzero(V38.sum(1) == 0)[0])
for model, cfg, view in [("Final, 8 turned", "aug", "_tta"), ("Plain ResNet-18, one view", "base", "")]:
    for seed in [3, 4]:
        z = np.load(os.path.join(WM, "shift", f"{cfg}_s{seed}_test{view}.npz"))
        P = softmax(comb_scores(z["probs"], V38, dtype=np.float64), axis=1)
        t38 = which(z["labels"], V38)
        conf, wrong, escape = P.max(1), P.argmax(1) != t38, (P.argmax(1) == none38) & (t38 != none38)
        w = np.where(t38 == none38, 10.0, 1.0)
        for c in CUTOFFS:
            accepted = conf >= c
            cut_rows.append(dict(setting="Shift: MixedWM38 model on WM-811K", model=model, seed=seed,
                                 rule=f"confidence >= {c}", accepted=100 * accepted.mean(),
                                 error=100 * wrong[accepted].mean(), escapes=100 * (accepted & escape).sum() / (t38 != none38).sum(),
                                 accepted_natural=100 * (w * accepted).sum() / w.sum(),
                                 error_natural=100 * (w * (accepted & wrong)).sum() / (w * accepted).sum()))

pd.set_option("display.width", 250)
COLUMNS = ["accepted", "error", "escapes", "accepted_natural", "error_natural"]
cut = pd.DataFrame(cut_rows).groupby(["setting", "model", "rule"], sort=False)[COLUMNS].mean().round(2)
cut.to_csv(os.path.join(OUT, "fixed_cutoff_vs_guarantee.csv"))
by_seed = pd.DataFrame(cut_rows).groupby(["setting", "model", "seed", "rule"], sort=False)[COLUMNS].mean()
by_seed.round(3).to_csv(os.path.join(OUT, "accept_by_seed.csv"))  # extra1 to extra3 read their accept numbers from it
pd.DataFrame(acc_rows).round(3).to_csv(os.path.join(OUT, "accuracy_by_run.csv"), index=False)
print("A. accept the answer when confident (accepted share and error among accepted, %):")
print(cut.to_string())
ens = pd.DataFrame(ens_rows)
ens.to_csv(os.path.join(OUT, "ensembles.csv"), index=False)
print("\nB. one model vs an ensemble of all seeds:")
print(ens.to_string(index=False))
