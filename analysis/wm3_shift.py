"""WM-811K step 3: MixedWM38 models (seeds 3, 4) on WM-811K without retraining: accuracy, whether sets and the
accept rule calibrated on MixedWM38 still hold (with escapes and the fab's share of normal maps), and how many
labelled WM-811K maps restore them. Writes out/shift_*.csv."""
import os

import numpy as np
import pandas as pd
from scipy.special import softmax

from common import NEW, OUT, comb_scores, cutoff, predict_sets, which
from step6_accept import choose_threshold
from wm1_tables import WM, scores

DEFECTS = ["Center", "Donut", "Edge-Loc", "Edge-Ring", "Loc", "Near-full", "Scratch", "Random"]
MODELS = [("Final, 8 turned", "aug", "_tta"), ("Plain ResNet-18, one view", "base", "")]
ALPHAS = [0.01, 0.005]
SIZES = [50, 100, 250, 500, 1000, 3275]  # labelled maps for recalibration (3275 = the whole val part)
REPEATS = 200

mixed_labels = np.load(os.path.join(NEW, "runs", "aug_s3", "probs.npz"))["labels"]
V38 = np.unique(mixed_labels, axis=0).astype(np.float32)
raw = np.load(os.path.join(WM, "labels_and_split.npz"))
V9 = np.unique(raw["arr_1"][raw["split"] == 0], axis=0).astype(np.float32)


def load(model_cfg, view, seed):
    """MixedWM38 test probabilities, and WM-811K val and test probabilities, for one MixedWM38 model."""
    mixed = np.load(os.path.join(NEW, "runs", f"{model_cfg}_s{seed}", f"probs{view}.npz"))["probs"]
    val = np.load(os.path.join(WM, "shift", f"{model_cfg}_s{seed}_val{view}.npz"))
    test = np.load(os.path.join(WM, "shift", f"{model_cfg}_s{seed}_test{view}.npz"))
    return mixed, (val["probs"], val["labels"]), (test["probs"], test["labels"])


rng = np.random.default_rng(2028)
acc_rows, per_class_rows, set_rows, recal_rows, accept_rows = [], [], [], [], []
for model, cfg, view in MODELS:
    for seed in [3, 4]:
        mixed, (vp, vy), (tp, ty) = load(cfg, view, seed)
        # 1. accuracy on WM-811K test maps
        pred38, pred9 = predict_sets(tp, V38, True), predict_sets(tp, V9, True)
        s38, s9 = scores(pred38, ty, V38), scores(pred9, ty, V9)
        acc_rows.append(dict(model=model, seed=seed, acc_38=s38["acc"], plain_38=s38["plain"],
                             acc_9=s9["acc"], plain_9=s9["plain"],
                             called_mixture=100 * (pred38.sum(1) >= 2).mean()))
        true38, guess38 = which(ty, V38), which(pred38, V38)
        for c in np.unique(true38):
            name = "+".join(d for d, on in zip(DEFECTS, V38[c]) if on) or "none"
            per_class_rows.append(dict(model=model, seed=seed, cls=name, acc=100 * np.mean(guess38[true38 == c] == c)))

        # 2. calibrated on all 7,603 MixedWM38 test maps, used on WM-811K
        Pm = softmax(comb_scores(mixed, V38, dtype=np.float64), axis=1)
        tm = which(mixed_labels, V38)
        Pv = softmax(comb_scores(vp, V38, dtype=np.float64), axis=1)
        Pt = softmax(comb_scores(tp, V38, dtype=np.float64), axis=1)
        tv, tt = which(vy, V38), which(ty, V38)
        rows_t = np.arange(len(Pt))

        def sets_from(q):
            s = Pt >= 1 - q
            s[rows_t, Pt.argmax(1)] = True
            return s

        for alpha in ALPHAS:
            s = sets_from(cutoff(1 - Pm[np.arange(len(Pm)), tm], alpha))
            set_rows.append(dict(model=model, seed=seed, alpha=alpha, calibrated_on="MixedWM38",
                                 covered=100 * s[rows_t, tt].mean(), size=s.sum(1).mean(),
                                 one_answer=100 * (s.sum(1) == 1).mean()))
            # 3. recalibrated on n labelled WM-811K val maps
            for n in SIZES:
                for rep in range(REPEATS if n < len(Pv) else 1):
                    pick = rng.choice(len(Pv), n, replace=False)
                    s = sets_from(cutoff(1 - Pv[pick, tv[pick]], alpha))
                    recal_rows.append(dict(model=model, seed=seed, alpha=alpha, n=n, covered=100 * s[rows_t, tt].mean(),
                                           size=s.sum(1).mean(), one_answer=100 * (s.sum(1) == 1).mean()))

        conf_m, wrong_m = Pm.max(1), Pm.argmax(1) != tm
        conf_v, wrong_v = Pv.max(1), Pv.argmax(1) != tv
        conf_t, wrong_t = Pt.max(1), Pt.argmax(1) != tt
        none = int(np.flatnonzero(V38.sum(1) == 0)[0])
        escape_t = (Pt.argmax(1) == none) & (tt != none)  # a defect wafer called normal
        w = np.where(tt == none, 10.0, 1.0)  # normal maps as common as in the fab
        for r in [0.005, 0.01, 0.02, 0.05]:
            for source, conf, wrong in [("MixedWM38", conf_m, wrong_m), ("WM-811K val (3,275 maps)", conf_v, wrong_v)]:
                t = choose_threshold(conf, wrong, r)
                accepted = conf_t >= t
                some = accepted.any()
                accept_rows.append(dict(model=model, seed=seed, target=r, calibrated_on=source,
                                        accepted=100 * accepted.mean(),
                                        error=100 * wrong_t[accepted].mean() if some else np.nan,
                                        escapes=100 * (accepted & escape_t).sum() / (tt != none).sum(),
                                        accepted_natural=100 * (w * accepted).sum() / w.sum(),
                                        error_natural=100 * (w * (accepted & wrong_t)).sum() / (w * accepted).sum() if some else np.nan))

pd.set_option("display.width", 250)
acc = pd.DataFrame(acc_rows).groupby("model").mean().drop(columns="seed")
acc.round(2).to_csv(os.path.join(OUT, "shift_accuracy.csv"))
print("1. MixedWM38 models on WM-811K test maps (mean of seeds 3 and 4):")
print("   acc_38 = averaged over WM-811K's 9 classes, decoding over the 38 MixedWM38 combinations (as in use)")
print("   acc_9  = same, if decoding knew that WM-811K maps carry at most one defect")
print(acc.round(2).to_string())
pc = pd.DataFrame(per_class_rows).groupby(["model", "cls"]).acc.mean().unstack(0).round(1)
pc.to_csv(os.path.join(OUT, "shift_per_class.csv"))
print("\n   accuracy per WM-811K class (decoding over 38):")
print(pc.to_string())

sets = pd.DataFrame(set_rows).groupby(["model", "alpha"]).mean(numeric_only=True).drop(columns="seed")
sets.round(2).to_csv(os.path.join(OUT, "shift_sets.csv"))
print("\n2. sets calibrated on MixedWM38, checked on WM-811K test maps:")
print(sets.round(2).to_string())
recal = pd.DataFrame(recal_rows)
recal["below_target"] = recal.covered < 100 * (1 - recal.alpha)
r = recal.groupby(["model", "alpha", "n"]).agg(covered=("covered", "mean"), size=("size", "mean"),
                                               one_answer=("one_answer", "mean"), below=("below_target", "mean"))
r["below"] = 100 * r["below"]
r.round(2).to_csv(os.path.join(OUT, "shift_recalibration.csv"))
print("\n3. recalibrated on n labelled WM-811K maps (200 random draws; below = % of draws under target):")
print(r.round(2).to_string())

acc_t = pd.DataFrame(accept_rows).groupby(["model", "target", "calibrated_on"]).mean(numeric_only=True).drop(columns="seed")
acc_t.round(2).to_csv(os.path.join(OUT, "shift_accept_refer.csv"))
print("\n   accept or refer on WM-811K test maps, threshold chosen on MixedWM38 or on WM-811K's val part:")
print(acc_t.round(2).to_string())
