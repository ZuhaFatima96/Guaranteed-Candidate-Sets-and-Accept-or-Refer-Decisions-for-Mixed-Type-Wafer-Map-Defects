"""Extra 3 on WM-811K: calibration halves split by lot, a 9-class softmax, a resize that keeps failing dies, and
fine-tuning variants. Writes out/lot_halves.csv, out/wm811k_variants.csv and out/finetune_v2.csv."""
import os

import numpy as np
import pandas as pd

from common import OUT, WM, WM_EXTRA, which
from extra_common import accuracy_scores, combination_probs, halves, mean_sd

raw = np.load(os.path.join(WM, "labels_and_split.npz"))
V = np.unique(raw["arr_1"][raw["split"] == 0], axis=0).astype(np.float32)  # the 9 label sets
labels = raw["arr_1"][raw["split"] == 2].astype(np.float32)
true = which(labels, V)


def lot_halves(rng):
    lots = np.load(os.path.join(WM_EXTRA, "wm811k_lots.npz"))
    assert (lots["labels"] == raw["arr_1"]).all() and (lots["split"] == raw["split"]).all(), "not the same maps"
    groups = lots["group"][raw["split"] == 2]
    print(f"test maps: {len(groups)} in {len(np.unique(groups))} lot groups")
    rows = []
    for cfg, name, file in [("aug", "Final, 8 views", "probs_tta.npz"), ("radius", "Radius, 1 view", "probs.npz"),
                            ("base", "Plain ResNet-18", "probs.npz")]:
        for seed in [0, 1, 2]:
            P = combination_probs(os.path.join(WM, "runs", f"{cfg}_s{seed}", file), V)
            for split_by, g in [("maps", None), ("lots", groups)]:
                for alpha in [0.01, 0.005]:
                    rows.append(dict(model=name, seed=seed, halves_by=split_by, target=100 * (1 - alpha),
                                     **halves(P, true, rng, alpha, 0.01, groups=g)))
    d = pd.DataFrame(rows)
    return d.groupby(["model", "target", "halves_by"], sort=False)[["covered", "size", "accepted", "error"]].mean().round(2)


def variants(rng):
    rows = []
    for name, folder, run in [("Final, 8 views (nearest die)", WM, "aug"),
                              ("9-class softmax, 8 views", WM_EXTRA, "wm_softmax"),
                              ("Final, 8 views, keeping failing dies", WM_EXTRA, "wm_max")]:
        for seed in [0, 1, 2]:
            P = combination_probs(os.path.join(folder, "runs", f"{run}_s{seed}", "probs_tta.npz"), V)
            rows.append(dict(model=name, seed=seed, **accuracy_scores(P, true, len(V)), **halves(P, true, rng, 0.01, 0.01)))
    d = pd.DataFrame(rows)
    return pd.DataFrame([{"Model": m, "Accuracy (%)": mean_sd(g.acc), "Plain accuracy (%)": mean_sd(g.plain),
                          "Macro F1 (%)": mean_sd(g.macro_f1), "Covered at 99% (%)": f"{g.covered.mean():.2f}",
                          "Set size at 99%": f"{g['size'].mean():.2f}", "Accepted at <= 1% (%)": mean_sd(g.accepted),
                          "Error among accepted (%)": f"{g.error.mean():.2f}"} for m, g in d.groupby("model", sort=False)])


def finetune(rng):
    rows = []
    for kind in ["finetune_lr1e-4", "finetune_lr1e-3", "probe", "scratch"]:
        for n in [100, 500, 2000]:
            for seed in [3, 4]:
                for epoch in ["last", "best"]:
                    path = os.path.join(WM_EXTRA, "runs", f"{kind}_{n}_s{seed}", f"probs_{epoch}_tta.npz")
                    P = combination_probs(path, V)
                    rows.append(dict(kind=kind, n=n, seed=seed, epoch=epoch, **accuracy_scores(P, true, len(V)),
                                     **halves(P, true, rng, 0.01, 0.05)))
    d = pd.DataFrame(rows)
    return d.groupby(["n", "kind", "epoch"])[["acc", "plain", "covered", "size", "accepted", "error"]].mean().round(2)


if __name__ == "__main__":
    pd.set_option("display.width", 250)
    rng = np.random.default_rng(103)
    t1 = lot_halves(rng)
    t1.to_csv(os.path.join(OUT, "lot_halves.csv"))
    print("1. Random halves of maps against halves of lot groups (accept: error <= 1%):")
    print(t1.to_string())
    t2 = variants(rng)
    t2.to_csv(os.path.join(OUT, "wm811k_variants.csv"), index=False)
    print("\n2-3. WM-811K variants:")
    print(t2.to_string(index=False))
    t3 = finetune(rng)
    t3.to_csv(os.path.join(OUT, "finetune_v2.csv"))
    print("\n4. Fine-tuning (seeds 3 and 4; sets at 99%, accept at error <= 5%):")
    print(t3.to_string())
