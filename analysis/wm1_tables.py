"""WM-811K step 1: every run's test scores (3 seeds) and the turned-wafer table, averaged over the 9 classes.
Writes out/wm811k_*.csv."""
import os

import numpy as np
import pandas as pd

from common import OUT, WM, predict_sets, which

NAMES = {"base": "Plain ResNet-18", "radius": "Radius channel", "aug": "Final: rotation/flip training"}
TURNS = ["as is", "90°", "180°", "270°", "flipped", "flipped + 90°", "flipped + 180°", "flipped + 270°"]


def scores(pred, labels, V):
    """Accuracy averaged over the classes present, plain accuracy over all maps, impossible outputs."""
    true, guess = which(labels, V), which(pred, V)
    per = np.array([np.mean(guess[true == c] == c) for c in np.unique(true)])
    return dict(acc=100 * per.mean(), plain=100 * np.mean(guess == true), impossible=int((guess == -1).sum()))


def ms(s):
    s = s.dropna()
    return f"{s.mean():.2f} ± {s.std(ddof=1):.2f}" if len(s) > 1 else "—"


if __name__ == "__main__":
    raw = np.load(os.path.join(WM, "labels_and_split.npz"))
    labels = raw["arr_1"][raw["split"] == 2].astype(np.float32)
    V = np.unique(raw["arr_1"][raw["split"] == 0], axis=0).astype(np.float32)  # the 9 label sets seen in training
    assert len(V) == 9

    rows = []
    for cfg in NAMES:
        for seed in [0, 1, 2]:
            d = os.path.join(WM, "runs", f"{cfg}_s{seed}")
            log = pd.read_csv(os.path.join(d, "log.csv"))
            best = log.val_acc.idxmax()
            row = dict(config=cfg, seed=seed, best_epoch=int(log.epoch[best]), logged_test=100 * log.test_acc[best])
            views = {"single": np.load(os.path.join(d, "probs.npz"))["probs"]}
            if os.path.exists(os.path.join(d, "probs_tta.npz")):
                views["tta"] = np.load(os.path.join(d, "probs_tta.npz"))["probs"]
            for view, probs in views.items():
                for dec in [False, True]:
                    tag = f"{view}_{'dec' if dec else 'thr'}"
                    row.update({f"{tag}_{k}": v for k, v in scores(predict_sets(probs, V, dec), labels, V).items()})
            rows.append(row)
    runs = pd.DataFrame(rows)
    runs.to_csv(os.path.join(OUT, "wm811k_all_runs.csv"), index=False)
    print("check: logged test accuracy = recomputed 0.5-threshold accuracy, max |diff| =",
          f"{(runs.logged_test - runs.single_thr_acc).abs().max():.4f} points")

    table = []
    for cfg, name in NAMES.items():
        g = runs[runs.config == cfg]
        table.append({"Model": name, "0.5 threshold": ms(g.single_thr_acc), "+ decoding": ms(g.single_dec_acc),
                      "8 turned + decoding": ms(g.tta_dec_acc) if cfg != "base" else "n/a",
                      "Plain accuracy (best rule)": ms(g.tta_dec_plain if cfg != "base" else g.single_dec_plain),
                      "Impossible outputs per run (0.5 threshold)": ms(g.single_thr_impossible)})
    table = pd.DataFrame(table)
    table.to_csv(os.path.join(OUT, "wm811k_main_table.csv"), index=False)
    pd.set_option("display.width", 250)
    print("\nWM-811K test maps (7,693), accuracy averaged over the 9 classes, 3 seeds:")
    print(table.to_string(index=False))

    # turned wafers, checked against turned_wafers.csv
    csv = pd.read_csv(os.path.join(WM, "turned_wafers.csv")).set_index("run")
    acc, worst = {}, 0.0
    for cfg in NAMES:
        for seed in [0, 1, 2]:
            run = f"{cfg}_s{seed}"
            t = np.load(os.path.join(WM, "turned", f"{run}.npy"))
            a = [scores(predict_sets(t[k], V, True), labels, V)["acc"] for k in range(8)]
            worst = max(worst, np.abs(np.array(a) - csv.loc[run, [f"turn {k}" for k in range(8)]].values).max())
            acc[run] = a + [scores(predict_sets(t.mean(0), V, True), labels, V)["acc"]]
    print(f"\ncheck: recomputed vs turned_wafers.csv, max |diff| = {worst:.2e} points")
    turned = pd.DataFrame(acc, index=TURNS + ["8 turned, averaged"]).T
    turned["config"] = [r.rsplit("_s", 1)[0] for r in turned.index]
    mean = turned.groupby("config").mean().loc[list(NAMES)]
    mean.index = [NAMES[c] for c in mean.index]
    mean.insert(8, "Worst turn", mean[TURNS].min(1))
    mean.round(2).to_csv(os.path.join(OUT, "wm811k_turned_table.csv"))
    print("\nturned WM-811K test maps, mean of 3 seeds, with decoding:")
    print(mean.round(2).to_string())
