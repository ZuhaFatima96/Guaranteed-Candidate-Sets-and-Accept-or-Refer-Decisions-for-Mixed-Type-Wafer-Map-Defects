"""Step 3: accuracy on the 8 turned versions of the test maps (seeds 3 and 4). Writes out/turned_table.csv."""
import os

import numpy as np
import pandas as pd

from common import NEW, OUT, predict_sets, scores

labels = np.load(os.path.join(NEW, "runs", "aug_s3", "probs.npz"))["labels"]
V = np.unique(labels, axis=0).astype(np.float32)
csv = pd.read_csv(os.path.join(NEW, "turned_wafers.csv")).set_index("run")
TURNS = ["as is", "90°", "180°", "270°", "flipped", "flipped + 90°", "flipped + 180°", "flipped + 270°"]
NAMES = {"rdpnet": "RDP-Net", "base": "Plain ResNet-18", "radius": "Radius channel", "aug": "Final: rotation/flip training"}

rows, worst_diff = [], 0.0
for cfg in NAMES:
    for seed in [3, 4]:
        run = f"{cfg}_s{seed}"
        t = np.load(os.path.join(NEW, "turned", f"{run}.npy"))  # (8 turns, maps, 8 defects)
        if cfg != "rdpnet":  # turn 0 and the 8-turn mean must match evaluate.py's saved probabilities
            single = np.load(os.path.join(NEW, "runs", run, "probs.npz"))["probs"]
            print(f"{run:10s} turn 0 vs probs.npz: max |diff| = {np.abs(t[0] - single).max():.1e}", end="")
            if os.path.exists(os.path.join(NEW, "runs", run, "probs_tta.npz")):
                tta = np.load(os.path.join(NEW, "runs", run, "probs_tta.npz"))["probs"]
                print(f" | 8-turn mean vs probs_tta.npz: {np.abs(t.mean(0) - tta).max():.1e}", end="")
            print()
        for k in range(8):
            for dec in [True, False]:
                rows.append(dict(config=cfg, seed=seed, turn=k, rule="decoding" if dec else "0.5 threshold",
                                 acc=scores(predict_sets(t[k], V, dec), labels, V)["acc"]))
        mine = [r["acc"] for r in rows if r["config"] == cfg and r["seed"] == seed and r["rule"] == "decoding"]
        worst_diff = max(worst_diff, np.abs(np.array(mine) - csv.loc[run, [f"turn {k}" for k in range(8)]].values).max())
print(f"\nrecomputed vs turned_wafers.csv (decoding): max |diff| = {worst_diff:.2e} points")

acc = pd.DataFrame(rows)
acc.to_csv(os.path.join(OUT, "turned_all.csv"), index=False)
dec = acc[acc.rule == "decoding"].groupby(["config", "turn"]).acc.mean().unstack()
table = pd.DataFrame({"Model": [NAMES[c] for c in NAMES]})
for k, name in enumerate(TURNS):
    table[name] = [round(dec.loc[c, k], 2) for c in NAMES]
table["Worst turn"] = [round(dec.loc[c].min(), 2) for c in NAMES]
table["8 turned, averaged"] = [round(csv[csv.index.str.startswith(c + "_")]["8 turned"].mean(), 2) for c in NAMES]
table.to_csv(os.path.join(OUT, "turned_table.csv"), index=False)
pd.set_option("display.width", 250)
print("\naccuracy averaged over the 38 combinations, mean of seeds 3 and 4, with decoding:")
print(table.to_string(index=False))

thr = acc[acc.rule == "0.5 threshold"].groupby(["config", "turn"]).acc.mean().unstack()
print("\nsame with the 0.5 threshold (RDP-Net's own rule):")
print(thr.round(2).rename(columns=dict(enumerate(TURNS))).to_string())
print("\nspread between seeds (max |s3 - s4| over turns), decoding:")
d = acc[acc.rule == "decoding"].pivot_table(index=["config", "turn"], columns="seed", values="acc")
print((d[3] - d[4]).abs().groupby(level=0).max().round(2).to_dict())
