"""Collects Table III: accuracy, accepted share and error at 0.5/1/2%, escapes, the fab's share of normal maps,
and a fixed 0.99 cut-off. Run step7_baselines.py and wm3_shift.py first. Writes out/table3.csv."""
import os

import pandas as pd

from common import OUT

by_seed = pd.read_csv(os.path.join(OUT, "accept_by_seed.csv"))
accuracy = pd.read_csv(os.path.join(OUT, "accuracy_by_run.csv"))
shift = pd.read_csv(os.path.join(OUT, "shift_accept_refer.csv"))
shift_acc = pd.read_csv(os.path.join(OUT, "shift_accuracy.csv"), index_col=0)

ROWS = [("MixedWM38", "Final, 8 turned"), ("MixedWM38", "Plain ResNet-18, one view"), ("MixedWM38", "RDP-Net, one view"),
        ("MixedWM38", "RDP-Net + rotations, 8 views"), ("MixedWM38", "38-class softmax, 8 views"),
        ("MixedWM38", "ConvNeXt-Tiny, 8 views"), ("WM-811K", "Final, 8 turned"), ("WM-811K", "Plain ResNet-18, one view")]
RULES = {"0.5%": "guaranteed error <= 0.5%", "1%": "guaranteed error <= 1%", "2%": "guaranteed error <= 2%",
         "cut-off 0.99": "confidence >= 0.99"}

rows = []
for setting, model in ROWS:
    d = by_seed[(by_seed.setting == setting) & (by_seed.model == model)]
    a = accuracy[(accuracy.setting == setting) & (accuracy.model == model)]
    for share in ["as tested"] + (["fab share of normal maps"] if setting == "WM-811K" else []):
        row = dict(setting=setting, model=model, normal_maps=share, seeds=d.seed.nunique(), accuracy=a.acc.mean())
        for name, rule in RULES.items():
            r = d[d.rule == rule].mean(numeric_only=True)  # mean over seeds
            if share == "as tested":
                row[f"accepted {name}"], row[f"error {name}"] = r.accepted, r.error
            else:
                row[f"accepted {name}"], row[f"error {name}"] = r.accepted_natural, r.error_natural
            if name in ["1%", "cut-off 0.99"]:
                row[f"escapes {name}"] = r.escapes  # % of defect wafers, the same at any share of normal maps
        rows.append(row)

for source in ["MixedWM38", "WM-811K val (3,275 maps)"]:  # MixedWM38 final model on WM-811K, without retraining
    d = shift[(shift.model == "Final, 8 turned") & (shift.calibrated_on == source)]
    row = dict(setting="MixedWM38 model on WM-811K", model=f"Final, 8 turned, calibrated on {source}",
               normal_maps="as tested", seeds=2, accuracy=shift_acc.loc["Final, 8 turned", "acc_38"])
    for name, target in [("0.5%", 0.005), ("1%", 0.01), ("2%", 0.02)]:
        r = d[d.target == target].iloc[0]
        row[f"accepted {name}"], row[f"error {name}"] = r.accepted, r.error
        if name == "1%":
            row["escapes 1%"] = r.escapes
    cut = by_seed[(by_seed.setting == "Shift: MixedWM38 model on WM-811K") & (by_seed.model == "Final, 8 turned")
                  & (by_seed.rule == "confidence >= 0.99")].mean(numeric_only=True)
    row["accepted cut-off 0.99"], row["error cut-off 0.99"] = cut.accepted, cut.error
    row["escapes cut-off 0.99"] = cut.escapes
    rows.append(row)

table = pd.DataFrame(rows).round(4)
table.to_csv(os.path.join(OUT, "table3.csv"), index=False)
pd.set_option("display.width", 250)
print(table.to_string(index=False))
