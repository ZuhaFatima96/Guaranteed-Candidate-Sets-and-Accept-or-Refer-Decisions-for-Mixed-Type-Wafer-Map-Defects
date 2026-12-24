"""Step 2: the 5-seed main table, with plain accuracy and without the 302 copied maps. Writes out/main_table.csv,
out/plain_accuracy.csv and out/without_copies.csv."""
import os

import pandas as pd
from scipy import stats

from common import OUT

runs = pd.read_csv(os.path.join(OUT, "all_runs.csv"))
NAMES = {"rdpnet": "RDP-Net (authors' code)", "base": "Plain ResNet-18", "radius": "Radius channel",
         "aug": "Final: rotation/flip training"}
RULES = {"0.5 threshold": "single_thr", "+ decoding": "single_dec", "8 turned + decoding": "tta_dec"}


def ms(s):
    """mean ± sd over seeds, with the number of seeds when it is not all 5."""
    s = s.dropna()
    if len(s) < 2:
        return "—"
    return f"{s.mean():.2f} ± {s.std(ddof=1):.2f}" + ("" if len(s) == 5 else f" (n={len(s)})")


def table(suffix):
    rows = []
    for cfg, name in NAMES.items():
        g = runs[runs.config == cfg]
        row = {"Model": name}
        for rule, col in RULES.items():
            turned_ok = cfg in ("aug", "radius") or rule != "8 turned + decoding"  # only these models were trained on turned maps
            row[rule] = ms(g[f"{col}_{suffix}"]) if turned_ok and f"{col}_{suffix}" in g else "n/a"
        rows.append(row)
    return pd.DataFrame(rows)


main = table("acc")
best = {"rdpnet": "single_dec", "base": "single_dec", "radius": "tta_dec", "aug": "tta_dec"}
main["Impossible outputs per run (0.5 threshold)"] = [ms(runs[runs.config == c].single_thr_impossible) for c in NAMES]
main["4-defect maps (best rule)"] = [ms(runs[runs.config == c][f"{best[c]}_mix4"]) for c in NAMES]
plain = table("plain")
nocopy = table("acc_nocopy")
main.to_csv(os.path.join(OUT, "main_table.csv"), index=False)
plain.to_csv(os.path.join(OUT, "plain_accuracy.csv"), index=False)
nocopy.to_csv(os.path.join(OUT, "without_copies.csv"), index=False)
pd.set_option("display.width", 250)
for title, t in [("accuracy averaged over the 38 combinations", main), ("plain accuracy over all 7,603 test maps", plain),
                 ("averaged over the 38 combinations, without the 302 copied maps", nocopy)]:
    print(f"\n{title}:\n{t.to_string(index=False)}")


def compare(label, a, b):
    a, b = a.dropna(), b.dropna()
    t = stats.ttest_ind(a, b, equal_var=False)
    print(f"  {label:62s} {a.mean() - b.mean():+.2f} points  (Welch p = {t.pvalue:.4f}, n = {len(a)} vs {len(b)})")


g = {c: runs[runs.config == c] for c in NAMES}
print("\ndifferences (accuracy averaged over the 38 combinations):")
compare("final, 8 turned + decoding  vs  plain ResNet-18 + decoding", g["aug"].tta_dec_acc, g["base"].single_dec_acc)
compare("final, 8 turned + decoding  vs  RDP-Net, 0.5 threshold", g["aug"].tta_dec_acc, g["rdpnet"].single_thr_acc)
compare("final, 8 turned + decoding  vs  RDP-Net + decoding", g["aug"].tta_dec_acc, g["rdpnet"].single_dec_acc)
compare("final, one view + decoding  vs  plain ResNet-18 + decoding", g["aug"].single_dec_acc, g["base"].single_dec_acc)
compare("radius, one view + decoding  vs  plain ResNet-18 + decoding", g["radius"].single_dec_acc, g["base"].single_dec_acc)
compare("radius, 8 turned + decoding  vs  final, 8 turned + decoding", g["radius"].tta_dec_acc, g["aug"].tta_dec_acc)
compare("plain ResNet-18, 0.5 threshold  vs  RDP-Net, 0.5 threshold", g["base"].single_thr_acc, g["rdpnet"].single_thr_acc)
compare("RDP-Net + decoding  vs  RDP-Net, 0.5 threshold (same seeds)",
        g["rdpnet"].single_dec_acc, g["rdpnet"][g["rdpnet"].single_dec_acc.notna()].single_thr_acc)

print("\nremoving the 302 copied maps, change per run (best rule):")
for cfg in NAMES:
    d = (g[cfg][f"{best[cfg]}_acc_nocopy"] - g[cfg][f"{best[cfg]}_acc"]).dropna()
    print(f"  {cfg:7s} {d.mean():+.3f} points (range {d.min():+.3f} to {d.max():+.3f}, {len(d)} runs)")
print("\nRDP-Net impossible outputs per run at 0.5 threshold:",
      g["rdpnet"].set_index("seed").single_thr_impossible.dropna().astype(int).to_dict())
