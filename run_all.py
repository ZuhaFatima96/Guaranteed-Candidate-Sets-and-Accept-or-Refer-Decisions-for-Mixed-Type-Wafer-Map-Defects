"""Remakes every table and figure from the saved results, in order: the analysis scripts write their CSV files to
analysis/out/, then the figure scripts draw from them into figures/out/. Unzip the results zip here first, so that
results/ sits next to analysis/. No GPU needed; about ten minutes on a laptop.

    python run_all.py
"""
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ANALYSIS = ["step1_runs", "step2_table", "step3_turned", "step5_sets", "step6_accept", "step7_baselines",
            "step9_per_class", "step10_timing", "step11_calibration", "step12_checks", "wm1_tables", "wm2_sets",
            "wm3_shift", "wm4_finetune", "wm5_random_split", "step13_examples", "step14_variants",
            "step15_more_checks", "extra1_matched_baselines", "extra2_unseen_and_convnext", "extra3_wm811k_checks",
            "table3", "fig_data"]
FIGURES = ["make_fig_sets", "make_fig_trust", "make_fig_beyond", "make_fig_turned", "make_fig_accept",
           "make_fig_examples"]
NEEDS_MAPS = ["step13_examples", "make_fig_examples"]  # need wm811k.npz, which is not in the results

for folder, scripts in [("analysis", ANALYSIS), ("figures", FIGURES)]:
    for name in scripts:
        if name in NEEDS_MAPS and not os.path.exists(os.path.join(HERE, "wm811k.npz")):
            print(f"\nskipping {name}.py: make wm811k.npz with prepare_wm811k.py first (see README)")
            continue
        print(f"\n=== {folder}/{name}.py")
        subprocess.run([sys.executable, name + ".py"], cwd=os.path.join(HERE, folder), check=True)
