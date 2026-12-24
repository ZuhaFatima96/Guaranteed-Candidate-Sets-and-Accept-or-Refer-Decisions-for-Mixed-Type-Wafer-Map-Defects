# Analysis: from saved results to the paper's tables

These scripts turn the saved run files into every table and number in the paper. They train nothing and run on a
normal CPU in about ten minutes.

## Setup

1. Download `Candidate-Sets_results.zip` from this repository's Releases page and unzip it in the repository's top
   folder, so that `results/` sits next to `analysis/`.
2. Install the packages: `pip install -r requirements.txt` (from the top folder).
3. Run the scripts below from this folder, in this order. Each writes CSV files to `analysis/out/`, which you can
   compare with the copies in `results/tables/`. The scripts in `../figures/` then draw the figures from these
   files. `python run_all.py` in the top folder does all of it.

Figure numbers below are the paper's (the Results and Discussion report numbers Figs. 3-5 as Figs. 1-3).

## Scripts

| Script | Writes | Used in the paper |
|---|---|---|
| `step1_runs.py` | `all_runs.csv` | every run's scores (read by step 2) |
| `step2_table.py` | `main_table.csv`, `plain_accuracy.csv`, `without_copies.csv` | Table I, Section V-A |
| `step3_turned.py` | `turned_table.csv`, `turned_all.csv` | Table I (worst turn), Section V-B, supplementary Fig. S1 |
| `step5_sets.py` | `sets_table.csv`, `sets_by_group.csv`, `sets_per_combination.csv` | Table II, Fig. 3, Section V-C |
| `step6_accept.py` | `accept_refer.csv` | the accept rule (Learn then Test, Section III-E), used by the later steps; also prints how many error-free calibration maps each target needs |
| `step7_baselines.py` | `fixed_cutoff_vs_guarantee.csv`, `accept_by_seed.csv`, `accuracy_by_run.csv`, `ensembles.csv` | Tables III and IV, Fig. 4b, Section V-D, supplementary Fig. S3 |
| `step9_per_class.py` | `per_class_coverage.csv` | Section VI |
| `step10_timing.py` | `timing.csv` | Section V-H |
| `step11_calibration.py` | `calibration.csv` | Section V-D |
| `step12_checks.py` | `guarantee_check.csv`, `error_among_most_confident.csv`, `macro_f1.csv` | Tables I and IV, Section V-D |
| `wm1_tables.py` | `wm811k_all_runs.csv`, `wm811k_main_table.csv`, `wm811k_turned_table.csv` | Table IV, Section V-B |
| `wm2_sets.py` | `wm811k_sets.csv`, `wm811k_accept_refer.csv` | Table IV, Section V-F |
| `wm3_shift.py` | `shift_*.csv` | Table III (last rows), Section V-G, supplementary material |
| `wm4_finetune.py` | `finetune.csv`, `finetune_all_runs.csv` | the first fine-tuning runs (superseded by `finetune_v2.csv`) |
| `wm5_random_split.py` | `random_vs_lot_split.csv` | Section V-H |
| `step13_examples.py` | `example_maps.npz`, `example_maps.json` | supplementary Fig. S2 |
| `step14_variants.py` | `set_variants.csv`, `rule_variants.csv` | other set rules and other ways of choosing the accept threshold (supplementary material) |
| `step15_more_checks.py` | `mcnemar.csv`, `escapes_*.csv`, `natural_prevalence.csv` | paired tests, escapes by defect type (supplementary material) |
| `extra1_matched_baselines.py` | `matched_baselines.csv`, `table1_new_rows.csv` | 38-class softmax and RDP-Net with rotation training, and their Welch tests in Table I (notebook `matched_baselines`) |
| `extra2_unseen_and_convnext.py` | `unseen_*.csv`, `convnext.csv` | combinations never seen in training (Fig. 5a), ConvNeXt-Tiny (notebook `unseen_combinations_convnext`) |
| `extra3_wm811k_checks.py` | `lot_halves.csv`, `wm811k_variants.csv`, `finetune_v2.csv` | WM-811K: halves by lot, 9-class softmax, resizing (Table IV), fine-tuning (Fig. 5b-c) (notebook `wm811k_extra_checks`) |
| `table3.py` | `table3.csv` | Table III in one file, with the cut-off escapes of Fig. 4c (collects steps 7 and wm3) |
| `fig_data.py` | `risk_coverage.csv` | Fig. 4a: error among the most confident test maps as more are accepted |

Every table comes out identical to its copy in `results/tables/`; `timing.csv` has no copy there, as it depends on
the computer.

## Notes

- The accept rule (`choose_threshold` in `step6_accept.py`) walks a fixed grid of 601 thresholds from 13 starting
  points, two per decade of 1 - t, and keeps the loosest threshold whose exact error bound stays below the target.
  `choose_threshold_sgr` keeps the binary search of selection with guaranteed risk, the rule of earlier drafts, for
  the comparison in `step14_variants.py`.
- Escapes are defect wafers accepted as normal, in % of all defect wafers. Our WM-811K file keeps a tenth of the
  normal maps, so `step7_baselines.py` also counts each normal test map ten times (the fab's share).
- `step13_examples.py` needs the WM-811K maps, which are not in the results. Make them once in the top folder with
  `python prepare_wm811k.py --pkl LSWMD.pkl --out wm811k.npz` (the same file every time).
- For RDP-Net seeds 3529, 1 and 2, only the scores its authors' code printed exist; `step1_runs.py` holds them as
  numbers. Seeds 3, 4 and 5 have full probability files (seed 5 is in `results/matched_baselines`).
- `results/matched_baselines`, `results/unseen_combinations_convnext` and `results/wm811k_extra_checks` hold the
  runs added after the first experiments, each saved by the Kaggle notebook of the same name in the repository's
  `notebooks` folder. `extra2_unseen_and_convnext.py` also reads `results/softmax_unseen_combinations` when it is
  there. Seed 5 of RDP-Net gets its own random halves in `step7_baselines.py`, so every number computed before it
  was added stays the same.
