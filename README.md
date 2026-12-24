# Guaranteed Candidate Sets and Accept-or-Refer Decisions for Mixed-Type Wafer Map Defects

Code for the paper of the same name (submitted to IEEE Transactions on Semiconductor Manufacturing).
It turns a multi-label wafer map classifier's outputs into answers that are always real defect combinations,
candidate sets with guaranteed coverage, and an accept-or-refer rule with a guaranteed error rate among the wafers
it accepts.

The model is a standard ResNet-18 (from torchvision) plus a few parts, each behind its own switch, so experiments
can measure what each one adds.

| Part | Switch | What it does |
|---|---|---|
| Rotation and flip | `--augment` in training, `--tta` in testing | Trains on maps turned one of 8 ways; at test time, averages over all 8 |
| Radius channel | `--radius` | Gives the network each die's distance from the wafer centre as a second input |
| Set-level loss | `--set-loss 1` | Trains the model to rank the true combination first among the 38 real ones |
| Valid-set decoding | `--decode` | Picks only real combinations at prediction time |
| Candidate sets, accept or refer | `conformal.py` | Lists the few combinations that contain the true one with a chosen probability, such as 99%, and accepts a wafer's answer only when the error rate among accepted wafers stays below a target |
| Per-defect queries | `--defect-queries --last-stride 1` | Each defect type learns where to look on a 4x4 feature map |
| Count head | `--count-head` | Also predicts how many defects the map has; decoding uses it |

Switches used only for comparisons and checks:

| Switch | What it does |
|---|---|
| `--head softmax` | One output per real combination instead of one per defect type: a plain 38-class classifier |
| `--arch convnext_tiny` | A second, quite different network (torchvision's ConvNeXt-Tiny) instead of the ResNet-18 |
| `--holdout Edge-Loc+Loc,...` | Keeps these combinations out of training and validation (they stay in the test maps) |
| `--init best.pt --freeze-backbone` | Starts from a saved model and trains only its last layer (a linear probe) |
| `prepare_wm811k.py --resize max` | Shrinks WM-811K maps so that every failing die is kept, instead of taking the nearest die |

## Files

| File | What it does |
|---|---|
| `data.py` | Loads MixedWM38, makes the fixed train/val/test split (72/8/20, seed 3529), turns maps |
| `model.py` | The network |
| `train.py` | Trains one model and keeps the epoch with the best validation accuracy |
| `evaluate.py` | Tests a model: threshold or decoding, with or without the 8 turned maps |
| `conformal.py` | Candidate sets (split conformal prediction) and accept-or-refer decisions, calibrated on random halves of the test maps |
| `show_attention.py` | Draws where each defect query looked |
| `check_duplicates.py` | Looks for repeated maps and test maps that also appear in training |
| `prepare_wm811k.py` | Converts WM-811K (real fab maps, one defect type each) to the same format, split by lot |
| `analysis/` | Scripts that turn the saved results into every table and number of the paper (no GPU) |
| `figures/` | Scripts that draw the paper's data figures from the analysis output |
| `run_all.py` | Runs every analysis script, then every figure script, in order |
| `notebooks/` | The Kaggle notebooks that trained the models |

## Running

```
pip install -r requirements.txt
python train.py --data Wafer_Map_Datasets.npz --out runs/final --augment
python evaluate.py --data Wafer_Map_Datasets.npz --ckpt runs/final/best.pt --decode --tta --save-probs runs/final/probs_tta.npz
python conformal.py --probs runs/final/probs_tta.npz
```

`conformal.py` splits the test maps at random into two halves, sets the cut-offs on one half and checks them on
the other, 200 times; the validation maps are not used, because they already chose the training epoch.

The dataset is MixedWM38: https://www.kaggle.com/datasets/co1d7era/mixedtype-wafer-defect-datasets

The second dataset is WM-811K (Wu, Jang and Chen, IEEE Transactions on Semiconductor Manufacturing 28(1), 2015),
the file `LSWMD.pkl` (on Kaggle as "WM-811K wafer map" by QINGYI). Convert it once, then use every script as above:

```
python prepare_wm811k.py --pkl LSWMD.pkl --out wm811k.npz
python train.py --data wm811k.npz --out runs/wm811k --augment
```

Fine-tuning a saved model on a few labelled maps, for example 500 WM-811K maps:

```
python train.py --data wm811k.npz --out runs/ft500 --augment --init runs/final/best.pt --train-limit 500 --lr 1e-4
```

## Reproducing the results

The raw results, every run's logs and test probabilities, are in `Candidate-Sets_results.zip`, attached to the
release `d3-final` on this repository's Releases page. Unzip it in this folder, so that `results/` sits next to
`analysis/`, then:

```
pip install -r requirements.txt
python run_all.py
```

`run_all.py` runs the scripts in `analysis/` in order, each writing CSV files to `analysis/out/`, then the scripts
in `figures/`, each drawing one figure into `figures/out/` (PDF, SVG and PNG). It needs no GPU and takes about ten
minutes. Every table comes out identical to its copy in `results/tables/`; `timing.csv` has no copy there, as it
depends on the computer. `step13_examples.py` and `make_fig_examples.py` (supplementary Fig. S2) also need the WM-811K maps: make
`wm811k.npz` first with `prepare_wm811k.py` (see Running).

### Commands for each table and figure

These are the tables and figures of the Results and Discussion section (the CS877 Deliverable 3 report, which
numbers the paper's Figs. 3-5 as Figs. 1-3). Each block runs on its own, from a fresh `analysis/out/`; the comments
say which file holds which part.

**Table I: accuracy on MixedWM38**

```
cd analysis
python step1_runs.py                  # all_runs.csv: every run's scores
python step2_table.py                 # main_table.csv (RDP-Net, plain ResNet-18, radius, final), plain_accuracy.csv;
                                      #   prints the Welch tests against RDP-Net and the plain ResNet-18
python step3_turned.py                # turned_table.csv: worst turn
python step7_baselines.py             # ensembles.csv: the ensemble of the five final models
python step12_checks.py               # macro_f1.csv: macro F1
python extra1_matched_baselines.py    # table1_new_rows.csv: RDP-Net + rotations and the 38-class softmax;
                                      #   prints their Welch tests
python extra2_unseen_and_convnext.py  # convnext.csv: ConvNeXt-Tiny
```

**Table II: candidate sets on MixedWM38**

```
cd analysis
python step5_sets.py                  # sets_table.csv (rows at the 99.5% target)
```

**Table III: accept or refer**

```
cd analysis
python step7_baselines.py             # accept_by_seed.csv, accuracy_by_run.csv
python wm3_shift.py                   # shift_*.csv: the MixedWM38 model on WM-811K
python table3.py                      # table3.csv: the whole table
```

**Table IV: WM-811K**

```
cd analysis
python wm1_tables.py                  # wm811k_main_table.csv: accuracy; wm811k_all_runs.csv: plain accuracy
python step12_checks.py               # macro_f1.csv: macro F1
python wm2_sets.py                    # wm811k_sets.csv: set size and one answer at 99%
python step7_baselines.py             # accept_by_seed.csv: accepted at an error of at most 1%
python extra3_wm811k_checks.py        # wm811k_variants.csv (9-class softmax, resizing), lot_halves.csv
python wm5_random_split.py            # random_vs_lot_split.csv: random split and exact copies
```

**Fig. 3 of the paper (report Fig. 1): candidate sets**

```
cd analysis && python step5_sets.py
cd ../figures && python make_fig_sets.py      # figures/out/fig_sets.pdf
```

**Fig. 4 of the paper (report Fig. 2): which wafers can be trusted**

```
cd analysis && python fig_data.py && python step7_baselines.py && python wm3_shift.py && python table3.py
cd ../figures && python make_fig_trust.py     # figures/out/fig_trust.pdf
```

**Fig. 5 of the paper (report Fig. 3): beyond the training data**

```
cd analysis && python step7_baselines.py && python extra2_unseen_and_convnext.py && python extra3_wm811k_checks.py
cd ../figures && python make_fig_beyond.py    # figures/out/fig_beyond.pdf
```

The supplementary figures come the same way: Fig. S1 from `step3_turned.py` and `make_fig_turned.py`, Fig. S2 from
`step13_examples.py` and `make_fig_examples.py`, Fig. S3 from `step7_baselines.py` and `make_fig_accept.py`.
Numbers given only in the text come from the scripts listed in `analysis/README.md`; for example,
`step6_accept.py` prints how many error-free calibration maps each guaranteed error rate needs.

The `notebooks/` folder holds the Kaggle notebooks that trained every model; `notebooks/README.md` says which
results each one made.

## Credit

The backbone is ResNet-18 (He et al., CVPR 2016) as implemented in torchvision; the second network is ConvNeXt-Tiny
(Liu et al., CVPR 2022), also from torchvision. We compare against RDP-Net (Liu and Wang, ISA Transactions 167,
2025) by running its authors' released code separately; none of that code is in this repository.
