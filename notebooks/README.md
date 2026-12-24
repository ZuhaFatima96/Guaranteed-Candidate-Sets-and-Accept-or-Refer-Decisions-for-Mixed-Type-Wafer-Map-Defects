# Kaggle notebooks

These notebooks trained every model in the paper, on Kaggle with free GPUs (T4). Each clones this repository, so
it runs the code as it was on GitHub at that time. The last column names the folder of `Candidate-Sets_results.zip`
(Releases page) that holds what the notebook saved.

| Notebook | What it trains | Seeds | Results folder |
|---|---|---|---|
| `ablation_part1.ipynb` | Plain ResNet-18, + rotation/flip training, + radius channel, + set-level loss (MixedWM38) | 3529, 1, 2 | `mixedwm38/part1` |
| `ablation_part2.ipynb` | + count head, + per-defect queries, + finer last feature map (MixedWM38) | 3529, 1, 2 | `mixedwm38/part2` |
| `final_runs.ipynb` | Final, radius and plain models; RDP-Net with its authors' code; the turned-wafer test (MixedWM38) | 3, 4 | `mixedwm38/part3` |
| `rdpnet_and_plain_cnn.ipynb`, `rdpnet_paper_schedule_and_dpm.ipynb` | RDP-Net with its authors' code (MixedWM38): RDP-Net and its plain CNN; then the paper's training schedule and the CNN with DPM only. Only the scores they printed were kept, and `analysis/step1_runs.py` holds them | 3529, 1, 2 | none |
| `wm811k_runs.ipynb` | Converts WM-811K; plain, radius and final models; MixedWM38 models used on WM-811K | 0, 1, 2 | `wm811k` |
| `wm811k_random_split.ipynb` | The final model on a random (not lot-based) WM-811K split | 0, 1, 2 | `wm811k_random` |
| `wm811k_finetune.ipynb` | First fine-tuning test: MixedWM38 model fine-tuned on 100 to 2,000 WM-811K maps, and from scratch | 3, 4 | `finetune` |
| `matched_baselines.ipynb` | 38-class softmax; RDP-Net with rotation/flip training; RDP-Net seed 5 (MixedWM38) | 3529, 1, 2; 3, 4, 5 | `matched_baselines` |
| `unseen_combinations_convnext.ipynb` | The final model without four combinations; ConvNeXt-Tiny (MixedWM38) | 3529, 1, 2 | `unseen_combinations_convnext` |
| `wm811k_extra_checks.ipynb` | WM-811K lots; 9-class softmax; resizing that keeps failing dies; fine-tuning with two learning rates, last layer only, and from scratch | 0, 1, 2; 3, 4 | `wm811k_extra_checks` |
| `softmax_unseen_combinations.ipynb` | The 38-class softmax without the same four combinations as in `unseen_combinations_convnext` (MixedWM38) | 3529, 1, 2 | `softmax_unseen_combinations` |

The last four notebooks run two models at a time, one on each of Kaggle's two T4 GPUs. Each needs the MixedWM38
dataset, WM-811K (`LSWMD.pkl`) or the output of `final_runs.ipynb` as an input; its first cell says which.
