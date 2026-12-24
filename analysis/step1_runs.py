"""Step 1: every run's test scores (one view and 8 views, threshold and decoding), with and without the 302 test
maps copied in training. Writes out/all_runs.csv."""
import os

import numpy as np
import pandas as pd

from common import NEW, OUT, predict_sets, rdpnet_runs, run_folders, scores

os.makedirs(OUT, exist_ok=True)
copies = np.load(os.path.join(NEW, "test_copies.npy"))
keep = ~copies
print(f"copied test maps: {copies.sum()} of {len(copies)}")

labels0 = np.load(os.path.join(NEW, "runs", "aug_s3", "probs.npz"))["labels"]
V = np.unique(labels0, axis=0).astype(np.float32)
assert len(V) == 38

rows = []
for name, seed, d in run_folders():
    if name == "rdpnet":
        continue  # handled below from the turned-wafer test
    log = pd.read_csv(os.path.join(d, "log.csv"))
    best = log.val_acc.idxmax()
    plain = np.load(os.path.join(d, "probs.npz"))
    assert (plain["labels"] == labels0).all(), "every run must use the same test maps"
    views = {"single": plain}
    if os.path.exists(os.path.join(d, "probs_tta.npz")):
        views["tta"] = np.load(os.path.join(d, "probs_tta.npz"))
    elif os.path.exists(os.path.join(NEW, "turned", f"{name}_s{seed}.npy")):  # plain ResNet-18, new seeds
        views["tta"] = {"probs": np.load(os.path.join(NEW, "turned", f"{name}_s{seed}.npy")).mean(0),
                        "count_probs": np.zeros((len(labels0), 0))}
    row = dict(config=name, seed=seed, best_epoch=int(log.epoch[best]), logged_test=100 * log.test_acc[best])
    for view, z in views.items():
        counts = z["count_probs"] if "count_probs" in z else None
        for dec in [False, True]:
            tag = f"{view}_{'dec' if dec else 'thr'}"
            pred = predict_sets(z["probs"], V, dec, counts)
            row.update({f"{tag}_{k}": v for k, v in scores(pred, labels0, V).items()})
            row.update({f"{tag}_{k}_nocopy": v for k, v in scores(pred[keep], labels0[keep], V).items()
                        if k in ("acc", "plain")})
    rows.append(row)

# RDP-Net seeds 3, 4, 5: from the turned-wafer test (turn 0 = as is)
for seed, t, log_path in rdpnet_runs():
    log = pd.read_csv(log_path)
    best = log.val_acc.idxmax()
    row = dict(config="rdpnet", seed=seed, best_epoch=int(log.epoch[best]), logged_test=100 * log.test_acc[best])
    for view, probs in [("single", t[0]), ("tta", t.mean(0))]:
        for dec in [False, True]:
            tag = f"{view}_{'dec' if dec else 'thr'}"
            pred = predict_sets(probs, V, dec)
            row.update({f"{tag}_{k}": v for k, v in scores(pred, labels0, V).items()})
            row.update({f"{tag}_{k}_nocopy": v for k, v in scores(pred[keep], labels0[keep], V).items()
                        if k in ("acc", "plain")})
    rows.append(row)

# RDP-Net seeds 3529, 1, 2: only the printed scores exist
for seed, thr, dec, impossible in [(3529, 97.3990, 97.6964, 30), (1, 97.3847, np.nan, np.nan), (2, 97.2049, np.nan, np.nan)]:
    rows.append(dict(config="rdpnet", seed=seed, single_thr_acc=thr, single_dec_acc=dec, logged_test=thr,
                     single_thr_impossible=impossible))

runs = pd.DataFrame(rows)
runs.to_csv(os.path.join(OUT, "all_runs.csv"), index=False)

# checks
r = runs.set_index(["config", "seed"])
print("\ncheck 1: logged test accuracy at the best epoch = recomputed 0.5-threshold accuracy (single view)")
print("  max |difference| over runs with files:",
      f"{(r.logged_test - r.single_thr_acc).abs().max():.4f} points")
print("\nruns per config:", runs.groupby("config").seed.apply(sorted).to_dict())
