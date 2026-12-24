"""Loading wafer maps, the fixed train/val/test split, and the 8 ways to turn a wafer."""
import numpy as np
import torch
from sklearn.model_selection import train_test_split

DEFECTS = ["Center", "Donut", "Edge-Loc", "Edge-Ring", "Loc", "Near-full", "Scratch", "Random"]  # column order of the labels
SPLIT_SEED = 3529  # one split for every run, including the RDP-Net runs


def split_indices(labels):
    """Stratified split: 20% test, then 10% of the rest for validation (about 72/8/20)."""
    _, combination = np.unique(labels, axis=0, return_inverse=True)  # combination index of each map
    train, test = train_test_split(np.arange(len(labels)), test_size=0.2, stratify=combination,
                                   random_state=SPLIT_SEED)
    train, val = train_test_split(train, test_size=0.1, stratify=combination[train], random_state=SPLIT_SEED)
    return train, val, test


def get_split(data):
    """Train, val and test indices: WM-811K files carry their own lot-based split, MixedWM38 uses split_indices."""
    if "split" in data.files:
        return tuple(np.flatnonzero(data["split"] == k) for k in range(3))
    return split_indices(data["arr_1"])


def load_splits(path):
    """Maps (N, 1, 52, 52) and labels (N, 8) of each split: {"train": (maps, labels), ...}."""
    data = np.load(path)
    maps = torch.from_numpy(data["arr_0"].astype(np.float32)).unsqueeze(1)  # 0 = no die, 1 = pass, 2 = fail
    labels = torch.from_numpy(data["arr_1"].astype(np.float32))
    train, val, test = get_split(data)
    print(f"train {len(train)} | val {len(val)} | test {len(test)} maps")
    return {"train": (maps[train], labels[train]), "val": (maps[val], labels[val]), "test": (maps[test], labels[test])}


def batches(maps, labels, batch_size=128, shuffle=False):
    order = torch.randperm(len(maps), device=maps.device) if shuffle else torch.arange(len(maps), device=maps.device)
    for idx in order.split(batch_size):
        yield maps[idx], labels[idx]


def turn(x, t):
    """One of the 8 rotations or flips of a batch (t = 0..7, 0 = unchanged). Labels stay the same."""
    x = torch.rot90(x, k=t % 4, dims=(-2, -1))
    return torch.flip(x, dims=(-1,)) if t >= 4 else x


def combination(name):
    """Label vector of a combination written like "Center+Loc+Scratch"."""
    parts = name.split("+")
    assert all(part in DEFECTS for part in parts), f"unknown defect type in {name}"
    return torch.tensor([float(d in parts) for d in DEFECTS])


def hold_out(splits, names):
    """Removes these combinations from the training and validation maps; the test maps keep them."""
    held = torch.stack([combination(n) for n in names])
    for part in ["train", "val"]:
        maps, labels = splits[part]
        seen = ~(labels[:, None, :] == held[None].to(labels.device)).all(-1).any(1)
        splits[part] = (maps[seen], labels[seen])
    print(f"held out {len(names)} combinations: train {len(splits['train'][0])} | val {len(splits['val'][0])} maps")
    return splits
