#!/usr/bin/env python3
"""Converts WM-811K (LSWMD.pkl) into the MixedWM38 format, so the other scripts run on it unchanged.

arr_0: maps resized to 52x52 (0 = no die, 1 = pass, 2 = fail); arr_1: the 8 defect labels (all 0 for none);
split: 0/1/2 = train/val/test (about 72/8/20), by lot, with lots that share an identical map kept together;
lot, group, size: each map's lot, lot group and size in dies before resizing.
Keeps every labelled defect map and a random share of the none maps.

    python prepare_wm811k.py --pkl LSWMD.pkl --out wm811k.npz
With --resize max, each position keeps the highest code of the dies it covers, so no failing die is lost.
"""
import argparse

import numpy as np
import pandas as pd
from pandas.compat import pickle_compat
from PIL import Image
from sklearn.model_selection import StratifiedGroupKFold

from data import DEFECTS, SPLIT_SEED


class OldPandas(pickle_compat.Unpickler):
    """LSWMD.pkl was saved with pandas 0.19, whose index classes lived in pandas.indexes."""
    def find_class(self, module, name):
        return super().find_class(module.replace("pandas.indexes.", "pandas.core.indexes."), name)


def read_lswmd(path):
    try:
        return pd.read_pickle(path)
    except (ImportError, AttributeError, TypeError):  # newer pandas moved the old classes
        with open(path, "rb") as f:
            return OldPandas(f).load()


def label_of(failure_type):
    """The failure type is a nested array, e.g. [['Center']], or empty for an unlabelled map."""
    values = np.asarray(failure_type, dtype=object).ravel()
    return values[0] if values.size else None


def resize(wafer):
    """Nearest-neighbour resize to 52 x 52, so every die stays 0, 1 or 2."""
    image = Image.fromarray(np.asarray(wafer, dtype=np.uint8))
    return np.array(image.resize((52, 52), Image.Resampling.NEAREST))


def resize_keep_fails(wafer):
    """Resize to 52x52 keeping the highest code (2 = fail) of the dies each position covers; small maps as nearest."""
    w = np.asarray(wafer, dtype=np.uint8)
    rows = (np.arange(52) * w.shape[0] / 52).astype(int)  # first source row of each new row
    cols = (np.arange(52) * w.shape[1] / 52).astype(int)
    return np.maximum.reduceat(np.maximum.reduceat(w, rows, axis=0), cols, axis=1)


p = argparse.ArgumentParser(description="Convert WM-811K to the MixedWM38 format")
p.add_argument("--pkl", default="LSWMD.pkl", help="Path to LSWMD.pkl")
p.add_argument("--out", default="wm811k.npz", help="Where to save the converted maps")
p.add_argument("--none-share", type=float, default=0.1, help="Share of the 'none' maps to keep")
p.add_argument("--seed", type=int, default=SPLIT_SEED, help="Seed for the 'none' sample and the split")
p.add_argument("--resize", default="nearest", choices=["nearest", "max"], help="How maps are resized to 52 x 52")
args = p.parse_args()

df = read_lswmd(args.pkl)
df["label"] = [label_of(t) for t in df["failureType"]]
df = df[df["label"].notna()]
print(f"{len(df)} labelled maps")
assert set(df["label"]) <= set(DEFECTS) | {"none"}, "unexpected failure type"

rng = np.random.default_rng(args.seed)
keep = (df["label"] != "none").to_numpy() | (rng.random(len(df)) < args.none_share)
df = df[keep].reset_index(drop=True)

maps = np.stack([resize(w) for w in df["waferMap"]])
labels = np.array([[label == d for d in DEFECTS] for label in df["label"]], dtype=np.uint8)

# lots sharing an identical map form one group, so no map is in two splits (Tolani, 2026)
joined = {lot: lot for lot in df["lotName"]}
def group_of(lot):
    while joined[lot] != lot:
        lot = joined[lot]
    return lot
first_lot = {}
for lot, wafer in zip(df["lotName"], maps):
    first = first_lot.setdefault(wafer.tobytes(), lot)
    joined[group_of(lot)] = group_of(first)
groups = np.array([group_of(lot) for lot in df["lotName"]])
sizes = pd.Series(groups).value_counts()
print(f"{df['lotName'].nunique()} lots -> {len(sizes)} groups after joining lots that share a map; largest: {sizes.iloc[0]} maps")

# split by group, stratified by defect type: 20% test, then 10% of the rest for validation
kind = pd.factorize(df["label"])[0]
rest, test = next(StratifiedGroupKFold(5, shuffle=True, random_state=args.seed).split(kind, kind, groups))
_, val = next(StratifiedGroupKFold(10, shuffle=True, random_state=args.seed).split(rest, kind[rest], groups[rest]))
split = np.zeros(len(df), dtype=np.uint8)
split[test], split[rest[val]] = 2, 1

table = pd.crosstab(df["label"], pd.Series(split, name="split").map({0: "train", 1: "val", 2: "test"}))
print(table[["train", "val", "test"]])
assert (table > 0).all().all(), "a defect type is missing from one split: try another --seed"
if args.resize == "max":  # same split as with the nearest-neighbour maps
    maps = np.stack([resize_keep_fails(w) for w in df["waferMap"]])
size = np.array([np.shape(w) for w in df["waferMap"]])  # rows and columns of dies before resizing
np.savez_compressed(args.out, arr_0=maps, arr_1=labels, split=split, lot=pd.factorize(df["lotName"])[0],
                    group=pd.factorize(groups)[0], size=size)
print(f"saved {len(maps)} maps to {args.out}")
