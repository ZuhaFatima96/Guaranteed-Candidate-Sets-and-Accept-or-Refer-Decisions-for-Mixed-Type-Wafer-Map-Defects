"""Step 13: six real WM-811K test maps for the examples figure, with the 99% candidate set and the accept decision
(error <= 1%) calibrated on the other half of the test maps; each is the first map of its kind in a seeded
random order. Writes example_maps.npz and example_maps.json to the paper's figures/data folder."""
import json
import os

import numpy as np
from scipy.special import softmax

from common import OUT, WM
from step6_accept import choose_threshold

DATASET = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "wm811k.npz")  # from prepare_wm811k.py
DEFECTS = ["Center", "Donut", "Edge-Loc", "Edge-Ring", "Loc", "Near-full", "Scratch", "Random"]  # as in data.py
ALPHA, TARGET = 0.01, 0.01  # 99% candidate sets; accept with error <= 1%

data = np.load(DATASET)
test, train = np.flatnonzero(data["split"] == 2), np.flatnonzero(data["split"] == 0)
maps, labels = data["arr_0"][test], data["arr_1"][test]
saved = np.load(os.path.join(WM, "runs", "aug_s0", "probs_tta.npz"))  # final model, seed 0, 8 views
assert (saved["labels"] == labels).all(), "probabilities are not in the test-map order"
probs = np.clip(saved["probs"].astype(np.float64), 1e-6, 1 - 1e-6)

V = np.unique(data["arr_1"][train], axis=0).astype(np.float64)  # the 9 label sets of WM-811K
P = softmax(np.log(probs) @ V.T + np.log(1 - probs) @ (1 - V).T, axis=1)  # probability of each label set
true = np.array([np.flatnonzero((V == row).all(1))[0] for row in labels])
top, conf = P.argmax(1), P.max(1)
wrong = top != true


def name(k):
    return DEFECTS[int(np.flatnonzero(V[k])[0])] if V[k].any() else "None"


order = np.random.default_rng(7).permutation(len(P))
cal, rest = order[: len(P) // 2], order[len(P) // 2:]
scores = np.sort(1 - P[cal, true[cal]])
q_hat = scores[int(np.ceil((len(cal) + 1) * (1 - ALPHA))) - 1]
t_hat = choose_threshold(conf[cal], wrong[cal], TARGET)
in_set = P >= 1 - q_hat
in_set[np.arange(len(P)), top] = True
accepted = conf >= t_hat
size = in_set.sum(1)
print(f"q_hat {q_hat:.4f} (sets keep P >= {1 - q_hat:.4f}), t_hat {t_hat:.4f}")
print(f"checking half: covered {100 * in_set[rest, true[rest]].mean():.2f}%, accepted {100 * accepted[rest].mean():.1f}%,"
      f" error among accepted {100 * wrong[rest][accepted[rest]].mean():.2f}%")

kinds = [  # (what the example shows, which maps qualify)
    ("accepted, right", lambda i: accepted[i] and not wrong[i] and size[i] == 1 and name(true[i]) == "Edge-Ring"),
    ("accepted, right", lambda i: accepted[i] and not wrong[i] and size[i] == 1 and name(true[i]) == "Center"),
    ("accepted, right", lambda i: accepted[i] and not wrong[i] and size[i] == 1 and name(true[i]) == "Donut"),
    ("referred, top answer right", lambda i: not accepted[i] and not wrong[i] and size[i] >= 2 and name(true[i]) == "Loc"),
    ("referred, top answer wrong, true one in the set",
     lambda i: not accepted[i] and wrong[i] and in_set[i, true[i]] and name(true[i]) == "Scratch"),
    ("accepted, but wrong (rare)", lambda i: accepted[i] and wrong[i]),
]
examples, chosen = [], []
for kind, ok in kinds:
    i = next(int(i) for i in rest if ok(i) and i not in chosen)
    chosen.append(i)
    members = sorted(np.flatnonzero(in_set[i]), key=lambda k: -P[i, k])
    examples.append({"kind": kind, "test_index": i, "true": name(true[i]), "top": name(top[i]),
                     "confidence": round(float(conf[i]), 4), "accepted": bool(accepted[i]),
                     "set": [[name(k), round(float(P[i, k]), 3)] for k in members]})
    print(examples[-1])
np.savez_compressed(os.path.join(OUT, "example_maps.npz"), maps=maps[chosen])
with open(os.path.join(OUT, "example_maps.json"), "w") as f:
    json.dump({"model": "final model (rotation/flip training), seed 0, 8 views, WM-811K test maps",
               "candidate_set": "99% coverage target", "accept_rule": "error <= 1% with 95% confidence",
               "q_hat": round(float(q_hat), 4), "t_hat": round(float(t_hat), 4), "examples": examples}, f, indent=1)
