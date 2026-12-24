"""Step 10: time per wafer of the final model, one view and 8 views, on a 2-core CPU with random maps (timing does
not depend on the weights). Writes out/timing.csv."""
import os
import sys
import time

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))  # model.py
from evaluate import predict  # noqa: E402
from model import WaferNet  # noqa: E402

from common import OUT  # noqa: E402

torch.manual_seed(0)
maps = torch.randint(0, 3, (1024, 1, 52, 52)).float()
model = WaferNet().eval()
predict(model, maps[:64], tta=True)  # warm-up


def ms_per_wafer(batch, tta, repeats=3):
    times = []
    for _ in range(repeats):
        start = time.perf_counter()
        predict(model, batch, tta=tta, batch_size=len(batch))
        times.append(time.perf_counter() - start)
    return 1000 * float(np.median(times)) / len(batch)


rows = []
for name, batch in [("batch of 1024 wafers", maps), ("one wafer at a time", maps[:1])]:
    for tta, views in [(False, "1 view"), (True, "8 turned views")]:
        rows.append({"Setting": name, "Views": views, "ms per wafer": round(ms_per_wafer(batch, tta), 2)})
table = pd.DataFrame(rows)
table["wafers per second"] = (1000 / table["ms per wafer"]).round(0)
table.to_csv(os.path.join(OUT, "timing.csv"), index=False)
print(f"CPU: {torch.get_num_threads()} threads, torch {torch.__version__}")
print(table.to_string(index=False))
