import pandas as pd
import numpy as np
import os
from glob import glob
import sys
from pathlib import Path

# Add project root to path for imports
project_root = Path(__file__).parent.parent.parent.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))
from config import PROCESSED_TRAIN_POS_PARTS, PROCESSED_ALL_APPS, PROCESSED_NEG_PROBS, GNN_CONFIG

parts = sorted(glob(str(PROCESSED_TRAIN_POS_PARTS / "*.parquet")))

num_apps = len(np.load(str(PROCESSED_ALL_APPS)))
app_counts = np.zeros(num_apps, dtype=np.int64)

total = 0
for p in parts:
    df = pd.read_parquet(p, columns=["pos"])
    vals = df["pos"].values
    # count occurrences
    c = np.bincount(vals, minlength=num_apps)
    app_counts += c
    total += len(df)
    print("read", os.path.basename(p), "rows=", len(df), "total=", total)

# استفاده از config
pow_ = GNN_CONFIG["negative_sampling_power"]
temperature = GNN_CONFIG["negative_sampling_temperature"]
min_count = GNN_CONFIG["min_count_threshold"]

# فیلتر کردن rare items
app_counts_filtered = app_counts.copy()
app_counts_filtered[app_counts < min_count] = 0

# probability proportional to count^power (مثل word2vec)
# با temperature برای smoothing
probs = (app_counts_filtered.astype(np.float64) ** pow_)

# اعمال temperature: probs^(1/temperature)
if temperature != 1.0:
    probs = np.power(probs + 1e-10, 1.0 / temperature)

# Normalize
probs_sum = probs.sum()
if probs_sum > 0:
    probs /= probs_sum
else:
    # fallback: uniform distribution
    probs = np.ones(num_apps, dtype=np.float64) / num_apps
    print("WARNING: All probabilities zero, using uniform distribution", flush=True)

# چک کردن برای NaN و Inf
if np.any(np.isnan(probs)) or np.any(np.isinf(probs)):
    print("WARNING: Found NaN or Inf in probabilities!", flush=True)
    probs = np.nan_to_num(probs, nan=0.0, posinf=1.0, neginf=0.0)
    probs /= probs.sum()

# Statistics
non_zero_count = (probs > 0).sum()
max_prob_idx = int(probs.argmax())
max_prob = float(probs.max())
mean_prob = float(probs[probs > 0].mean()) if non_zero_count > 0 else 0.0

print("Negative sampling statistics:", flush=True)
print("  Power: {}, Temperature: {}, Min count: {}".format(pow_, temperature, min_count), flush=True)
print("  Non-zero probabilities: {} / {}".format(non_zero_count, num_apps), flush=True)
print("  Most popular app idx: {}, prob: {:.6f}".format(max_prob_idx, max_prob), flush=True)
print("  Mean prob (non-zero): {:.6f}".format(mean_prob), flush=True)

np.save(str(PROCESSED_NEG_PROBS), probs.astype(np.float32))
print("saved", PROCESSED_NEG_PROBS, flush=True)
