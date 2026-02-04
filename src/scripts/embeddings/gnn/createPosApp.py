import pandas as pd
import numpy as np
import ast
import os
import sys
from pathlib import Path

# Configuration - local definitions for standalone execution
SCRIPT_DIR = Path(__file__).parent
PROJECT_ROOT = SCRIPT_DIR.parent.parent.parent

# Data paths
RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"
PROCESSED_DATA_DIR = PROJECT_ROOT / "data" / "processed"

RAW_INSTALLED_APPS = RAW_DATA_DIR / "installed_apps.csv"
RAW_RELATED_APPS = RAW_DATA_DIR / "related_apps.csv"
PROCESSED_ALL_APPS = PROCESSED_DATA_DIR / "all_apps.npy"
PROCESSED_TRAIN_POS_PARTS = PROCESSED_DATA_DIR / "train_pos_parts"

# GNN Configuration
GNN_CONFIG = {
    "recency_gamma": 0.8,
    "recency_decay": "exponential",
}

installed_path = RAW_INSTALLED_APPS
related_path = RAW_RELATED_APPS
all_apps = np.load(str(PROCESSED_ALL_APPS))
app2idx = {int(a): i for i, a in enumerate(all_apps)}

def parse_apps_safe(s):
    try:
        lst = ast.literal_eval(s)
        return [int(x) for x in lst]
    except Exception:
        s = str(s).strip().strip("[]")
        parts = [p.strip().strip("'").strip('"') for p in s.split(",") if p.strip()]
        return [int(x) for x in parts]

def compute_weight(dist, T, gamma, decay_type="exponential"):
    """محاسبه وزن بر اساس فاصله از آخر"""
    if decay_type == "exponential":
        # w = gamma^dist (فعلی)
        return gamma ** dist
    elif decay_type == "linear":
        # w = 1 - dist/T
        return max(0.0, 1.0 - dist / T)
    elif decay_type == "inverse":
        # w = 1/(1+dist)
        return 1.0 / (1.0 + dist)
    elif decay_type == "sigmoid":
        # w = sigmoid((T-dist)/T)
        x = (T - dist) / max(T, 1.0)
        return 1.0 / (1.0 + np.exp(-x))
    else:
        # default: exponential
        return gamma ** dist

def main():
    """Main function for creating position-based app training data"""
    # تنظیمات از config
    chunk_size = 50_000
    L = 10
    gamma = GNN_CONFIG["recency_gamma"]
    decay_type = GNN_CONFIG["recency_decay"]
    normalize_weights = True  # normalize weights در هر sequence

    out_dir = PROCESSED_TRAIN_POS_PARTS
    os.makedirs(str(out_dir), exist_ok=True)

    part = 0
    total_rows = 0
    weight_stats = {"min": float('inf'), "max": float('-inf'), "sum": 0.0, "count": 0}

    for chunk in pd.read_csv(installed_path, chunksize=chunk_size):
        user_ids = chunk["user_id"].values
        seqs = chunk["installed_apps"].astype(str).map(parse_apps_safe).values

        u_list = []
        pos_list = []
        w_list = []

        for u, seq in zip(user_ids, seqs):
            if not seq:
                continue
            tail = seq[-L:]
            T = len(tail)

            # محاسبه weights
            weights = []
            for t, app_id in enumerate(tail):
                dist = (T - 1) - t
                w = compute_weight(dist, T, gamma, decay_type)
                weights.append(w)

            # Normalize weights در هر sequence (اختیاری)
            if normalize_weights and len(weights) > 0:
                weight_sum = sum(weights)
                if weight_sum > 0:
                    weights = [w / weight_sum for w in weights]

            # اضافه کردن به lists
            for t, app_id in enumerate(tail):
                try:
                    pos_idx = app2idx[int(app_id)]
                    w = weights[t]

                    u_list.append(int(u))
                    pos_list.append(int(pos_idx))
                    w_list.append(float(w))

                    # جمع‌آوری statistics
                    weight_stats["min"] = min(weight_stats["min"], w)
                    weight_stats["max"] = max(weight_stats["max"], w)
                    weight_stats["sum"] += w
                    weight_stats["count"] += 1
                except (KeyError, ValueError):
                    # skip invalid app_id
                    continue

        if len(u_list) == 0:
            continue

        df_part = pd.DataFrame({
            "u": np.array(u_list, dtype=np.int32),
            "pos": np.array(pos_list, dtype=np.int32),
            "w": np.array(w_list, dtype=np.float32),
        })

        part_path = str(out_dir / f"part_{part:04d}.parquet")
        df_part.to_parquet(part_path, index=False)

        total_rows += len(df_part)
        print(f"wrote {part_path} rows={len(df_part)} total={total_rows}")

        part += 1

    # چاپ statistics
    if weight_stats["count"] > 0:
        mean_weight = weight_stats["sum"] / weight_stats["count"]
        print("\nWeight statistics:", flush=True)
        print("  Decay type: {}, Gamma: {}".format(decay_type, gamma), flush=True)
        print("  Min weight: {:.6f}".format(weight_stats["min"]), flush=True)
        print("  Max weight: {:.6f}".format(weight_stats["max"]), flush=True)
        print("  Mean weight: {:.6f}".format(mean_weight), flush=True)
        print("  Normalize per sequence: {}".format(normalize_weights), flush=True)

    print("DONE. parts:", part, "total_rows:", total_rows, flush=True)


if __name__ == "__main__":
    main()
