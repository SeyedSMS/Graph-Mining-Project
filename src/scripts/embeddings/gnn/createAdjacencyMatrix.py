import torch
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
from config import PROCESSED_TRAIN_POS_PARTS, PROCESSED_ALL_APPS, MODEL_A_NORM

# تنظیمات
device = "cuda" if torch.cuda.is_available() else "cpu"
parts = sorted(glob(str(PROCESSED_TRAIN_POS_PARTS / "*.parquet")))

num_users = 1_000_000
num_apps = len(np.load(str(PROCESSED_ALL_APPS)))
N = num_users + num_apps  # کل نودها (user + app)

# برای ساخت COO indices
row_idx = []
col_idx = []

total = 0
for p in parts:
    df = pd.read_parquet(p, columns=["u", "pos"])
    u = df["u"].values.astype(np.int64)
    a = df["pos"].values.astype(np.int64) + num_users  # shift app indices

    # یال‌های دوطرفه: u<->a
    row_idx.append(np.concatenate([u, a]))
    col_idx.append(np.concatenate([a, u]))

    total += len(df)
    print("loaded", os.path.basename(p), "rows=", len(df), "total_rows=", total)

row_idx = np.concatenate(row_idx)
col_idx = np.concatenate(col_idx)

# ساخت sparse adjacency (بدون وزن، فقط 1)
indices = torch.tensor(np.stack([row_idx, col_idx]), dtype=torch.long)
values = torch.ones(indices.shape[1], dtype=torch.float32)

A = torch.sparse_coo_tensor(indices, values, (N, N)).coalesce()

# degree
deg = torch.sparse.sum(A, dim=1).to_dense()  # (N,)
deg_inv_sqrt = torch.pow(deg, -0.5)
deg_inv_sqrt[torch.isinf(deg_inv_sqrt)] = 0.0

# normalize: D^{-1/2} A D^{-1/2}
r, c = A.indices()
v = A.values()
v_norm = deg_inv_sqrt[r] * v * deg_inv_sqrt[c]

A_norm = torch.sparse_coo_tensor(A.indices(), v_norm, (N, N)).coalesce().to(device)

print("A_norm ready:", A_norm.shape, "nnz:", A_norm._nnz())
torch.save(A_norm, str(MODEL_A_NORM))
print("saved", MODEL_A_NORM)
