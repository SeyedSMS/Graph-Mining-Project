import torch
import pandas as pd
import numpy as np
import os
from glob import glob
import sys
from pathlib import Path
from collections import defaultdict
import itertools

# Configuration - local definitions for standalone execution
SCRIPT_DIR = Path(__file__).parent
PROJECT_ROOT = SCRIPT_DIR.parent.parent.parent

# Data and model paths
RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"
PROCESSED_DATA_DIR = PROJECT_ROOT / "data" / "processed"
MODELS_DIR = PROJECT_ROOT / "models"

RAW_RELATED_APPS = RAW_DATA_DIR / "related_apps.csv"
PROCESSED_ALL_APPS = PROCESSED_DATA_DIR / "all_apps.npy"
PROCESSED_TRAIN_POS_PARTS = PROCESSED_DATA_DIR / "train_pos_parts"
MODEL_A_NORM_UA_AA = MODELS_DIR / "A_norm_ua_aa.pt"

# GNN Configuration
GNN_CONFIG = {
    "use_log_installs": True,
    "beta_index": 0.5,
    "alpha_aa": 0.5,
    "normalization_method": "symmetric_clipped",
    "normalization_epsilon": 1e-8,
}

# ---------------- تنظیمات محلی ----------------
device = "cuda" if torch.cuda.is_available() else "cpu"

installed_parts_dir = PROCESSED_TRAIN_POS_PARTS
related_path = RAW_RELATED_APPS

num_users = 1_000_000
all_apps = np.load(str(PROCESSED_ALL_APPS))
app2idx = {int(a): i for i, a in enumerate(all_apps)}
num_apps = len(all_apps)
N = num_users + num_apps

# وزن‌دهی app-app از config
use_log = GNN_CONFIG["use_log_installs"]
beta_index = GNN_CONFIG["beta_index"]
alpha_aa = GNN_CONFIG["alpha_aa"]
normalization_method = GNN_CONFIG["normalization_method"]
normalization_epsilon = GNN_CONFIG["normalization_epsilon"]

print("N:", N, "num_users:", num_users, "num_apps:", num_apps, "device:", device, flush=True)
print("Config: alpha_aa={}, beta_index={}, norm_method={}".format(
    alpha_aa, beta_index, normalization_method), flush=True)

# ---------------- 1) جمع کردن یال‌های user-app (وزن recency) ----------------
parts = sorted(glob(str(installed_parts_dir / "*.parquet")))

# استفاده از dictionary برای aggregate کردن duplicate edges
edge_dict = defaultdict(float)

total = 0
for p in parts:
    df = pd.read_parquet(p, columns=["u", "pos", "w"])
    u = df["u"].values.astype(np.int64)
    a = (df["pos"].values.astype(np.int64) + num_users)  # shift app indices
    w = df["w"].values.astype(np.float32)

    # دوطرفه و aggregate
    for i in range(len(u)):
        # u -> a
        edge_dict[(u[i], a[i])] += w[i]
        # a -> u
        edge_dict[(a[i], u[i])] += w[i]

    total += len(df)
    print("UA loaded", os.path.basename(p), "rows=", len(df), "total_rows=", total, flush=True)

print("UA edges prepared (unique edges):", len(edge_dict), flush=True)

# ---------------- 2) جمع کردن یال‌های app-app از Related_apps.csv ----------------
rel = pd.read_csv(related_path)

src = rel["src_app_id"].values
dst = rel["dst_app_id"].values
idx = rel["index"].values
inst = rel["installs"].values

# وزن پایه با بهبودهای علمی
if use_log:
    w_aa = np.log1p(inst.astype(np.float32))
else:
    w_aa = inst.astype(np.float32)

# بهبود وزن‌دهی جایگاه با استفاده از تابع sigmoid برای smoother decay
idx_norm = idx.astype(np.float32) / np.max(idx) if np.max(idx) > 0 else idx.astype(np.float32)
position_weight = 1.0 / (1.0 + np.exp(beta_index * (idx_norm - 0.5)))  # sigmoid-based decay
w_aa = w_aa * position_weight

# اضافه کردن normalization برای جلوگیری از وزن‌های خیلی بزرگ
w_aa = w_aa / (np.max(w_aa) + 1e-8)  # normalize to [0, 1]

# ضریب کلی با تنظیم بهتر
w_aa = alpha_aa * w_aa

# اضافه کردن minimum threshold برای edge weights
min_weight_threshold = 1e-6
w_aa = np.maximum(w_aa, min_weight_threshold)

# map به pos index (فقط اپ‌هایی که در all_apps هستن)
src_m = np.array([app2idx.get(int(x), -1) for x in src], dtype=np.int64)
dst_m = np.array([app2idx.get(int(x), -1) for x in dst], dtype=np.int64)

mask = (src_m >= 0) & (dst_m >= 0)
src_m = src_m[mask]
dst_m = dst_m[mask]
w_aa = w_aa[mask].astype(np.float32)

# shift به فضای نودها
src_n = src_m + num_users
dst_n = dst_m + num_users

# برای LightGCN بهتره undirected کنیم: i<->j و aggregate
for i in range(len(src_n)):
    edge_dict[(src_n[i], dst_n[i])] += w_aa[i]
    edge_dict[(dst_n[i], src_n[i])] += w_aa[i]

print("AA edges kept:", len(w_aa), " (after filtering)", flush=True)
print("Total unique edges (UA+AA):", len(edge_dict), flush=True)

# ---------------- 3) Enhanced sparse A construction ----------------
# تبدیل dictionary به arrays
row_idx = np.array([k[0] for k in edge_dict.keys()], dtype=np.int64)
col_idx = np.array([k[1] for k in edge_dict.keys()], dtype=np.int64)
vals = np.array([v for v in edge_dict.values()], dtype=np.float32)

# Enhanced preprocessing of edge weights
# Remove self-loops if they exist (though they shouldn't in this bipartite setup)
valid_edges = row_idx != col_idx
if not np.all(valid_edges):
    print(f"Removing {np.sum(~valid_edges)} self-loops", flush=True)
    row_idx = row_idx[valid_edges]
    col_idx = col_idx[valid_edges]
    vals = vals[valid_edges]

# Enhanced NaN and Inf handling with statistical clipping
if np.any(np.isnan(vals)) or np.any(np.isinf(vals)):
    print("WARNING: Found NaN or Inf in edge weights!", flush=True)
    vals = np.nan_to_num(vals, nan=0.0, posinf=np.percentile(vals[~np.isinf(vals)], 99),
                         neginf=np.percentile(vals[~np.isinf(vals)], 1))

# Statistical outlier removal using IQR method
if len(vals) > 100:
    q75, q25 = np.percentile(vals, [75, 25])
    iqr = q75 - q25
    upper_bound = q75 + 3 * iqr  # More lenient than 1.5*IQR
    lower_bound = max(0, q25 - 1.5 * iqr)  # Don't go below 0
    outlier_mask = (vals > upper_bound) | (vals < lower_bound)
    if np.any(outlier_mask):
        print(f"Clipping {np.sum(outlier_mask)} outlier edge weights", flush=True)
        vals = np.clip(vals, lower_bound, upper_bound)

# Normalize edge weights to improve numerical stability
vals_sum = np.sum(vals)
if vals_sum > 0:
    vals = vals / vals_sum * len(vals)  # Preserve total weight while normalizing scale

indices = torch.tensor(np.stack([row_idx, col_idx]), dtype=torch.long)
values = torch.tensor(vals, dtype=torch.float32)

A = torch.sparse_coo_tensor(indices, values, (N, N)).coalesce()

# degree وزن‌دار
deg = torch.sparse.sum(A, dim=1).to_dense()
deg = torch.clamp(deg, min=normalization_epsilon)  # جلوگیری از division by zero

# Enhanced graph statistics computation
isolated_nodes = (deg < normalization_epsilon).sum().item()
connected_nodes = N - isolated_nodes
mean_degree = deg.mean().item()
max_degree = deg.max().item()
min_degree = deg[deg > normalization_epsilon].min().item() if isolated_nodes < N else 0.0
std_degree = deg[deg > normalization_epsilon].std().item() if isolated_nodes < N else 0.0

# Degree distribution analysis
degree_counts = torch.bincount(deg.long(), minlength=0)
max_degree_for_hist = min(50, max_degree)  # Cap for histogram
degree_hist = torch.bincount(torch.clamp(deg.long(), 0, max_degree_for_hist), minlength=max_degree_for_hist+1)

# Edge weight statistics
edge_weights = A.values()
mean_edge_weight = edge_weights.mean().item()
std_edge_weight = edge_weights.std().item()
min_edge_weight = edge_weights.min().item()
max_edge_weight = edge_weights.max().item()

print("Enhanced Graph Statistics:", flush=True)
print("  Total nodes:", N, flush=True)
print("  Isolated nodes:", isolated_nodes, f"({isolated_nodes/N*100:.2f}%)", flush=True)
print("  Connected nodes:", connected_nodes, f"({connected_nodes/N*100:.2f}%)", flush=True)
print("  Edges (nnz):", A._nnz(), flush=True)
print("  Sparsity: {:.6f}%".format((1 - A._nnz() / (N * N)) * 100), flush=True)
print("  Average degree: {:.4f} ± {:.4f}".format(mean_degree, std_degree), flush=True)
print("  Degree range: [{:.1f}, {:.1f}]".format(min_degree, max_degree), flush=True)
print("  Edge weight stats: mean={:.6f}, std={:.6f}, range=[{:.6f}, {:.6f}]".format(
    mean_edge_weight, std_edge_weight, min_edge_weight, max_edge_weight), flush=True)

# Power-law analysis (basic)
if connected_nodes > 10:
    sorted_degrees = torch.sort(deg[deg > normalization_epsilon], descending=True)[0]
    if len(sorted_degrees) > 10:
        # Check if top 10% have disproportionately high degrees
        top_10_pct = sorted_degrees[:len(sorted_degrees)//10]
        bottom_90_pct = sorted_degrees[len(sorted_degrees)//10:]
        power_law_ratio = top_10_pct.mean().item() / (bottom_90_pct.mean().item() + 1e-8)
        print("  Power-law indicator: {:.2f} (higher = more skewed)".format(power_law_ratio), flush=True)

# Enhanced normalization with better numerical stability
if normalization_method == "symmetric":
    # D^{-1/2} A D^{-1/2} (استاندارد LightGCN) with improved stability
    deg_inv_sqrt = torch.pow(deg + normalization_epsilon, -0.5)  # Add epsilon to avoid zero division
    deg_inv_sqrt[deg < normalization_epsilon] = 0.0  # isolated nodes

    r, c = A.indices()
    v = A.values()
    v_norm = deg_inv_sqrt[r] * v * deg_inv_sqrt[c]

elif normalization_method == "symmetric_clipped":
    # Clipped symmetric normalization for very sparse graphs
    deg_clipped = torch.clamp(deg, min=normalization_epsilon, max=torch.quantile(deg[deg > 0], 0.95))
    deg_inv_sqrt = torch.pow(deg_clipped, -0.5)

    r, c = A.indices()
    v = A.values()
    v_norm = deg_inv_sqrt[r] * v * deg_inv_sqrt[c]

elif normalization_method == "row":
    # D^{-1} A (row normalization) with stability improvements
    deg_inv = torch.clamp(1.0 / (deg + normalization_epsilon), max=1e3)  # Prevent extremely large values
    deg_inv[deg < normalization_epsilon] = 0.0

    r, c = A.indices()
    v = A.values()
    v_norm = deg_inv[r] * v

elif normalization_method == "column":
    # A D^{-1} (column normalization) with stability improvements
    deg_inv = torch.clamp(1.0 / (deg + normalization_epsilon), max=1e3)
    deg_inv[deg < normalization_epsilon] = 0.0

    r, c = A.indices()
    v = A.values()
    v_norm = v * deg_inv[c]

elif normalization_method == "rw_symmetric":
    # Random walk symmetric normalization: D^{-1/2} (D^{-1/2} A D^{-1/2})
    deg_inv_sqrt = torch.pow(deg + normalization_epsilon, -0.5)
    deg_inv_sqrt[deg < normalization_epsilon] = 0.0

    # First normalize
    r, c = A.indices()
    v = A.values()
    v_temp = deg_inv_sqrt[r] * v * deg_inv_sqrt[c]

    # Create normalized adjacency
    A_norm_temp = torch.sparse_coo_tensor(A.indices(), v_temp, (N, N)).coalesce()

    # Apply random walk: D^{-1/2} A_norm D^{-1/2} again
    v_norm = deg_inv_sqrt[r] * v_temp * deg_inv_sqrt[c]

else:
    raise ValueError(f"Unknown normalization method: {normalization_method}")

# چک کردن برای NaN و Inf در normalized values
if torch.any(torch.isnan(v_norm)) or torch.any(torch.isinf(v_norm)):
    print("WARNING: Found NaN or Inf in normalized values!", flush=True)
    v_norm = torch.nan_to_num(v_norm, nan=0.0, posinf=1.0, neginf=0.0)

A_norm = torch.sparse_coo_tensor(A.indices(), v_norm, (N, N)).coalesce().to(device)



def main():
    """Main function for building LightGCN adjacency matrix"""
    # تنظیمات از config
    device = "cuda" if torch.cuda.is_available() else "cpu"

    installed_parts_dir = PROCESSED_TRAIN_POS_PARTS
    related_path = RAW_RELATED_APPS

    num_users = 1_000_000
    all_apps = np.load(PROCESSED_ALL_APPS)
    app2idx = {int(a): i for i, a in enumerate(all_apps)}
    num_apps = len(all_apps)
    N = num_users + num_apps

    # وزن‌دهی app-app از config
    use_log = GNN_CONFIG["use_log_installs"]
    beta_index = GNN_CONFIG["beta_index"]
    alpha_aa = GNN_CONFIG["alpha_aa"]
    normalization_method = GNN_CONFIG["normalization_method"]
    normalization_epsilon = GNN_CONFIG["normalization_epsilon"]

    print("N:", N, "num_users:", num_users, "num_apps:", num_apps, "device:", device, flush=True)
    print("Config: alpha_aa={}, beta_index={}, norm_method={}".format(
        alpha_aa, beta_index, normalization_method), flush=True)

    # ---------------- 1) جمع کردن یال‌های user-app (وزن recency) ----------------
    parts = sorted(glob(str(installed_parts_dir / "*.parquet")))

    # استفاده از dictionary برای aggregate کردن duplicate edges
    edge_dict = defaultdict(float)

    total = 0
    for p in parts:
        df = pd.read_parquet(p, columns=["u", "pos", "w"])
        u = df["u"].values.astype(np.int64)
        a = (df["pos"].values.astype(np.int64) + num_users)  # shift app indices
        w = df["w"].values.astype(np.float32)

        # دوطرفه و aggregate
        for i in range(len(u)):
            # u -> a
            edge_dict[(u[i], a[i])] += w[i]
            # a -> u
            edge_dict[(a[i], u[i])] += w[i]

        total += len(df)
        print("UA loaded", os.path.basename(p), "rows=", len(df), "total_rows=", total, flush=True)

    print("UA edges prepared (unique edges):", len(edge_dict), flush=True)

    # ---------------- 2) جمع کردن یال‌های app-app از Related_apps.csv ----------------
    rel = pd.read_csv(related_path)

    src = rel["src_app_id"].values
    dst = rel["dst_app_id"].values
    idx = rel["index"].values
    inst = rel["installs"].values

    # وزن پایه
    if use_log:
        w_aa = np.log1p(inst.astype(np.float32))
    else:
        w_aa = inst.astype(np.float32)

    # اثر جایگاه (index)
    w_aa = w_aa / ((1.0 + idx.astype(np.float32)) ** beta_index)

    # ضریب کلی
    w_aa = alpha_aa * w_aa

    # map به pos index (فقط اپ‌هایی که در all_apps هستن)
    src_m = np.array([app2idx.get(int(x), -1) for x in src], dtype=np.int64)
    dst_m = np.array([app2idx.get(int(x), -1) for x in dst], dtype=np.int64)

    mask = (src_m >= 0) & (dst_m >= 0)
    src_m = src_m[mask]
    dst_m = dst_m[mask]
    w_aa = w_aa[mask].astype(np.float32)

    # shift به فضای نودها
    src_n = src_m + num_users
    dst_n = dst_m + num_users

    # برای LightGCN بهتره undirected کنیم: i<->j و aggregate
    for i in range(len(src_n)):
        edge_dict[(src_n[i], dst_n[i])] += w_aa[i]
        edge_dict[(dst_n[i], src_n[i])] += w_aa[i]

    print("AA edges kept:", len(w_aa), " (after filtering)", flush=True)
    print("Total unique edges (UA+AA):", len(edge_dict), flush=True)

    # ---------------- 3) ساخت sparse A و نرمال‌سازی ----------------
    print("Converting edge dictionary to sparse tensor...", flush=True)

    # Memory-efficient conversion: process in chunks to avoid MemoryError
    num_edges = len(edge_dict)
    chunk_size = 1000000  # Process 1M edges at a time

    if num_edges > chunk_size:
        print(f"Processing {num_edges} edges in chunks of {chunk_size}...", flush=True)

        # Create lists to collect all data
        all_row_idx = []
        all_col_idx = []
        all_vals = []

        # Use itertools.islice for memory efficiency
        import itertools
        edge_items = iter(edge_dict.items())

        for chunk_idx in range(0, num_edges, chunk_size):
            chunk = list(itertools.islice(edge_items, chunk_size))
            if not chunk:
                break

            chunk_row = [k[0] for k, v in chunk]
            chunk_col = [k[1] for k, v in chunk]
            chunk_vals = [v for k, v in chunk]

            all_row_idx.extend(chunk_row)
            all_col_idx.extend(chunk_col)
            all_vals.extend(chunk_vals)

            print(f"  Processed chunk {i//chunk_size + 1}/{(num_edges + chunk_size - 1)//chunk_size}", flush=True)

        # Convert to numpy arrays with smaller dtypes
        row_idx = np.array(all_row_idx, dtype=np.int32)  # int32 instead of int64
        col_idx = np.array(all_col_idx, dtype=np.int32)
        vals = np.array(all_vals, dtype=np.float32)

    else:
        # For smaller graphs, use memory-efficient method
        print("Processing edges directly...", flush=True)
        # Use generator expressions instead of list comprehensions to save memory
        row_idx = np.fromiter((k[0] for k in edge_dict.keys()), dtype=np.int32, count=len(edge_dict))
        col_idx = np.fromiter((k[1] for k in edge_dict.keys()), dtype=np.int32, count=len(edge_dict))
        vals = np.fromiter(edge_dict.values(), dtype=np.float32, count=len(edge_dict))

    # چک کردن برای NaN و Inf
    if np.any(np.isnan(vals)) or np.any(np.isinf(vals)):
        print("WARNING: Found NaN or Inf in edge weights!", flush=True)
        vals = np.nan_to_num(vals, nan=0.0, posinf=1e6, neginf=0.0)

    print("Creating torch sparse tensor...", flush=True)
    # Use int64 for indices (required by torch.sparse_coo_tensor) but create more efficiently
    indices = torch.tensor(np.stack([row_idx.astype(np.int64), col_idx.astype(np.int64)]), dtype=torch.long)
    values = torch.tensor(vals, dtype=torch.float32)

    # Clear numpy arrays to free memory
    del row_idx, col_idx, vals
    import gc
    gc.collect()

    print("Creating sparse adjacency matrix...", flush=True)
    A = torch.sparse_coo_tensor(indices, values, (N, N)).coalesce()

    # Clear indices and values to free memory
    del indices, values
    gc.collect()

    # degree وزن‌دار
    deg = torch.sparse.sum(A, dim=1).to_dense()
    deg = torch.clamp(deg, min=normalization_epsilon)  # جلوگیری از division by zero

    # محاسبه statistics
    isolated_nodes = (deg < normalization_epsilon).sum().item()
    mean_degree = deg.mean().item()
    max_degree = deg.max().item()
    min_degree = deg[deg > normalization_epsilon].min().item() if isolated_nodes < N else 0.0

    print("Graph statistics:", flush=True)
    print("  Isolated nodes:", isolated_nodes, flush=True)
    print("  Mean degree: {:.4f}".format(mean_degree), flush=True)
    print("  Min degree (non-zero): {:.4f}".format(min_degree), flush=True)
    print("  Max degree: {:.4f}".format(max_degree), flush=True)
    print("  Sparsity: {:.6f}%".format((1 - A._nnz() / (N * N)) * 100), flush=True)

    # Normalization
    if normalization_method == "symmetric":
        # D^{-1/2} A D^{-1/2} (استاندارد LightGCN)
        deg_inv_sqrt = torch.pow(deg, -0.5)
        deg_inv_sqrt[deg < normalization_epsilon] = 0.0  # isolated nodes

        r, c = A.indices()
        v = A.values()
        v_norm = deg_inv_sqrt[r] * v * deg_inv_sqrt[c]

    elif normalization_method == "symmetric_clipped":
        # Clipped symmetric normalization for very sparse graphs
        deg_clipped = torch.clamp(deg, min=normalization_epsilon, max=torch.quantile(deg[deg > 0], 0.95))
        deg_inv_sqrt = torch.pow(deg_clipped, -0.5)

        r, c = A.indices()
        v = A.values()
        v_norm = deg_inv_sqrt[r] * v * deg_inv_sqrt[c]

    elif normalization_method == "row":
        # D^{-1} A (row normalization)
        deg_inv = 1.0 / deg
        deg_inv[deg < normalization_epsilon] = 0.0

        r, c = A.indices()
        v = A.values()
        v_norm = deg_inv[r] * v

    elif normalization_method == "column":
        # A D^{-1} (column normalization)
        deg_inv = 1.0 / deg
        deg_inv[deg < normalization_epsilon] = 0.0

        r, c = A.indices()
        v = A.values()
        v_norm = v * deg_inv[c]

    elif normalization_method == "rw_symmetric":
        # Random walk symmetric normalization: D^{-1/2} (D^{-1/2} A D^{-1/2})
        deg_inv_sqrt = torch.pow(deg + normalization_epsilon, -0.5)
        deg_inv_sqrt[deg < normalization_epsilon] = 0.0

        # First normalize
        r, c = A.indices()
        v = A.values()
        v_temp = deg_inv_sqrt[r] * v * deg_inv_sqrt[c]

        # Create normalized adjacency
        A_norm_temp = torch.sparse_coo_tensor(A.indices(), v_temp, (N, N)).coalesce()

        # Apply random walk: D^{-1/2} A_norm D^{-1/2} again
        v_norm = deg_inv_sqrt[r] * v_temp * deg_inv_sqrt[c]

    else:
        raise ValueError(f"Unknown normalization method: {normalization_method}")

    # چک کردن برای NaN و Inf در normalized values
    if torch.any(torch.isnan(v_norm)) or torch.any(torch.isinf(v_norm)):
        print("WARNING: Found NaN or Inf in normalized values!", flush=True)
        v_norm = torch.nan_to_num(v_norm, nan=0.0, posinf=1.0, neginf=0.0)

    A_norm = torch.sparse_coo_tensor(A.indices(), v_norm, (N, N)).coalesce().to(device)

    print("A_norm (UA+AA) ready:", A_norm.shape, "nnz:", int(A_norm._nnz()), flush=True)
    print("Normalized weight stats: min={:.6f}, max={:.6f}, mean={:.6f}".format(
        float(v_norm.min()), float(v_norm.max()), float(v_norm.mean())), flush=True)

    torch.save(A_norm, str(MODEL_A_NORM_UA_AA))
    print("saved", MODEL_A_NORM_UA_AA, flush=True)


if __name__ == "__main__":
    main()
