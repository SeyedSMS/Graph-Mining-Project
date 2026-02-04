import torch
import numpy as np
import sys
from pathlib import Path

# Add project root to path for imports
project_root = Path(__file__).parent.parent.parent.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))
from config import PROCESSED_ALL_APPS, MODEL_A_NORM_UA_AA

num_users = 1_000_000
all_apps = np.load(str(PROCESSED_ALL_APPS))
A = torch.load(str(MODEL_A_NORM_UA_AA), map_location="cpu").coalesce()
rows, cols = A.indices()
vals = A.values()

def node_label(idx: int):
    if idx < num_users:
        return f"user({idx})"
    pos = idx - num_users
    return f"app(pos={pos}, app_id={int(all_apps[pos])})"

def show_app_app_neighbors(app_pos: int, topk: int = 20):
    row_id = num_users + app_pos
    mask = (rows == row_id)
    c = cols[mask]
    v = vals[mask]

    # فقط همسایه‌های app
    mask_app = (c >= num_users)
    c = c[mask_app]
    v = v[mask_app]

    if c.numel() == 0:
        print("NO app-app neighbors for", node_label(row_id))
        return

    order = torch.argsort(v, descending=True)
    c = c[order]
    v = v[order]

    print("\nAPP-APP neighbors of", node_label(row_id), "count:", c.numel())
    for i in range(min(topk, c.numel())):
        col_id = int(c[i])
        print(f"{i+1:02d}) {node_label(col_id)}  A_norm={float(v[i]):.6g}")

# تست برای app 59
show_app_app_neighbors(59, topk=20)

# تست برای app 0 هم
show_app_app_neighbors(0, topk=20)
