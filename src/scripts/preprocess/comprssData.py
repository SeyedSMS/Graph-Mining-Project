import numpy as np
import pandas as pd
import sys
from pathlib import Path

# Add project root to path for imports
project_root = Path(__file__).parent.parent.parent.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))
from config import RAW_INSTALLED_APPS, PROCESSED_CACHE

IN_CSV = RAW_INSTALLED_APPS
OUT_NPZ = PROCESSED_CACHE
CHUNK = 50000

def parse_apps_series(s: pd.Series):
    s = s.fillna("").astype(str)
    s = s.str.strip()
    s = s.str.strip("[]")
    s = s.str.replace('"', "", regex=False).str.replace("'", "", regex=False)
    parts = s.str.split(",", expand=False)
    out = []
    lens = np.zeros(len(parts), dtype=np.int32)
    for i, lst in enumerate(parts):
        if not lst or (len(lst) == 1 and lst[0].strip() == ""):
            out.append(np.empty(0, dtype=np.int64))
            lens[i] = 0
            continue
        arr = np.fromiter((int(x) for x in (t.strip() for t in lst) if x != ""), dtype=np.int64)
        out.append(arr)
        lens[i] = arr.size
    return out, lens

def first_pass_counts():
    user_ids = []
    lengths = []
    for chunk in pd.read_csv(IN_CSV, usecols=["user_id", "installed_apps"], chunksize=CHUNK):
        uid = chunk["user_id"].to_numpy(dtype=np.int64)
        arrs, lens = parse_apps_series(chunk["installed_apps"])
        user_ids.append(uid)
        lengths.append(lens)
    user_ids = np.concatenate(user_ids, axis=0)
    lengths = np.concatenate(lengths, axis=0).astype(np.int64)
    offsets = np.zeros(len(lengths) + 1, dtype=np.int64)
    np.cumsum(lengths, out=offsets[1:])
    total = int(offsets[-1])
    return user_ids, offsets, total

def second_pass_fill(apps_flat, offsets):
    pos = 0
    row_idx = 0
    for chunk in pd.read_csv(IN_CSV, usecols=["user_id", "installed_apps"], chunksize=CHUNK):
        arrs, lens = parse_apps_series(chunk["installed_apps"])
        for a in arrs:
            s = offsets[row_idx]
            e = offsets[row_idx + 1]
            if e > s:
                apps_flat[s:e] = a
            row_idx += 1
        pos += len(chunk)

def main():
    user_ids, offsets, total = first_pass_counts()
    apps_flat = np.empty(total, dtype=np.int64)
    second_pass_fill(apps_flat, offsets)
    np.savez_compressed(OUT_NPZ, user_ids=user_ids, offsets=offsets, apps_flat=apps_flat)
    print("Saved:", OUT_NPZ)
    print("Users:", len(user_ids), "Total items:", len(apps_flat))

if __name__ == "__main__":
    main()
