import numpy as np
import sys
from pathlib import Path

# Add project root to path for imports
project_root = Path(__file__).parent.parent.parent.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))
from config import PROCESSED_CACHE, PROCESSED_CACHE_IDX, PROCESSED_VOCAB

IN_NPZ = PROCESSED_CACHE
OUT_NPZ = PROCESSED_CACHE_IDX
OUT_VOCAB = PROCESSED_VOCAB

def main():
    data = np.load(IN_NPZ, allow_pickle=False)
    user_ids = data["user_ids"]
    offsets = data["offsets"]
    apps_flat = data["apps_flat"].astype(np.int64)

    uniq = np.unique(apps_flat)
    app2idx_keys = uniq
    app2idx_vals = np.arange(1, len(uniq) + 1, dtype=np.int32)

    pos = np.searchsorted(app2idx_keys, apps_flat)
    apps_idx = app2idx_vals[pos].astype(np.int32)

    np.savez_compressed(OUT_VOCAB, app_id=app2idx_keys.astype(np.int64), app_idx=app2idx_vals)
    np.savez_compressed(OUT_NPZ, user_ids=user_ids.astype(np.int64), offsets=offsets.astype(np.int64), apps_flat=apps_idx)

    print("Saved:", OUT_NPZ)
    print("Saved:", OUT_VOCAB)
    print("Vocab size:", len(uniq) + 1)

if __name__ == "__main__":
    main()
