import numpy as np
import sys
from pathlib import Path

# Add project root to path for imports
project_root = Path(__file__).parent.parent.parent.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))
from config import PROCESSED_CACHE_IDX, SPLIT_TRAIN_USERS, SPLIT_VAL_USERS

IN_NPZ = PROCESSED_CACHE_IDX
OUT_TRAIN = SPLIT_TRAIN_USERS
OUT_VAL = SPLIT_VAL_USERS

SEED = 42
TRAIN_USERS_N = 100000
VAL_USERS_N = 5000

def main():
    data = np.load(IN_NPZ, allow_pickle=False)
    offsets = data["offsets"]
    n_users = len(offsets) - 1

    rng = np.random.default_rng(SEED)
    idx = np.arange(n_users, dtype=np.int64)
    rng.shuffle(idx)

    train_n = min(TRAIN_USERS_N, n_users)
    val_n = min(VAL_USERS_N, n_users - train_n)

    train_users = idx[:train_n]
    val_users = idx[train_n:train_n + val_n]

    np.save(OUT_TRAIN, train_users)
    np.save(OUT_VAL, val_users)

    print("Saved:", OUT_TRAIN, len(train_users))
    print("Saved:", OUT_VAL, len(val_users))

if __name__ == "__main__":
    main()
