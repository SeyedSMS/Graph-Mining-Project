# 02_make_split.py
import numpy as np

CACHE = "installed_cache_idx.npz"
OUT_TRAIN = "train_users.npy"
OUT_VAL = "val_users.npy"
VAL_RATIO = 0.05
SEED = 42

def main():
    data = np.load(CACHE, allow_pickle=False)
    n_users = len(data["user_ids"])

    rng = np.random.default_rng(SEED)
    idx = np.arange(n_users)
    rng.shuffle(idx)

    n_val = int(n_users * VAL_RATIO)
    val_idx = idx[:n_val]
    train_idx = idx[n_val:]

    np.save(OUT_TRAIN, train_idx)
    np.save(OUT_VAL, val_idx)

    print("Saved:", OUT_TRAIN, "len=", len(train_idx))
    print("Saved:", OUT_VAL, "len=", len(val_idx))

if __name__ == "__main__":
    main()
