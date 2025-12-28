import numpy as np

IN_NPZ = "installed_cache_idx.npz"
OUT_TRAIN = "train_users.npy"
OUT_VAL = "val_users.npy"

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
