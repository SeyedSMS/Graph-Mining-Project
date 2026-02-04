import numpy as np

CACHE = "C:/Users/Rayan Tech/Desktop/Graph mining project/src/data/processed/installed_cache_idx.npz"
OUT = "dgsr_val.npz"

SEED = 42
VAL_USERS_N = 5000
MAX_LEN = 50

def main():
    data = np.load(CACHE, allow_pickle=False)
    offsets = data["offsets"].astype(np.int64)
    apps_flat = data["apps_flat"].astype(np.int32)

    n_users = len(offsets) - 1
    rng = np.random.default_rng(SEED)

    users = np.arange(n_users)
    rng.shuffle(users)
    val_users = users[:VAL_USERS_N]

    X, HL, T, U = [], [], [], []
    installed_sets = []

    for u in val_users:
        s, e = offsets[u], offsets[u+1]
        seq = apps_flat[s:e]
        if len(seq) < 2:
            continue

        hist = seq[:-1]
        tgt = int(seq[-1])

        hist = hist[-MAX_LEN:]
        hl = len(hist)

        x = np.zeros(MAX_LEN, dtype=np.int32)
        x[-hl:] = hist

        X.append(x)
        HL.append(hl)
        T.append(tgt)
        U.append(int(u))
        installed_sets.append(set(hist.tolist()))

    np.savez_compressed(
        OUT,
        u=np.array(U, dtype=np.int32),
        hist=np.stack(X).astype(np.int32),
        hist_len=np.array(HL, dtype=np.int16),
        target=np.array(T, dtype=np.int32),
        # نصب‌شده‌ها را ذخیره نمی‌کنیم چون set تو npz سخت است
    )
    print("saved", OUT, "val_examples:", len(U))

if __name__ == "__main__":
    main()
