import numpy as np

IN_NPZ = "installed_cache.npz"
OUT_NPZ = "installed_cache_idx.npz"
OUT_VOCAB = "app_vocab.npz"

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
