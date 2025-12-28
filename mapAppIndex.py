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
    apps_idx = app2idx_vals[pos] 

    np.savez_compressed(OUT_VOCAB, app_id=app2idx_keys, app_idx=app2idx_vals)
    np.savez_compressed(OUT_NPZ, user_ids=user_ids, offsets=offsets, apps_flat=apps_idx)

    print("Done.")
    print("Saved:", OUT_NPZ)
    print("Vocab size:", len(uniq) + 1, "(including PAD=0)")

if __name__ == "__main__":
    main()
