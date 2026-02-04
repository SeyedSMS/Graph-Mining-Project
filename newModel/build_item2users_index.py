import os
import numpy as np

CACHE = "C:/Users/Rayan Tech/Desktop/Graph mining project/src/data/processed/installed_cache_idx.npz"
OUT_DIR = "dgsr_item_index"
CHUNK_USERS = 50_000

os.makedirs(OUT_DIR, exist_ok=True)

def main():
    data = np.load(CACHE, allow_pickle=False)
    offsets = data["offsets"].astype(np.int64)
    apps_flat = data["apps_flat"].astype(np.int32)

    n_users = len(offsets) - 1

    # ✅ NUM_ITEMS را از خود داده دربیار
    NUM_ITEMS = int(apps_flat.max()) + 1

    print("n_users:", n_users, "apps_flat:", apps_flat.shape, flush=True)
    print("NUM_ITEMS(from cache):", NUM_ITEMS, "min/max:", int(apps_flat.min()), int(apps_flat.max()), flush=True)

    # -------- Pass 1: counts per item --------
    counts = np.zeros(NUM_ITEMS, dtype=np.int64)
    for start in range(0, n_users, CHUNK_USERS):
        end = min(start + CHUNK_USERS, n_users)
        s0, e0 = offsets[start], offsets[end]
        chunk_items = apps_flat[s0:e0]
        counts += np.bincount(chunk_items, minlength=NUM_ITEMS).astype(np.int64)
        print(f"count pass users {start}-{end} chunk_len={len(chunk_items)}", flush=True)

    total_occ = int(counts.sum())
    print("total_occurrences:", total_occ, "(should equal apps_flat len:", len(apps_flat), ")", flush=True)

    # -------- prefix ptr --------
    ptr = np.zeros(NUM_ITEMS + 1, dtype=np.int64)
    ptr[1:] = np.cumsum(counts)
    total = int(ptr[-1])
    assert total == total_occ

    # -------- allocate output --------
    item_users = np.empty(total, dtype=np.int32)
    item_pos = np.empty(total, dtype=np.int16)

    # -------- Pass 2: fill arrays --------
    cursor = ptr[:-1].copy()

    for start in range(0, n_users, CHUNK_USERS):
        end = min(start + CHUNK_USERS, n_users)

        for u in range(start, end):
            s, e = offsets[u], offsets[u + 1]
            seq = apps_flat[s:e]
            if len(seq) == 0:
                continue

            pos = np.arange(len(seq), dtype=np.int16)

            for it, p in zip(seq, pos):
                idx = cursor[it]
                item_users[idx] = u
                item_pos[idx] = p
                cursor[it] += 1

        print(f"fill pass users {start}-{end} done.", flush=True)

    # sanity
    if not np.all(cursor == ptr[1:]):
        bad = np.where(cursor != ptr[1:])[0][:10]
        raise RuntimeError(f"cursor mismatch in items: {bad}")

    # save
    np.save(os.path.join(OUT_DIR, "item_ptr.npy"), ptr)
    np.save(os.path.join(OUT_DIR, "item_users.npy"), item_users)
    np.save(os.path.join(OUT_DIR, "item_pos.npy"), item_pos)
    np.save(os.path.join(OUT_DIR, "num_items.npy"), np.array([NUM_ITEMS], dtype=np.int32))

    print("saved:", OUT_DIR, flush=True)
    print("item_ptr shape:", ptr.shape, "item_users shape:", item_users.shape, "item_pos shape:", item_pos.shape, flush=True)

if __name__ == "__main__":
    main()
