import numpy as np
import sys
from pathlib import Path

# Add project root to path for imports
project_root = Path(__file__).parent.parent.parent.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))
from config import PROCESSED_CACHE, PROCESSED_VOCAB, PROCESSED_COOC_PAIRS

CACHE = PROCESSED_CACHE
VOCAB = PROCESSED_VOCAB
OUT_NPZ = PROCESSED_COOC_PAIRS

WINDOW = 10
MAX_USERS = 1_000_000
MAX_SEQ_LEN = 300
SYMMETRIC = True

FLUSH_KEYS = 10_000_000
KEEP_TOP = 2_000_000

def load_cache():
    data = np.load(CACHE, allow_pickle=False)
    offsets = data["offsets"].astype(np.int64)
    apps_flat = data["apps_flat"].astype(np.int64)
    return offsets, apps_flat

def load_n_items():
    vocab = np.load(VOCAB, allow_pickle=False)
    n_items = int(vocab["app_idx"].max()) + 1
    return n_items

def merge_sorted_counts(k1, c1, k2, c2):
    i = j = 0
    out_k = []
    out_c = []
    n1, n2 = len(k1), len(k2)
    while i < n1 and j < n2:
        a = k1[i]
        b = k2[j]
        if a == b:
            out_k.append(a)
            out_c.append(c1[i] + c2[j])
            i += 1
            j += 1
        elif a < b:
            out_k.append(a)
            out_c.append(c1[i])
            i += 1
        else:
            out_k.append(b)
            out_c.append(c2[j])
            j += 1
    if i < n1:
        out_k.extend(k1[i:].tolist())
        out_c.extend(c1[i:].tolist())
    if j < n2:
        out_k.extend(k2[j:].tolist())
        out_c.extend(c2[j:].tolist())
    return np.array(out_k, dtype=np.int64), np.array(out_c, dtype=np.int64)

def prune_top(keys, counts, keep_top):
    if keep_top is None or len(keys) <= keep_top:
        return keys, counts
    idx = np.argpartition(counts, -keep_top)[-keep_top:]
    keys2 = keys[idx]
    counts2 = counts[idx]
    order = np.argsort(keys2)
    return keys2[order], counts2[order]

def flush_accumulator(acc_keys, global_keys, global_counts, keep_top):
    arr = np.concatenate(acc_keys, axis=0)
    acc_keys.clear()
    uniq, cnt = np.unique(arr, return_counts=True)
    cnt = cnt.astype(np.int64)
    if global_keys is None:
        global_keys = uniq
        global_counts = cnt
    else:
        global_keys, global_counts = merge_sorted_counts(global_keys, global_counts, uniq, cnt)
    global_keys, global_counts = prune_top(global_keys, global_counts, keep_top)
    return global_keys, global_counts

def main():
    offsets, apps_flat = load_cache()
    n_items = load_n_items()
    n_users = len(offsets) - 1
    n_use = min(n_users, MAX_USERS)

    global_keys = None
    global_counts = None
    acc = []
    acc_n = 0

    for u in range(n_use):
        s = offsets[u]
        e = offsets[u + 1]
        seq = apps_flat[s:e]
        if seq.size < 2:
            continue
        if MAX_SEQ_LEN is not None and seq.size > MAX_SEQ_LEN:
            seq = seq[-MAX_SEQ_LEN:]

        for d in range(1, WINDOW + 1):
            if seq.size <= d:
                break
            a = seq[:-d]
            b = seq[d:]
            m = (a != 0) & (b != 0) & (a != b)
            if not np.any(m):
                continue
            aa = a[m]
            bb = b[m]
            keys = aa * n_items + bb
            acc.append(keys)
            acc_n += keys.size
            if SYMMETRIC:
                keys2 = bb * n_items + aa
                acc.append(keys2)
                acc_n += keys2.size

        if acc_n >= FLUSH_KEYS:
            global_keys, global_counts = flush_accumulator(acc, global_keys, global_counts, KEEP_TOP)
            acc_n = 0

        if (u + 1) % 50000 == 0:
            nk = 0 if global_keys is None else len(global_keys)
            print(f"users={u+1}/{n_use} | kept_pairs={nk}")

    if acc:
        global_keys, global_counts = flush_accumulator(acc, global_keys, global_counts, KEEP_TOP)

    if global_keys is None:
        print("No pairs found.")
        return

    src = (global_keys // n_items).astype(np.int32)
    dst = (global_keys % n_items).astype(np.int32)
    cnt = global_counts.astype(np.int32)

    np.savez_compressed(str(OUT_NPZ), src=src, dst=dst, count=cnt, n_items=np.int32(n_items), window=np.int32(WINDOW), symmetric=np.int8(1 if SYMMETRIC else 0))
    print("Saved:", OUT_NPZ)
    print("Pairs kept:", len(cnt))

    top = np.argsort(cnt)[-50:][::-1]
    print("\nTop-50 pairs:")
    for i in top:
        print(int(src[i]), int(dst[i]), int(cnt[i]))

if __name__ == "__main__":
    main()
