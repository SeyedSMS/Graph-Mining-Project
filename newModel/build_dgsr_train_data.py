import os
import numpy as np

# ------------- config -------------
CACHE = "C:/Users/Rayan Tech/Desktop/Graph mining project/src/data/processed/installed_cache_idx.npz"
OUT_DIR = "dgsr_train_chunks"  # خروجی chunkها
MAX_LEN = 50  # L (آخرین L آیتم)
MIN_SEQ_LEN = 2  # حداقل طول برای ساخت نمونه
CHUNK_USERS = 50_000  # هر chunk چند user
SEED = 42

os.makedirs(OUT_DIR, exist_ok=True)


def build_samples_for_user(seq, max_len):
    """
    seq: 1D np array از item_idx ها (padding ندارد)
    خروجی: لیست نمونه‌ها:
      hist: [L]
      hist_len: int
      target: int
      t: step index
    """
    T = len(seq)
    if T < MIN_SEQ_LEN:
        return []

    samples = []
    # می‌تونیم همه prefixها را بسازیم (multi-sample per user)
    # برای سبک‌تر شدن می‌تونی فقط آخرین نمونه را نگه داری
    for t in range(1, T):
        hist = seq[:t]  # قبل از target
        target = int(seq[t])  # next item

        # فقط آخرین MAX_LEN آیتم
        hist = hist[-max_len:]
        hist_len = len(hist)

        x = np.zeros(max_len, dtype=np.int32)
        x[-hist_len:] = hist.astype(np.int32)  # right-aligned padding

        samples.append((x, hist_len, target, t))
    return samples


def main():
    data = np.load(CACHE, allow_pickle=False)
    offsets = data["offsets"].astype(np.int64)
    apps_flat = data["apps_flat"].astype(np.int32)

    n_users = len(offsets) - 1
    print("n_users:", n_users)
    print("apps_flat:", apps_flat.shape)

    rng = np.random.default_rng(SEED)
    user_ids = np.arange(n_users, dtype=np.int64)

    # اگر خواستی shuffle کنی (برای train بهتر)
    # rng.shuffle(user_ids)

    chunk_id = 0
    total_samples = 0

    for start in range(0, n_users, CHUNK_USERS):
        end = min(start + CHUNK_USERS, n_users)
        users_chunk = user_ids[start:end]

        U_list = []
        T_list = []
        H_list = []
        HL_list = []
        Y_list = []

        for u in users_chunk:
            s, e = offsets[u], offsets[u + 1]
            seq = apps_flat[s:e]  # item_idx sequence

            samples = build_samples_for_user(seq, MAX_LEN)
            if not samples:
                continue

            for (x, hl, y, t) in samples:
                U_list.append(int(u))
                T_list.append(int(t))
                H_list.append(x)
                HL_list.append(int(hl))
                Y_list.append(int(y))

        if len(U_list) == 0:
            print(f"chunk {chunk_id:04d}: EMPTY (users {start}-{end})")
            chunk_id += 1
            continue

        U_arr = np.array(U_list, dtype=np.int32)
        T_arr = np.array(T_list, dtype=np.int32)
        H_arr = np.stack(H_list).astype(np.int32)  # [N,L]
        HL_arr = np.array(HL_list, dtype=np.int16)
        Y_arr = np.array(Y_list, dtype=np.int32)

        out_path = os.path.join(OUT_DIR, f"chunk_{chunk_id:04d}.npz")
        np.savez_compressed(out_path,
                            u=U_arr,
                            t=T_arr,
                            hist=H_arr,
                            hist_len=HL_arr,
                            target=Y_arr)

        total_samples += len(U_arr)
        print(f"wrote {out_path}  users={end - start}  samples={len(U_arr)}  total_samples={total_samples}")

        chunk_id += 1

    print("DONE. total_samples:", total_samples)


if __name__ == "__main__":
    main()
