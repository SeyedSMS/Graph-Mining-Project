import os
import numpy as np
import torch

from trainModel import DGSRLike  # همون مدلی که train کردی

CACHE = "C:/Users/Rayan Tech/Desktop/Graph mining project/src/data/processed/installed_cache_idx.npz"
IDX_DIR = "dgsr_item_index"
VAL = "dgsr_val.npz"
MODEL_PATH = "dgsr_like_test.pt"  # توجه: باید با DGSRLike سازگار باشد

DEVICE = "cpu"
EMB_DIM = 64
HID_DIM = 128
MAX_REL = 128

NUM_NEG = 40000   # total candidates = 1000 (1 pos + 999 neg)
TOPK = 10

# hop sampling مثل train
K_ITEM2USER = 5
K_USER2ITEM = 5
SEED = 42
rng = np.random.default_rng(SEED)


def sample_users_for_item(it, k, item_ptr, item_users, item_pos):
    s = int(item_ptr[it])
    e = int(item_ptr[it + 1])
    if e <= s:
        return np.empty(0, dtype=np.int32), np.empty(0, dtype=np.int16)

    size = e - s
    if size <= k:
        idx = np.arange(s, e, dtype=np.int64)
    else:
        idx = rng.integers(low=s, high=e, size=k, dtype=np.int64)

    return item_users[idx].astype(np.int32), item_pos[idx].astype(np.int16)


def sample_items_for_user(u, k, offsets, apps_flat):
    s = int(offsets[u])
    e = int(offsets[u + 1])
    if e <= s:
        return np.empty(0, dtype=np.int32), np.empty(0, dtype=np.int16)

    seq = apps_flat[s:e]
    pos = np.arange(len(seq), dtype=np.int16)

    if len(seq) <= k:
        pick = np.arange(len(seq))
    else:
        w = np.linspace(0.1, 1.0, len(seq)).astype(np.float32)
        w = w / w.sum()
        pick = rng.choice(len(seq), size=k, replace=False, p=w)

    return seq[pick].astype(np.int32), pos[pick].astype(np.int16)


def build_hop2(hist, hl, item_ptr, item_users, item_pos, offsets, apps_flat, seed_n=3):
    seq = hist[hist != 0]
    if len(seq) == 0:
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64)

    seeds = seq[-seed_n:] if len(seq) >= seed_n else seq

    hop1_users_all = []
    for it in seeds:
        us, _ = sample_users_for_item(int(it), K_ITEM2USER, item_ptr, item_users, item_pos)
        if len(us) > 0:
            hop1_users_all.append(us)

    if not hop1_users_all:
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64)

    hop1_users = np.concatenate(hop1_users_all).astype(np.int32)

    hop2_items_all, hop2_pos_all = [], []
    for nu in hop1_users:
        it2, ps2 = sample_items_for_user(int(nu), K_USER2ITEM, offsets, apps_flat)
        if len(it2) > 0:
            hop2_items_all.append(it2)
            hop2_pos_all.append(ps2)

    if not hop2_items_all:
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64)

    return (
        np.concatenate(hop2_items_all).astype(np.int64),
        np.concatenate(hop2_pos_all).astype(np.int64),
    )


def sample_negatives(num_items, hist_set, tgt, n):
    # rejection sampling
    negs = []
    while len(negs) < n:
        x = int(rng.integers(1, num_items))
        if x == tgt:
            continue
        if x in hist_set:
            continue
        negs.append(x)
    return np.array(negs, dtype=np.int64)


def main():
    NUM_ITEMS = int(np.load(os.path.join(IDX_DIR, "num_items.npy"))[0])
    print("NUM_ITEMS:", NUM_ITEMS, flush=True)

    # indices for hop sampling
    item_ptr = np.load(os.path.join(IDX_DIR, "item_ptr.npy"), mmap_mode="r")
    item_users = np.load(os.path.join(IDX_DIR, "item_users.npy"), mmap_mode="r")
    item_pos = np.load(os.path.join(IDX_DIR, "item_pos.npy"), mmap_mode="r")

    data = np.load(CACHE, allow_pickle=False)
    offsets = data["offsets"].astype(np.int64)
    apps_flat = data["apps_flat"].astype(np.int32)
    n_users = len(offsets) - 1
    print("n_users:", n_users, flush=True)

    val = np.load(VAL)
    U = val["u"].astype(np.int64)
    HIST = val["hist"].astype(np.int64)
    HL = val["hist_len"].astype(np.int64)
    T = val["target"].astype(np.int64)
    print("val size:", len(U), flush=True)

    model = DGSRLike(
        n_users=n_users,
        n_items=NUM_ITEMS,
        emb_dim=EMB_DIM,
        hid_dim=HID_DIM,
        max_rel=MAX_REL
    ).to(DEVICE)

    sd = torch.load(MODEL_PATH, map_location=DEVICE)
    model.load_state_dict(sd, strict=True)
    model.eval()
    print("loaded model:", MODEL_PATH, flush=True)

    hits = 0
    total = 0

    with torch.no_grad():
        for i in range(len(U)):
            u = int(U[i])
            hist = HIST[i]
            hl = int(HL[i])
            tgt = int(T[i])

            # hop2 مثل train
            hop2_items, hop2_pos = build_hop2(hist, hl, item_ptr, item_users, item_pos, offsets, apps_flat)

            # candidate: target + negatives not in hist  (⚠️ این همون کاریه که عدد رو بالا می‌بره)
            hist_set = set(int(x) for x in hist if x != 0)
            negs = sample_negatives(NUM_ITEMS, hist_set, tgt, NUM_NEG)
            cand = np.concatenate([np.array([tgt], dtype=np.int64), negs])  # [1000]

            # forward
            u_t = torch.tensor([u], dtype=torch.long, device=DEVICE)
            hist_t = torch.from_numpy(hist).to(DEVICE, dtype=torch.long).unsqueeze(0)
            hl_t = torch.tensor([hl], dtype=torch.long, device=DEVICE)

            hop2_items_t = torch.from_numpy(hop2_items).to(DEVICE, dtype=torch.long)
            hop2_pos_t = torch.from_numpy(hop2_pos).to(DEVICE, dtype=torch.long)

            ctx = model(u_t, hist_t, hl_t, [hop2_items_t], [hop2_pos_t])  # [1,D]

            items_t = torch.from_numpy(cand).to(DEVICE, dtype=torch.long).unsqueeze(0)  # [1,1000]
            scores = model.score(ctx, items_t).squeeze(0).cpu().numpy()

            top_idx = np.argsort(-scores)[:TOPK]
            recs = cand[top_idx]

            hits += int(tgt in recs)
            total += 1

            if total % 500 == 0:
                print("eval", total, "hit@10", hits / total, flush=True)

    print("FINAL hit@10:", hits / max(total, 1))

if __name__ == "__main__":
    main()
