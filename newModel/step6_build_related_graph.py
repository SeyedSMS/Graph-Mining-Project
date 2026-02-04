import os
import time
import numpy as np
import torch
import torch.nn as nn
from collections import Counter

# ---------------- paths ----------------
VAL = "dgsr_val.npz"
MODEL_PATH = "dgsr_like_test.pt"
TRANS = "related_transitions.npz"
IDX_DIR = "dgsr_item_index"
CACHE = "C:/Users/Rayan Tech/Desktop/Graph mining project/src/data/processed/installed_cache_idx.npz"

DEVICE = "cpu"
TOPK = 10

# candidate config (no RWR)
SEED_N = 20
HOP1_PER_SEED = 200     # از هر seed چند همسایه
USE_HOP2 = True
HOP2_LIMIT = 5000       # کنترل انفجار
CAND_K = 1000           # هرچقدر بیشتر، recall بهتر (تا حدی)

# hop sampling for model (train-style)
K_ITEM2USER = 5
K_USER2ITEM = 5

MAX_EVAL = 4975
PRINT_EVERY = 200
SEED = 42
rng = np.random.default_rng(SEED)

torch.set_num_threads(max(1, os.cpu_count() // 2))

EMB_DIM = 64
HID_DIM = 128
MAX_REL = 128


class DGSRLike(nn.Module):
    def __init__(self, n_users, n_items, emb_dim=64, hid_dim=128, max_rel=128):
        super().__init__()
        self.u_emb = nn.Embedding(n_users, emb_dim)
        self.i_emb = nn.Embedding(n_items, emb_dim, padding_idx=0)
        self.rel_emb = nn.Embedding(max_rel + 1, emb_dim)

        self.q_short = nn.Linear(emb_dim, emb_dim, bias=False)
        self.k_short = nn.Linear(emb_dim, emb_dim, bias=False)
        self.v_short = nn.Linear(emb_dim, emb_dim, bias=False)

        self.q_long = nn.Linear(emb_dim, emb_dim, bias=False)
        self.k_long = nn.Linear(emb_dim, emb_dim, bias=False)
        self.v_long = nn.Linear(emb_dim, emb_dim, bias=False)

        self.fuse = nn.Sequential(
            nn.Linear(emb_dim * 3, hid_dim),
            nn.ReLU(),
            nn.Linear(hid_dim, emb_dim),
        )

    @staticmethod
    def attn_pool(q, K, V):
        scores = (q.unsqueeze(1) * K).sum(dim=-1) / (K.size(-1) ** 0.5)
        w = torch.softmax(scores, dim=1)
        return (w.unsqueeze(-1) * V).sum(dim=1)

    def forward(self, u, hist, hl, hop2_items_list, hop2_pos_list):
        B, L = hist.shape
        u_e = self.u_emb(u)

        last_idx = (hl - 1).clamp(min=0)
        start = (L - hl).clamp(min=0)
        last_item = hist[torch.arange(B, device=hist.device), start + last_idx]
        last_e = self.i_emb(last_item)

        hist_e = self.i_emb(hist)
        pos = torch.arange(L, device=hist.device).unsqueeze(0).repeat(B, 1)
        pos_in_hist = (pos - start.unsqueeze(1)).clamp(min=0)
        rel = (hl.unsqueeze(1) - 1 - pos_in_hist).clamp(min=0, max=self.rel_emb.num_embeddings - 1)
        rel_e = self.rel_emb(rel)

        mask = (hist != 0).unsqueeze(-1)
        hist_e = (hist_e + rel_e) * mask

        q = self.q_short(last_e)
        K = self.k_short(hist_e)
        V = self.v_short(hist_e)
        short = self.attn_pool(q, K, V)

        maxN = max((len(x) for x in hop2_items_list), default=0)
        if maxN == 0:
            long = torch.zeros_like(short)
        else:
            items_pad = torch.zeros((B, maxN), dtype=torch.long, device=hist.device)
            rel_pad = torch.zeros((B, maxN), dtype=torch.long, device=hist.device)
            mask2 = torch.zeros((B, maxN), dtype=torch.float32, device=hist.device)

            for b in range(B):
                items = hop2_items_list[b].to(hist.device)
                pos2 = hop2_pos_list[b].to(hist.device)
                n = len(items)
                if n == 0:
                    continue
                items_pad[b, :n] = items
                rel2 = (pos2.max() - pos2).clamp(min=0, max=self.rel_emb.num_embeddings - 1)
                rel_pad[b, :n] = rel2
                mask2[b, :n] = 1.0

            hop2_e = self.i_emb(items_pad) + self.rel_emb(rel_pad)
            hop2_e = hop2_e * mask2.unsqueeze(-1)

            q2 = self.q_long(u_e + last_e)
            K2 = self.k_long(hop2_e)
            V2 = self.v_long(hop2_e)
            long = self.attn_pool(q2, K2, V2)

        ctx = self.fuse(torch.cat([u_e, short, long], dim=1))
        return ctx

    def score_items_1d(self, ctx_1d, items_1d):
        e = self.i_emb(items_1d)
        return (e * ctx_1d.unsqueeze(0)).sum(dim=-1)


def sample_users_for_item(it, k, item_ptr, item_users, item_pos):
    s = int(item_ptr[it]); e = int(item_ptr[it + 1])
    if e <= s:
        return np.empty(0, dtype=np.int32), np.empty(0, dtype=np.int16)
    size = e - s
    if size <= k:
        idx = np.arange(s, e, dtype=np.int64)
    else:
        idx = rng.integers(low=s, high=e, size=k, dtype=np.int64)
    return item_users[idx].astype(np.int32), item_pos[idx].astype(np.int16)

def sample_items_for_user(u, k, offsets, apps_flat):
    s = int(offsets[u]); e = int(offsets[u + 1])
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

def build_hop2_for_model(hist, hl, item_ptr, item_users, item_pos, offsets, apps_flat):
    seq = hist[hist != 0]
    if len(seq) == 0:
        return np.empty(0, dtype=np.int32), np.empty(0, dtype=np.int16)

    seeds = seq[-min(SEED_N, len(seq)):]
    hop1_users_all = []
    for it in seeds[-3:]:  # فقط 3 تای آخر برای hop2 مدل کافیست (سریع‌تر)
        us, _ = sample_users_for_item(int(it), K_ITEM2USER, item_ptr, item_users, item_pos)
        if len(us) > 0:
            hop1_users_all.append(us)

    if not hop1_users_all:
        return np.empty(0, dtype=np.int32), np.empty(0, dtype=np.int16)

    hop1_users = np.concatenate(hop1_users_all).astype(np.int32)

    hop2_items_all, hop2_pos_all = [], []
    for nu in hop1_users:
        it2, ps2 = sample_items_for_user(int(nu), K_USER2ITEM, offsets, apps_flat)
        if len(it2) > 0:
            hop2_items_all.append(it2)
            hop2_pos_all.append(ps2)

    if not hop2_items_all:
        return np.empty(0, dtype=np.int32), np.empty(0, dtype=np.int16)

    return np.concatenate(hop2_items_all).astype(np.int32), np.concatenate(hop2_pos_all).astype(np.int16)


def neighbors_of(src, src2row, ptr, dst, p, topn=200):
    j = src2row.get(int(src))
    if j is None:
        return np.empty(0, dtype=np.int64)
    s = int(ptr[j]); e = int(ptr[j + 1])
    if e <= s:
        return np.empty(0, dtype=np.int64)
    d = dst[s:e]
    pr = p[s:e]
    if len(d) <= topn:
        return d.astype(np.int64)
    idx = np.argpartition(-pr, topn)[:topn]
    return d[idx].astype(np.int64)


def build_candidates_union(seeds, src2row, ptr, dst, p, hop1_per_seed, use_hop2, hop2_limit, cand_k, fallback_items):
    # 1-hop union
    pool = []
    for s in seeds:
        nb = neighbors_of(s, src2row, ptr, dst, p, topn=hop1_per_seed)
        if len(nb):
            pool.append(nb)
    if not pool:
        # fallback فقط
        return fallback_items[:cand_k].copy()

    hop1 = np.unique(np.concatenate(pool)).astype(np.int64)

    if not use_hop2:
        # remove seeds
        hop1 = hop1[~np.isin(hop1, np.array(seeds, dtype=np.int64))]
        if len(hop1) >= cand_k:
            return hop1[:cand_k]
        # pad fallback
        need = cand_k - len(hop1)
        extra = fallback_items[:need]
        return np.concatenate([hop1, extra]).astype(np.int64)

    # 2-hop limited: از hop1 چندتا رو می‌گیریم که منفجر نشه
    if len(hop1) > hop2_limit:
        hop1_pick = hop1[rng.choice(len(hop1), size=hop2_limit, replace=False)]
    else:
        hop1_pick = hop1

    pool2 = [hop1]
    for x in hop1_pick:
        nb2 = neighbors_of(x, src2row, ptr, dst, p, topn=50)
        if len(nb2):
            pool2.append(nb2)

    cand = np.unique(np.concatenate(pool2)).astype(np.int64)
    cand = cand[~np.isin(cand, np.array(seeds, dtype=np.int64))]

    if len(cand) >= cand_k:
        return cand[:cand_k]
    need = cand_k - len(cand)
    extra = fallback_items[:need]
    return np.concatenate([cand, extra]).astype(np.int64)


def main():
    t0 = time.time()

    NUM_ITEMS = int(np.load(os.path.join(IDX_DIR, "num_items.npy"))[0])
    item_ptr = np.load(os.path.join(IDX_DIR, "item_ptr.npy"), mmap_mode="r")
    item_users = np.load(os.path.join(IDX_DIR, "item_users.npy"), mmap_mode="r")
    item_pos = np.load(os.path.join(IDX_DIR, "item_pos.npy"), mmap_mode="r")

    cache = np.load(CACHE, allow_pickle=False)
    offsets = cache["offsets"].astype(np.int64)
    apps_flat = cache["apps_flat"].astype(np.int32)
    n_users = int(len(offsets) - 1)

    val = np.load(VAL)
    U = val["u"].astype(np.int64)
    HIST = val["hist"].astype(np.int64)
    HL = val["hist_len"].astype(np.int64)
    T = val["target"].astype(np.int64)

    if MAX_EVAL is not None:
        U, HIST, HL, T = U[:MAX_EVAL], HIST[:MAX_EVAL], HL[:MAX_EVAL], T[:MAX_EVAL]

    N = len(U)
    print(f"VAL loaded: N={N} hist_shape={HIST.shape} (elapsed {time.time()-t0:.1f}s)", flush=True)

    trans = np.load(TRANS)
    unique_src = trans["unique_src"].astype(np.int64)
    ptr = trans["ptr"].astype(np.int64)
    dst = trans["dst"].astype(np.int64)
    p = trans["p"].astype(np.float32)
    src2row = {int(s): i for i, s in enumerate(unique_src)}

    print("NUM_ITEMS:", NUM_ITEMS, "n_users:", n_users)
    print("dst min/max:", int(dst.min()), int(dst.max()))
    print("target min/max:", int(T.min()), int(T.max()), flush=True)

    # fallback: آیتم‌های پر-درجه (تقریب محبوبیت)
    deg = np.diff(ptr).astype(np.int64)
    top_deg_idx = np.argsort(-deg)[:5000]
    fallback_items = unique_src[top_deg_idx].astype(np.int64)

    model = DGSRLike(n_users=n_users, n_items=NUM_ITEMS, emb_dim=EMB_DIM, hid_dim=HID_DIM, max_rel=MAX_REL).to(DEVICE)
    model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
    model.eval()

    hits = 0
    cand_hits = 0
    total = 0

    with torch.no_grad():
        for i in range(N):
            u = int(U[i])
            hist = HIST[i]
            hl = int(HL[i])
            tgt = int(T[i])

            seq = hist[hist != 0]
            if len(seq) == 0:
                continue

            seeds = seq[-min(SEED_N, len(seq)):]
            cand = build_candidates_union(
                seeds=seeds,
                src2row=src2row, ptr=ptr, dst=dst, p=p,
                hop1_per_seed=HOP1_PER_SEED,
                use_hop2=USE_HOP2,
                hop2_limit=HOP2_LIMIT,
                cand_k=CAND_K,
                fallback_items=fallback_items
            )
            if len(cand) == 0:
                continue

            cand_hits += int(tgt in cand)

            # model hop2
            hop2_items, hop2_pos = build_hop2_for_model(hist, hl, item_ptr, item_users, item_pos, offsets, apps_flat)

            u_t = torch.tensor([u], dtype=torch.long, device=DEVICE)
            hist_t = torch.from_numpy(hist).to(device=DEVICE, dtype=torch.long).unsqueeze(0)
            hl_t = torch.tensor([hl], dtype=torch.long, device=DEVICE)

            hop2_items_t = torch.from_numpy(hop2_items.astype(np.int64)).to(device=DEVICE)
            hop2_pos_t = torch.from_numpy(hop2_pos.astype(np.int64)).to(device=DEVICE)

            ctx = model(u_t, hist_t, hl_t, [hop2_items_t], [hop2_pos_t]).squeeze(0)
            items_t = torch.from_numpy(cand.astype(np.int64)).to(device=DEVICE)
            scores = model.score_items_1d(ctx, items_t).cpu().numpy()

            recs = cand[np.argsort(-scores)[:TOPK]]
            hits += int(tgt in recs)
            total += 1

            if total % PRINT_EVERY == 0:
                print(
                    "eval", total,
                    "cand_recall", f"{cand_hits/total:.4f}",
                    "hit@10", f"{hits/total:.4f}",
                    "elapsed", f"{time.time()-t0:.1f}s",
                    flush=True
                )

    print("FINAL cand_recall:", cand_hits / max(total, 1))
    print("FINAL hit@10:", hits / max(total, 1))
    print("done (secs):", int(time.time() - t0))


if __name__ == "__main__":
    main()
