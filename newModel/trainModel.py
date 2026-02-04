import os
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from glob import glob

# -------------- paths --------------
TRAIN_CHUNKS_DIR = "dgsr_train_chunks"
IDX_DIR = "dgsr_item_index"
CACHE = "C:/Users/Rayan Tech/Desktop/Graph mining project/src/data/processed/installed_cache_idx.npz"

# -------------- sampling config --------------
K_ITEM2USER = 5
K_USER2ITEM = 5
MAX_FILES = 1          # فعلاً فقط chunk_0000
BATCH_SIZE = 32
DEVICE = "cpu"
SEED = 42

# -------------- model config --------------
EMB_DIM = 64
HID_DIM = 128
MAX_REL = 128          # حداکثر فاصله نسبی برای embedding (seq max=99، ولی hop2 ممکنه بیشتر)
NEG_K = 10             # تعداد نگتیو برای هر نمونه

rng = np.random.default_rng(SEED)

# ---------- load indices ----------
item_ptr = np.load(os.path.join(IDX_DIR, "item_ptr.npy"), mmap_mode="r")
item_users = np.load(os.path.join(IDX_DIR, "item_users.npy"), mmap_mode="r")
item_pos = np.load(os.path.join(IDX_DIR, "item_pos.npy"), mmap_mode="r")
NUM_ITEMS = int(np.load(os.path.join(IDX_DIR, "num_items.npy"))[0])

cache = np.load(CACHE, allow_pickle=False)
offsets = cache["offsets"].astype(np.int64)
apps_flat = cache["apps_flat"].astype(np.int32)
n_users = len(offsets) - 1

print("NUM_ITEMS:", NUM_ITEMS, "n_users:", n_users, "DEVICE:", DEVICE, flush=True)

# -------- sampling helpers --------
def sample_users_for_item(it, k):
    s = int(item_ptr[it]); e = int(item_ptr[it + 1])
    if e <= s:
        return np.empty(0, dtype=np.int32), np.empty(0, dtype=np.int16)
    size = e - s
    if size <= k:
        idx = np.arange(s, e, dtype=np.int64)
    else:
        idx = rng.integers(low=s, high=e, size=k, dtype=np.int64)
    return item_users[idx].astype(np.int32), item_pos[idx].astype(np.int16)

def sample_items_for_user(u, k):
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

# -------- dataset (reusing your sampler style) --------
class DGSRChunkDataset(torch.utils.data.Dataset):
    def __init__(self, chunk_files):
        self.data = []
        self.index = []
        for fi, f in enumerate(chunk_files):
            d = np.load(f)
            pack = {
                "u": d["u"],
                "hist": d["hist"],
                "hist_len": d["hist_len"],
                "target": d["target"],
            }
            self.data.append(pack)
            n = len(pack["u"])
            self.index.extend([(fi, i) for i in range(n)])

    def __len__(self):
        return len(self.index)

    def __getitem__(self, idx):
        fi, i = self.index[idx]
        d = self.data[fi]
        u = int(d["u"][i])
        hist = d["hist"][i].astype(np.int32)
        hl = int(d["hist_len"][i])
        y = int(d["target"][i])

        seeds = hist[-hl:] if hl > 0 else np.empty(0, dtype=np.int32)
        seeds = seeds[(seeds != 0)]

        hop1_users_all, hop1_pos_all = [], []
        for it in seeds:
            us, ps = sample_users_for_item(int(it), K_ITEM2USER)
            if len(us) > 0:
                hop1_users_all.append(us)
                hop1_pos_all.append(ps)

        if len(hop1_users_all) == 0:
            hop1_users = np.empty(0, dtype=np.int32)
            hop1_u_pos = np.empty(0, dtype=np.int16)
        else:
            hop1_users = np.concatenate(hop1_users_all).astype(np.int32)
            hop1_u_pos = np.concatenate(hop1_pos_all).astype(np.int16)

        hop2_items_all, hop2_pos_all = [], []
        for nu in hop1_users:
            it2, ps2 = sample_items_for_user(int(nu), K_USER2ITEM)
            if len(it2) > 0:
                hop2_items_all.append(it2)
                hop2_pos_all.append(ps2)

        if len(hop2_items_all) == 0:
            hop2_items = np.empty(0, dtype=np.int32)
            hop2_i_pos = np.empty(0, dtype=np.int16)
        else:
            hop2_items = np.concatenate(hop2_items_all).astype(np.int32)
            hop2_i_pos = np.concatenate(hop2_pos_all).astype(np.int16)

        return (u, hist, hl, y, hop2_items, hop2_i_pos)

def collate_fn(batch):
    u = torch.tensor([b[0] for b in batch], dtype=torch.long)
    hist = torch.tensor(np.stack([b[1] for b in batch]), dtype=torch.long)
    hl = torch.tensor([b[2] for b in batch], dtype=torch.long)
    y = torch.tensor([b[3] for b in batch], dtype=torch.long)
    hop2_items = [torch.tensor(b[4], dtype=torch.long) for b in batch]
    hop2_pos = [torch.tensor(b[5], dtype=torch.long) for b in batch]
    return u, hist, hl, y, hop2_items, hop2_pos

# -------- model --------
class DGSRLike(nn.Module):
    def __init__(self, n_users, n_items, emb_dim=64, hid_dim=128, max_rel=128):
        super().__init__()
        self.u_emb = nn.Embedding(n_users, emb_dim)
        self.i_emb = nn.Embedding(n_items, emb_dim, padding_idx=0)
        self.rel_emb = nn.Embedding(max_rel + 1, emb_dim)

        nn.init.normal_(self.u_emb.weight, std=0.1)
        nn.init.normal_(self.i_emb.weight, std=0.1)
        nn.init.normal_(self.rel_emb.weight, std=0.1)

        # attention projections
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

    def attn_pool(self, q, K, V):
        # q: [B,D], K/V: [B,N,D]
        # scores: [B,N]
        scores = (q.unsqueeze(1) * K).sum(dim=-1) / np.sqrt(K.size(-1))
        w = torch.softmax(scores, dim=1)
        out = (w.unsqueeze(-1) * V).sum(dim=1)
        return out

    def forward(self, u, hist, hl, hop2_items_list, hop2_pos_list):
        """
        خروجی: context embedding [B,D]
        """
        B, L = hist.shape
        u_e = self.u_emb(u)  # [B,D]

        # -------- short-term over hist --------
        # last item embedding (right-aligned)
        last_idx = (hl - 1).clamp(min=0)
        last_item = hist[torch.arange(B), (L - hl).clamp(min=0) + last_idx]
        last_e = self.i_emb(last_item)  # [B,D]

        hist_e = self.i_emb(hist)  # [B,L,D]

        # relative distance inside hist: r = (hl-1) - pos_in_hist
        # pos_in_hist for padded part is irrelevant; we will mask
        pos = torch.arange(L, device=hist.device).unsqueeze(0).repeat(B, 1)  # [B,L]
        start = (L - hl).unsqueeze(1)  # [B,1]
        pos_in_hist = (pos - start).clamp(min=0)  # padded becomes >=0 but we mask
        rel = (hl.unsqueeze(1) - 1 - pos_in_hist).clamp(min=0, max=self.rel_emb.num_embeddings - 1)  # [B,L]
        rel_e = self.rel_emb(rel)  # [B,L,D]

        mask = (hist != 0).unsqueeze(-1)  # [B,L,1]
        hist_e = hist_e + rel_e
        hist_e = hist_e * mask

        q = self.q_short(last_e)
        K = self.k_short(hist_e)
        V = self.v_short(hist_e)
        short = self.attn_pool(q, K, V)  # [B,D]

        # -------- long-term over hop2 items --------
        # make variable lists into padded tensor
        maxN = max([len(x) for x in hop2_items_list])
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
                items_pad[b, :n] = items
                # relative distance in neighbor-user seq: bigger distance less important
                # چون seq max=99، clamp می‌کنیم
                rel2 = (pos2.max() - pos2).clamp(min=0, max=self.rel_emb.num_embeddings - 1)
                rel_pad[b, :n] = rel2
                mask2[b, :n] = 1.0

            hop2_e = self.i_emb(items_pad) + self.rel_emb(rel_pad)  # [B,N,D]
            hop2_e = hop2_e * mask2.unsqueeze(-1)

            q2 = self.q_long(u_e + last_e)
            K2 = self.k_long(hop2_e)
            V2 = self.v_long(hop2_e)
            long = self.attn_pool(q2, K2, V2)

        # -------- fusion --------
        ctx = self.fuse(torch.cat([u_e, short, long], dim=1))  # [B,D]
        return ctx

    def score(self, ctx, items):
        # ctx: [B,D], items: [B] or [B,K]
        e = self.i_emb(items)
        return (ctx.unsqueeze(1) * e).sum(dim=-1) if items.dim() == 2 else (ctx * e).sum(dim=-1)

def bpr_loss(pos, neg):
    return -torch.log(torch.sigmoid(pos - neg) + 1e-12).mean()

def main():
    files = sorted(glob(os.path.join(TRAIN_CHUNKS_DIR, "chunk_*.npz")))[:MAX_FILES]
    print("train files:", files, flush=True)

    ds = DGSRChunkDataset(files)
    dl = DataLoader(ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=0, collate_fn=collate_fn)

    model = DGSRLike(n_users=n_users, n_items=NUM_ITEMS, emb_dim=EMB_DIM, hid_dim=HID_DIM, max_rel=MAX_REL).to(DEVICE)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)

    steps = 0
    t0 = time.time()
    for batch in dl:
        u, hist, hl, y, hop2_items, hop2_pos = batch
        u = u.to(DEVICE); hist = hist.to(DEVICE); hl = hl.to(DEVICE); y = y.to(DEVICE)

        ctx = model(u, hist, hl, hop2_items, hop2_pos)

        # negative sampling
        neg = torch.randint(low=1, high=NUM_ITEMS, size=(len(u), NEG_K), device=DEVICE)

        pos_score = model.score(ctx, y)                 # [B]
        neg_score = model.score(ctx, neg).mean(dim=1)   # [B] average over K neg

        loss = bpr_loss(pos_score, neg_score)

        opt.zero_grad()
        loss.backward()
        opt.step()

        steps += 1
        if steps % 100 == 0:
            print(f"step {steps} loss {loss.item():.4f} elapsed {int(time.time()-t0)}s", flush=True)

        if steps >= 500:   # فقط تست اولیه
            break

    torch.save(model.state_dict(), "dgsr_like_test.pt")
    print("saved dgsr_like_test.pt", flush=True)

if __name__ == "__main__":
    main()
