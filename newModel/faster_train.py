import os
import time
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from glob import glob

# ======================
# Config
# ======================
TRAIN_CHUNKS_DIR = "dgsr_train_chunks"
CACHE = "C:/Users/Rayan Tech/Desktop/Graph mining project/src/data/processed/installed_cache_idx.npz"

VAL = "dgsr_val.npz"
MODEL_OUT = "dgsr_fast_12k.pt"

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
SEED = 42
np.random.seed(SEED)
torch.manual_seed(SEED)

BATCH_SIZE = 128
EPOCHS = 3
MAX_FILES = 5

MAX_STEPS_PER_EPOCH = 12_000   # ⭐⭐ این همون چیزیه که خواستی

LR = 1e-3
GRAD_CLIP = 1.0

EMB_DIM = 64
HID_DIM = 128
NEG_K = 20

# ======================
# Load cache
# ======================
cache = np.load(CACHE, allow_pickle=False)
offsets = cache["offsets"].astype(np.int64)
apps_flat = cache["apps_flat"].astype(np.int32)

n_users = len(offsets) - 1
NUM_ITEMS = int(apps_flat.max()) + 1

print("n_users:", n_users, "NUM_ITEMS:", NUM_ITEMS, "DEVICE:", DEVICE, flush=True)

# ======================
# Dataset
# ======================
class DGSRFastDataset(Dataset):
    def __init__(self, chunk_files):
        self.data = []
        self.index = []
        for fi, f in enumerate(chunk_files):
            d = np.load(f)
            pack = {
                "u": d["u"].astype(np.int64),
                "hist": d["hist"].astype(np.int64),
                "hl": d["hist_len"].astype(np.int64),
                "y": d["target"].astype(np.int64),
            }
            self.data.append(pack)
            self.index.extend([(fi, i) for i in range(len(pack["u"]))])

    def __len__(self):
        return len(self.index)

    def __getitem__(self, idx):
        fi, i = self.index[idx]
        d = self.data[fi]
        return d["u"][i], d["hist"][i], d["hl"][i], d["y"][i]

def collate_fn(batch):
    u = torch.tensor([b[0] for b in batch], dtype=torch.long)
    hist = torch.tensor(np.stack([b[1] for b in batch]), dtype=torch.long)
    hl = torch.tensor([b[2] for b in batch], dtype=torch.long)
    y = torch.tensor([b[3] for b in batch], dtype=torch.long)
    return u, hist, hl, y

# ======================
# Model
# ======================
class DGSRFast(nn.Module):
    def __init__(self, n_users, n_items, emb_dim=64, hid_dim=128):
        super().__init__()
        self.u_emb = nn.Embedding(n_users, emb_dim)
        self.i_emb = nn.Embedding(n_items, emb_dim, padding_idx=0)

        self.q = nn.Linear(emb_dim, emb_dim, bias=False)
        self.k = nn.Linear(emb_dim, emb_dim, bias=False)
        self.v = nn.Linear(emb_dim, emb_dim, bias=False)

        self.fuse = nn.Sequential(
            nn.Linear(emb_dim * 3, hid_dim),
            nn.ReLU(),
            nn.Linear(hid_dim, emb_dim),
        )

        nn.init.normal_(self.u_emb.weight, std=0.1)
        nn.init.normal_(self.i_emb.weight, std=0.1)

    def forward(self, u, hist, hl):
        B, L = hist.shape
        u_e = self.u_emb(u)

        start = (L - hl).clamp(min=0)
        last_idx = (hl - 1).clamp(min=0)
        last_item = hist[torch.arange(B), start + last_idx]
        last_e = self.i_emb(last_item)

        hist_e = self.i_emb(hist)
        mask = (hist != 0)

        q = self.q(last_e)
        K = self.k(hist_e)
        V = self.v(hist_e)

        scores = (q.unsqueeze(1) * K).sum(-1) / (K.size(-1) ** 0.5)
        scores = scores.masked_fill(~mask, -1e9)
        w = torch.softmax(scores, dim=1)

        short = (w.unsqueeze(-1) * V).sum(dim=1)

        ctx = self.fuse(torch.cat([u_e, short, last_e], dim=1))
        return ctx

    def score(self, ctx, items):
        e = self.i_emb(items)
        if items.dim() == 1:
            return (ctx * e).sum(-1)
        else:
            return (ctx.unsqueeze(1) * e).sum(-1)

# ======================
# Loss
# ======================
def bpr_loss(pos, neg):
    return -torch.log(torch.sigmoid(pos.unsqueeze(1) - neg) + 1e-12).mean()

# ======================
# Train
# ======================
def train():
    files = sorted(glob(os.path.join(TRAIN_CHUNKS_DIR, "chunk_*.npz")))[:MAX_FILES]
    print("train files:", files, flush=True)

    ds = DGSRFastDataset(files)
    dl = DataLoader(ds, batch_size=BATCH_SIZE, shuffle=True,
                    num_workers=0, collate_fn=collate_fn)

    model = DGSRFast(n_users, NUM_ITEMS, EMB_DIM, HID_DIM).to(DEVICE)
    opt = torch.optim.Adam(model.parameters(), lr=LR)

    global_step = 0

    for ep in range(1, EPOCHS + 1):
        model.train()
        t0 = time.time()
        ep_step = 0
        ep_loss = 0.0

        for u, hist, hl, y in dl:
            if ep_step >= MAX_STEPS_PER_EPOCH:
                break

            u = u.to(DEVICE)
            hist = hist.to(DEVICE)
            hl = hl.to(DEVICE)
            y = y.to(DEVICE)

            ctx = model(u, hist, hl)

            neg = torch.randint(1, NUM_ITEMS, (u.size(0), NEG_K), device=DEVICE)
            pos_scores = model.score(ctx, y)
            neg_scores = model.score(ctx, neg)

            loss = bpr_loss(pos_scores, neg_scores)

            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
            opt.step()

            ep_step += 1
            global_step += 1
            ep_loss += loss.item()

            if ep_step % 500 == 0:
                print(
                    f"epoch {ep} step {ep_step}/{MAX_STEPS_PER_EPOCH} "
                    f"avg_loss {ep_loss/ep_step:.4f} "
                    f"time {int(time.time()-t0)}s",
                    flush=True
                )

        print(
            f"Epoch {ep} DONE | steps={ep_step} "
            f"avg_loss={ep_loss/max(ep_step,1):.4f}",
            flush=True
        )

    torch.save(model.state_dict(), MODEL_OUT)
    print("saved", MODEL_OUT, flush=True)
    return model

# ======================
# Main
# ======================
if __name__ == "__main__":
    train()
