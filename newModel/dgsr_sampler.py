import os
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from glob import glob

# ---------------- CONFIG ----------------
TRAIN_CHUNKS_DIR = "dgsr_train_chunks"
IDX_DIR = "dgsr_item_index"
CACHE = "C:/Users/Rayan Tech/Desktop/Graph mining project/src/data/processed/installed_cache_idx.npz"

# hop sampling sizes (برای شروع کوچک)
K_ITEM2USER = 5     # hop1: per seed item چند user
K_USER2ITEM = 5     # hop2: per neighbor user چند item

BATCH_SIZE = 32
DEVICE = "cpu"
SEED = 42

# فقط برای تست: چند فایل اول
MAX_FILES = 1   # 1 یعنی فقط chunk_0000

rng = np.random.default_rng(SEED)

# ---------------- Load indices (mmap) ----------------
item_ptr = np.load(os.path.join(IDX_DIR, "item_ptr.npy"), mmap_mode="r")
item_users = np.load(os.path.join(IDX_DIR, "item_users.npy"), mmap_mode="r")
item_pos = np.load(os.path.join(IDX_DIR, "item_pos.npy"), mmap_mode="r")
NUM_ITEMS = int(np.load(os.path.join(IDX_DIR, "num_items.npy"))[0])

cache = np.load(CACHE, allow_pickle=False)
offsets = cache["offsets"].astype(np.int64)
apps_flat = cache["apps_flat"].astype(np.int32)
n_users = len(offsets) - 1

print("NUM_ITEMS:", NUM_ITEMS, "min/max apps_flat:", int(apps_flat.min()), int(apps_flat.max()), flush=True)

def sample_users_for_item(it, k):
    """item -> users (و position آن item در seq آن user)"""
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

def sample_items_for_user(u, k):
    """user -> items (و position هر item در seq user)"""
    s = int(offsets[u])
    e = int(offsets[u + 1])
    if e <= s:
        return np.empty(0, dtype=np.int32), np.empty(0, dtype=np.int16)

    seq = apps_flat[s:e]
    pos = np.arange(len(seq), dtype=np.int16)

    if len(seq) <= k:
        pick = np.arange(len(seq))
    else:
        # recency-biased sampling: از آخرها بیشتر
        w = np.linspace(0.1, 1.0, len(seq)).astype(np.float32)
        w = w / w.sum()
        pick = rng.choice(len(seq), size=k, replace=False, p=w)

    return seq[pick].astype(np.int32), pos[pick].astype(np.int16)

class DGSRChunkDataset(Dataset):
    def __init__(self, chunk_files):
        self.files = chunk_files
        self.data = []
        for f in self.files:
            d = np.load(f)
            self.data.append({
                "u": d["u"],
                "hist": d["hist"],
                "hist_len": d["hist_len"],
                "target": d["target"]
            })
        # ساخت اندیس کلی روی همه فایل‌ها
        self.index = []
        for fi, d in enumerate(self.data):
            n = len(d["u"])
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

        # hop0 seeds (حذف padding=0)
        seeds = hist[-hl:] if hl > 0 else np.empty(0, dtype=np.int32)
        seeds = seeds[(seeds != 0)]

        # hop1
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

        # hop2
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

        return (u, hist, hl, y, hop1_users, hop1_u_pos, hop2_items, hop2_i_pos)

def collate_fn(batch):
    u = torch.tensor([b[0] for b in batch], dtype=torch.long)
    hist = torch.tensor(np.stack([b[1] for b in batch]), dtype=torch.long)
    hl = torch.tensor([b[2] for b in batch], dtype=torch.long)
    y = torch.tensor([b[3] for b in batch], dtype=torch.long)

    hop1_users = [torch.tensor(b[4], dtype=torch.long) for b in batch]
    hop1_pos = [torch.tensor(b[5], dtype=torch.long) for b in batch]
    hop2_items = [torch.tensor(b[6], dtype=torch.long) for b in batch]
    hop2_pos = [torch.tensor(b[7], dtype=torch.long) for b in batch]

    return u, hist, hl, y, hop1_users, hop1_pos, hop2_items, hop2_pos

if __name__ == "__main__":
    files = sorted(glob(os.path.join(TRAIN_CHUNKS_DIR, "chunk_*.npz")))[:MAX_FILES]
    print("using files:", files, flush=True)

    ds = DGSRChunkDataset(files)
    dl = DataLoader(ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=0, collate_fn=collate_fn)

    # تست 2 batch
    for step, batch in enumerate(dl, 1):
        u, hist, hl, y, hop1_users, hop1_pos, hop2_items, hop2_pos = batch
        print("\nBatch", step)
        print("u:", u.shape, "hist:", hist.shape, "hl:", hl.shape, "y:", y.shape)
        print("hop1 lens (first 5):", [len(x) for x in hop1_users[:5]])
        print("hop2 lens (first 5):", [len(x) for x in hop2_items[:5]])
        if step == 2:
            break
