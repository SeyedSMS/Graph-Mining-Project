import numpy as np
import torch
import torch.nn as nn
from glob import glob
import os

from trainModel import DGSRLike  # اگر جداست، کپی کلاس مدل

CACHE = "C:/Users/Rayan Tech/Desktop/Graph mining project/src/data/processed/installed_cache_idx.npz"
IDX_DIR = "dgsr_item_index"
VAL = "dgsr_val.npz"
MODEL_PATH = "dgsr_like_test.pt"

DEVICE = "cpu"
EMB_DIM = 64
HID_DIM = 128
MAX_REL = 128
NUM_CAND = 200
TOPK = 10

def main():
    NUM_ITEMS = int(np.load(os.path.join(IDX_DIR, "num_items.npy"))[0])

    data = np.load(CACHE, allow_pickle=False)
    offsets = data["offsets"].astype(np.int64)
    apps_flat = data["apps_flat"].astype(np.int32)
    n_users = len(offsets) - 1

    val = np.load(VAL)
    U = val["u"]
    HIST = val["hist"]
    HL = val["hist_len"]
    T = val["target"]

    model = DGSRLike(n_users=n_users, n_items=NUM_ITEMS, emb_dim=EMB_DIM, hid_dim=HID_DIM, max_rel=MAX_REL).to(DEVICE)
    model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
    model.eval()

    hits = 0
    total = 0

    for i in range(len(U)):
        u = int(U[i])
        hist = HIST[i]
        hl = int(HL[i])
        tgt = int(T[i])

        # اینجا hop2 را خالی می‌گذاریم (فقط short-term)
        hop2_items = [torch.empty(0, dtype=torch.long)]
        hop2_pos = [torch.empty(0, dtype=torch.long)]

        with torch.no_grad():
            ctx = model(
                torch.tensor([u]),
                torch.tensor([hist]),
                torch.tensor([hl]),
                hop2_items,
                hop2_pos
            )  # [1,D]

        # candidates رندوم (برای تست)
        cand = np.random.randint(1, NUM_ITEMS, size=NUM_CAND, dtype=np.int32)

        items_t = torch.tensor(cand, dtype=torch.long).unsqueeze(0)
        with torch.no_grad():
            scores = model.score(ctx, items_t).squeeze(0).cpu().numpy()

        top_idx = np.argsort(-scores)[:TOPK]
        recs = cand[top_idx]

        if tgt in recs:
            hits += 1
        total += 1

        if total % 500 == 0:
            print("eval", total, "hit@10", hits/total)

    print("FINAL hit@10:", hits/total)

if __name__ == "__main__":
    main()
