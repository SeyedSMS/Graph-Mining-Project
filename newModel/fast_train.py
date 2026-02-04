# import os
# import time
# import numpy as np
# import torch
# import torch.nn as nn
# from torch.utils.data import DataLoader
# from glob import glob
#
# # =======================
# # Paths
# # =======================
# TRAIN_CHUNKS_DIR = "dgsr_train_chunks"
# IDX_DIR = "dgsr_item_index"
# CACHE = "C:/Users/Rayan Tech/Desktop/Graph mining project/src/data/processed/installed_cache_idx.npz"
#
# VAL = "dgsr_val.npz"
# MODEL_OUT = "dgsr_like_improved.pt"
#
# # (اختیاری) اگر related graph داری و می‌خوای نگتیو سخت بسازی:
# TRANS = "related_transitions.npz"
# USE_RELATED_HARD_NEG = True
#
# # =======================
# # Train Config
# # =======================
# SEED = 42
# rng = np.random.default_rng(SEED)
# torch.manual_seed(SEED)
#
# DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
# torch.set_num_threads(max(1, os.cpu_count() // 2))
#
# BATCH_SIZE = 64
# NUM_WORKERS = 0
#
# EPOCHS = 2                 # برای شروع. اگر وقت داری 5-10 بهتر
# MAX_FILES = 5              # تعداد chunk_* که می‌خونی (بیشتر = بهتر)
# LR = 1e-3
# WEIGHT_DECAY = 0.0
# GRAD_CLIP = 1.0
#
# EMB_DIM = 64
# HID_DIM = 128
# MAX_REL = 128
#
# # hop sampling (مثل کد قبلی)
# K_ITEM2USER = 5
# K_USER2ITEM = 5
#
# # negatives
# NEG_K = 20                 # تعداد نگتیوها برای هر نمونه (بیشتر = بهتر ولی کندتر)
# HARD_NEG_RATIO = 0.5       # چه سهمی از نگتیوها "سخت" باشند (۰.۳ تا ۰.۷ خوبه)
# POPULAR_POOL = 5000        # pool آیتم‌های محبوب/پر-degree برای hard neg
#
# # Eval sampled config (1 pos + 999 neg)
# EVAL_NEG = 999
# TOPK = 10
#
#
# # =======================
# # Load indices
# # =======================
# item_ptr = np.load(os.path.join(IDX_DIR, "item_ptr.npy"), mmap_mode="r")
# item_users = np.load(os.path.join(IDX_DIR, "item_users.npy"), mmap_mode="r")
# item_pos = np.load(os.path.join(IDX_DIR, "item_pos.npy"), mmap_mode="r")
# NUM_ITEMS = int(np.load(os.path.join(IDX_DIR, "num_items.npy"))[0])
#
# cache = np.load(CACHE, allow_pickle=False)
# offsets = cache["offsets"].astype(np.int64)
# apps_flat = cache["apps_flat"].astype(np.int32)
# n_users = len(offsets) - 1
#
# print("NUM_ITEMS:", NUM_ITEMS, "n_users:", n_users, "DEVICE:", DEVICE, flush=True)
#
#
# # =======================
# # Related transitions (optional hard neg)
# # =======================
# if USE_RELATED_HARD_NEG and os.path.exists(TRANS):
#     trans = np.load(TRANS)
#     unique_src = trans["unique_src"].astype(np.int64)
#     ptr_rel = trans["ptr"].astype(np.int64)
#     dst_rel = trans["dst"].astype(np.int64)
#     p_rel = trans["p"].astype(np.float32)
#     src2row_rel = {int(s): i for i, s in enumerate(unique_src)}
#     print("Related graph loaded for hard negatives.", flush=True)
# else:
#     USE_RELATED_HARD_NEG = False
#     src2row_rel = None
#     ptr_rel = dst_rel = p_rel = None
#     print("Related graph NOT used for hard negatives.", flush=True)
#
#
# # =======================
# # Helpers: hop sampling
# # =======================
# def sample_users_for_item(it, k):
#     s = int(item_ptr[it]); e = int(item_ptr[it + 1])
#     if e <= s:
#         return np.empty(0, dtype=np.int32), np.empty(0, dtype=np.int16)
#     size = e - s
#     if size <= k:
#         idx = np.arange(s, e, dtype=np.int64)
#     else:
#         idx = rng.integers(low=s, high=e, size=k, dtype=np.int64)
#     return item_users[idx].astype(np.int32), item_pos[idx].astype(np.int16)
#
# def sample_items_for_user(u, k):
#     s = int(offsets[u]); e = int(offsets[u + 1])
#     if e <= s:
#         return np.empty(0, dtype=np.int32), np.empty(0, dtype=np.int16)
#     seq = apps_flat[s:e]
#     pos = np.arange(len(seq), dtype=np.int16)
#     if len(seq) <= k:
#         pick = np.arange(len(seq))
#     else:
#         w = np.linspace(0.1, 1.0, len(seq)).astype(np.float32)
#         w = w / w.sum()
#         pick = rng.choice(len(seq), size=k, replace=False, p=w)
#     return seq[pick].astype(np.int32), pos[pick].astype(np.int16)
#
# def build_hop2(hist, hl):
#     seeds = hist[-hl:] if hl > 0 else np.empty(0, dtype=np.int32)
#     seeds = seeds[(seeds != 0)]
#     if len(seeds) == 0:
#         return np.empty(0, dtype=np.int32), np.empty(0, dtype=np.int16)
#
#     # hop1 users from seed items
#     hop1_users_all, hop1_pos_all = [], []
#     for it in seeds:
#         us, ps = sample_users_for_item(int(it), K_ITEM2USER)
#         if len(us) > 0:
#             hop1_users_all.append(us)
#             hop1_pos_all.append(ps)
#
#     if len(hop1_users_all) == 0:
#         return np.empty(0, dtype=np.int32), np.empty(0, dtype=np.int16)
#
#     hop1_users = np.concatenate(hop1_users_all).astype(np.int32)
#
#     # hop2 items from hop1 users
#     hop2_items_all, hop2_pos_all = [], []
#     for nu in hop1_users:
#         it2, ps2 = sample_items_for_user(int(nu), K_USER2ITEM)
#         if len(it2) > 0:
#             hop2_items_all.append(it2)
#             hop2_pos_all.append(ps2)
#
#     if len(hop2_items_all) == 0:
#         return np.empty(0, dtype=np.int32), np.empty(0, dtype=np.int16)
#
#     hop2_items = np.concatenate(hop2_items_all).astype(np.int32)
#     hop2_pos = np.concatenate(hop2_pos_all).astype(np.int16)
#     return hop2_items, hop2_pos
#
#
# # =======================
# # Dataset
# # =======================
# class DGSRChunkDataset(torch.utils.data.Dataset):
#     def __init__(self, chunk_files):
#         self.data = []
#         self.index = []
#         for fi, f in enumerate(chunk_files):
#             d = np.load(f)
#             pack = {
#                 "u": d["u"].astype(np.int64),
#                 "hist": d["hist"].astype(np.int64),
#                 "hist_len": d["hist_len"].astype(np.int64),
#                 "target": d["target"].astype(np.int64),
#             }
#             self.data.append(pack)
#             n = len(pack["u"])
#             self.index.extend([(fi, i) for i in range(n)])
#
#     def __len__(self):
#         return len(self.index)
#
#     def __getitem__(self, idx):
#         fi, i = self.index[idx]
#         d = self.data[fi]
#         u = int(d["u"][i])
#         hist = d["hist"][i].astype(np.int64)
#         hl = int(d["hist_len"][i])
#         y = int(d["target"][i])
#
#         hop2_items, hop2_pos = build_hop2(hist.astype(np.int32), hl)
#         return (u, hist, hl, y, hop2_items.astype(np.int64), hop2_pos.astype(np.int64))
#
# def collate_fn(batch):
#     u = torch.tensor([b[0] for b in batch], dtype=torch.long)
#     hist = torch.tensor(np.stack([b[1] for b in batch]), dtype=torch.long)
#     hl = torch.tensor([b[2] for b in batch], dtype=torch.long)
#     y = torch.tensor([b[3] for b in batch], dtype=torch.long)
#     hop2_items = [torch.tensor(b[4], dtype=torch.long) for b in batch]
#     hop2_pos = [torch.tensor(b[5], dtype=torch.long) for b in batch]
#     return u, hist, hl, y, hop2_items, hop2_pos
#
#
# # =======================
# # Model
# # =======================
# class DGSRLike(nn.Module):
#     def __init__(self, n_users, n_items, emb_dim=64, hid_dim=128, max_rel=128):
#         super().__init__()
#         self.u_emb = nn.Embedding(n_users, emb_dim)
#         self.i_emb = nn.Embedding(n_items, emb_dim, padding_idx=0)
#         self.rel_emb = nn.Embedding(max_rel + 1, emb_dim)
#
#         nn.init.normal_(self.u_emb.weight, std=0.1)
#         nn.init.normal_(self.i_emb.weight, std=0.1)
#         nn.init.normal_(self.rel_emb.weight, std=0.1)
#
#         self.q_short = nn.Linear(emb_dim, emb_dim, bias=False)
#         self.k_short = nn.Linear(emb_dim, emb_dim, bias=False)
#         self.v_short = nn.Linear(emb_dim, emb_dim, bias=False)
#
#         self.q_long = nn.Linear(emb_dim, emb_dim, bias=False)
#         self.k_long = nn.Linear(emb_dim, emb_dim, bias=False)
#         self.v_long = nn.Linear(emb_dim, emb_dim, bias=False)
#
#         self.fuse = nn.Sequential(
#             nn.Linear(emb_dim * 3, hid_dim),
#             nn.ReLU(),
#             nn.Linear(hid_dim, emb_dim),
#         )
#
#     @staticmethod
#     def attn_pool(q, K, V):
#         scores = (q.unsqueeze(1) * K).sum(dim=-1) / (K.size(-1) ** 0.5)
#         w = torch.softmax(scores, dim=1)
#         return (w.unsqueeze(-1) * V).sum(dim=1)
#
#     def forward(self, u, hist, hl, hop2_items_list, hop2_pos_list):
#         B, L = hist.shape
#         u_e = self.u_emb(u)
#
#         last_idx = (hl - 1).clamp(min=0)
#         start = (L - hl).clamp(min=0)
#         last_item = hist[torch.arange(B, device=hist.device), start + last_idx]
#         last_e = self.i_emb(last_item)
#
#         # short-term
#         hist_e = self.i_emb(hist)
#         pos = torch.arange(L, device=hist.device).unsqueeze(0).repeat(B, 1)
#         pos_in_hist = (pos - start.unsqueeze(1)).clamp(min=0)
#         rel = (hl.unsqueeze(1) - 1 - pos_in_hist).clamp(min=0, max=self.rel_emb.num_embeddings - 1)
#         rel_e = self.rel_emb(rel)
#
#         mask = (hist != 0).unsqueeze(-1)
#         hist_e = (hist_e + rel_e) * mask
#
#         q = self.q_short(last_e)
#         K = self.k_short(hist_e)
#         V = self.v_short(hist_e)
#         short = self.attn_pool(q, K, V)
#
#         # long-term
#         maxN = max((len(x) for x in hop2_items_list), default=0)
#         if maxN == 0:
#             long = torch.zeros_like(short)
#         else:
#             items_pad = torch.zeros((B, maxN), dtype=torch.long, device=hist.device)
#             rel_pad = torch.zeros((B, maxN), dtype=torch.long, device=hist.device)
#             mask2 = torch.zeros((B, maxN), dtype=torch.float32, device=hist.device)
#
#             for b in range(B):
#                 items = hop2_items_list[b].to(hist.device)
#                 pos2 = hop2_pos_list[b].to(hist.device)
#                 n = len(items)
#                 if n == 0:
#                     continue
#                 items_pad[b, :n] = items
#                 rel2 = (pos2.max() - pos2).clamp(min=0, max=self.rel_emb.num_embeddings - 1)
#                 rel_pad[b, :n] = rel2
#                 mask2[b, :n] = 1.0
#
#             hop2_e = self.i_emb(items_pad) + self.rel_emb(rel_pad)
#             hop2_e = hop2_e * mask2.unsqueeze(-1)
#
#             q2 = self.q_long(u_e + last_e)
#             K2 = self.k_long(hop2_e)
#             V2 = self.v_long(hop2_e)
#             long = self.attn_pool(q2, K2, V2)
#
#         ctx = self.fuse(torch.cat([u_e, short, long], dim=1))
#         return ctx
#
#     def score(self, ctx, items):
#         e = self.i_emb(items)
#         return (ctx.unsqueeze(1) * e).sum(dim=-1) if items.dim() == 2 else (ctx * e).sum(dim=-1)
#
#
# # =======================
# # Better BPR (use all negatives)
# # =======================
# def bpr_loss_all(pos_scores, neg_scores):
#     """
#     pos_scores: [B]
#     neg_scores: [B,K]
#     """
#     # maximize pos > neg
#     return -torch.log(torch.sigmoid(pos_scores.unsqueeze(1) - neg_scores) + 1e-12).mean()
#
#
# # =======================
# # Hard negative sampling
# # =======================
# def build_popular_pool():
#     # محبوبیت تقریبی: degree در item_ptr (تعداد یوزرهایی که اون آیتم رو داشتن)
#     deg = (item_ptr[1:] - item_ptr[:-1]).astype(np.int64)  # [NUM_ITEMS]
#     # 0 padding را کنار بگذار
#     top = np.argsort(-deg)[1:POPULAR_POOL+1]
#     return top.astype(np.int64)
#
# POPULAR_ITEMS = build_popular_pool()
#
# def related_neighbors_for_seed(seed, topn=50):
#     if not USE_RELATED_HARD_NEG:
#         return np.empty(0, dtype=np.int64)
#     j = src2row_rel.get(int(seed))
#     if j is None:
#         return np.empty(0, dtype=np.int64)
#     a, b = int(ptr_rel[j]), int(ptr_rel[j+1])
#     if b <= a:
#         return np.empty(0, dtype=np.int64)
#     d = dst_rel[a:b].astype(np.int64)
#     pr = p_rel[a:b]
#     if len(d) <= topn:
#         return d
#     idx = np.argpartition(-pr, topn)[:topn]
#     return d[idx]
#
# def sample_negatives_batch(y, hist, hop2_items_list, neg_k):
#     """
#     y: [B]
#     hist: [B,L]
#     hop2_items_list: list[tensor] each [Ni]
#     """
#     B = y.shape[0]
#     neg = np.empty((B, neg_k), dtype=np.int64)
#
#     for b in range(B):
#         tgt = int(y[b].item())
#         hist_set = set(int(x) for x in hist[b].detach().cpu().numpy() if x != 0)
#         hist_set.add(tgt)
#
#         hard_k = int(neg_k * HARD_NEG_RATIO)
#         rand_k = neg_k - hard_k
#
#         hard_pool = []
#
#         # 1) محبوب‌ها
#         hard_pool.append(POPULAR_ITEMS)
#
#         # 2) hop2 items (از کاربرای مشابه)
#         hop2_np = hop2_items_list[b].detach().cpu().numpy()
#         if hop2_np.size > 0:
#             hard_pool.append(hop2_np.astype(np.int64))
#
#         # 3) related neighbors از آخرین آیتم history (اختیاری)
#         # آخرین آیتم واقعی را پیدا کن
#         seq = [x for x in hist[b].detach().cpu().numpy().tolist() if x != 0]
#         if len(seq) > 0 and USE_RELATED_HARD_NEG:
#             nb = related_neighbors_for_seed(seq[-1], topn=200)
#             if nb.size > 0:
#                 hard_pool.append(nb)
#
#         hard_pool = np.unique(np.concatenate(hard_pool)).astype(np.int64) if len(hard_pool) else np.empty(0, dtype=np.int64)
#
#         # hard picks
#         hard_negs = []
#         if hard_pool.size > 0:
#             # کمی oversample و بعد فیلتر
#             pick = hard_pool[rng.integers(0, len(hard_pool), size=hard_k * 3)]
#             pick = [int(x) for x in pick if int(x) not in hist_set and int(x) > 0]
#             # unique
#             seen = set()
#             for x in pick:
#                 if x not in seen:
#                     seen.add(x)
#                     hard_negs.append(x)
#                 if len(hard_negs) >= hard_k:
#                     break
#
#         # random picks
#         rand_negs = []
#         while len(rand_negs) < rand_k:
#             x = int(rng.integers(1, NUM_ITEMS))
#             if x in hist_set:
#                 continue
#             rand_negs.append(x)
#
#         # اگر hard کافی نبود، با random پر کن
#         while len(hard_negs) < hard_k:
#             x = int(rng.integers(1, NUM_ITEMS))
#             if x in hist_set:
#                 continue
#             hard_negs.append(x)
#
#         neg[b, :] = np.array(hard_negs + rand_negs, dtype=np.int64)
#
#     return torch.from_numpy(neg)
#
#
# # =======================
# # Train
# # =======================
# def train():
#     files = sorted(glob(os.path.join(TRAIN_CHUNKS_DIR, "chunk_*.npz")))[:MAX_FILES]
#     print("train files:", files, flush=True)
#
#     ds = DGSRChunkDataset(files)
#     dl = DataLoader(ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=NUM_WORKERS, collate_fn=collate_fn)
#
#     model = DGSRLike(n_users=n_users, n_items=NUM_ITEMS, emb_dim=EMB_DIM, hid_dim=HID_DIM, max_rel=MAX_REL).to(DEVICE)
#     opt = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
#
#     t0 = time.time()
#     step = 0
#
#     model.train()
#     for ep in range(1, EPOCHS + 1):
#         for batch in dl:
#             u, hist, hl, y, hop2_items, hop2_pos = batch
#             u = u.to(DEVICE); hist = hist.to(DEVICE); hl = hl.to(DEVICE); y = y.to(DEVICE)
#             hop2_items = [x.to(DEVICE) for x in hop2_items]
#             hop2_pos = [x.to(DEVICE) for x in hop2_pos]
#
#             ctx = model(u, hist, hl, hop2_items, hop2_pos)   # [B,D]
#
#             # better negatives
#             neg = sample_negatives_batch(y, hist, hop2_items, NEG_K).to(DEVICE)  # [B,K]
#
#             pos_scores = model.score(ctx, y)        # [B]
#             neg_scores = model.score(ctx, neg)      # [B,K]  <-- مهم: mean قبل loss نگیریم
#
#             loss = bpr_loss_all(pos_scores, neg_scores)
#
#             opt.zero_grad(set_to_none=True)
#             loss.backward()
#             if GRAD_CLIP is not None:
#                 torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
#             opt.step()
#
#             step += 1
#             if step % 200 == 0:
#                 print(f"ep {ep} step {step} loss {loss.item():.4f} elapsed {int(time.time()-t0)}s", flush=True)
#
#     torch.save(model.state_dict(), MODEL_OUT)
#     print("saved", MODEL_OUT, flush=True)
#     return model
#
#
# # =======================
# # Eval (sampled 1 pos + 999 neg) with hop2
# # =======================
# def build_hop2_eval(hist, hl):
#     hop2_items, hop2_pos = build_hop2(hist.astype(np.int32), hl)
#     return hop2_items.astype(np.int64), hop2_pos.astype(np.int64)
#
# def sample_negatives_eval(num_items, hist_set, tgt, n):
#     negs = []
#     while len(negs) < n:
#         x = int(rng.integers(1, num_items))
#         if x == tgt:
#             continue
#         if x in hist_set:
#             continue
#         negs.append(x)
#     return np.array(negs, dtype=np.int64)
#
# def evaluate(model):
#     val = np.load(VAL)
#     U = val["u"].astype(np.int64)
#     HIST = val["hist"].astype(np.int64)
#     HL = val["hist_len"].astype(np.int64)
#     T = val["target"].astype(np.int64)
#
#     model.eval()
#     hits = 0
#     total = 0
#
#     with torch.no_grad():
#         for i in range(len(U)):
#             u = int(U[i])
#             hist = HIST[i]
#             hl = int(HL[i])
#             tgt = int(T[i])
#
#             hop2_items, hop2_pos = build_hop2_eval(hist, hl)
#
#             hist_set = set(int(x) for x in hist if x != 0)
#             negs = sample_negatives_eval(NUM_ITEMS, hist_set, tgt, EVAL_NEG)
#             cand = np.concatenate([np.array([tgt], dtype=np.int64), negs])  # [1000]
#
#             u_t = torch.tensor([u], dtype=torch.long, device=DEVICE)
#             hist_t = torch.from_numpy(hist).to(DEVICE, dtype=torch.long).unsqueeze(0)
#             hl_t = torch.tensor([hl], dtype=torch.long, device=DEVICE)
#
#             hop2_items_t = torch.from_numpy(hop2_items).to(DEVICE, dtype=torch.long)
#             hop2_pos_t = torch.from_numpy(hop2_pos).to(DEVICE, dtype=torch.long)
#
#             ctx = model(u_t, hist_t, hl_t, [hop2_items_t], [hop2_pos_t])  # [1,D]
#
#             items_t = torch.from_numpy(cand).to(DEVICE, dtype=torch.long).unsqueeze(0)  # [1,1000]
#             scores = model.score(ctx, items_t).squeeze(0).cpu().numpy()
#
#             top_idx = np.argsort(-scores)[:TOPK]
#             recs = cand[top_idx]
#
#             hits += int(tgt in recs)
#             total += 1
#
#             if total % 500 == 0:
#                 print("eval", total, "hit@10", hits / total, flush=True)
#
#     print("FINAL hit@10:", hits / max(total, 1), flush=True)
#
#
# def main():
#     model = train()
#     evaluate(model)
#
# if __name__ == "__main__":
#     main()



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
CACHE = "installed_cache_idx.npz"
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
