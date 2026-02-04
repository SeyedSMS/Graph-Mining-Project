import time
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

# ----------------------------
# Paths
import time
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

# ----------------------------
# Paths
# ----------------------------

import sys
from pathlib import Path
project_root = Path(__file__).parent.parent.parent.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))
from config import (
    EMB_GNN_USER, EMB_GNN_APP, PROCESSED_CACHE_IDX, PROCESSED_VOCAB,
    MODEL_GRU4REC_GNN
)

# GNN embeddings (از LightGCN خروجی گرفتی)
GNN_USER_EMB = EMB_GNN_USER  # shape: [1000000, 64]

# ----------------------------
CACHE = PROCESSED_CACHE_IDX
VOCAB = PROCESSED_VOCAB
OUT_CKPT = MODEL_GRU4REC_GNN

# GNN embeddings (از LightGCN خروجی گرفتی)
GNN_APP_EMB = EMB_GNN_APP   # shape: [45231, 64]

# ----------------------------
# ----------------------------
# CPU-friendly settings
# ----------------------------
DEVICE = "cpu"

SEED = 42
TRAIN_USERS_N = 100_000
VAL_USERS_N = 5_000

MAX_LEN = 80
BATCH_SIZE = 8
EMB_DIM = 64
HIDDEN_DIM = 128
EPOCHS = 2

LR = 1e-3
WEIGHT_DECAY = 1e-4
GRAD_CLIP = 1.0

LOGIT_CHUNK = 256

# Eval settings
CANDIDATE_TOPK = 200
RECS_K = 20
LAMBDAS = [0.0, 0.5, 0.7, 0.8, 0.9, 1.0]


# ----------------------------
# Build GNN item embedding table aligned to seq-vocab
# ----------------------------
def build_gnn_item_embedding_table(vocab_npz_path, gnn_app_emb_path, emb_dim=64):
    """
    خروجی:
      gnn_table: [n_items, emb_dim] که index آن همان app_idx داخل دیتاست سکوئنسی است (padding=0)
      n_items
    """
    vocab = np.load(vocab_npz_path, allow_pickle=False)
    print("VOCAB keys:", vocab.files, flush=True)

    if "app_idx" not in vocab.files:
        raise ValueError("در VOCAB کلید app_idx پیدا نشد. keys را چاپ کردیم؛ نام درست را جایگزین کن.")

    app_idx = vocab["app_idx"].astype(np.int64)
    n_items = int(app_idx.max()) + 1

    app_ids = None
    if "app_ids" in vocab.files:
        app_ids = vocab["app_ids"].astype(np.int64)
    elif "app_id" in vocab.files:
        app_ids = vocab["app_id"].astype(np.int64)

    gnn_app = np.load(gnn_app_emb_path).astype(np.float32)  # [num_apps, emb_dim]
    if gnn_app.shape[1] != emb_dim:
        raise ValueError(f"GNN emb dim mismatch: got {gnn_app.shape[1]} expected {emb_dim}")

    gnn_table = np.zeros((n_items, emb_dim), dtype=np.float32)

    if app_ids is None:
        # fallback: فرض app_idx == app_id (ممکنه همیشه درست نباشه)
        max_copy = min(n_items, gnn_app.shape[0])
        gnn_table[:max_copy] = gnn_app[:max_copy]
        gnn_table[0] = 0.0
        print("WARNING: app_ids/app_id not found in VOCAB. Used fallback app_idx==app_id.", flush=True)
        return gnn_table, n_items

    # mapping دقیق: (app_id -> app_idx)
    for aid, aidx in zip(app_ids, app_idx):
        if 0 <= aidx < n_items and 0 <= aid < gnn_app.shape[0]:
            gnn_table[aidx] = gnn_app[aid]

    gnn_table[0] = 0.0
    return gnn_table, n_items


# ----------------------------
# Load/align user gnn embedding table
# ----------------------------
def load_user_gnn_table(gnn_user_emb_path, n_users_needed, emb_dim=64):
    """
    user_emb_gnn.npy معمولاً برای 1,000,000 یوزر است.
    offsets هم n_users را مشخص می‌کند.
    ما تا حداقلِ مشترک align می‌کنیم.
    """
    user_gnn = np.load(gnn_user_emb_path).astype(np.float32)  # [N_user_gnn, emb_dim]
    if user_gnn.shape[1] != emb_dim:
        raise ValueError(f"user GNN dim mismatch: got {user_gnn.shape[1]} expected {emb_dim}")

    n = min(n_users_needed, user_gnn.shape[0])
    if n < n_users_needed:
        print(f"WARNING: user_gnn has {user_gnn.shape[0]} rows but need {n_users_needed}. using first {n}.", flush=True)

    return user_gnn[:n], n


# ----------------------------
# Model: GRU4Rec + (item GNN fusion) + (user GNN h0 + user-item dot-term)
# ----------------------------
class GRU4Rec(nn.Module):
    def __init__(
        self,
        n_items,
        n_users,
        emb_dim=64,
        hidden_dim=128,
        gnn_item_table=None,
        gnn_user_table=None,
        freeze_gnn_items=True,
        freeze_gnn_users=True,
        use_user_h0=True,
        use_user_dot_term=True,
    ):
        super().__init__()
        self.n_items = n_items
        self.n_users = n_users
        self.emb_dim = emb_dim
        self.hidden_dim = hidden_dim

        # 1) آیتم embedding سکوئنسیال (trainable)
        self.emb_seq = nn.Embedding(n_items, emb_dim, padding_idx=0)

        # 2) آیتم embedding گرافی (pretrained, usually frozen)
        if gnn_item_table is None:
            self.emb_gnn_item = None
        else:
            self.emb_gnn_item = nn.Embedding.from_pretrained(
                torch.tensor(gnn_item_table, dtype=torch.float32),
                freeze=freeze_gnn_items,
                padding_idx=0,
            )

        # 3) یوزر embedding گرافی (pretrained)
        if gnn_user_table is None:
            self.emb_gnn_user = None
        else:
            self.emb_gnn_user = nn.Embedding.from_pretrained(
                torch.tensor(gnn_user_table, dtype=torch.float32),
                freeze=freeze_gnn_users,
            )

        self.use_user_h0 = use_user_h0 and (self.emb_gnn_user is not None)
        self.use_user_dot_term = use_user_dot_term and (self.emb_gnn_user is not None)

        # GRU
        self.gru = nn.GRU(emb_dim, hidden_dim, batch_first=True)

        # head اصلی (مثل قبل)
        self.out = nn.Linear(hidden_dim, n_items)

        # برای h0 از user_gnn -> hidden_dim
        if self.use_user_h0:
            self.user_to_h0 = nn.Linear(emb_dim, hidden_dim, bias=True)

        # برای term دوم: (W e_u)^T e_j
        # user_gnn -> emb_dim
        if self.use_user_dot_term:
            self.user_to_emb = nn.Linear(emb_dim, emb_dim, bias=False)

    def item_repr_matrix(self):
        """
        ماتریس embedding آیتم‌ها برای dot-term کاربر:
          E_items[j] = e_seq(j) + e_gnn_item(j)  (اگر gnn فعال باشد)
        خروجی: [n_items, emb_dim]
        """
        E = self.emb_seq.weight  # [V,D]
        if self.emb_gnn_item is not None:
            E = E + self.emb_gnn_item.weight
        # padding idx=0 باید صفر بماند (برای احتیاط)
        E = E.clone()
        E[0].zero_()
        return E

    def forward_hidden(self, x, u=None):
        """
        x: [B,L] item_idx
        u: [B] user_idx (offset-index)
        """
        e = self.emb_seq(x)  # [B,L,D]
        if self.emb_gnn_item is not None:
            e = e + self.emb_gnn_item(x)

        h0 = None
        if self.use_user_h0 and (u is not None):
            uemb = self.emb_gnn_user(u)                 # [B,D]
            h0b = self.user_to_h0(uemb).unsqueeze(0)    # [1,B,H]
            h0 = h0b

        h, _ = self.gru(e, h0)  # [B,L,H]
        return h

    def logits_from_hidden(self, h_last, u=None):
        """
        h_last: [B,H]
        u: [B]
        logits = out(h_last) + user_dot_term
        """
        logits = self.out(h_last)  # [B,V]
        if self.use_user_dot_term and (u is not None):
            uemb = self.emb_gnn_user(u)          # [B,D]
            uvec = self.user_to_emb(uemb)        # [B,D]
            E_items = self.item_repr_matrix()    # [V,D]
            logits = logits + (uvec @ E_items.t())  # [B,V]
        return logits


# ----------------------------
# Dataset (teacher forcing) — now returns (u, x, y)
# ----------------------------
class UserSeqDataset(Dataset):
    """
    از هر user:
      padded len = MAX_LEN+1
      x = padded[:-1], y = padded[1:]
    (Right-aligned padding)
    """
    def __init__(self, offsets, apps_flat, user_indices, max_len):
        self.offsets = offsets
        self.apps_flat = apps_flat
        self.user_indices = user_indices
        self.max_len = max_len

    def __len__(self):
        return len(self.user_indices)

    def __getitem__(self, k):
        u = int(self.user_indices[k])
        s, e = self.offsets[u], self.offsets[u + 1]
        seq = self.apps_flat[s:e].astype(np.int64)

        if len(seq) < 2:
            x = np.zeros(self.max_len, dtype=np.int64)
            y = np.zeros(self.max_len, dtype=np.int64)
            return u, x, y

        seq = seq[-(self.max_len + 1):]
        padded = np.zeros(self.max_len + 1, dtype=np.int64)
        padded[-len(seq):] = seq  # right-aligned

        x = padded[:-1]
        y = padded[1:]
        return u, x, y


def collate_fn(batch):
    u = np.array([b[0] for b in batch], dtype=np.int64)
    x = np.stack([b[1] for b in batch])
    y = np.stack([b[2] for b in batch])
    return torch.from_numpy(u).long(), torch.from_numpy(x).long(), torch.from_numpy(y).long()


# ----------------------------
# Split / Popularity / Eval helpers
# ----------------------------
def build_train_val_users(n_users, seed, train_n, val_n):
    rng = np.random.default_rng(seed)
    all_users = np.arange(n_users)
    rng.shuffle(all_users)

    train_n = min(train_n, n_users)
    val_n = min(val_n, n_users - train_n)

    train_users = all_users[:train_n]
    val_users = all_users[train_n:train_n + val_n]
    return train_users, val_users


def compute_popularity_from_users(offsets, apps_flat, user_idx, n_items):
    counts = np.zeros(n_items, dtype=np.int64)
    for u in user_idx:
        s, e = offsets[u], offsets[u + 1]
        seq = apps_flat[s:e]
        if len(seq) == 0:
            continue
        counts += np.bincount(seq, minlength=n_items).astype(np.int64)
    counts[0] = 0
    return counts


def zscore_popularity(pop_counts):
    pop_score = np.log1p(pop_counts.astype(np.float64))
    mu = pop_score[1:].mean()
    sigma = pop_score[1:].std() + 1e-12
    z = (pop_score - mu) / sigma
    z[0] = -1e9
    return z.astype(np.float32)


def make_val_examples(offsets, apps_flat, user_idx, max_len):
    """
    input = seq[:-1]
    target = seq[-1]
    installed_set = set(seq[:-1])
    """
    U, X, T, installed_sets = [], [], [], []
    for u in user_idx:
        s, e = offsets[u], offsets[u + 1]
        seq = apps_flat[s:e]
        if len(seq) < 2:
            continue

        inp = seq[:-1]
        tgt = int(seq[-1])

        inp = inp[-max_len:]
        x = np.zeros(max_len, dtype=np.int64)
        x[-len(inp):] = inp

        U.append(int(u))
        X.append(x)
        T.append(tgt)
        installed_sets.append(set(inp.tolist()))

    return np.array(U, dtype=np.int64), np.stack(X), np.array(T, dtype=np.int64), installed_sets


@torch.no_grad()
def eval_hit10_grid(model, U_val, X_val, T_val, installed_sets, pop_z):
    model.eval()
    pop_t = torch.tensor(pop_z, dtype=torch.float32, device=DEVICE).unsqueeze(0)  # [1,V]

    results = {}
    for lam in LAMBDAS:
        hits = 0
        total = 0

        for i in range(0, len(X_val), 64):
            ub_np = U_val[i:i+64]
            xb_np = X_val[i:i+64]
            tb_np = T_val[i:i+64]
            inst_batch = installed_sets[i:i+64]

            u = torch.from_numpy(ub_np).long().to(DEVICE)  # [B]
            xb = torch.from_numpy(xb_np).long().to(DEVICE)  # [B,L]
            B, L = xb.shape

            h_all = model.forward_hidden(xb, u=u)   # [B,L,H]
            h_last = h_all[:, L-1, :]               # right-aligned padding

            logits = model.logits_from_hidden(h_last, u=u)  # [B,V]
            logits[:, 0] = -1e9

            scores = lam * logits + (1.0 - lam) * pop_t
            scores[:, 0] = -1e9

            topk = torch.topk(scores, k=CANDIDATE_TOPK, dim=1).indices.cpu().numpy()

            for r in range(B):
                target = int(tb_np[r])
                installed = inst_batch[r]

                recs = []
                for item in topk[r]:
                    it = int(item)
                    if it in installed:
                        continue
                    recs.append(it)
                    if len(recs) == RECS_K:
                        break

                if target in recs:
                    hits += 1
                total += 1

        results[lam] = hits / max(total, 1)

    best_lam = max(results, key=lambda k: results[k])
    return results, best_lam, results[best_lam]


# ----------------------------
# Train
# ----------------------------
def train_one_epoch(model, dl, opt, ce):
    model.train()
    total_loss = 0.0
    steps = 0
    t0 = time.time()

    for u, x, y in dl:
        u = u.to(DEVICE)
        x = x.to(DEVICE)
        y = y.to(DEVICE)

        h_all = model.forward_hidden(x, u=u)  # [B,L,H]
        mask = (y != 0)
        if mask.sum() == 0:
            continue

        h2 = h_all[mask]  # [N,H]
        y2 = y[mask]      # [N]

        # برای logits هم باید u را به تعداد N expand کنیم (همان عناصر mask شده)
        u2 = u.unsqueeze(1).expand_as(y)[mask]  # [N]

        loss_sum = 0.0
        cnt = 0
        for s in range(0, h2.size(0), LOGIT_CHUNK):
            e = s + LOGIT_CHUNK
            logits_c = model.logits_from_hidden(h2[s:e], u=u2[s:e])  # [c,V]
            loss_sum = loss_sum + ce(logits_c, y2[s:e])
            cnt += 1
        loss = loss_sum / cnt

        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
        opt.step()

        steps += 1
        total_loss += float(loss.item())

        if steps % 200 == 0:
            print(f"  step {steps:>5} | avg_loss {total_loss/steps:.4f} | elapsed {int(time.time()-t0)}s", flush=True)

    return total_loss / max(steps, 1)


def main():
    # Load cache
    data = np.load(str(CACHE), allow_pickle=False)
    offsets = data["offsets"]
    apps_flat = data["apps_flat"]
    n_users = len(offsets) - 1

    # Load GNN tables
    gnn_item_table, n_items = build_gnn_item_embedding_table(VOCAB, GNN_APP_EMB, emb_dim=EMB_DIM)
    user_gnn_table, n_users_aligned = load_user_gnn_table(GNN_USER_EMB, n_users_needed=n_users, emb_dim=EMB_DIM)

    print("n_users:", n_users, "| aligned_user_gnn:", n_users_aligned, flush=True)
    print("n_items:", n_items, flush=True)
    print("GNN item table:", gnn_item_table.shape, flush=True)
    print("GNN user table:", user_gnn_table.shape, flush=True)

    # Split (حتماً فقط یوزرهای داخل aligned range)
    all_user_ids = np.arange(n_users_aligned)
    train_users, val_users = build_train_val_users(len(all_user_ids), SEED, TRAIN_USERS_N, VAL_USERS_N)

    print("Train users:", len(train_users), "| Val users:", len(val_users), flush=True)
    print("Params:",
          f"max_len={MAX_LEN}, batch={BATCH_SIZE}, emb={EMB_DIM}, hidden={HIDDEN_DIM}, epochs={EPOCHS}, chunk={LOGIT_CHUNK}",
          flush=True)

    # Popularity from train subset
    pop_counts = compute_popularity_from_users(offsets, apps_flat, train_users, n_items)
    pop_z = zscore_popularity(pop_counts)

    # Val examples for next-item eval
    U_val, X_val, T_val, installed_sets = make_val_examples(offsets, apps_flat, val_users, max_len=MAX_LEN)
    print("Val examples (filtered short):", len(X_val), flush=True)

    # DataLoader train
    ds_train = UserSeqDataset(offsets, apps_flat, train_users, max_len=MAX_LEN)
    dl_train = DataLoader(ds_train, batch_size=BATCH_SIZE, shuffle=True, num_workers=0, collate_fn=collate_fn)

    # Model
    model = GRU4Rec(
        n_items=n_items,
        n_users=n_users_aligned,
        emb_dim=EMB_DIM,
        hidden_dim=HIDDEN_DIM,
        gnn_item_table=gnn_item_table,
        gnn_user_table=user_gnn_table,
        freeze_gnn_items=True,
        freeze_gnn_users=True,
        use_user_h0=True,
        use_user_dot_term=True,
    ).to(DEVICE)

    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    ce = nn.CrossEntropyLoss()

    best_hit = -1.0
    best_info = None

    for ep in range(1, EPOCHS + 1):
        print(f"\n=== Epoch {ep}/{EPOCHS} ===", flush=True)
        t0 = time.time()
        avg_loss = train_one_epoch(model, dl_train, opt, ce)
        print(f"Epoch {ep} done | avg_loss={avg_loss:.4f} | time={int(time.time()-t0)}s", flush=True)

        results, best_lam, best_val_hit = eval_hit10_grid(model, U_val, X_val, T_val, installed_sets, pop_z)

        print("Val Hit@10 by lambda:", flush=True)
        for lam in sorted(results.keys()):
            print(f"  lambda={lam:.1f} -> {results[lam]:.4f}", flush=True)
        print(f"BEST lambda={best_lam} | BEST val_hit@10={best_val_hit:.4f}", flush=True)

        if best_val_hit > best_hit:
            best_hit = best_val_hit
            best_info = (ep, best_lam, best_val_hit)
            torch.save({
                "state_dict": model.state_dict(),
                "n_items": n_items,
                "n_users_aligned": int(n_users_aligned),
                "max_len": MAX_LEN,
                "emb_dim": EMB_DIM,
                "hidden_dim": HIDDEN_DIM,
                "best_lambda": float(best_lam),
                "best_val_hit10": float(best_val_hit),
                "seed": SEED,
                "train_users_n": len(train_users),
                "val_users_n": len(val_users),
                "freeze_gnn_items": True,
                "freeze_gnn_users": True,
                "use_user_h0": True,
                "use_user_dot_term": True,
            }, OUT_CKPT)
            print("Saved BEST checkpoint ->", OUT_CKPT, flush=True)

    print("\nDONE.", flush=True)
    if best_info:
        print(f"Best was: epoch={best_info[0]} | lambda={best_info[1]} | hit@10={best_info[2]:.4f}", flush=True)


if __name__ == "__main__":
    main()

# CPU-friendly settings
# ----------------------------
DEVICE = "cpu"

SEED = 42
TRAIN_USERS_N = 100_000
VAL_USERS_N = 5_000

MAX_LEN = 80
BATCH_SIZE = 8
EMB_DIM = 64
HIDDEN_DIM = 128
EPOCHS = 2

LR = 1e-3
WEIGHT_DECAY = 1e-4
GRAD_CLIP = 1.0

LOGIT_CHUNK = 256

# Eval settings
CANDIDATE_TOPK = 200
RECS_K = 10
LAMBDAS = [0.0, 0.5, 0.7, 0.8, 0.9, 1.0]


# ----------------------------
# Build GNN item embedding table aligned to seq-vocab
# ----------------------------
def build_gnn_item_embedding_table(vocab_npz_path, gnn_app_emb_path, emb_dim=64):
    """
    خروجی:
      gnn_table: [n_items, emb_dim] که index آن همان app_idx داخل دیتاست سکوئنسی است (با padding=0)
      n_items
    """
    vocab = np.load(vocab_npz_path, allow_pickle=False)
    print("VOCAB keys:", vocab.files)

    # app_idx لازم است
    if "app_idx" not in vocab.files:
        raise ValueError("در VOCAB کلید app_idx پیدا نشد. keys را نگاه کن و نام درست را بگو.")

    app_idx = vocab["app_idx"].astype(np.int64)
    n_items = int(app_idx.max()) + 1

    # تلاش برای پیدا کردن app_ids
    app_ids = None
    if "app_ids" in vocab.files:
        app_ids = vocab["app_ids"].astype(np.int64)
    elif "app_id" in vocab.files:
        app_ids = vocab["app_id"].astype(np.int64)

    gnn_app = np.load(gnn_app_emb_path).astype(np.float32)  # [num_apps, emb_dim]
    if gnn_app.shape[1] != emb_dim:
        raise ValueError(f"GNN emb dim mismatch: got {gnn_app.shape[1]} expected {emb_dim}")

    gnn_table = np.zeros((n_items, emb_dim), dtype=np.float32)

    if app_ids is None:
        # fallback: فرض می‌کنیم app_idx==app_id (ممکنه همیشه درست نباشه)
        max_copy = min(n_items, gnn_app.shape[0])
        gnn_table[:max_copy] = gnn_app[:max_copy]
        gnn_table[0] = 0.0
        print("WARNING: app_ids not found in VOCAB. Used fallback app_idx==app_id.")
        return gnn_table, n_items

    # mapping دقیق: (app_id -> app_idx)
    # هر app_id باید embedding گرافی خودش را در ردیف app_idx بگیرد.
    for aid, aidx in zip(app_ids, app_idx):
        if 0 <= aidx < n_items and 0 <= aid < gnn_app.shape[0]:
            gnn_table[aidx] = gnn_app[aid]

    gnn_table[0] = 0.0  # padding
    return gnn_table, n_items


# ----------------------------
# Model (GRU4Rec + GNN item emb fusion)
# ----------------------------
class GRU4Rec(nn.Module):
    def __init__(self, n_items, emb_dim=64, hidden_dim=128, gnn_item_table=None, freeze_gnn=True):
        super().__init__()
        self.emb_seq = nn.Embedding(n_items, emb_dim, padding_idx=0)

        if gnn_item_table is None:
            self.emb_gnn = None
        else:
            # gnn_item_table باید [n_items, emb_dim] باشد
            self.emb_gnn = nn.Embedding.from_pretrained(
                torch.tensor(gnn_item_table, dtype=torch.float32),
                freeze=freeze_gnn,
                padding_idx=0
            )

        self.gru = nn.GRU(emb_dim, hidden_dim, batch_first=True)
        self.out = nn.Linear(hidden_dim, n_items)

    def forward_hidden(self, x):
        e = self.emb_seq(x)  # [B,L,D]
        if self.emb_gnn is not None:
            e = e + self.emb_gnn(x)  # ✅ fusion: sum

        h, _ = self.gru(e)   # [B,L,H]
        return h

    def logits_from_hidden(self, h):
        return self.out(h)


# ----------------------------
# Dataset (teacher forcing)
# ----------------------------
class UserSeqDataset(Dataset):
    """
    از هر user:
      padded len = MAX_LEN+1
      x = padded[:-1], y = padded[1:]
    (Right-aligned padding)
    """
    def __init__(self, offsets, apps_flat, user_indices, max_len):
        self.offsets = offsets
        self.apps_flat = apps_flat
        self.user_indices = user_indices
        self.max_len = max_len

    def __len__(self):
        return len(self.user_indices)

    def __getitem__(self, k):
        u = int(self.user_indices[k])
        s, e = self.offsets[u], self.offsets[u + 1]
        seq = self.apps_flat[s:e].astype(np.int64)

        if len(seq) < 2:
            x = np.zeros(self.max_len, dtype=np.int64)
            y = np.zeros(self.max_len, dtype=np.int64)
            return x, y

        seq = seq[-(self.max_len + 1):]
        padded = np.zeros(self.max_len + 1, dtype=np.int64)
        padded[-len(seq):] = seq  # right-aligned

        x = padded[:-1]
        y = padded[1:]
        return x, y


def collate_fn(batch):
    x = np.stack([b[0] for b in batch])
    y = np.stack([b[1] for b in batch])
    return torch.from_numpy(x).long(), torch.from_numpy(y).long()


# ----------------------------
# Split / Popularity / Eval helpers
# ----------------------------
def build_train_val_users(n_users, seed, train_n, val_n):
    rng = np.random.default_rng(seed)
    all_users = np.arange(n_users)
    rng.shuffle(all_users)

    train_n = min(train_n, n_users)
    val_n = min(val_n, n_users - train_n)

    train_users = all_users[:train_n]
    val_users = all_users[train_n:train_n + val_n]
    return train_users, val_users


def compute_popularity_from_users(offsets, apps_flat, user_idx, n_items):
    counts = np.zeros(n_items, dtype=np.int64)
    for u in user_idx:
        s, e = offsets[u], offsets[u + 1]
        seq = apps_flat[s:e]
        if len(seq) == 0:
            continue
        counts += np.bincount(seq, minlength=n_items).astype(np.int64)
    counts[0] = 0
    return counts


def zscore_popularity(pop_counts):
    pop_score = np.log1p(pop_counts.astype(np.float64))
    mu = pop_score[1:].mean()
    sigma = pop_score[1:].std() + 1e-12
    z = (pop_score - mu) / sigma
    z[0] = -1e9
    return z.astype(np.float32)


def make_val_examples(offsets, apps_flat, user_idx, max_len):
    X, T, installed_sets = [], [], []
    for u in user_idx:
        s, e = offsets[u], offsets[u + 1]
        seq = apps_flat[s:e]
        if len(seq) < 2:
            continue

        inp = seq[:-1]
        tgt = int(seq[-1])

        inp = inp[-max_len:]
        x = np.zeros(max_len, dtype=np.int64)
        x[-len(inp):] = inp

        X.append(x)
        T.append(tgt)
        installed_sets.append(set(inp.tolist()))

    return np.stack(X), np.array(T, dtype=np.int64), installed_sets


@torch.no_grad()
def eval_hit10_grid(model, X_val, T_val, installed_sets, pop_z):
    model.eval()
    pop_t = torch.tensor(pop_z, dtype=torch.float32, device=DEVICE).unsqueeze(0)

    results = {}
    for lam in LAMBDAS:
        hits = 0
        total = 0

        for i in range(0, len(X_val), 64):
            xb_np = X_val[i:i+64]
            tb_np = T_val[i:i+64]
            inst_batch = installed_sets[i:i+64]

            xb = torch.from_numpy(xb_np).long().to(DEVICE)
            B, L = xb.shape

            h_all = model.forward_hidden(xb)
            h_last = h_all[:, L-1, :]

            logits = model.logits_from_hidden(h_last)
            logits[:, 0] = -1e9

            scores = lam * logits + (1.0 - lam) * pop_t
            scores[:, 0] = -1e9

            topk = torch.topk(scores, k=CANDIDATE_TOPK, dim=1).indices.cpu().numpy()

            for r in range(B):
                target = int(tb_np[r])
                installed = inst_batch[r]

                recs = []
                for item in topk[r]:
                    it = int(item)
                    if it in installed:
                        continue
                    recs.append(it)
                    if len(recs) == RECS_K:
                        break

                if target in recs:
                    hits += 1
                total += 1

        results[lam] = hits / max(total, 1)

    best_lam = max(results, key=lambda k: results[k])
    return results, best_lam, results[best_lam]


# ----------------------------
# Train
# ----------------------------
def train_one_epoch(model, dl, opt, ce):
    model.train()
    total_loss = 0.0
    steps = 0
    t0 = time.time()

    for x, y in dl:
        x = x.to(DEVICE)
        y = y.to(DEVICE)

        h_all = model.forward_hidden(x)
        mask = (y != 0)
        if mask.sum() == 0:
            continue

        h2 = h_all[mask]
        y2 = y[mask]

        loss_sum = 0.0
        cnt = 0
        for s in range(0, h2.size(0), LOGIT_CHUNK):
            e = s + LOGIT_CHUNK
            logits_c = model.logits_from_hidden(h2[s:e])
            loss_sum = loss_sum + ce(logits_c, y2[s:e])
            cnt += 1
        loss = loss_sum / cnt

        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
        opt.step()

        steps += 1
        total_loss += float(loss.item())

        if steps % 200 == 0:
            print(f"  step {steps:>5} | avg_loss {total_loss/steps:.4f} | elapsed {int(time.time()-t0)}s", flush=True)

    return total_loss / max(steps, 1)


def main():
    # Load cache
    data = np.load(str(CACHE), allow_pickle=False)
    offsets = data["offsets"]
    apps_flat = data["apps_flat"]
    n_users = len(offsets) - 1

    # GNN item table aligned to vocab
    gnn_item_table, n_items = build_gnn_item_embedding_table(VOCAB, GNN_APP_EMB, emb_dim=EMB_DIM)
    print("n_users:", n_users)
    print("n_items:", n_items)
    print("GNN table:", gnn_item_table.shape)

    # Split
    train_users, val_users = build_train_val_users(n_users, SEED, TRAIN_USERS_N, VAL_USERS_N)

    print("Train users:", len(train_users), "| Val users:", len(val_users))
    print("Params:",
          f"max_len={MAX_LEN}, batch={BATCH_SIZE}, emb={EMB_DIM}, hidden={HIDDEN_DIM}, epochs={EPOCHS}, chunk={LOGIT_CHUNK}")

    # Popularity from train subset
    pop_counts = compute_popularity_from_users(offsets, apps_flat, train_users, n_items)
    pop_z = zscore_popularity(pop_counts)

    # Val examples for next-item eval
    X_val, T_val, installed_sets = make_val_examples(offsets, apps_flat, val_users, max_len=MAX_LEN)
    print("Val examples (filtered short):", len(X_val))

    # DataLoader train
    ds_train = UserSeqDataset(offsets, apps_flat, train_users, max_len=MAX_LEN)
    dl_train = DataLoader(ds_train, batch_size=BATCH_SIZE, shuffle=True, num_workers=0, collate_fn=collate_fn)

    # Model (✅ fusion)
    model = GRU4Rec(
        n_items=n_items,
        emb_dim=EMB_DIM,
        hidden_dim=HIDDEN_DIM,
        gnn_item_table=gnn_item_table,
        freeze_gnn=True,   # برای شروع
    ).to(DEVICE)

    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    ce = nn.CrossEntropyLoss()

    best_hit = -1.0
    best_info = None

    for ep in range(1, EPOCHS + 1):
        print(f"\n=== Epoch {ep}/{EPOCHS} ===", flush=True)
        t0 = time.time()
        avg_loss = train_one_epoch(model, dl_train, opt, ce)
        print(f"Epoch {ep} done | avg_loss={avg_loss:.4f} | time={int(time.time()-t0)}s", flush=True)

        results, best_lam, best_val_hit = eval_hit10_grid(model, X_val, T_val, installed_sets, pop_z)

        print("Val Hit@10 by lambda:", flush=True)
        for lam in sorted(results.keys()):
            print(f"  lambda={lam:.1f} -> {results[lam]:.4f}", flush=True)
        print(f"BEST lambda={best_lam} | BEST val_hit@10={best_val_hit:.4f}", flush=True)

        if best_val_hit > best_hit:
            best_hit = best_val_hit
            best_info = (ep, best_lam, best_val_hit)
            torch.save({
                "state_dict": model.state_dict(),
                "n_items": n_items,
                "max_len": MAX_LEN,
                "emb_dim": EMB_DIM,
                "hidden_dim": HIDDEN_DIM,
                "best_lambda": float(best_lam),
                "best_val_hit10": float(best_val_hit),
                "seed": SEED,
                "train_users_n": len(train_users),
                "val_users_n": len(val_users),
                "freeze_gnn": True,
            }, OUT_CKPT)
            print("Saved BEST checkpoint ->", OUT_CKPT, flush=True)

    print("\nDONE.", flush=True)
    if best_info:
        print(f"Best was: epoch={best_info[0]} | lambda={best_info[1]} | hit@10={best_info[2]:.4f}", flush=True)


if __name__ == "__main__":
    main()
