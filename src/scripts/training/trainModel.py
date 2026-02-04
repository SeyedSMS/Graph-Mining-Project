import numpy as np
import torch
import torch.nn as nn
import sys
from pathlib import Path

# Add project root to path for imports
project_root = Path(__file__).parent.parent.parent.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))
from config import PROCESSED_CACHE_IDX, PROCESSED_VOCAB, MODEL_GRU4REC_TINY

CACHE = PROCESSED_CACHE_IDX
VOCAB = PROCESSED_VOCAB
CKPT = MODEL_GRU4REC_TINY

SEED = 42
TRAIN_USERS_N = 20000
VAL_USERS_N = 2000

DEVICE = "cpu"

LAMBDAS = [0.0, 0.3, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]

CANDIDATE_TOPK = 200
RECS_K = 10


# ---------------- Model ----------------
class GRU4Rec(nn.Module):
    def __init__(self, n_items, emb_dim=64, hidden_dim=128):
        super().__init__()
        self.emb = nn.Embedding(n_items, emb_dim, padding_idx=0)
        self.gru = nn.GRU(emb_dim, hidden_dim, batch_first=True)
        self.out = nn.Linear(hidden_dim, n_items)

    def forward_hidden(self, x):
        e = self.emb(x)
        h, _ = self.gru(e)
        return h

    def logits_from_hidden(self, h_last):
        return self.out(h_last)


# ---------------- Data helpers ----------------
def build_train_val_users(n_users, seed=SEED, train_n=TRAIN_USERS_N, val_n=VAL_USERS_N):
    rng = np.random.default_rng(seed)
    all_users = np.arange(n_users)
    rng.shuffle(all_users)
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
    ورودی: inp = seq[:-1]
    هدف:  tgt = seq[-1]
    فیلتر نصب‌شده: فقط اپ‌های inp (نه شامل tgt)
    """
    X = []
    T = []
    installed_sets = []

    for u in user_idx:
        s, e = offsets[u], offsets[u + 1]
        seq = apps_flat[s:e]
        if len(seq) < 2:
            continue

        inp = seq[:-1]
        tgt = int(seq[-1])

        inp = inp[-max_len:]
        x = np.zeros(max_len, dtype=np.int64)
        x[-len(inp):] = inp  # right-aligned

        X.append(x)
        T.append(tgt)
        installed_sets.append(set(inp.tolist()))  # ✅ فقط history، target داخلش نیست

    return np.stack(X), np.array(T, dtype=np.int64), installed_sets


# ---------------- Evaluation ----------------
@torch.no_grad()
def hit10_for_lambda(model, X, T, installed_sets, pop_z, lam, batch_size=64):
    model.eval()
    pop_t = torch.tensor(pop_z, dtype=torch.float32, device=DEVICE).unsqueeze(0)  # [1,V]

    hits = 0
    total = 0

    for i in range(0, len(X), batch_size):
        xb_np = X[i:i + batch_size]
        tb_np = T[i:i + batch_size]
        inst_batch = installed_sets[i:i + batch_size]

        xb = torch.from_numpy(xb_np).long().to(DEVICE)   # [B,L]
        tb = torch.from_numpy(tb_np).long().to(DEVICE)   # [B]

        h_all = model.forward_hidden(xb)                 # [B,L,H]

        # ✅ چون right-aligned padding داریم، "آخرین قدم" همیشه L-1 است
        B, L = xb.shape
        b = torch.arange(B, device=DEVICE)
        h_last = h_all[b, L - 1, :]                      # [B,H]

        logits = model.logits_from_hidden(h_last)        # [B,V]
        logits[:, 0] = -1e9

        scores = lam * logits + (1.0 - lam) * pop_t      # [B,V]
        scores[:, 0] = -1e9

        # topK بزرگ برای اینکه بعد از فیلتر هنوز 10تا داشته باشیم
        topk = torch.topk(scores, k=CANDIDATE_TOPK, dim=1).indices.cpu().numpy()  # [B,topK]

        for r in range(B):
            target = int(tb_np[r])
            installed = inst_batch[r]  # فقط history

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

    return hits / max(total, 1)


def main():
    data = np.load(str(CACHE), allow_pickle=False)
    offsets = data["offsets"]
    apps_flat = data["apps_flat"]
    n_users = len(offsets) - 1

    v = np.load(str(VOCAB), allow_pickle=False)
    n_items = int(v["app_idx"].max()) + 1

    ckpt = torch.load(str(CKPT), map_location=DEVICE)
    max_len = int(ckpt["max_len"])
    emb_dim = int(ckpt["emb_dim"])
    hidden_dim = int(ckpt["hidden_dim"])

    model = GRU4Rec(n_items=n_items, emb_dim=emb_dim, hidden_dim=hidden_dim).to(DEVICE)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()

    train_users, val_users = build_train_val_users(n_users)

    print("n_users:", n_users)
    print("n_items:", n_items)
    print("max_len:", max_len)
    print("Train users:", len(train_users), "| Val users:", len(val_users))
    print("Candidate topK:", CANDIDATE_TOPK, "| Recs K:", RECS_K)

    pop_counts = compute_popularity_from_users(offsets, apps_flat, train_users, n_items)
    pop_z = zscore_popularity(pop_counts)

    X_val, T_val, installed_sets = make_val_examples(offsets, apps_flat, val_users, max_len=max_len)
    print("Val examples (after filtering short seq):", len(X_val))

    best_lam = None
    best_hit = -1.0

    for lam in LAMBDAS:
        h = hit10_for_lambda(model, X_val, T_val, installed_sets, pop_z, lam=lam, batch_size=64)
        print(f"lambda={lam:.1f} -> Hit@10={h:.4f}")
        if h > best_hit:
            best_hit = h
            best_lam = lam

    print("\nBEST:")
    print(f"best_lambda={best_lam} | best_hit@10={best_hit:.4f}")


if __name__ == "__main__":
    main()
